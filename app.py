"""Food Delivery Rating Analyzer (AI-53).

Single-file Streamlit application that:
1. Uploads & validates delivery_ratings.csv using Pandas.
2. Computes restaurant scorecards & delivery-time vs. rating links in Pandas.
3. Enforces the Critical AI Rule: filters orders with rating <= 2 in Pandas
   FIRST, then sends only filtered rows/columns to Groq (openai/gpt-oss-20b).
4. Validates every AI root-cause label against the fixed list and verifies
   order IDs to prevent hallucinations.
5. Generates a 3-action restaurant improvement note and constructive replies to
   the 5 most negative comments (without blaming delivery partners by name).
"""

import json
import os
import re
from typing import Any

import pandas as pd
import streamlit as st
from groq import Groq

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback if python-dotenv is absent
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


GROQ_MODEL = "openai/gpt-oss-20b"
SAMPLE_CSV_PATH = os.path.join("data", "delivery_ratings.csv")
REQUIRED_COLUMNS = [
    "order_id",
    "restaurant",
    "cuisine",
    "delivery_minutes",
    "food_rating",
    "delivery_rating",
    "comment",
]
VALID_ROOT_CAUSES = ["Food", "Delivery", "Packaging", "Price", "Other"]
PLACEHOLDER_KEYS = {
    "",
    "gsk_paste_your_real_key_here",
    "your_groq_api_key_here",
    "gsk_your_real_key_here",
}

CLASSIFICATION_SYSTEM_PROMPT = (
    "You are a food delivery operations quality analyst. "
    "Classify each low-rated order into EXACTLY ONE root cause from this fixed list: "
    "['Food', 'Delivery', 'Packaging', 'Price', 'Other']. "
    "Rules:\n"
    "1. Base your label on what caused the low rating (food_rating <= 2 or delivery_rating <= 2).\n"
    "2. If a comment praises the food (e.g., high food_rating) while delivery_rating <= 2 or "
    "the complaint mentions late/slow/wrong-gate delivery, classify as 'Delivery', NOT 'Food'.\n"
    "3. If the comment is empty or whitespace-only, do not invent details; classify as 'Other'.\n"
    "4. Return ONLY valid raw JSON with no markdown or extra prose."
)

IMPROVEMENT_SYSTEM_PROMPT = (
    "You are a restaurant operations advisor. Using ONLY the provided Pandas statistics "
    "and low-rated order comments for one restaurant, write a short diagnostic summary and "
    "EXACTLY 3 concrete, actionable improvements. "
    "Do not invent numbers or blame delivery partners by name. "
    "Return ONLY valid raw JSON."
)

REPLIES_SYSTEM_PROMPT = (
    "You are a customer care specialist writing replies on behalf of a restaurant partner. "
    "For each of the provided negative orders, write a polite, empathetic, constructive reply "
    "(2-3 sentences) addressing the specific concern. "
    "STRICT RULE: Never blame delivery partners, drivers, or couriers by name or shift "
    "personal blame onto individual delivery staff. Focus on restaurant accountability and fixes. "
    "Return ONLY valid raw JSON."
)


def get_groq_api_key(override_key: str = "") -> str:
    """Resolve GROQ_API_KEY safely from override, st.secrets, or .env / environment."""
    if override_key and override_key.strip() not in PLACEHOLDER_KEYS:
        return override_key.strip()

    load_dotenv()

    secret_val = ""
    try:
        secret_val = str(st.secrets.get("GROQ_API_KEY", "") or "").strip()
    except Exception:
        secret_val = ""

    if secret_val and secret_val not in PLACEHOLDER_KEYS:
        return secret_val

    env_val = str(os.getenv("GROQ_API_KEY", "") or "").strip()
    if env_val and env_val not in PLACEHOLDER_KEYS:
        return env_val

    return ""


def load_and_validate_csv(file_source: Any) -> tuple[pd.DataFrame | None, str | None]:
    """Load CSV and validate schema, non-emptiness, and numeric ranges."""
    try:
        df = pd.read_csv(file_source, keep_default_na=True)
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file is empty (no columns or rows found)."
    except pd.errors.ParserError as exc:
        return None, f"Unable to parse CSV file: {exc}"
    except UnicodeDecodeError:
        return None, "File encoding error. Please upload a UTF-8 encoded CSV file."
    except FileNotFoundError:
        return None, f"Sample file not found at '{SAMPLE_CSV_PATH}'."
    except Exception as exc:
        return None, f"Unexpected error reading CSV: {exc}"

    if df.empty:
        return None, "The CSV file contains headers but 0 order rows."

    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            None,
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + f". Expected columns: {', '.join(REQUIRED_COLUMNS)}.",
        )

    cleaned = df[REQUIRED_COLUMNS].copy()
    cleaned["order_id"] = cleaned["order_id"].fillna("").astype(str).str.strip()
    cleaned["restaurant"] = cleaned["restaurant"].fillna("").astype(str).str.strip()
    cleaned["cuisine"] = cleaned["cuisine"].fillna("").astype(str).str.strip()
    cleaned["comment"] = cleaned["comment"].fillna("").astype(str).str.strip()

    if (cleaned["order_id"] == "").any():
        return None, "Some rows have an empty 'order_id'. Every order must have a unique ID."

    if cleaned["order_id"].duplicated().any():
        dup_count = int(cleaned["order_id"].duplicated().sum())
        return None, f"Found {dup_count} duplicate 'order_id' value(s). Order IDs must be unique."

    if (cleaned["restaurant"] == "").any():
        return None, "Some rows have an empty 'restaurant' name."

    for num_col in ["delivery_minutes", "food_rating", "delivery_rating"]:
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")
        if cleaned[num_col].isna().any():
            return None, f"Column '{num_col}' contains non-numeric or missing values."

    if (cleaned["delivery_minutes"] <= 0).any():
        return None, "Column 'delivery_minutes' must contain positive numbers (> 0)."

    invalid_food = ~cleaned["food_rating"].between(1, 5)
    invalid_delivery = ~cleaned["delivery_rating"].between(1, 5)
    if invalid_food.any() or invalid_delivery.any():
        return None, "Columns 'food_rating' and 'delivery_rating' must be between 1 and 5."

    cleaned["delivery_minutes"] = cleaned["delivery_minutes"].round(1)
    cleaned["food_rating"] = cleaned["food_rating"].astype(int)
    cleaned["delivery_rating"] = cleaned["delivery_rating"].astype(int)

    return cleaned, None


def compute_overall_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute high-level KPIs strictly in Pandas."""
    low_mask = (df["food_rating"] <= 2) | (df["delivery_rating"] <= 2)
    total_orders = int(len(df))
    low_rated_orders = int(low_mask.sum())
    low_rated_pct = round((low_rated_orders / total_orders) * 100, 1) if total_orders else 0.0
    return {
        "total_orders": total_orders,
        "low_rated_orders": low_rated_orders,
        "low_rated_pct": low_rated_pct,
        "avg_food_rating": round(float(df["food_rating"].mean()), 2),
        "avg_delivery_rating": round(float(df["delivery_rating"].mean()), 2),
        "avg_delivery_minutes": round(float(df["delivery_minutes"].mean()), 1),
    }


def compute_restaurant_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-restaurant average ratings, delivery times, and low-rating rates in Pandas."""
    temp = df.copy()
    temp["is_low_rated"] = (temp["food_rating"] <= 2) | (temp["delivery_rating"] <= 2)

    scorecards = (
        temp.groupby("restaurant", as_index=False)
        .agg(
            cuisine=("cuisine", lambda s: ", ".join(sorted(set(s)))),
            total_orders=("order_id", "count"),
            low_rated_orders=("is_low_rated", "sum"),
            avg_food_rating=("food_rating", "mean"),
            avg_delivery_rating=("delivery_rating", "mean"),
            avg_delivery_minutes=("delivery_minutes", "mean"),
        )
        .sort_values(by=["low_rated_orders", "avg_delivery_rating"], ascending=[False, True])
    )
    scorecards["low_rated_orders"] = scorecards["low_rated_orders"].astype(int)
    scorecards["low_rating_pct"] = (
        (scorecards["low_rated_orders"] / scorecards["total_orders"]) * 100
    ).round(1)
    scorecards["avg_food_rating"] = scorecards["avg_food_rating"].round(2)
    scorecards["avg_delivery_rating"] = scorecards["avg_delivery_rating"].round(2)
    scorecards["avg_delivery_minutes"] = scorecards["avg_delivery_minutes"].round(1)
    return scorecards.reset_index(drop=True)


def compute_delivery_time_link(df: pd.DataFrame) -> tuple[dict[str, float | None], pd.DataFrame]:
    """Compute correlation and bucketed breakdown between delivery_minutes and ratings in Pandas."""
    corr_delivery = df["delivery_minutes"].corr(df["delivery_rating"])
    corr_food = df["delivery_minutes"].corr(df["food_rating"])

    corrs = {
        "delivery_rating_corr": None if pd.isna(corr_delivery) else round(float(corr_delivery), 3),
        "food_rating_corr": None if pd.isna(corr_food) else round(float(corr_food), 3),
    }

    temp = df.copy()
    temp["is_low_rated"] = (temp["food_rating"] <= 2) | (temp["delivery_rating"] <= 2)
    temp["delivery_bucket"] = pd.cut(
        temp["delivery_minutes"],
        bins=[0, 30, 45, 60, float("inf")],
        labels=["<= 30 min", "31-45 min", "46-60 min", "> 60 min"],
    )

    bucket_df = (
        temp.groupby("delivery_bucket", observed=False, as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_food_rating=("food_rating", "mean"),
            avg_delivery_rating=("delivery_rating", "mean"),
            low_rated_orders=("is_low_rated", "sum"),
        )
    )
    bucket_df["avg_food_rating"] = bucket_df["avg_food_rating"].round(2)
    bucket_df["avg_delivery_rating"] = bucket_df["avg_delivery_rating"].round(2)
    bucket_df["low_rating_pct"] = (
        (bucket_df["low_rated_orders"] / bucket_df["orders"].replace(0, pd.NA)) * 100
    ).fillna(0.0).round(1)
    return corrs, bucket_df


def filter_low_rated_orders(df: pd.DataFrame) -> pd.DataFrame:
    """CRITICAL AI RULE: filter orders with rating <= 2 in Pandas BEFORE calling Groq."""
    low_df = df[(df["food_rating"] <= 2) | (df["delivery_rating"] <= 2)].copy()
    if low_df.empty:
        return low_df
    low_df["min_rating"] = low_df[["food_rating", "delivery_rating"]].min(axis=1)
    low_df["combined_rating"] = low_df["food_rating"] + low_df["delivery_rating"]
    return low_df.reset_index(drop=True)


def select_most_negative_orders(low_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Select the top_n most negative low-rated orders in Pandas (preferring non-empty comments)."""
    if low_df.empty:
        return low_df

    temp = low_df.copy()
    temp["has_comment"] = temp["comment"].str.strip().ne("")
    if "min_rating" not in temp.columns:
        temp["min_rating"] = temp[["food_rating", "delivery_rating"]].min(axis=1)
    if "combined_rating" not in temp.columns:
        temp["combined_rating"] = temp["food_rating"] + temp["delivery_rating"]

    ranked = temp.sort_values(
        by=["has_comment", "combined_rating", "min_rating", "delivery_minutes", "order_id"],
        ascending=[False, True, True, False, True],
    )
    return ranked.head(top_n).drop(columns=["has_comment"]).reset_index(drop=True)


def extract_json_payload(raw_text: str) -> Any:
    """Extract and parse raw JSON even if wrapped in markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Model returned an empty response.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        obj_start = text.find("{")
        obj_end = text.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            return json.loads(text[obj_start : obj_end + 1])
        raise ValueError("Model output was not valid JSON.")


def call_groq_json(client: Groq, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Call Groq API (openai/gpt-oss-20b) and parse strict JSON response."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        # Fallback in case response_format json_object is rejected by an endpoint config
        if "response_format" in str(exc).lower():
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.1,
            )
        else:
            raise

    content = response.choices[0].message.content or ""
    parsed = extract_json_payload(content)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from Groq.")
    return parsed


def normalize_root_cause(label: Any) -> str | None:
    """Validate and normalize a root-cause label against VALID_ROOT_CAUSES."""
    if not isinstance(label, str):
        return None
    cleaned = label.strip().lower()
    mapping = {cause.lower(): cause for cause in VALID_ROOT_CAUSES}
    return mapping.get(cleaned)


def validate_classifications(
    raw_items: Any, expected_order_ids: set[str]
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Validate AI classifications: verify order_id exists and label is in fixed list."""
    valid_map: dict[str, dict[str, str]] = {}
    stats = {"hallucinated_ids_rejected": 0, "invalid_labels_rejected": 0}

    if not isinstance(raw_items, list):
        return valid_map, stats

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        order_id = str(item.get("order_id", "")).strip()
        if order_id not in expected_order_ids:
            stats["hallucinated_ids_rejected"] += 1
            continue

        norm_cause = normalize_root_cause(item.get("root_cause"))
        if norm_cause is None:
            stats["invalid_labels_rejected"] += 1
            continue

        reason = str(item.get("reason", "") or "").strip()
        valid_map[order_id] = {
            "root_cause": norm_cause,
            "reason": reason or "Classified from order feedback.",
        }

    return valid_map, stats


def classify_low_rated_orders(
    client: Groq, low_df: pd.DataFrame, batch_size: int = 20
) -> tuple[pd.DataFrame, dict[str, int], list[str]]:
    """Classify filtered low-rated orders in batches using ONLY needed columns."""
    warnings: list[str] = []
    agg_stats = {
        "hallucinated_ids_rejected": 0,
        "invalid_labels_rejected": 0,
        "missing_fallbacks": 0,
    }
    all_valid: dict[str, dict[str, str]] = {}

    # Send ONLY needed columns from already-filtered low_df (never full CSV)
    payload_cols = ["order_id", "food_rating", "delivery_rating", "delivery_minutes", "comment"]
    records = low_df[payload_cols].to_dict(orient="records")

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        expected_ids = {row["order_id"] for row in batch}

        user_prompt = (
            "Classify each low-rated order below into one of "
            f"{VALID_ROOT_CAUSES}.\n"
            "Return JSON in this exact format:\n"
            '{"classifications": [{"order_id": "ORD001", "root_cause": "Delivery", '
            '"reason": "short 1-line reason"}]}\n\n'
            f"Orders:\n{json.dumps(batch, ensure_ascii=False)}"
        )

        parsed = call_groq_json(client, CLASSIFICATION_SYSTEM_PROMPT, user_prompt)
        batch_valid, batch_stats = validate_classifications(
            parsed.get("classifications"), expected_ids
        )
        all_valid.update(batch_valid)
        agg_stats["hallucinated_ids_rejected"] += batch_stats["hallucinated_ids_rejected"]
        agg_stats["invalid_labels_rejected"] += batch_stats["invalid_labels_rejected"]

    classified_df = low_df.copy()
    causes = []
    reasons = []
    for _, row in classified_df.iterrows():
        oid = row["order_id"]
        if oid in all_valid:
            causes.append(all_valid[oid]["root_cause"])
            reasons.append(all_valid[oid]["reason"])
        else:
            agg_stats["missing_fallbacks"] += 1
            causes.append("Other")
            reasons.append("Fallback label applied after strict post-AI validation.")

    classified_df["root_cause"] = causes
    classified_df["ai_reason"] = reasons

    if agg_stats["hallucinated_ids_rejected"] > 0:
        warnings.append(
            f"Rejected {agg_stats['hallucinated_ids_rejected']} unverified order ID(s) returned by AI."
        )
    if agg_stats["invalid_labels_rejected"] > 0:
        warnings.append(
            f"Rejected {agg_stats['invalid_labels_rejected']} out-of-list root-cause label(s)."
        )
    if agg_stats["missing_fallbacks"] > 0:
        warnings.append(
            f"Applied 'Other' fallback to {agg_stats['missing_fallbacks']} row(s) missing valid AI labels."
        )

    return classified_df, agg_stats, warnings


def generate_improvement_note(
    client: Groq,
    restaurant_name: str,
    restaurant_stats: dict[str, Any],
    restaurant_low_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate a restaurant improvement note with 3 concrete actions."""
    sample_rows = (
        restaurant_low_df[
            ["order_id", "root_cause", "food_rating", "delivery_rating", "delivery_minutes", "comment"]
        ]
        .head(15)
        .to_dict(orient="records")
    )
    user_prompt = (
        f"Restaurant: {restaurant_name}\n"
        f"Pandas Summary Stats: {json.dumps(restaurant_stats, ensure_ascii=False)}\n"
        f"Representative Low-Rated Orders (up to 15): {json.dumps(sample_rows, ensure_ascii=False)}\n\n"
        "Return JSON in this exact format:\n"
        "{\n"
        '  "summary": "2-3 sentence diagnosis grounded in the stats and feedback",\n'
        '  "actions": [\n'
        '    {"title": "Action 1 title", "target_cause": "Food|Delivery|Packaging|Price|Other", '
        '"action_detail": "Specific operational fix"}\n'
        "  ]\n"
        "}\n"
        "Provide EXACTLY 3 items in 'actions'."
    )
    parsed = call_groq_json(client, IMPROVEMENT_SYSTEM_PROMPT, user_prompt)
    summary = str(parsed.get("summary", "") or "").strip()
    actions = parsed.get("actions", [])
    if not summary or not isinstance(actions, list) or len(actions) == 0:
        raise ValueError("AI improvement note did not include a summary and 3 actions.")

    clean_actions = []
    for act in actions[:3]:
        if isinstance(act, dict):
            cause = normalize_root_cause(act.get("target_cause")) or "Other"
            clean_actions.append(
                {
                    "title": str(act.get("title", "Operational Improvement")).strip(),
                    "target_cause": cause,
                    "action_detail": str(act.get("action_detail", "")).strip(),
                }
            )
    return {"summary": summary, "actions": clean_actions}


def check_reply_responsible_ai(reply_text: str) -> tuple[bool, str]:
    """Verify drafted reply does not blame delivery partners by name or use blame tropes."""
    lowered = reply_text.lower()
    disallowed_patterns = [
        r"\bdriver\s+named\b",
        r"\brider\s+named\b",
        r"\bdelivery\s+(?:boy|guy|man|girl|person)\s+(?:named|was|did|failed)\b",
        r"\b(?:driver|rider|courier)'s\s+fault\b",
        r"\bfault\s+of\s+(?:the\s+)?(?:driver|rider|courier|delivery\s+partner)\b",
        r"\bblame\s+(?:the\s+)?(?:driver|rider|courier|delivery\s+partner)\b",
    ]
    for pattern in disallowed_patterns:
        if re.search(pattern, lowered):
            return False, "Flagged potential blame toward delivery partner."
    return True, "Passed (constructive, no named courier blame)"


def draft_negative_replies(
    client: Groq, negative_df: pd.DataFrame
) -> tuple[list[dict[str, Any]], int]:
    """Draft replies for up to 5 most negative orders and verify IDs + Responsible AI rules."""
    cols = ["order_id", "restaurant", "food_rating", "delivery_rating", "root_cause", "comment"]
    records = negative_df[cols].to_dict(orient="records")
    expected_ids = {row["order_id"] for row in records}

    user_prompt = (
        "Draft polite, constructive customer replies for each of these negative orders.\n"
        "Remember: NEVER blame delivery partners by name or shift blame to individual riders.\n"
        "Return JSON in this exact format:\n"
        '{"replies": [{"order_id": "ORD001", "reply": "..."}]}\n\n'
        f"Negative Orders:\n{json.dumps(records, ensure_ascii=False)}"
    )

    parsed = call_groq_json(client, REPLIES_SYSTEM_PROMPT, user_prompt)
    raw_replies = parsed.get("replies", [])
    if not isinstance(raw_replies, list):
        raise ValueError("AI output 'replies' must be a list.")

    reply_map: dict[str, str] = {}
    rejected_ids = 0
    for item in raw_replies:
        if not isinstance(item, dict):
            continue
        oid = str(item.get("order_id", "")).strip()
        if oid not in expected_ids:
            rejected_ids += 1
            continue
        reply_text = str(item.get("reply", "") or "").strip()
        if reply_text:
            reply_map[oid] = reply_text

    final_replies = []
    for row in records:
        oid = row["order_id"]
        reply_text = reply_map.get(
            oid,
            (
                f"Thank you for sharing feedback on order {oid} with {row['restaurant']}. "
                "We sincerely apologize for the experience and are reviewing this internally "
                "to improve our service."
            ),
        )
        passed_rai, rai_note = check_reply_responsible_ai(reply_text)
        final_replies.append(
            {
                "order_id": oid,
                "restaurant": row["restaurant"],
                "food_rating": row["food_rating"],
                "delivery_rating": row["delivery_rating"],
                "root_cause": row.get("root_cause", "Other"),
                "comment": row["comment"] or "(No comment provided)",
                "reply": reply_text,
                "rai_passed": passed_rai,
                "rai_note": rai_note,
            }
        )

    return final_replies, rejected_ids


def build_download_report(
    restaurant_name: str,
    restaurant_stats: dict[str, Any],
    improvement_note: dict[str, Any] | None,
    replies: list[dict[str, Any]] | None,
) -> str:
    """Format improvement note and drafted replies into a clean Markdown report."""
    lines = [
        f"# Food Delivery Rating Analyzer Report — {restaurant_name}",
        "",
        "## Restaurant Performance Summary (Pandas)",
        f"- Total Orders: {restaurant_stats.get('total_orders', 0)}",
        f"- Low-Rated Orders (<= 2): {restaurant_stats.get('low_rated_orders', 0)} ({restaurant_stats.get('low_rating_pct', 0)}%)",
        f"- Average Food Rating: {restaurant_stats.get('avg_food_rating', 'N/A')} / 5",
        f"- Average Delivery Rating: {restaurant_stats.get('avg_delivery_rating', 'N/A')} / 5",
        f"- Average Delivery Time: {restaurant_stats.get('avg_delivery_minutes', 'N/A')} min",
        "",
    ]

    if improvement_note:
        lines.extend(
            [
                "## Restaurant Improvement Note",
                improvement_note["summary"],
                "",
                "### 3 Recommended Actions",
            ]
        )
        for idx, action in enumerate(improvement_note["actions"], start=1):
            lines.append(
                f"{idx}. **{action['title']}** (*Target: {action['target_cause']}*) — {action['action_detail']}"
            )
        lines.append("")

    if replies:
        lines.append("## Drafted Replies to 5 Most Negative Comments")
        for item in replies:
            lines.extend(
                [
                    f"### Order {item['order_id']} — {item['restaurant']} "
                    f"(Food: {item['food_rating']}/5, Delivery: {item['delivery_rating']}/5, Cause: {item['root_cause']})",
                    f"- **Customer Comment:** {item['comment']}",
                    f"- **Drafted Reply:** {item['reply']}",
                    f"- **Responsible AI Check:** {item['rai_note']}",
                    "",
                ]
            )

    return "\n".join(lines)


def main() -> None:
    st.set_page_config(
        page_title="Food Delivery Rating Analyzer | AI-53",
        page_icon="🍽️",
        layout="wide",
    )

    st.title("🍽️ Food Delivery Rating Analyzer")
    st.caption(
        "Find why delivery orders receive low ratings (<= 2), inspect restaurant scorecards "
        "in Pandas, classify root causes via Groq (`openai/gpt-oss-20b`), and draft constructive fixes."
    )

    with st.sidebar:
        st.header("Configuration")
        use_sample = st.checkbox(
            "Load sample dataset (data/delivery_ratings.csv)",
            value=True,
            help="Uncheck or upload your own CSV in the main panel.",
        )
        session_key = st.text_input(
            "Optional Groq API Key (session only)",
            type="password",
            help="Reads GROQ_API_KEY from st.secrets or .env by default.",
        )
        api_key = get_groq_api_key(session_key)
        if api_key:
            st.success("GROQ_API_KEY detected.")
        else:
            st.warning("GROQ_API_KEY not configured yet (set in .streamlit/secrets.toml or .env).")

        st.markdown("---")
        st.markdown(f"**Model:** `{GROQ_MODEL}`")
        st.markdown("**AI Rule:** Only rows with `food_rating <= 2` or `delivery_rating <= 2` are sent to Groq.")

    st.subheader("1. Upload & Validate CSV Dataset")
    uploaded_file = st.file_uploader(
        "Upload delivery_ratings.csv",
        type=["csv"],
        help="Required columns: order_id, restaurant, cuisine, delivery_minutes, food_rating, delivery_rating, comment",
    )

    file_source: Any = None
    source_label = ""
    if uploaded_file is not None:
        file_source = uploaded_file
        source_label = f"Uploaded file: `{uploaded_file.name}`"
    elif use_sample:
        file_source = SAMPLE_CSV_PATH
        source_label = f"Sample dataset: `{SAMPLE_CSV_PATH}`"

    if file_source is None:
        st.info("Upload a `delivery_ratings.csv` file or enable the sample dataset checkbox in the sidebar.")
        return

    df, err_msg = load_and_validate_csv(file_source)
    if err_msg or df is None:
        st.error(err_msg or "Failed to load CSV.")
        return

    st.success(f"Loaded {len(df)} valid order rows ({source_label}).")
    st.dataframe(df, use_container_width=True, height=260)

    # Clear cached AI results if dataset changes
    dataset_sig = f"{source_label}:{len(df)}:{df['order_id'].iloc[0]}:{df['order_id'].iloc[-1]}"
    if st.session_state.get("dataset_sig") != dataset_sig:
        st.session_state["dataset_sig"] = dataset_sig
        st.session_state.pop("classified_df", None)
        st.session_state.pop("classification_warnings", None)
        st.session_state.pop("improvement_note", None)
        st.session_state.pop("improvement_restaurant", None)
        st.session_state.pop("negative_replies", None)

    # 2. Pandas Scorecards & Delivery Time Analysis
    st.subheader("2. Restaurant Scorecards & Delivery Time Link (Computed in Pandas)")
    kpis = compute_overall_metrics(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Orders", kpis["total_orders"])
    c2.metric("Low-Rated Orders (<= 2)", f"{kpis['low_rated_orders']} ({kpis['low_rated_pct']}%)")
    c3.metric("Avg Food Rating", f"{kpis['avg_food_rating']} / 5")
    c4.metric("Avg Delivery Rating", f"{kpis['avg_delivery_rating']} / 5")
    c5.metric("Avg Delivery Time", f"{kpis['avg_delivery_minutes']} min")

    scorecards_df = compute_restaurant_scorecards(df)
    st.markdown("#### Restaurant Scorecards")
    card_cols = st.columns(min(3, max(1, len(scorecards_df))))
    for idx, row in scorecards_df.iterrows():
        col = card_cols[idx % len(card_cols)]
        with col:
            with st.container(border=True):
                st.markdown(f"**{row['restaurant']}**")
                st.caption(f"Cuisine: {row['cuisine']} • Orders: {row['total_orders']}")
                m1, m2 = st.columns(2)
                m1.metric("Food Avg", f"{row['avg_food_rating']}/5")
                m2.metric("Delivery Avg", f"{row['avg_delivery_rating']}/5")
                st.write(
                    f"Low-Rated: **{row['low_rated_orders']}** ({row['low_rating_pct']}%) • "
                    f"Avg Time: **{row['avg_delivery_minutes']} min**"
                )

    with st.expander("View Full Restaurant Scorecard Table"):
        st.dataframe(scorecards_df, use_container_width=True)

    corrs, bucket_df = compute_delivery_time_link(df)
    st.markdown("#### Delivery Time vs. Rating Link")
    l1, l2 = st.columns([1, 2])
    with l1:
        d_corr = corrs["delivery_rating_corr"]
        f_corr = corrs["food_rating_corr"]
        st.metric(
            "Corr(delivery_minutes, delivery_rating)",
            f"{d_corr}" if d_corr is not None else "N/A",
        )
        st.metric(
            "Corr(delivery_minutes, food_rating)",
            f"{f_corr}" if f_corr is not None else "N/A",
        )
        if d_corr is not None and d_corr < -0.25:
            st.info("Negative correlation confirms longer delivery times reduce delivery ratings.")
        st.dataframe(bucket_df, use_container_width=True, hide_index=True)
    with l2:
        chart_df = bucket_df.set_index("delivery_bucket")[["avg_food_rating", "avg_delivery_rating"]]
        st.bar_chart(chart_df)

    # 3. Critical AI Rule: Filter in Pandas FIRST
    st.subheader("3. Low-Rated Order Root-Cause Analysis (Groq AI)")
    low_df = filter_low_rated_orders(df)
    if low_df.empty:
        st.info("No orders with food_rating <= 2 or delivery_rating <= 2 were found. Nothing sent to Groq.")
        return

    st.write(
        f"Pandas filtered **{len(low_df)}** low-rated order(s) out of {len(df)} total orders "
        "(only orders with rating <= 2 are sent to Groq)."
    )

    if st.button("Classify Low-Rated Root Causes with Groq", type="primary"):
        if not api_key:
            st.error("Missing GROQ_API_KEY. Set it in `.streamlit/secrets.toml`, `.env`, or the sidebar.")
        else:
            with st.spinner(f"Classifying {len(low_df)} low-rated orders via {GROQ_MODEL}..."):
                try:
                    client = Groq(api_key=api_key)
                    classified_df, _stats, warn_list = classify_low_rated_orders(client, low_df)
                    st.session_state["classified_df"] = classified_df
                    st.session_state["classification_warnings"] = warn_list
                    # Reset downstream restaurant note/replies so they use fresh classifications
                    st.session_state.pop("improvement_note", None)
                    st.session_state.pop("negative_replies", None)
                except Exception as exc:
                    st.error(f"Groq API error during classification: {exc}")

    classified_df: pd.DataFrame | None = st.session_state.get("classified_df")
    if classified_df is not None:
        for warn in st.session_state.get("classification_warnings", []):
            st.warning(warn)

        # All counts & charts computed in Pandas
        cause_counts = (
            classified_df["root_cause"]
            .value_counts()
            .reindex(VALID_ROOT_CAUSES, fill_value=0)
            .rename_axis("root_cause")
            .reset_index(name="count")
        )
        by_rest_cause = pd.crosstab(classified_df["restaurant"], classified_df["root_cause"])
        for cause in VALID_ROOT_CAUSES:
            if cause not in by_rest_cause.columns:
                by_rest_cause[cause] = 0
        by_rest_cause = by_rest_cause[VALID_ROOT_CAUSES]

        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("#### Overall Root-Cause Chart")
            st.bar_chart(cause_counts.set_index("root_cause")["count"])
        with ch2:
            st.markdown("#### Root Causes by Restaurant")
            st.bar_chart(by_rest_cause)

        st.dataframe(
            classified_df[
                [
                    "order_id",
                    "restaurant",
                    "food_rating",
                    "delivery_rating",
                    "delivery_minutes",
                    "root_cause",
                    "ai_reason",
                    "comment",
                ]
            ],
            use_container_width=True,
            height=280,
        )

        st.download_button(
            "Download Classified Low-Rated Orders (CSV)",
            data=classified_df.to_csv(index=False).encode("utf-8"),
            file_name="low_rated_root_causes.csv",
            mime="text/csv",
        )

        # 4. Restaurant Improvement Note & 5 Most Negative Replies
        st.subheader("4. Restaurant Improvement Note & Customer Replies")
        restaurants_with_low = sorted(classified_df["restaurant"].unique().tolist())
        selected_restaurant = st.selectbox(
            "Select restaurant for improvement note (3 actions)",
            options=restaurants_with_low,
        )

        rest_row = scorecards_df[scorecards_df["restaurant"] == selected_restaurant].iloc[0].to_dict()
        rest_low_df = classified_df[classified_df["restaurant"] == selected_restaurant]
        rest_cause_counts = rest_low_df["root_cause"].value_counts().to_dict()
        rest_stats_payload = {
            "total_orders": int(rest_row["total_orders"]),
            "low_rated_orders": int(rest_row["low_rated_orders"]),
            "low_rating_pct": float(rest_row["low_rating_pct"]),
            "avg_food_rating": float(rest_row["avg_food_rating"]),
            "avg_delivery_rating": float(rest_row["avg_delivery_rating"]),
            "avg_delivery_minutes": float(rest_row["avg_delivery_minutes"]),
            "root_cause_counts": rest_cause_counts,
        }

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Generate 3-Action Improvement Note"):
                if not api_key:
                    st.error("Missing GROQ_API_KEY.")
                else:
                    with st.spinner(f"Generating improvement note for {selected_restaurant}..."):
                        try:
                            client = Groq(api_key=api_key)
                            note = generate_improvement_note(
                                client, selected_restaurant, rest_stats_payload, rest_low_df
                            )
                            st.session_state["improvement_note"] = note
                            st.session_state["improvement_restaurant"] = selected_restaurant
                        except Exception as exc:
                            st.error(f"Groq API error generating improvement note: {exc}")

        with b2:
            if st.button("Draft Replies to 5 Most Negative Comments"):
                if not api_key:
                    st.error("Missing GROQ_API_KEY.")
                else:
                    top5_negative = select_most_negative_orders(classified_df, top_n=5)
                    with st.spinner("Drafting constructive replies for top 5 negative orders..."):
                        try:
                            client = Groq(api_key=api_key)
                            replies, rejected_id_cnt = draft_negative_replies(client, top5_negative)
                            if rejected_id_cnt > 0:
                                st.warning(
                                    f"Rejected {rejected_id_cnt} hallucinated order ID(s) in reply output."
                                )
                            st.session_state["negative_replies"] = replies
                        except Exception as exc:
                            st.error(f"Groq API error drafting replies: {exc}")

        improvement_note = st.session_state.get("improvement_note")
        if improvement_note and st.session_state.get("improvement_restaurant") == selected_restaurant:
            st.markdown(f"#### Improvement Note: {selected_restaurant}")
            st.info(improvement_note["summary"])
            for idx, act in enumerate(improvement_note["actions"], start=1):
                st.markdown(
                    f"**Action {idx}: {act['title']}** (`{act['target_cause']}`)  \n"
                    f"{act['action_detail']}"
                )

        negative_replies = st.session_state.get("negative_replies")
        if negative_replies:
            st.markdown("#### Draft Replies to 5 Most Negative Comments")
            for item in negative_replies:
                with st.container(border=True):
                    st.markdown(
                        f"**{item['order_id']}** • {item['restaurant']} • "
                        f"Food `{item['food_rating']}/5` | Delivery `{item['delivery_rating']}/5` | "
                        f"Cause: `{item['root_cause']}`"
                    )
                    st.caption(f"Customer Comment: {item['comment']}")
                    st.write(f"**Suggested Reply:** {item['reply']}")
                    if item["rai_passed"]:
                        st.caption(f"✅ Responsible AI Check: {item['rai_note']}")
                    else:
                        st.warning(f"⚠️ Responsible AI Check: {item['rai_note']}")

        if (
            improvement_note and st.session_state.get("improvement_restaurant") == selected_restaurant
        ) or negative_replies:
            report_md = build_download_report(
                selected_restaurant,
                rest_stats_payload,
                improvement_note
                if st.session_state.get("improvement_restaurant") == selected_restaurant
                else None,
                negative_replies,
            )
            st.download_button(
                "Download Improvement Note & Replies (.md)",
                data=report_md.encode("utf-8"),
                file_name="improvement_note_and_replies.md",
                mime="text/markdown",
            )

    st.markdown("---")
    st.caption(
        "Responsible AI Notice: Only orders with food_rating <= 2 or delivery_rating <= 2 are sent "
        "to Groq after Pandas filtering. All totals, averages, and correlations are computed in Pandas. "
        "Root-cause labels are strictly validated, hallucinated order IDs are rejected, replies never "
        "blame delivery partners by name, and no personal/confidential data should be uploaded."
    )


if __name__ == "__main__":
    main()
