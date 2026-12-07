# Food Delivery Rating Analyzer (`AI-53`)

A Streamlit + Pandas + Groq AI web application that helps restaurant partners diagnose why delivery orders receive low ratings (`<= 2`), quantify the relationship between delivery duration and customer ratings, classify low-rated feedback into fixed root-cause categories, generate a 3-action improvement plan, and draft constructive replies to the 5 most negative comments.

---

## 1. Problem & Dataset Source

- **Problem:** Restaurant partners receive mixed numerical ratings (`food_rating`, `delivery_rating`) alongside free-text comments and need a reliable, hallucination-safe way to separate food quality, delivery delays, packaging failures, pricing complaints, and other operational issues.
- **Dataset Source:** Synthetic dataset generated deterministically by `generate_data.py` and saved to `data/delivery_ratings.csv`.
  - **Rows:** `180` orders (exceeds the 150-row minimum), with `69` low-rated orders (`food_rating <= 2` or `delivery_rating <= 2`).
  - **Columns:** `order_id`, `restaurant`, `cuisine`, `delivery_minutes`, `food_rating`, `delivery_rating`, `comment`.
  - **Privacy:** 100% synthetic data containing zero real customer, restaurant, or delivery partner personal information.

---

## 2. AI Workflow & Prompts

The application enforces strict separation between deterministic analytics (Pandas) and language understanding (Groq):

1. **CSV Upload & Schema Validation (Pandas):** Validates `st.file_uploader` CSV or `data/delivery_ratings.csv` for non-emptiness, required columns, unique `order_id`, positive `delivery_minutes`, and ratings in `1..5`.
2. **Restaurant Scorecards & Delivery Link (Pandas):** Computes per-restaurant averages, low-rating percentages, Pearson correlation (`delivery_minutes` vs. `delivery_rating` = `-0.615`), and bucketed delivery-time charts strictly in Pandas.
3. **Critical AI Rule Filter (Pandas First):** Filters rows where `food_rating <= 2` or `delivery_rating <= 2` **before** calling Groq. High/moderate-rated orders are never sent for root-cause analysis, and prompts receive only the needed columns—never the full CSV.
4. **Root-Cause Classification & Post-AI Validation (Groq + Python):** Classifies each low-rated order into the fixed list `['Food', 'Delivery', 'Packaging', 'Price', 'Other']`, rejects any hallucinated `order_id` or out-of-list label, and computes all root-cause charts in Pandas.
5. **Improvement Note & Top-5 Replies (Groq + Python):** Produces a 3-action restaurant improvement note from Pandas stats + that restaurant's low-rated feedback, drafts empathetic replies for the 5 most negative comments selected by Pandas, and provides `.csv` / `.md` downloads.

All exact system and user prompts are documented in [`prompts/prompts.md`](prompts/prompts.md).

---

## 3. Model Used

- **Provider:** Groq API (`groq` Python SDK)
- **Model:** `openai/gpt-oss-20b`
- **API Key Management:** Loaded securely from `st.secrets["GROQ_API_KEY"]` or `.env` (`GROQ_API_KEY`), with zero hardcoded or committed secrets (`.streamlit/secrets.toml` and `.env` are excluded in `.gitignore`).

---

## 4. Test Results Summary

- **Automated Test Suite:** `python -m unittest test_app.py -v` -> **12 / 12 tests passed** (using synthetic data and mocked Groq JSON responses for offline verification).
- **Coverage:** Schema validation, empty/malformed CSV handling, Pandas scorecard & correlation calculations, Critical AI Rule filtering, edge cases (`ORD001` food-praise/delivery-1 and `ORD003` empty comment), hallucinated ID/label rejection, 3-action note parsing, top-5 reply selection, and Responsible AI checks.
- See [`test-log.md`](test-log.md) for the complete 12-row test table.

---

## 5. Prompt Improvement & Re-Test

- **What Changed:** Tightened `CLASSIFICATION_SYSTEM_PROMPT` (v1 -> v2) by adding explicit edge-case rules requiring mixed-sentiment reviews (`food_rating = 5`, `delivery_rating = 1`) to be labeled `Delivery` (not `Food`) and empty comments to be labeled `Other` without inventing defects.
- **Outcome:** Re-running the edge-case verification in `test_app.py` (`test_07`) confirmed clean label alignment (`ORD001` -> `Delivery`, `ORD003` -> `Other`) and minimal prompt payloads. Live Groq API verification on `openai/gpt-oss-20b` requires adding your `GROQ_API_KEY` locally or in Streamlit Cloud Secrets.

---

## 6. Responsible AI Checks

- **No Blaming Delivery Partners by Name:** `REPLIES_SYSTEM_PROMPT` prohibits naming or blaming individual couriers/riders, and `check_reply_responsible_ai()` in `app.py` checks every generated reply before display.
- **Manual Ground-Truth Check of 15 Labels:** Audited 15 low-rated rows (`ORD001`–`ORD034`) in [`test-log.md`](test-log.md) against the 5-label taxonomy.
- **No Personal or Confidential Data:** Sample dataset and test inputs contain strictly synthetic order IDs, restaurants, and generic comments.

---

## 7. Run Locally & Live App Link

```bash
pip install -r requirements.txt
python generate_data.py
python -m streamlit run app.py
```

- **Live App Link:** `[Pending Streamlit Community Cloud deployment — paste your https://<app-name>.streamlit.app URL here after deploying with GROQ_API_KEY in App Secrets]`
