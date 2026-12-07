"""Automated test suite for Food Delivery Rating Analyzer (app.py).

Tests CSV validation, Pandas analytics, Critical AI Rule filtering,
edge cases (praising food while rating delivery 1, empty comment),
post-AI validation against hallucinated IDs and out-of-list labels,
improvement note generation, 5 most negative replies, and Responsible AI checks.
"""

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import app


def make_mock_groq_client(response_payload: dict) -> MagicMock:
    """Create a mock Groq client returning JSON string in chat.completions.create."""
    client = MagicMock()
    message = SimpleNamespace(content=json.dumps(response_payload))
    choice = SimpleNamespace(message=message)
    client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


class TestFoodDeliveryAnalyzer(unittest.TestCase):
    def test_01_load_sample_dataset_valid(self) -> None:
        df, err = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        self.assertIsNone(err)
        self.assertIsNotNone(df)
        self.assertGreaterEqual(len(df), 150)
        self.assertEqual(list(df.columns), app.REQUIRED_COLUMNS)

    def test_02_empty_csv_rejected(self) -> None:
        empty_buf = io.StringIO("")
        df, err = app.load_and_validate_csv(empty_buf)
        self.assertIsNone(df)
        self.assertIn("empty", err.lower())

    def test_03_missing_columns_rejected(self) -> None:
        bad_csv = io.StringIO("order_id,restaurant,comment\nORD1,Test Rest,Cold food\n")
        df, err = app.load_and_validate_csv(bad_csv)
        self.assertIsNone(df)
        self.assertIn("Missing required column(s)", err)
        self.assertIn("delivery_rating", err)

    def test_04_invalid_rating_range_rejected(self) -> None:
        bad_csv = io.StringIO(
            "order_id,restaurant,cuisine,delivery_minutes,food_rating,delivery_rating,comment\n"
            "ORD1,Test Rest,Italian,30,6,2,Too salty\n"
        )
        df, err = app.load_and_validate_csv(bad_csv)
        self.assertIsNone(df)
        self.assertIn("between 1 and 5", err)

    def test_05_pandas_scorecards_and_delivery_link(self) -> None:
        df, err = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        self.assertIsNone(err)
        kpis = app.compute_overall_metrics(df)
        self.assertEqual(kpis["total_orders"], 180)
        self.assertEqual(kpis["low_rated_orders"], 69)

        scorecards = app.compute_restaurant_scorecards(df)
        self.assertEqual(len(scorecards), 6)
        self.assertEqual(int(scorecards["total_orders"].sum()), 180)

        corrs, buckets = app.compute_delivery_time_link(df)
        self.assertIsNotNone(corrs["delivery_rating_corr"])
        self.assertLess(corrs["delivery_rating_corr"], 0)
        self.assertEqual(int(buckets["orders"].sum()), 180)

    def test_06_critical_ai_rule_pandas_filter_first(self) -> None:
        df, _ = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        low_df = app.filter_low_rated_orders(df)
        self.assertEqual(len(low_df), 69)
        self.assertTrue(((low_df["food_rating"] <= 2) | (low_df["delivery_rating"] <= 2)).all())
        # ORD005 has food_rating=4, delivery_rating=5 -> must NOT be in low_df
        self.assertNotIn("ORD005", set(low_df["order_id"]))

    def test_07_edge_case_praise_food_delivery_1_and_empty_comment(self) -> None:
        df, _ = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        low_df = app.filter_low_rated_orders(df)
        edge_df = low_df[low_df["order_id"].isin(["ORD001", "ORD003"])].copy()
        self.assertEqual(len(edge_df), 2)

        mock_client = make_mock_groq_client(
            {
                "classifications": [
                    {
                        "order_id": "ORD001",
                        "root_cause": "Delivery",
                        "reason": "Praised food (5/5) but delivery took 76 minutes (1/5).",
                    },
                    {
                        "order_id": "ORD003",
                        "root_cause": "Other",
                        "reason": "No customer comment provided.",
                    },
                ]
            }
        )
        classified_df, stats, warnings = app.classify_low_rated_orders(mock_client, edge_df)
        self.assertEqual(warnings, [])
        self.assertEqual(stats["hallucinated_ids_rejected"], 0)
        self.assertEqual(
            classified_df.loc[classified_df["order_id"] == "ORD001", "root_cause"].iloc[0],
            "Delivery",
        )
        self.assertEqual(
            classified_df.loc[classified_df["order_id"] == "ORD003", "root_cause"].iloc[0],
            "Other",
        )

        # Verify only needed columns (no restaurant/cuisine) were sent in the user prompt
        sent_kwargs = mock_client.chat.completions.create.call_args.kwargs
        user_msg = sent_kwargs["messages"][1]["content"]
        self.assertNotIn("Royal Biryani Palace", user_msg)
        self.assertNotIn("ORD005", user_msg)

    def test_08_post_ai_validation_rejects_hallucinations_and_invalid_labels(self) -> None:
        df, _ = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        low_df = app.filter_low_rated_orders(df).head(2)
        valid_ids = list(low_df["order_id"])

        mock_client = make_mock_groq_client(
            {
                "classifications": [
                    {"order_id": valid_ids[0], "root_cause": "Delivery", "reason": "Late"},
                    {"order_id": valid_ids[1], "root_cause": "Weather", "reason": "Invalid label"},
                    {"order_id": "ORD999", "root_cause": "Food", "reason": "Hallucinated ID"},
                ]
            }
        )
        classified_df, stats, warnings = app.classify_low_rated_orders(mock_client, low_df)
        self.assertEqual(stats["hallucinated_ids_rejected"], 1)
        self.assertEqual(stats["invalid_labels_rejected"], 1)
        self.assertEqual(stats["missing_fallbacks"], 1)
        self.assertEqual(len(warnings), 3)
        # Second row falls back safely to 'Other'
        self.assertEqual(classified_df.iloc[1]["root_cause"], "Other")

    def test_09_improvement_note_three_actions(self) -> None:
        df, _ = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        low_df = app.filter_low_rated_orders(df)
        low_df["root_cause"] = "Delivery"
        rest_low = low_df[low_df["restaurant"] == "Royal Biryani Palace"]

        mock_client = make_mock_groq_client(
            {
                "summary": "Delivery delays drive most low ratings despite strong food scores.",
                "actions": [
                    {
                        "title": "Tighten Dispatch Prep Buffer",
                        "target_cause": "Delivery",
                        "action_detail": "Start packing 5 minutes earlier for peak dinner slots.",
                    },
                    {
                        "title": "Add Tamper-Evident Drink Seals",
                        "target_cause": "Packaging",
                        "action_detail": "Seal beverage cups with adhesive strips before bagging.",
                    },
                    {
                        "title": "Verify Pot Heat Retention",
                        "target_cause": "Food",
                        "action_detail": "Use insulated foil liners on biryani containers.",
                    },
                ],
            }
        )
        note = app.generate_improvement_note(
            mock_client,
            "Royal Biryani Palace",
            {"total_orders": 30, "low_rated_orders": len(rest_low)},
            rest_low,
        )
        self.assertEqual(len(note["actions"]), 3)
        self.assertIn("Delivery delays", note["summary"])

    def test_10_top5_negative_and_responsible_ai_check(self) -> None:
        df, _ = app.load_and_validate_csv(app.SAMPLE_CSV_PATH)
        low_df = app.filter_low_rated_orders(df)
        low_df["root_cause"] = "Food"
        top5 = app.select_most_negative_orders(low_df, top_n=5)
        self.assertEqual(len(top5), 5)
        # All selected top 5 should have non-empty comments when >= 5 exist
        self.assertTrue((top5["comment"].str.strip() != "").all())

        # Responsible AI helper catches named courier blame and approves constructive replies
        ok_good, _ = app.check_reply_responsible_ai(
            "We apologize for the late delivery and are reviewing our dispatch timing."
        )
        self.assertTrue(ok_good)

        ok_bad, _ = app.check_reply_responsible_ai(
            "Sorry, this was the driver's fault because the delivery boy named Alex was late."
        )
        self.assertFalse(ok_bad)

        # Draft replies validation rejects hallucinated order_id
        payload = {
            "replies": [
                {"order_id": oid, "reply": f"Apologies for order {oid}; we are fixing this."}
                for oid in top5["order_id"]
            ]
            + [{"order_id": "ORD999", "reply": "Hallucinated order reply"}]
        }
        mock_client = make_mock_groq_client(payload)
        replies, rejected = app.draft_negative_replies(mock_client, top5)
        self.assertEqual(len(replies), 5)
        self.assertEqual(rejected, 1)
        self.assertTrue(all(r["rai_passed"] for r in replies))

    def test_11_invalid_json_from_ai_raises_clear_error(self) -> None:
        client = MagicMock()
        message = SimpleNamespace(content="Here is my analysis without JSON")
        choice = SimpleNamespace(message=message)
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])

        with self.assertRaises(ValueError):
            app.call_groq_json(client, "sys", "user")

    def test_12_placeholder_api_key_rejected(self) -> None:
        self.assertEqual(app.get_groq_api_key("gsk_paste_your_real_key_here"), "")
        self.assertEqual(app.get_groq_api_key("your_groq_api_key_here"), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
