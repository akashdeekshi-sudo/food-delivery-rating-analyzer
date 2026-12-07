# Test Log — Food Delivery Rating Analyzer (`AI-53`)

**Verification Scope:** Automated unit & integration tests (`test_app.py`) executed locally against `app.py` and `data/delivery_ratings.csv`, with Groq API calls mocked via `unittest.mock.MagicMock` (live Groq API calls require setting a real `GROQ_API_KEY` in `.streamlit/secrets.toml` or `.env`).

## 1. Test Cases (12 Tests Run)

| Test # | Input | Expected Result | Actual Result (Pass/Fail) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Load sample dataset `data/delivery_ratings.csv` (180 rows) | Validates all 7 required columns and loads 180 rows cleanly | **Pass** | Verified `len(df) == 180` and exact column order |
| 2 | Upload completely empty CSV file (`""`) | Clear error message in UI without crashing | **Pass** | Returns `"The uploaded CSV file is empty (no columns or rows found)."` |
| 3 | Upload CSV missing `delivery_rating` and `food_rating` | Clear error listing exact missing columns | **Pass** | Returns `"Missing required column(s): ..."` |
| 4 | Upload CSV with out-of-range rating (`food_rating = 6`) | Clear validation error rejecting rating outside 1–5 | **Pass** | Returns `"Columns 'food_rating' and 'delivery_rating' must be between 1 and 5."` |
| 5 | Compute restaurant scorecards & delivery-time link on 180 rows | Exact Pandas metrics & negative delivery correlation computed without LLM | **Pass** | Verified 6 restaurants, 69 low-rated orders, `corr = -0.615` |
| 6 | Apply Critical AI Rule (`filter_low_rated_orders`) on 180 rows | Retains only rows with `food_rating <= 2` or `delivery_rating <= 2`; excludes `ORD005` (4/5) | **Pass** | Exactly 69 rows retained; `ORD005` excluded |
| 7 | **Edge Case 1 & 2:** `ORD001` (praises food `5/5`, `delivery_rating = 1`) + `ORD003` (empty comment `""`, `2/2`) | `ORD001` classified as `Delivery` (not `Food`), `ORD003` as `Other`; only needed columns sent | **Pass** | Verified with mocked Groq output & prompt payload inspection (no restaurant name or `ORD005` leaked) |
| 8 | AI returns hallucinated `order_id` (`ORD999`) & invalid label (`"Weather"`) | Rejects `ORD999` and `"Weather"`, applies safe `"Other"` fallback, emits warnings | **Pass** | `hallucinated_ids_rejected == 1`, `invalid_labels_rejected == 1`, `missing_fallbacks == 1` |
| 9 | Generate 3-action improvement note for `Royal Biryani Palace` | Returns summary + exactly 3 structured actions grounded in Pandas stats | **Pass** | Verified 3 valid actions returned and parsed |
| 10 | Select 5 most negative comments & draft replies (`draft_negative_replies`) | Ranks lowest combined ratings with non-empty comments; rejects `ORD999`; passes Responsible AI check | **Pass** | `check_reply_responsible_ai` passes constructive replies and flags `"driver's fault"` / named courier blame |
| 11 | Groq returns non-JSON prose (`"Here is my analysis without JSON"`) | Raises `ValueError` caught by UI with clear error message | **Pass** | Verified `ValueError` raised cleanly by `call_groq_json` |
| 12 | Placeholder `GROQ_API_KEY` (`gsk_paste_your_real_key_here`, `your_groq_api_key_here`) | Treated as unconfigured key (`""`) rather than calling Groq with fake key | **Pass** | Verified `get_groq_api_key` returns `""` |

**Automated Test Execution Summary:** `python -m unittest test_app.py -v` -> **12/12 passed** (`Ran 12 tests in 1.030s — OK`).

---

## 2. Prompt Improvement & Honest Re-Test Report

- **Prompt Changed:** `CLASSIFICATION_SYSTEM_PROMPT` in `app.py` (documented in `prompts/prompts.md`, v1 -> v2).
- **What Changed:** Added two explicit rules:
  - *"If a comment praises the food (e.g., high food_rating) while delivery_rating <= 2 or the complaint mentions late/slow/wrong-gate delivery, classify as 'Delivery', NOT 'Food'."*
  - *"If the comment is empty or whitespace-only, do not invent details; classify as 'Other'."*
- **Honest Assessment:** Tightening these two rules eliminated ambiguity on our two required edge cases (`ORD001`/`ORD002` mixed-sentiment reviews and `ORD003`/`ORD004` empty-comment rows) in mocked/structural verification, ensuring the prompt explicitly enforces `"Delivery"` and `"Other"` rather than guessing `"Food"`. Because no live `GROQ_API_KEY` was configured in this local environment, live end-to-end LLM accuracy on `openai/gpt-oss-20b` must be confirmed once you paste your key into `.streamlit/secrets.toml` and run `python -m streamlit run app.py`.

---

## 3. Responsible AI Manual Check of 15 Low-Rated Orders

Manual ground-truth audit of the first 15 low-rated rows from `data/delivery_ratings.csv` against the fixed label set `["Food", "Delivery", "Packaging", "Price", "Other"]` (verified free of any real personal or courier names):

| # | Order ID | Food / Delivery Rating | Mins | Comment Summary | Expected Ground-Truth Label |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | `ORD001` | 5 / 1 | 76 | Biryani tasted amazing, delivery took 76 minutes | `Delivery` |
| 2 | `ORD002` | 5 / 1 | 68 | Loved wood-fired pizza flavor, over-an-hour delay | `Delivery` |
| 3 | `ORD003` | 2 / 2 | 54 | *(Empty comment)* | `Other` |
| 4 | `ORD004` | 1 / 2 | 62 | *(Empty comment)* | `Other` |
| 5 | `ORD006` | 2 / 1 | 32 | Drink cup had no tamper seal and leaked inside bag | `Packaging` |
| 6 | `ORD008` | 5 / 1 | 53 | Waited over an hour, order left unattended at lobby | `Delivery` |
| 7 | `ORD011` | 2 / 4 | 33 | Curry was overly salty and lukewarm | `Food` |
| 8 | `ORD014` | 1 / 3 | 24 | Chicken pieces were tough and lukewarm inside biryani pot | `Food` |
| 9 | `ORD018` | 2 / 1 | 26 | Packaging lacked proper insulation and containers cracked | `Packaging` |
| 10 | `ORD021` | 3 / 2 | 42 | Foil wrap torn and food spilled inside outer carton | `Packaging` |
| 11 | `ORD023` | 2 / 3 | 35 | Paneer tasted stale and rubbery | `Food` |
| 12 | `ORD026` | 2 / 5 | 22 | Paneer tasted stale and rubbery | `Food` |
| 13 | `ORD029` | 1 / 3 | 33 | Burger patty dry and overcooked, fries limp and cold | `Food` |
| 14 | `ORD033` | 2 / 3 | 45 | Disappointing overall experience | `Other` |
| 15 | `ORD034` | 1 / 5 | 32 | Garlic bread rock hard and lasagna lukewarm inside | `Food` |
