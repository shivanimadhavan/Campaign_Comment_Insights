# Campaign Comment Insights

**WEFRA LIFE Innovation Hub — Junior Software Developer Case Study**  
**Client:** Halvoria Pharma (fictional)  
**Stack:** Python, SQLite, SQLAlchemy, pandas, Google Gemini Batch API, openFDA, Streamlit

## 1. Project overview

This project turns social-media campaign exports into a reusable data pipeline and dashboard for three over-the-counter products: **Calmeryn Night**, **Gastrelle**, and **Dermolyx**. It handles duplicate, missing, inconsistent, and edited records; classifies German and English customer comments with Gemini; and supplements the results with public openFDA adverse-event reaction counts.

The most important use case is **finding comments that might describe a side effect and making them available for human review**. The prompt favors sensitivity over certainty: a plausible adverse reaction should be flagged even if the relationship to the product is uncertain. These flags are screening results, **not medical diagnoses or confirmation that a product caused a reaction**.

### How the solution meets the case

| Case requirement | Implementation |
|---|---|
| Relational database | Six SQLAlchemy/SQLite tables with primary keys and validated foreign keys |
| Data cleaning | `src/pipeline.py`, with per-delivery JSON ingestion reports and decisions documented below |
| Public API | `src/fda_client.py` retrieves aggregated ingredient-level reaction counts from openFDA |
| LLM analysis | `batch_api.py` classifies comments using the asynchronous Gemini Batch API; prompt in `prompts/classify_comment.txt` |
| Web report | `dashboard/app.py` presents sentiment, product safety screening, openFDA results, and a human-review queue |
| Later deliveries | `main.py` imports each delivery with upserts; Gemini reuses valid predictions for unchanged text |
| Required CSV | `output/classified_comments.csv` with exactly five specified columns |
| Bonus A | `evaluation/evaluate.py` compares existing predictions to 20 manually labelled examples |

**Important architectural distinction:** `python main.py data/delivery_N` is the **single command for delivery ingestion, cleaning, openFDA enrichment, and exporting available results**. Gemini classification is run separately through `batch_api.py` because it uses an **asynchronous** job.

## 2. Project structure

```text
Campaign_Comment_Insights/
├── main.py                         # Ingest one delivery, refresh openFDA, export
├── batch_api.py                    # Gemini prepare / submit / status / collect / retry
├── src/
│   ├── explore_data.py            # Read-only source-data inspection
│   ├── pipeline.py                # Cleaning, validation, deduplication, upserts
│   ├── database.py                # SQLite configuration and six table models
│   ├── classifier.py              # Classification validation and response schema
│   ├── fda_client.py              # openFDA ingredient queries and database refresh
│   └── export.py                  # Produce the exact required CSV
├── prompts/
│   └── classify_comment.txt       # LLM rules and side-effect safety priority
├── dashboard/
│   └── app.py                     # Streamlit web dashboard
├── evaluation/
│   ├── labelled_sample.csv        # 20 human-labelled comments
│   ├── evaluate.py                # Bonus A; reads saved predictions, no API calls
│   └── results/                   # Comparison and metrics reports
├── tests/
│   └── test_date_validation.py    # Date and edited-comment tests
├── data/
│   ├── delivery_1/               # Original product/campaign/post/comment CSVs
│   ├── delivery_2/               # Later campaign/post/comment CSVs
│   └── campaign_insights.db      # Generated local SQLite database
├── output/
│   ├── classified_comments.csv    # Required classification export
│   ├── ingestion_reports/         # Cleaning and data-integrity reports
│   └── gemini_batch_jobs/         # Local job state, results, validation errors
├── .env                           # Local Gemini API key (do not commit)
├── .gitignore
├── requirements.txt
├── AI_LOG.md                       # AI tools and three verified corrections
└── README.md
```

## 3. Setup

Run these commands from the **project root** in a Windows PowerShell / VS Code terminal. Python **3.10 or newer** is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Dependency note:**  Install the packages from `requirements.txt`

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` file at the project root (or use your existing one):

```dotenv
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=your_available_batch_supported_model
```

The Gemini API key is required only for online Gemini classification. It is **not** needed to inspect CSVs, ingest into SQLite, run an evaluation using already-stored predictions, or view the dashboard. openFDA requires internet access but no API key.

> Do not commit your `.env` file, reveal your API key in screenshots, or distribute a ZIP containing it. If PowerShell blocks `.venv` activation, use `Set-ExecutionPolicy -Scope Process Bypass` for that terminal session and activate again.

## 4. Run the complete workflow

### Step 1 — Inspect source data (optional)

```powershell
python src/explore_data.py
```

This reports missing values, duplicate rows, and other source-data issues. It is a **read-only exploration step**, not the cleaning process itself.

### Step 2 — Process Delivery 1

```powershell
python main.py data/delivery_1
```

This performs these stages:

1. `src/pipeline.py`: validate/clean CSVs, remove duplicates, and insert or update records in SQLite through `src/database.py`.
2. `src/fda_client.py`: request the top reported reaction terms for each product's normalized active ingredient and store successful results.
3. `src/export.py`: export **already available** valid classifications.

Options:

```powershell
python main.py data/delivery_1 --ingest-only   # Database only; no FDA or CSV export
python main.py data/delivery_1 --skip-fda      # Ingest and export; no FDA refresh
```

### Step 3 — Classify Delivery 1 using Gemini Batch API

```powershell
python batch_api.py prepare --all --group-size 10
```

`--all` means **all currently imported SQLite comments that need classification**, not all delivery folders on disk. The script excludes blank text and skips usable saved classifications. `prepare` creates an input JSONL job.

**Only if the output says requests were prepared**, run:

```powershell
python batch_api.py submit
python batch_api.py status
```

Check `status` as needed. Once the remote status becomes `JOB_STATE_SUCCEEDED`, run:

```powershell
python batch_api.py collect
```

`collect` validates predictions, saves successful results to `comment_analysis`, and regenerates `output/classified_comments.csv`. A job being marked successful remotely **does not mean its results have been imported**; `collect` is required.

If a response is invalid, the current implementation can automatically **submit one additional Batch job for failed comments**. Check `status` and run `collect` again after that retry job succeeds. It records failures in `output/gemini_batch_jobs/validation_errors.json`. After two failed attempts, the comment remains unclassified rather than being assigned an invented label. **Each submitted retry is a paid API operation.**

### Step 4 — Process Delivery 2

```powershell
python main.py data/delivery_2
python batch_api.py prepare --all --group-size 10
```

If new/changed comments were prepared, complete the `submit` → `status` → `collect` sequence above. Previously classified comments are reused when the stored text is unchanged.

For subsequent deliveries, put the same-format CSV files in `data/delivery_3/`, then run `python main.py data/delivery_3` followed by the same Batch API commands. Deliveries may omit files for entities that have already been imported (for example, Delivery 2 has no `products.csv`). **There is no automatic folder watcher in this version.**

### Step 5 — Evaluate the classifications (optional Bonus A)

```powershell
python -m evaluation.evaluate
```

This reads the supplied `evaluation/labelled_sample.csv` and the existing SQLite predictions.

### Step 6 — Open the dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). The dashboard reads SQLite; it does not ingest new deliveries or call Gemini.

## 5. Database schema and relationships

**Database path:** `data/campaign_insights.db`  
**Database engine:** SQLite with foreign-key checking enabled.

```mermaid
erDiagram
    PRODUCTS ||--o{ CAMPAIGNS : has
    CAMPAIGNS ||--o{ POSTS : contains
    POSTS ||--o{ COMMENTS : receives
    COMMENTS ||--o| COMMENT_ANALYSIS : analysed_as
    PRODUCTS ||--o{ FDA_REACTIONS : has_reports

    PRODUCTS {
        string product_id PK
        string product_name
        string active_ingredient
        string category
        string form
        string launch_date
    }
    CAMPAIGNS {
        string campaign_id PK
        string source_product_id
        string product_id FK
        string campaign_name
        string start_date
        string end_date
        float budget_eur
    }
    POSTS {
        string post_id PK
        string source_campaign_id
        string campaign_id FK
        string platform
        string published_at
        int impressions
    }
    COMMENTS {
        string comment_id PK
        string source_post_id
        string post_id FK
        string comment_text
        string created_at
        string edited_at
        string text_hash
    }
    COMMENT_ANALYSIS {
        string comment_id PK,FK
        string topic
        string sentiment
        boolean side_effect_flag
        string reason
        string analysed_hash
        string prompt_version
    }
    FDA_REACTIONS {
        int reaction_id PK
        string product_id FK
        string reaction
        int report_count
    }
```

`product_id` in `campaigns`, `campaign_id` in `posts`, and `post_id` in `comments` are **nullable validated foreign keys**. The corresponding `source_*_id` fields preserve the original references even if the parent is missing. This avoids fake relationships and keeps the data available for later reconciliation and safety review. 

### Verified SQLite snapshot (both deliveries loaded)

| Table | Rows |
|---|---:|
| `products` | 3 |
| `campaigns` | 10 |
| `posts` | 86 |
| `comments` | 3,464 |
| `comment_analysis` | 3,417 |
| `fda_reactions` | 30 (10 per product) |

These numbers were checked against the database included in the supplied project ZIP. 
## 6. Data Cleaning — Findings, Actions, and Rationale

I inspected the raw CSV exports using `src/explore_data.py` and implemented data cleaning and validation in `src/pipeline.py`. **The original CSV files remain unchanged.** Cleaned records are stored in SQLite, and delivery-specific results are recorded in `output/ingestion_reports/delivery_1.json` and `output/ingestion_reports/delivery_2.json`.

### Cleaning decisions

| Problem identified | Action taken | Reason |
|---|---|---|
| **Duplicate records:** Delivery 1 contains 75 exact duplicate comment rows, one duplicate campaign, and one duplicate post. Delivery 2 contains 10 duplicate comment rows. | Remove exact duplicates before insertion and enforce unique record IDs. | Prevent duplicate storage, inflated counts, and repeated AI classifications. |
| **Multiple versions of one comment:** Delivery 2 contains an edited version of `CM000276` mentioning nausea. | Use reliable `edited_at` values to select the latest version; reject versions that cannot be ordered safely. | Preserve updated safety information without creating a second comment. |
| **Blank comments:** Delivery 1 has 45 blank raw entries (42 unique after deduplication); the combined database has 47 blank comments. | Retain the comment records but exclude empty text from Gemini classification. | Preserve source records without generating meaningless predictions. |
| **Missing edit timestamps:** All 3,105 Delivery 1 comment rows and 484 Delivery 2 rows have no `edited_at` value. | Store missing timestamps as `NULL`; compare edit times only when reliable. | Avoid inventing edit dates or selecting the wrong version. |
| **Invalid post references:** 25 comments after Delivery 1, and 29 after both deliveries, reference posts that are not available. | Preserve the original reference in `source_post_id`, set the validated `post_id` to `NULL`, and attempt to resolve it on later deliveries. | Keep customer feedback without inventing campaign or product relationships. |
| **Inconsistent product ID:** Campaign `C07` references `P1` instead of `P01`. | Correct the ID only after confirming `P01` exists; retain the original in `source_product_id`. | Fix a verified formatting mismatch without guessing. |
| **Missing impressions:** Two posts in Delivery 1 and one in Delivery 2 have no impression count. | Store these values as SQL `NULL`, not `0`. | Missing data and zero impressions mean different things. |
| **Mixed dates and time zones:** Exports contain ISO dates, German dates, Unix timestamps, and timezone differences. | Normalize supported formats; reject invalid dates and report ambiguous comparisons, including `CM002061`. | Keep date comparisons reliable without assuming an unknown timezone. |
| **Mixed numeric formats:** Budgets may use European separators, such as `25.000`. | Parse supported numeric formats and reject invalid, negative, or non-finite measurements. | Avoid incorrect budget and reporting values. |
| **Inconsistent platform names:** Variants include `Insta`, `instagram`, `facebook`, and `tiktok`. | Standardize supported variants to consistent platform names. | Avoid fragmented platform statistics. |
| **Partial deliveries:** Delivery 2 does not include `products.csv`. | Reuse previously stored products and record the file as not supplied. | Incremental deliveries should not erase existing data. |
| **Malformed records or ambiguous conflicts:** Some issues cannot be corrected confidently. | Validate required columns, IDs, relationships, and dates; reject unsafe conflicts and roll back invalid deliveries. | Prevent silent data corruption. |

### Missing post references

Comments linked to missing posts are kept in the database instead of being deleted. The original post ID is saved in `source_post_id`, while `post_id` remains `NULL`. If the missing post is added in a later delivery, the comment is linked to it. This ensures no customer feedback is lost and prevents comments from being linked to the wrong campaign or product.

### Reruns and edited comments

The pipeline inserts new IDs, avoids duplicate inserts for unchanged records, and updates comments when a reliably newer edit is supplied. Changes to comment text update its SHA-256 `text_hash`, making the previous Gemini classification stale. Unchanged text can reuse its saved classification. Older versions are skipped; ambiguous version conflicts are rejected rather than guessed.

**Verified totals:** Delivery 1 contains **3,105 raw comment rows → 3,030 unique comments**. Delivery 2 contains **514 raw rows → 503 unique IDs** after deduplication and version resolution. After processing both deliveries, the database contains **3,464 unique comments**, including **47 blank comments with missing or unusable text** and **29 unresolved post references**. Existing comments are updated when a newer valid version is received; unchanged comments are retained without reclassification.


## 7. Bonus A — Check the AI

Run:

```powershell
python -m evaluation.evaluate
```

The evaluator compares stored Gemini predictions to WEFRA's **20 human-labelled comments**. It writes:

```text
evaluation/results/comparison.csv
evaluation/results/incorrect_predictions.csv
evaluation/results/evaluation_metrics.json
```

**Results verified from the supplied `evaluation_metrics.json`:**

| Metric | Result |
|---|---:|
| Comments evaluated | 20 |
| Topic agreement | 20/20 = **100%** |
| Sentiment agreement | 20/20 = **100%** |
| Side-effect precision | **100%** (3 true positives; 0 false positives) |
| Side-effect recall | **100%** (3 true positives; 0 false negatives) |
| Side-effect F1 | **100%** |
| Exact text matches with current database | **19/20** |

One labelled sample (`CM001235`) has text differing from the current stored comment. The evaluator reports separate metrics for the 19 exact-text matches (also 100% on this snapshot). **A perfect score on 20 examples, including one mismatched text pair and prior prompt iteration, does not demonstrate generalization or guarantee that all possible adverse reactions will be found.** The error-review report should be interpreted together with this limitation.

> Documentation consistency: `evaluation/readme.md` in the supplied ZIP still describes an **older 90% sentiment accuracy result**. The current machine-generated `evaluation/results/evaluation_metrics.json` shows **100%**. Update that older note before submission if you retain it.

##  Testing and reproducibility

Run the available unit tests:

```powershell
python -m pytest tests/test_date_validation.py -v
```

The test suite covers important input-validation cases; it does **not** constitute a full end-to-end automated integration test of the live Gemini and openFDA services.
