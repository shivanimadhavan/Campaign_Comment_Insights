# AI_LOG.md — WEFRA LIFE Campaign Comment Insights

## AI tools used

- **ChatGPT (OpenAI):** Assisted with planning the application architecture, drafting and reviewing Python code, investigating errors, simplifying the classification workflow, and preparing documentation. I reviewed suggestions against the project requirements and tested or inspected changes rather than accepting generated code without checking it.
- **Google Gemini API (asynchronous Batch API):** Used the gemini-3.5-flash-lite model to analyse German and English customer comments and produce structured predictions: `topic`, `sentiment`, `side_effect_flag`, and `reason`. The classification instructions are stored in `prompts/classify_comment.txt`; response validation is defined in `src/classifier.py`.

### 1. Gemini API Rate Limits and Server Errors

**Problem:** I first classified comments individually using synchronous Gemini API calls and encountered HTTP 429 errors when I exceeded my 15-requests-per-minute limit. I then tried manual batching, sending 5–10 comments in each synchronous API request, but encountered HTTP 503 (temporary service unavailability) errors.

**How I noticed:** The terminal showed HTTP 429 errors during individual classification and HTTP 503 errors during manual batching. While investigating, I found a [Google AI Developers Forum discussion](https://discuss.ai.google.dev/t/handling-429-503-errors-from-the-gemini-api/124640#p-234342-h-503-errors-4) that helped me identify the asynchronous Batch API as an alternative.

**Correction:** I switched to Gemini's official asynchronous Batch API in `batch_api.py`, grouping 10 comments per request and reusing saved and successfully processed the full delivery without relying on repeated synchronous requests.


| Metric | Synchronous API (Free Tier) | Batch API (Paid Tier 1) |
|---|---|---|
| Delivery 1 requests | 3000 individual requests | 300 grouped requests |
| Processing | Slow; rate-limit errors | Asynchronous bulk processing |
| Cost | Restrictive free-tier limits | 50% lower token prices than paid synchronous API |

**Result:** Reduced the number of requests by approximately **90%** compared with individual requests and successfully processed the delivery.

### 2. Incorrect Ingredient Handling in openFDA Integration

**Problem:** The initial implementation used the complete active ingredient
value (`hydrocortisone 1%`) when querying openFDA, resulting in no matching
reaction records for Dermolyx.

**How I noticed:** While checking the SQLite database, I found that
Dermolyx had no reaction records, while the other products had data.

**Correction:** I identified that `1%` was the concentration, not part of the ingredient name. I changed the openFDA search term to
`hydrocortisone` while preserving the original ingredient value. This corrected query allows openFDA to retrieve matching
reaction records when available.

### 3. Gemini returned an inconsistent side-effect classification

**Problem:** During a Delivery 1 Batch API run, one Gemini response contained a contradiction between `topic` and `side_effect_flag`. The Pydantic validator reported: `side_effect topic and flag must agree`. Out of 2,988 nonblank comments, 2,987 classifications were imported successfully and one remained pending.

**How I noticed:** The Batch API collection output reported one invalid item and `pending_classification: 1`; the validation error identified the inconsistent fields.

**Correction:** I kept the strict validation rule instead of silently forcing a flag or topic. Retrying **only the failed comment** produced a valid response. The updated Batch API workflow provides at most **one automatic retry** for an invalid prediction and writes validation errors to `output/gemini_batch_jobs/validation_errors.json`. If the retry also fails, the comment remains pending instead of being treated as a valid prediction.
