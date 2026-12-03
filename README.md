# Urban Company AI Discovery Engine

Part 1 of the PM Fellowship graduation project. It analyses public reviews to find out why customers do or
do not book another home service within 90 days. Independent student project, not affiliated with Urban Company.

## How it works

1. **Collect** (`collect.py`), **automatically and incrementally**: Google Play and App Store reviews (public
   endpoints), YouTube comments (official Data API), plus hand-collected Trustpilot, consumer-forum and Reddit excerpts
   (`data/manual_sources.csv`). It never uses logged-in Urban Company pages or the app. One-word reviews are dropped.
   Each run adds only reviews it hasn't seen; a GitHub Actions job runs fetch → analyse every day at 06:00 IST,
   and the app has a **Fetch latest** button.
2. **Analyse** (`engine.py`): an LLM tags each review against a 10-theme codebook. It also tags service category,
   a repeat signal (returned / will return / won't return / stopped / unknown), alternatives used
   (local provider, neighbour/family, WhatsApp, other app, DIY) and the trigger for the need.
3. **Verify**: every tag needs a verbatim quote from the review. Tags with a quote that isn't in the review are dropped.
4. **Compare** (`app.py`): compares theme share for returners vs non-returners, by category, rating band and source.
   Each theme is also marked by whether a customer-side fix is allowed under the brief.
5. **Validate**: a hand-labelled golden set of 20 reviews, scored for precision, recall, agreement and disagreements.
6. **Synthesise**: repeat-booking drivers vs non-return barriers, customer workarounds, AI-clustered unmet needs
   (each backed by verified quotes), an opportunity ranking and a candidate target segment.
7. **Correct and export**: reviewers can override any AI label (logged with the AI's original), and every table
   downloads as CSV or one zip.

**Biases.** *Negative-review bias:* reviews pile up at 1★ and 5★, so theme shares are shown both raw and with
every star rating weighted equally, making the bias effect visible per theme. *Silent non-returners:* they leave no
reviews, so engine outputs are treated as hypotheses and tested in interviews with people who did not rebook.

**Terminology.** Reviews only show *signals*: a stated intention or self-reported behaviour. "Return signal" and
"non-return signal" are not measured 90-day outcomes, and no review gives the metric itself.

**Instruction versions.** v1 (first full run) was reviewed and found to read satisfaction as intent to return,
count complaints about other companies against UC, treat watching videos as repeat use, and include InstaHelp
(outside the metric). v2 adds explicit rules and examples for each and flags InstaHelp, which is excluded from all
counts. v1 output is kept in `data/analysis_v1.jsonl`; the Validation view lists every label that changed.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add a free Gemini key
.venv/bin/python collect.py                  # fetch new reviews -> data/reviews.csv
.venv/bin/python engine.py                   # analyse new ones -> data/analysis.jsonl (resumable)
.venv/bin/streamlit run app.py
.venv/bin/python -m unittest discover -s tests
```

Any OpenAI-compatible API works. Set `LLM_BASE_URL` and `LLM_MODEL` to switch provider.

## Golden set

In the app's **Validation** view, label the 20 reviews (or open `data/golden_to_label.csv` and fill in `category`, `repeat_signal` and `themes` (separated by semicolons,
using the codebook names in `engine.py`) **before** looking at the engine's output, saved as `data/golden.csv`).
The Validation tab then shows agreement and every disagreement, which feeds the AI Evidence Log.

## Deploy (Streamlit Community Cloud, free)

Push this folder to a GitHub repo (commit `data/analysis.jsonl` so the app loads with results), create an app at
share.streamlit.io pointing to `app.py`, and paste the `LLM_*` (and optional `YOUTUBE_API_KEY`) settings into
**Secrets**. Add the same values as GitHub repo secrets (Settings → Secrets and variables → Actions) to switch on
the daily refresh in `.github/workflows/refresh.yml`; it commits new data and Streamlit redeploys by itself.

## Data and privacy

`data/` holds short public review texts and comments with their public links, kept for this non-commercial student
project. No usernames or profile details are stored, and phone numbers and emails are replaced with `[phone]` /
`[email]` before anything is saved. API keys live only in `.streamlit/secrets.toml` (not in this repo) and in the
deployment's secret settings. Reddit and Trustpilot are not collected automatically because their robots.txt rules
forbid it; excerpts from them are added by hand with links. To have an item removed, open an issue.

## Files

| File | Purpose |
|---|---|
| `collect.py` | Fetch new public reviews and comments (incremental) |
| `engine.py` | Codebook, LLM call, quote verification, aggregation, golden-set scoring |
| `app.py` | Streamlit app: Findings, Evidence, Try it, Validation, How it works |
| `data/reviews.csv` | All collected reviews (grows with each refresh) |
| `data/analysis.jsonl` | Cached, verified LLM output |
| `.github/workflows/refresh.yml` | Daily automatic fetch + analyse |
