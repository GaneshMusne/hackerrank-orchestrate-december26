# Campaign Allocation Agent & Evaluator

## Setup

1. Create and activate a Python 3.11+ virtual environment and install dependencies:

```bash
python3 -m venv code/.venv
source code/.venv/bin/activate
pip install -r code/requirements.txt
```

2. Set your Gemini API key using `.env.example` as a template (save as `.env` at the repository root or `code/.env`; do not commit or zip `.env`):

```env
GEMINI_API_KEY=your_api_key_here
```

## Reproducing `output.csv` and Evaluation Reports

Run from the repository root:

```bash
# Optional: pre-cache multimodal descriptions for dataset/media/ once
python3 code/main.py --precache-media

# Generate output.csv for all 500 scored requests
python3 code/main.py

# Run the evaluator to generate evaluation/evaluation.md and evaluation/usage_report.md
python3 code/evaluation/main.py
```

To test on the 37 sample requests first:

```bash
python3 code/main.py --sample
python3 code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --csv code/.cache/sample_output_gen.csv
```

## Architecture & Design Notes

- **Cutoff & Metric Integrity (`data_layer.py`):** All SQLite queries (`outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `delivery_report`) strictly filter `reported_on <= as_of`. Primary metrics (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary limits (`<=`, `>=`) are computed deterministically.
- **Comparisons (`agent.py`):** Completed A/B tests (`ab_tests.sqlite`) are retrieved with their arm assignments, varied elements, and held-fixed controls, and reported as `status: "analyzed"`. When a request asks for a follow-up test, the agent proposes `status: "proposed"` with decision rules and test cost/deadline feasibility when specified.
- **Evaluator (`evaluation/main.py`):** Checks every scored `case_id` across **Evidence** (trace & citations), **Reasoning** (metric values vs deterministic calculations), and **Decision** (budget reconciliation, scope eligibility, spend caps, secondary limits).
- **Reproducibility & Nondeterminism:** Calls use `temperature=0.0` with Pydantic structured JSON output (`PlanOutput`). Minor phrasing differences in `rationale` or `evidence_refs` details may still occur across runs; hard numeric invariants are enforced by `verifier.py`.
