# RetailIQ — Market Basket Intelligence

A Streamlit dashboard for exploring product co-occurrence in transaction baskets. It uses FP-Growth and Apriori to find frequent itemsets, generate association rules, recommend items from a current basket, and compare mining runtimes.

## What the project reports

- Transaction and distinct-product counts
- Frequent itemsets and association rules
- Support, confidence, and lift
- Basket-based product recommendations
- Apriori and FP-Growth runtime and itemset counts

The included dataset is synthetic and contains only transaction IDs and product lists. It does not support revenue estimates, time trends, or customer segmentation. Association patterns describe co-occurrence and do not establish causality.

## Project structure

```text
app.py                      Streamlit entry point
src/dashboard.py            Dashboard pages and presentation logic
src/                        Data preparation, mining, rules, recommendations
run_pipeline.py              Rebuild analysis outputs and benchmarks
data/synthetic_transactions.csv
outputs/                     Generated rules, itemsets, and benchmarks
.streamlit/config.toml       Theme and hosted-app settings
backups/                     Local archive of the original working project
```

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

macOS/Linux activation:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

The dashboard can load the checked-in sample dataset and outputs without rerunning the pipeline. `run_pipeline.py` recreates the synthetic 5,000-transaction dataset and CSV analysis outputs. Optional settings:

```bash
python run_pipeline.py --transactions 5000 --support 0.01 --confidence 0.30
```

The pipeline writes to `data/` and `outputs/` relative to the project directory. Benchmark timings depend on the machine, data, and installed packages.

## Dashboard pages

1. **Overview** — basket coverage, product counts, frequent products, strongest rules.
2. **Recommendations** — select one or more basket products and inspect supporting rules.
3. **Association rules** — filter by lift, confidence, or product text.
4. **Product network** — explore single-product rule pairs; edge weight reflects lift.
5. **Algorithm lab** — compare saved runtime and itemset benchmarks, including support and transaction-volume sensitivity.
6. **Data explorer** — inspect rows and upload a CSV for an in-session analysis.
7. **Reports** — download rules, itemsets, algorithm results, and a Markdown summary.

### Upload format

Upload a CSV with one row per transaction and an `items` column. Each cell should contain a Python-style list of product names, for example:

```csv
transaction_id,items
1,"['milk', 'bread']"
2,"['coffee', 'sugar']"
```

Uploaded files are parsed with Python's safe literal parser, normalized to lowercase, and analyzed in memory for that session. Empty or malformed baskets are reported instead of silently used.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload the app files. Include `app.py`, `src/`, `data/`, `outputs/`, `requirements.txt`, `.streamlit/config.toml`, and this README. The local `backups/` archive is excluded by `.gitignore`.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub, select **Create app**, then choose the repository, branch, and `app.py` entrypoint.
3. In **Advanced settings**, select Python 3.11 to match the recommended local environment, then deploy.
4. Open the app URL and check each page. Future pushes to the selected GitHub branch update the deployed app.

Community Cloud installs Python dependencies from `requirements.txt` and reads theme settings from `.streamlit/config.toml`. Keep any credentials out of the repository; this project does not require secrets. See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for current screen labels and options.

## Reproducibility and interpretation

The synthetic data generator uses a fixed seed. The mining defaults are minimum support `0.01`, minimum confidence `0.30`, lift at least `1.0`, and maximum itemset length 3. The algorithm lab timings are local benchmark observations, not universal performance guarantees.
