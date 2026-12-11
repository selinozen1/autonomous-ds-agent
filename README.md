# Autonomous DS Agent

**How much of a tabular machine learning workflow can an LLM drive without manual intervention?**

Autonomous DS Agent studies that question on customer churn, credit card fraud, and loan default prediction. It runs exploratory data analysis (EDA), preprocessing, feature engineering, model training, and evaluation. Across four modes and an iterative AutoResearch loop, the project gives the LLM progressively more responsibility for designing experiments.

## Research Modes

| Workflow | What the LLM does | What the pipeline does |
| --- | --- | --- |
| **Mode 1** | Interprets results and suggests revisions | Profiles the data, applies deterministic transformations, and trains baseline and alternative models |
| **Mode 2** | Proposes feature templates, weighting, and threshold strategies from a registry | Executes the proposal and validates it against the baseline |
| **Mode 3** | Designs competing hypotheses for a tournament | Evaluates candidates and promotes an eligible winner |
| **AutoResearch** | Uses prior results and failures to design the next experiment | Runs a multi-step search, records each attempt, and tracks the best result |
| **Mode 4** | Interprets EDA, writes new feature-engineering Python, chooses a model and imbalance strategy, and defines hyperparameter ranges | Computes EDA statistics, runs Optuna search, and evaluates precision and recall |

Mode 4 tests broader autonomy in **experiment design**, including writing feature code beyond a fixed template registry. The training loop, supported model families, and precision floor are still defined in Python. Tested model families include Random Forest, XGBoost, LightGBM, and CatBoost.

## Selected Experiment Results

| Dataset | Mode 1 recall | Mode 2 recall | Mode 3 recall | Outcome |
| --- | ---: | ---: | ---: | --- |
| Credit card fraud | 0.8788 | 0.9091 | **0.9394** | The 100k-sample Mode 3 winner used `log_Amount` and `V1_x_V2`, with precision 0.5636. |
| Customer churn | 0.7346 | **0.7592** | 0.7248 | The selected Mode 2 candidate reached precision 0.5211 under a 0.52 floor. The reported Mode 3 tournament promoted no candidate. |
| Loan default | 0.1624 | **0.1697** | 0.1615 | Mode 2 passed the +0.005 recall gate. The Mode 3 tournament retained the Mode 2 result. |

These are historical results from selected runs. Treat cross-mode comparisons as descriptive unless the split, sampling, and precision policy match. The loan AutoResearch log includes a candidate with recall 0.1701, only +0.0004 over the Mode 2 reference, so it was not promoted. Mode 4 is an additional experiment in autonomy and is outside this comparison table.

## Run Locally

Run the commands from the repository root. The examples use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt google-generativeai optuna streamlit
```

Set `OPENAI_API_KEY` in the environment or in a local `.env` file. The project also reads `GOOGLE_API_KEY` for Gemini and `LLM_MODEL` in entry points that support model overrides.

Provide local CSV files and set `dataset_path` in the relevant dataset configuration. The loan configuration contains a machine-specific path that must be updated for your environment.

| Domain | Configuration | Target column |
| --- | --- | --- |
| `churn` | [`churn_config.json`](config/datasets/churn_config.json) | `churn` |
| `fraud` | [`creditcard_config.json`](config/datasets/creditcard_config.json) | `Class` |
| `loan` | [`loan_config.json`](config/datasets/loan_config.json) | `Default` |

```powershell
# Mode 1 baseline
$env:DATASET_CONFIG = 'config/datasets/loan_config.json'
python main.py

# Research workflows for the loan dataset
python run_loan_mode2.py
python run_loan_mode3.py
python run_loan_autoresearch.py
python run_loan_mode4.py

# Optional dashboard
python -m streamlit run streamlit_app.py
```

The research entry points also have `run_churn_*` and `run_fraud_*` variants. Individual runners may use saved or predefined baselines. Check the runner and dataset config before comparing results. Reports and CSVs are written to `outputs/reports/`. Experiment memory is kept locally, and raw datasets and generated outputs are excluded from Git.

## MCP Integration

Configure an MCP client to launch `python mcp_server.py` over stdio, using the project root as its working directory and the configured Python environment.

| Tool | Purpose |
| --- | --- |
| `run_mode2` | Start structured research for a domain |
| `run_autoresearch` | Start an iterative research run for a domain |
| `get_pipeline_status` | Read progress and recent output |
| `get_global_best_metrics` | Read the saved best metrics |
| `get_revision_history` | Read the revision history |

## Evaluation and Execution Notes

- Compare candidates on the same data split and precision policy. Accuracy alone can obscure missed positives in imbalanced datasets.
- Mode 4 executes generated feature code in the Python process. Review that code before running it or use a disposable environment isolated from credentials and private files.
- The current Mode 4 pipeline selects its final threshold using the test labels. Treat those metrics as exploratory. For an unbiased estimate, select the threshold on validation data or out-of-fold predictions and score it once on an untouched test set.
