# Knowledge Without Barriers — NLP Pipeline

Modular NLP and MLOps baseline for **Knowledge Without Barriers**, supporting bilingual English–Hindi educational workflows, prerequisite DAG checks, layer MAC estimation, softmax-entropy abstention guardrails, and local SQLite MLflow experiment tracking.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run Pipeline & Tests

```powershell
python kwb_pipeline.py
python -m pytest -v
```