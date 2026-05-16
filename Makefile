# Makefile — Churn MLOps pipeline
# Usage: make <target>

.PHONY: install preprocess train evaluate serve test mlflow-ui drift-report pipeline clean

PYTHON = python
PYTEST = pytest
SRC = src
API = api
TESTS = tests

# ── Dependencies ─────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt

# ── Pipeline steps ───────────────────────────────────────────────────────────

preprocess:
	$(PYTHON) $(SRC)/preprocess.py

train:
	$(PYTHON) $(SRC)/train.py

evaluate:
	$(PYTHON) $(SRC)/evaluate.py

# ── API server ───────────────────────────────────────────────────────────────

serve:
	uvicorn api.app:app --reload --port 8000

# ── Tests ────────────────────────────────────────────────────────────────────

test:
	$(PYTEST) $(TESTS)/ -v --tb=short

test-cov:
	$(PYTEST) $(TESTS)/ -v --tb=short \
		--cov=$(SRC) --cov=$(API) --cov-report=term-missing

# ── MLflow UI ────────────────────────────────────────────────────────────────

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000

# ── Drift monitoring ─────────────────────────────────────────────────────────

drift-report:
	$(PYTHON) monitoring/drift_report.py

# ── Full pipeline (preprocess → train → evaluate) ────────────────────────────

pipeline: preprocess train evaluate

# ── Cleanup ──────────────────────────────────────────────────────────────────

clean:
	rm -rf data/processed/ models/ mlruns.db monitoring/drift_report.html
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned processed data, models, and MLflow database"
