# THE GUARD — development status and local start

## Run the API

From the repository root in Python 3.11+:

```bash
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

Then visit `http://127.0.0.1:8000/docs` for the interactive API documentation. Currently implemented endpoints:

- `GET /health`
- `GET /readiness` — explicitly reports the network ML engine is not integrated.
- `POST /api/v1/fraud/assess` — explainable **rules-only research baseline**, not a deployed fraud classifier.

Example request:

```json
{
  "amount_inr": 65000,
  "payer_id": "demo-payer",
  "payee_id": "demo-payee",
  "timestamp": "2026-12-12T12:00:00+05:30",
  "transactions_last_10m": 6,
  "is_new_payee": true,
  "is_new_device": false,
  "device_location_changed": false,
  "account_age_days": 30
}
```

No account credentials, PINs, real card identifiers, or private payment data should be sent to this demo. The endpoint is a rules benchmark, not a decision to block transactions.

## Run tests

```bash
python -m pytest -q tests/
```

## Model research status

XGBoost, Isolation Forest and Autoencoder experiments were performed in Colab, but the model artifacts are not part of this GitHub repository. The primary model-serving pipeline, feature extraction, fusion calibration and independent test are **not** available in the API yet. Do not claim live IDS protection.

## Remaining work

1. Resolve Phase 2F validation score mismatch and verify row alignment using the saved Colab artifacts.
2. Freeze fusion parameters; run Phase 2G on an untouched test set.
3. Implement production model loader, canonical network flow schema, SHAP explanations and event serialization.
4. Curate sourced Indian threat-intelligence documents with provenance and version dates; add evaluation to RAG.
5. Obtain permissioned, representative payment datasets and develop actual fraud classification (current rules are placeholders).
6. Add persistent event store, auth, rate limits, logging hygiene, streaming ingestion and a SOC UI.
7. Validate security, deployment, latency and reproducibility.

Do not change names of historical model artifact files merely to rebrand: preserve checkpoint references until every loader is migrated and tested.
