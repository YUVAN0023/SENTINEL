# THE GUARD — local research deployment

The current API is a **demo-only research preview**, not a production security appliance. No trained network classifier is loaded; fraud scoring is a transparent heuristic, not a learned model.

## Run directly

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the dashboard and http://127.0.0.1:8000/docs for API documentation.

## Build container

```bash
docker build -t the-guard:dev .
docker run --rm -p 127.0.0.1:8000:8000 the-guard:dev
```

Binding port 8000 to localhost limits exposure to the local machine. Avoid deploying this demo publicly before implementing authentication, throttling, logging/redaction, secrets management and security testing.

## Production blockers

- No authenticating users, authorization model, rate limiting, or durable event storage.
- Trained models and feature extractors are not integrated into API.
- India-focused catalog uses summaries of official documents, not a full licensed corpus or a continuously refreshed legal reference.
- Incident report endpoint drafts only and **never sends** reports to CERT-In.
- The `/readiness` endpoint intentionally reports `production_ready: false`.

## Smoke tests

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/
node --check frontend/app.js
```
