# THE GUARD

**AI-Powered Cyber Defense & Fraud Intelligence System**

THE GUARD is an India-focused, independent AI/ML cybersecurity research and engineering project. The aim is to detect and explain suspicious network traffic, combine supervised intrusion classification with unsupervised anomaly detection, and develop threat-intelligence, financial-fraud, and incident-reporting assistance capabilities.

> **Research status, not a production security product.** Current evaluation uses CICIDS2017. Reported validation performance is not proof of zero-day detection or real-world deployment readiness.

## Current progress

- **Phase 1 — Foundation:** Repository structure, environment and Colab development workflow established.
- **Phase 2A — Data preparation:** CICIDS2017 preprocessing, class normalization, feature selection and train/validation/test partitioning.
- **Phase 2B — Baseline models:** Dummy classifier, logistic regression, decision tree and random forest.
- **Phase 2C — Gradient boosting:** Weighted and unweighted XGBoost experiments.
- **Phase 2D — Isolation Forest:** Benign-only anomaly detection and false-positive threshold calibration.
- **Phase 2E — Autoencoder:** Benign-only PyTorch reconstruction-based anomaly detection.
- **Phase 2F — Hybrid risk engine:** **In progress.** Integration, score alignment, calibration and audit. The independent test partition is reserved for Phase 2G.
- **Phase 2G — Independent evaluation:** Planned, including held-out testing and broader generalization checks.

## Planned platform components

- Hybrid ML intrusion detection and anomaly scoring
- Explainable AI (SHAP)
- Streaming network-flow analysis
- Threat intelligence and MITRE ATT&CK mapping
- India-focused CERT-In reporting assistance
- Digital payment / UPI fraud research
- FastAPI backend, dashboard, and deployment pipeline

## Technology

Python, scikit-learn, XGBoost, PyTorch, Google Colab; planned FastAPI, Next.js, PostgreSQL, Docker and retrieval-augmented generation.

## Project layout

`ml/` — detection and risk engines  
`data/` — datasets and preprocessing outputs (large/private data not committed)  
`models/` — model artifacts (not committed)  
`notebooks/` — experimentation notebooks  
`rag/`, `compliance/`, `fraud_detection/` — planned capabilities  
`backend/`, `frontend/`, `streaming/` — service and UI development

Google Colab notebooks use the Drive project directory `/content/drive/MyDrive/THE_GUARD` after the migration. Existing historical artifacts and checkpoint filenames may retain their original names for compatibility.

## Research safeguards

- Report precision, recall, F1, false-positive rates and per-class support, not accuracy alone.
- Fit preprocessing only on permitted training data.
- Verify feature order and prediction-row alignment before combining models.
- Do not use the independent test split to tune thresholds.
- Treat a 0–100 risk index as operational evidence, **not a calibrated probability of compromise**.

## Disclaimer

THE GUARD is an independent educational and research project. It is not affiliated with, approved by, or certified by CERT-In, RBI, NPCI, or the Government of India.
