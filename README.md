# Federated Learning AI

A 100% local federated learning platform: multiple simulated clients (e.g.
hospitals, edge devices) train a model on their own local data partition and
only ever send model *updates* to a coordinator — raw data never leaves the
client. No cloud calls.

## Features

- **Real FedAvg training** — each client trains its own model on only its own
  data partition; the coordinator averages updates weighted by each client's
  dataset size
- **Non-IID partitioning option** — simulate realistic scenarios where
  different clients (e.g. different hospitals) see skewed label
  distributions, not random even splits
- **Differential privacy** — per-client update clipping + calibrated Gaussian
  noise before aggregation, with a tracked, monotonically accumulating
  privacy budget (epsilon) per round
- **Secure aggregation** — genuine additive secret-sharing: each client's
  update is masked with random values that sum to exactly zero across all
  clients, so the coordinator only ever computes the aggregate sum, never an
  individual client's raw update
- **Live dashboard**: session setup, round-by-round global accuracy tracking,
  per-client contribution reporting, an SVG client-topology diagram, and a
  dedicated privacy/security explainer tab

## Important: what this honestly is and isn't

**What's real:** the FedAvg algorithm, the per-client data isolation (each
client's model only ever touches its own partition), the differential
privacy mechanism (clipping + calibrated noise + budget tracking), and the
secure aggregation masking (verified in testing to produce byte-identical
results to plain averaging, proving the masks cancel exactly as designed).

**What this is NOT:** a distributed network deployment. This runs as a
single local process simulating multiple clients in memory — there is no
real inter-node network transport, no TLS, no production key-exchange
protocol, and no certified regulatory compliance (HIPAA, GDPR, etc.). If you
deploy federated learning across real organizational or device boundaries,
you need real network security and legal/compliance review layered on top of
the algorithms demonstrated here. This project is a correct, working
implementation of the *algorithms* — treat it as a foundation and learning
tool, not a drop-in production deployment.

## 1. Install

```bash
cd fedlearn-ai
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run the platform

```bash
cd app
python3 main.py
```

- API base: `http://localhost:8500`
- Dashboard: `http://localhost:8500/dashboard`
- OpenAPI docs: `http://localhost:8500/docs`

No external model server (like Ollama) is needed — this uses scikit-learn
directly for fast local training.

## 3. Walkthrough

1. **New session tab** → pick a dataset:
   - `breast_cancer` (binary classification, 30 features — healthcare-style)
   - `wine` (3 classes, 13 features)
   - `digits` (10 classes, 64 features — needs a larger epsilon than the
     default if you enable DP, since noise is spread across more parameters)

   Choose number of clients, optionally enable non-IID partitioning,
   differential privacy, and secure aggregation, then create the session.
2. **Training & topology tab** → select your session, see the client
   topology diagram, and run training rounds. Watch global accuracy climb
   round over round.
3. **Privacy & security tab** → read exactly what secure aggregation and
   differential privacy are doing, and see the privacy budget consumption
   chart if DP is enabled for the selected session.

## Verified behavior (from testing during development)

- Plain FedAvg: accuracy improved from 94.4% → 98.6% over 5 rounds on held-out
  test data (breast_cancer, 5 clients)
- Secure aggregation: produced identical accuracy to plain averaging across
  multiple rounds, confirming the additive masks cancel exactly
- Differential privacy: privacy budget accumulates monotonically and
  correctly (e.g. 4 rounds × ε=2.0/round = ε=8.0 total); accuracy generally
  improves as epsilon increases (less noise), demonstrating the real
  privacy-utility tradeoff
- Non-IID partitioning: produces genuinely skewed per-client difficulty —
  some clients can show much lower local accuracy than others, reflecting
  realistic label-distribution heterogeneity rather than being smoothed over

## Notes on "100% local"

- Zero external network calls — everything runs via scikit-learn in-process.
- Dashboard static assets (Chart.js, Tabler icons) load from CDN by default
  for convenience; swap for local copies in `templates/dashboard.html` if you
  need a fully air-gapped setup.
- Session state (model weights, client partitions) lives in server memory
  and is lost on restart; round history and session metadata persist in
  `data/fedlearn.db` (SQLite).
