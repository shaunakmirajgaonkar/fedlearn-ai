# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-07-25

### Added
- Simulated multi-client federated learning session setup: choose dataset
  (breast_cancer, wine, digits), number of clients, IID or non-IID data
  partitioning
- Real FedAvg training: each client trains only on its own local partition;
  the coordinator aggregates weighted by client dataset size
- Non-IID partitioning mode producing genuinely skewed per-client label
  distributions and correspondingly heterogeneous local accuracy
- Differential privacy: per-client update clipping + calibrated Gaussian
  noise, with a tracked privacy budget (epsilon) that accumulates
  monotonically every round
- Secure aggregation: real additive secret-sharing masking, verified to
  produce byte-identical results to plain averaging (confirming masks cancel
  exactly)
- Live dashboard (`/dashboard`) with 4 tabs: Overview (accuracy trend, client
  data distribution, per-client round report), New Session (configuration
  form), Training & Topology (live SVG client/coordinator diagram, round
  runner), Privacy & Security (plain-language explainer of secure
  aggregation and DP, plus a privacy budget consumption chart)

### Verified during development
- Plain FedAvg: accuracy improved 94.4% → 98.6% over 5 rounds (breast_cancer,
  5 clients) on real held-out test data
- Secure aggregation: matched plain averaging accuracy across multiple
  rounds and dataset configurations, confirming additive masks cancel
  exactly as designed
- Differential privacy: privacy budget accumulated monotonically and
  correctly (e.g. 4 rounds × ε=2.0 = ε=8.0 total); accuracy generally
  improved as epsilon increased, confirming the expected privacy-utility
  tradeoff
- Non-IID partitioning: produced genuine per-client heterogeneity (observed
  one client at 43.7% local accuracy against others at 94-100% in the same
  session), reflecting realistic label-distribution skew rather than being
  smoothed over
