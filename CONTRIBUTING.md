# Contributing to Federated Learning AI

Thanks for your interest in improving this project. Contributions of any
size — new aggregation strategies, additional datasets, dashboard
improvements, or bug fixes — are welcome.

## Getting started

1. Fork the repo and clone your fork
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the platform:
   ```bash
   cd app
   python3 main.py
   ```

## Making changes

- **FedAvg / aggregation logic** lives in `FedSession.run_round()` in
  `app/main.py`. If you add a new aggregation strategy (e.g. FedProx,
  weighted-by-accuracy schemes), keep the existing weighted-by-sample-count
  averaging as the default and add new strategies as an option, not a
  replacement.
- **Differential privacy** (`_apply_dp_noise`) uses a straightforward
  clip-then-noise mechanism with linear epsilon composition per round. If you
  improve the privacy accounting (e.g. moments accountant / RDP composition),
  keep the reported budget honest and at least as conservative as the
  current linear approximation — never silently under-report cumulative
  privacy spend.
- **Secure aggregation** (`_simulate_secure_sum`) implements real additive
  masking where per-client masks sum to zero. Any change here must preserve
  that exact cancellation property — verify with a test comparing
  secure-agg output against plain averaging on the same data split.
- **New datasets**: add to the `DATASETS` dict in `app/main.py` using any
  scikit-learn dataset loader with `.data`/`.target` attributes.
- If you touch the dashboard, keep `static/dashboard.css` and
  `static/dashboard.js` framework-free — no build step, by design.
- Update `README.md` if you change setup steps, endpoints, or the
  scope-honesty section — especially if you add anything that touches real
  network transport, since that section's accuracy matters for anyone
  evaluating this for actual deployment.

## Submitting a pull request

1. Push your branch and open a PR against `main`.
2. Describe what changed and why, and how you tested it — for aggregation or
   privacy changes, include a before/after accuracy comparison, ideally
   confirming secure aggregation still matches plain averaging and DP budget
   still accumulates correctly.
3. Be responsive to review feedback.

## Reporting bugs

Open an issue with:
- What you expected to happen vs. what actually happened
- The exact session configuration (dataset, client count, non-IID/DP/secure
  agg settings) that reproduces it
- Whether the issue is in training, aggregation, privacy accounting, or the
  dashboard specifically

## Code of conduct

By participating, you agree to abide by the project's
[Code of Conduct](CODE_OF_CONDUCT.md).
