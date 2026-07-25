# Run instructions

## 1. Install dependencies

```bash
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

No external model server is needed — training runs directly via
scikit-learn in-process.

## 3. Basic workflow

1. **New session tab** → pick a dataset (`breast_cancer`, `wine`, or
   `digits`), set the number of simulated clients, and optionally enable:
   - **non-IID partitioning** — realistic skewed label distributions per
     client instead of random splits
   - **secure aggregation** — additive masking so the coordinator never sees
     an individual client's raw update
   - **differential privacy** — calibrated noise added before each client's
     update leaves the client, with a tracked privacy budget
2. **Training & topology tab** → select your session, view the client
   topology diagram, and run training rounds. Watch global accuracy improve
   round over round.
3. **Privacy & security tab** → see exactly what secure aggregation and
   differential privacy are doing, plus a privacy budget consumption chart
   if DP is enabled for the selected session.

## Notes on dataset choice with differential privacy

If you enable differential privacy, the `digits` dataset (10 classes, 64
features → more model parameters) needs a noticeably larger epsilon than
`breast_cancer` (binary, 30 features) to reach comparable accuracy, since the
same clipping norm is spread across more parameters. Start around ε=10-20 for
`digits` and ε=2-5 for `breast_cancer`/`wine` if you want to see reasonable
accuracy alongside the privacy protection.

## Troubleshooting

- **`address already in use`** — a previous instance is still running. Find
  and stop it: `lsof -i :8500` then `kill -9 <PID>`.
- **Session not found after a server restart** — session state (model
  weights, client data partitions) lives in server memory only and is lost
  on restart. Round history and session metadata persist in
  `data/fedlearn.db`, but you'll need to create a new session to keep
  training.
- **Accuracy is very low with differential privacy enabled** — this is
  expected with a small epsilon on a dataset with many model parameters
  (see the note above); try a larger epsilon value.
- **One client shows much lower local accuracy than others** — expected with
  non-IID partitioning enabled; some clients land on harder class splits.
  This is realistic behavior, not a bug.
