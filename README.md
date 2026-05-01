# MLOps Task 0 — Rolling Mean Signal Batch Job

A minimal MLOps-style batch job that loads OHLCV data, computes a rolling mean
on the `close` price, generates a binary trading signal, and outputs structured
metrics + detailed logs.

---

## Project Structure

```
mlops_task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration
├── data.csv          # Input OHLCV dataset (10 000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The script prints the final metrics JSON to stdout and writes:
- `metrics.json` — machine-readable result
- `run.log` — full structured log

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container bundles `data.csv` and `config.yaml`, runs the pipeline, and
prints the metrics JSON to stdout. Exit code is `0` on success, non-zero on
failure.

---

## Config (`config.yaml`)

| Key     | Type   | Description                        |
|---------|--------|------------------------------------|
| seed    | int    | Numpy random seed for reproducibility |
| window  | int    | Rolling mean window size           |
| version | string | Pipeline version tag               |

---

## Processing Pipeline

1. **Load + validate config** — parse YAML, check required fields, set seed  
2. **Load + validate dataset** — read CSV, verify `close` column exists, handle edge cases  
3. **Rolling mean** — `close.rolling(window=window, min_periods=window).mean()`; first `window-1` rows are NaN and excluded from signal computation  
4. **Signal** — `1` if `close > rolling_mean`, else `0`  
5. **Metrics + timing** — compute `rows_processed`, `signal_rate`, `latency_ms`  

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 35,
  "seed": 42,
  "status": "success"
}
```

> **Note:** `rows_processed` is 9996 (not 10 000) because the first 4 warm-up
> rows (window − 1 = 4) do not yet have a valid rolling mean and are excluded
> from signal computation — this is consistent and deterministic across runs.

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: [...]"
}
```

---

## Reproducibility

All runs with the same `config.yaml` and `data.csv` produce identical output.
The numpy seed (`seed: 42`) is set before any processing begins.

---

## Error Handling

The job handles and reports these cases cleanly:
- Missing input file
- Missing config file
- Invalid CSV format
- Empty dataset
- Missing `close` column
- Invalid config structure (missing fields, wrong types)

In every error case the metrics JSON is still written (with `status: error`)
and the script exits with a non-zero code.
