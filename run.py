"""
MLOps Batch Job - Rolling Mean Signal Generator
Reads OHLCV data, computes rolling mean on close, generates binary signals,
and outputs structured metrics + detailed logs.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler (INFO and above)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict) -> None:
    """Write metrics dict to JSON file. Always called—even on error."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config. Raises ValueError on bad config."""
    logger.info(f"Loading config from: {config_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config YAML must be a mapping/dictionary.")

    required = {"seed", "window", "version"}
    missing = required - set(config.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"Config 'version' must be a string, got: {type(config['version'])}")

    logger.info(
        f"Config validated — seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate CSV dataset. Raises on any data issue."""
    logger.info(f"Loading dataset from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if Path(input_path).stat().st_size == 0:
        raise ValueError("Input file is empty.")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Dataset has no rows after parsing.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    # Drop rows where close is NaN
    initial_rows = len(df)
    df = df.dropna(subset=["close"])
    if len(df) < initial_rows:
        logger.warning(f"Dropped {initial_rows - len(df)} rows with NaN in 'close'.")

    if df.empty:
        raise ValueError("All rows have NaN in 'close' — nothing to process.")

    logger.info(f"Dataset loaded: {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean(series: pd.Series, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean on close price.
    The first (window-1) rows will be NaN; these are excluded from signal computation.
    """
    logger.info(f"Computing rolling mean with window={window}")
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    valid_count = rolling_mean.notna().sum()
    logger.info(
        f"Rolling mean computed — {valid_count} valid values "
        f"({window - 1} warm-up rows excluded as NaN)"
    )
    return rolling_mean


def generate_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    Generate binary signal: 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN (warm-up) are excluded (signal = NaN there).
    """
    logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
    # Only compute where rolling_mean is valid
    signal = pd.Series(np.nan, index=close.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)
    ones = int(signal[valid_mask].sum())
    zeros = int((signal[valid_mask] == 0).sum())
    logger.info(f"Signal generated — 1s: {ones}, 0s: {zeros} (from {valid_mask.sum()} valid rows)")
    return signal


def main():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Job")
    parser.add_argument("--input",    required=True, help="Path to input CSV")
    parser.add_argument("--config",   required=True, help="Path to YAML config")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("JOB START")
    logger.info("=" * 60)
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"Log:     {args.log_file}")

    # Default version for error output (overwritten on config load success)
    version = "unknown"

    try:
        # ── Step 1: Config ────────────────────────────────────────────
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set reproducibility seed
        np.random.seed(seed)
        logger.info(f"Random seed set: numpy.random.seed({seed})")

        # ── Step 2: Dataset ───────────────────────────────────────────
        df = load_dataset(args.input, logger)
        rows_loaded = len(df)

        # ── Step 3: Rolling mean ──────────────────────────────────────
        rolling_mean = compute_rolling_mean(df["close"], window, logger)

        # ── Step 4: Signal ────────────────────────────────────────────
        signal = generate_signal(df["close"], rolling_mean, logger)

        # Rows processed = rows where signal is valid (warm-up excluded)
        valid_signal = signal.dropna()
        rows_processed = len(valid_signal)
        signal_rate = round(float(valid_signal.mean()), 4)

        latency_ms = int((time.time() - start_time) * 1000)

        # ── Step 5: Metrics ───────────────────────────────────────────
        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")
        logger.info(f"Metrics written to: {args.output}")
        logger.info("=" * 60)
        logger.info(f"JOB END — status=success")
        logger.info("=" * 60)

        # Print final metrics to stdout
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {e}", exc_info=True)
        logger.info("=" * 60)
        logger.info("JOB END — status=error")
        logger.info("=" * 60)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(e),
        }
        write_metrics(args.output, error_metrics)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
