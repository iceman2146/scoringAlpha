from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_FEATURES_PATH = ROOT / "features" / "test_features.parquet"
DEFAULT_SAMPLE_PATH = ROOT / "Zadacha" / "data_from_org" / "sample_submission.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "lgbm_baseline.joblib"
DEFAULT_OUTPUT_PATH = ROOT / "submissions" / "lgbm_baseline.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create submission from saved baseline model.")
    parser.add_argument("--test-features-path", type=Path, default=DEFAULT_TEST_FEATURES_PATH)
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--chunk-size", type=int, default=200_000)
    return parser.parse_args()


def predict_positive_class(model, chunk, best_iteration: int | None):
    try:
        return model.predict_proba(chunk, num_iteration=best_iteration)[:, 1]
    except TypeError:
        if best_iteration:
            try:
                return model.predict_proba(chunk, ntree_end=best_iteration)[:, 1]
            except TypeError:
                pass
        return model.predict_proba(chunk)[:, 1]


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(args.model_path)
    model = bundle["model"]
    feature_columns: list[str] = bundle["feature_columns"]

    frame = pl.read_parquet(args.test_features_path)
    missing = sorted(set(feature_columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(feature_columns) - {"id"})
    if missing:
        raise RuntimeError(f"Missing test feature columns: {missing[:20]}")
    if extra:
        print(f"ignoring {len(extra)} extra test feature columns")

    ids = frame["id"].to_numpy()
    predictions = np.empty(frame.height, dtype=np.float32)

    for offset in range(0, frame.height, args.chunk_size):
        chunk = (
            frame.slice(offset, args.chunk_size)
            .select(feature_columns)
            .with_columns(pl.all().fill_null(0).cast(pl.Float32))
            .to_pandas()
        )
        end = min(offset + args.chunk_size, frame.height)
        predictions[offset:end] = predict_positive_class(
            model,
            chunk,
            bundle["metadata"].get("best_iteration"),
        )
        print(f"predicted rows {offset}:{end}")

    pred_frame = pl.DataFrame({"id": ids, "flag": predictions})
    sample = pl.read_csv(args.sample_path, schema_overrides={"id": pl.Int64, "flag": pl.Float64})
    submission = sample.select("id").join(pred_frame, on="id", how="left")
    missing_predictions = submission["flag"].null_count()
    if missing_predictions:
        raise RuntimeError(f"Submission has {missing_predictions} missing predictions.")

    submission.write_csv(args.output_path)
    elapsed = time.perf_counter() - started
    print(f"wrote {args.output_path} rows={submission.height} elapsed_sec={elapsed:.1f}")


if __name__ == "__main__":
    main()
