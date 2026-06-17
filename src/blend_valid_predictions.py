from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend validation prediction parquet files.")
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="Prediction spec in the form name=path/to/predictions.parquet.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name", default="blend_valid")
    parser.add_argument("--grid-step", type=float, default=0.01)
    return parser.parse_args()


def parse_prediction_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Prediction spec must be name=path, got: {spec}")
    name, path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Prediction name is empty in spec: {spec}")
    return name, Path(path)


def read_prediction(name: str, path: Path) -> pl.DataFrame:
    df = pl.read_parquet(path)
    required = {"id", "flag", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df.select(
        pl.col("id"),
        pl.col("flag").alias(f"flag__{name}"),
        pl.col("prediction").alias(f"prediction__{name}"),
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = [parse_prediction_spec(spec) for spec in args.prediction]
    if len(specs) < 2:
        raise ValueError("At least two prediction files are required for blending.")

    joined: pl.DataFrame | None = None
    for name, path in specs:
        df = read_prediction(name, path)
        joined = df if joined is None else joined.join(df, on="id", how="inner")

    assert joined is not None
    if joined.height == 0:
        raise RuntimeError("Prediction files have no overlapping ids.")

    names = [name for name, _ in specs]
    y = joined[f"flag__{names[0]}"].to_numpy()
    for name in names[1:]:
        other_y = joined[f"flag__{name}"].to_numpy()
        if not np.array_equal(y, other_y):
            raise RuntimeError(f"Target mismatch for prediction file {name}.")

    prediction_arrays = {name: joined[f"prediction__{name}"].to_numpy() for name in names}
    individual_auc = {
        name: float(roc_auc_score(y, prediction_arrays[name]))
        for name in names
    }

    best = None
    if len(names) == 2:
        left, right = names
        steps = int(round(1 / args.grid_step))
        for i in range(steps + 1):
            weight_left = i / steps
            blended = weight_left * prediction_arrays[left] + (1 - weight_left) * prediction_arrays[right]
            auc = float(roc_auc_score(y, blended))
            candidate = {
                "auc": auc,
                "weights": {left: weight_left, right: 1 - weight_left},
            }
            if best is None or candidate["auc"] > best["auc"]:
                best = candidate
    else:
        weight = 1 / len(names)
        blended = sum(prediction_arrays[name] * weight for name in names)
        best = {
            "auc": float(roc_auc_score(y, blended)),
            "weights": {name: weight for name in names},
        }

    best_prediction = sum(prediction_arrays[name] * best["weights"][name] for name in names)
    metrics = {
        "name": args.name,
        "rows": int(joined.height),
        "prediction_files": {name: str(path) for name, path in specs},
        "individual_auc": individual_auc,
        "best_blend": best,
    }

    metrics_path = args.output_dir / f"{args.name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    predictions_path = args.output_dir / f"{args.name}_valid_predictions.parquet"
    pl.DataFrame({"id": joined["id"], "flag": y, "prediction": best_prediction}).write_parquet(
        predictions_path,
        compression="zstd",
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"saved metrics {metrics_path}")
    print(f"saved validation predictions {predictions_path}")


if __name__ == "__main__":
    main()
