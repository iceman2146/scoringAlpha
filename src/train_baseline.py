from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES_PATH = ROOT / "features" / "train_features.parquet"
DEFAULT_TARGET_PATH = ROOT / "Zadacha" / "data_from_org" / "train_target.csv"
DEFAULT_MODEL_DIR = ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM baseline.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--target-path", type=Path, default=DEFAULT_TARGET_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-name", default="lgbm_baseline.joblib")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--num-leaves", type=int, default=96)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--subsample", type=float, default=0.85)
    parser.add_argument("--colsample-bytree", type=float, default=0.85)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=2.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--log-period", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def load_training_frame(features_path: Path, target_path: Path, max_rows: int | None) -> pl.DataFrame:
    features = pl.scan_parquet(features_path)
    target = pl.scan_csv(target_path, schema_overrides={"id": pl.Int64, "flag": pl.Int8})
    frame = features.join(target, on="id", how="inner")
    if max_rows:
        frame = frame.collect().sample(n=max_rows, seed=42, shuffle=True)
    else:
        frame = frame.collect()
    if frame["flag"].null_count() != 0:
        raise RuntimeError("Some feature rows have no target.")
    return frame


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.features_path}")
    frame = load_training_frame(args.features_path, args.target_path, args.max_train_rows)
    feature_columns = [col for col in frame.columns if col not in {"id", "flag"}]
    print(f"rows={frame.height} features={len(feature_columns)} positives={int(frame['flag'].sum())}")

    frame = frame.with_columns(pl.col(feature_columns).fill_null(0).cast(pl.Float32))
    ids = frame["id"].to_numpy()
    y = frame["flag"].to_numpy()
    x = frame.select(feature_columns).to_pandas()

    x_train, x_valid, y_train, y_valid, ids_train, ids_valid = train_test_split(
        x,
        y,
        ids,
        test_size=args.valid_size,
        random_state=args.seed,
        stratify=y,
    )

    model = lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        subsample_freq=1,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        force_col_wise=True,
        verbosity=-1,
    )

    print("training LightGBM")
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(args.early_stopping_rounds),
            lgb.log_evaluation(args.log_period),
        ],
    )

    valid_pred = model.predict_proba(x_valid, num_iteration=model.best_iteration_)[:, 1]
    auc = roc_auc_score(y_valid, valid_pred)
    elapsed = time.perf_counter() - started
    print(f"valid_auc={auc:.6f} best_iteration={model.best_iteration_} elapsed_sec={elapsed:.1f}")

    model_path = args.model_dir / args.model_name
    metadata = {
        "valid_auc": auc,
        "best_iteration": int(model.best_iteration_ or args.n_estimators),
        "feature_count": len(feature_columns),
        "features_path": str(args.features_path),
        "target_path": str(args.target_path),
        "valid_size": args.valid_size,
        "seed": args.seed,
        "max_train_rows": args.max_train_rows,
        "elapsed_sec": elapsed,
        "params": model.get_params(),
    }
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "metadata": metadata,
        },
        model_path,
    )

    metrics_path = args.model_dir / "lgbm_baseline_metrics.json"
    metrics_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    valid_path = args.model_dir / "lgbm_baseline_valid_predictions.parquet"
    pl.DataFrame({"id": ids_valid, "flag": y_valid, "prediction": valid_pred}).write_parquet(
        valid_path,
        compression="zstd",
    )

    print(f"saved model {model_path}")
    print(f"saved metrics {metrics_path}")
    print(f"saved validation predictions {valid_path}")


if __name__ == "__main__":
    main()
