from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES_PATH = ROOT / "features" / "train_features.parquet"
DEFAULT_TARGET_PATH = ROOT / "Zadacha" / "data_from_org" / "train_target.csv"
DEFAULT_MODEL_DIR = ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost baseline.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--target-path", type=Path, default=DEFAULT_TARGET_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-name", default="catboost_baseline.joblib")
    parser.add_argument(
        "--validation-strategy",
        choices=["stratified", "time"],
        default="time",
        help="stratified: random stratified holdout; time: train on lower ids, validate on higher ids.",
    )
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--l2-leaf-reg", type=float, default=10.0)
    parser.add_argument("--subsample", type=float, default=0.85)
    parser.add_argument("--rsm", type=float, default=0.85)
    parser.add_argument("--early-stopping-rounds", type=int, default=80)
    parser.add_argument("--log-period", type=int, default=50)
    parser.add_argument("--thread-count", type=int, default=-1)
    return parser.parse_args()


def load_training_frame(
    features_path: Path,
    target_path: Path,
    max_rows: int | None,
    seed: int,
) -> pl.DataFrame:
    features = pl.scan_parquet(features_path)
    target = pl.scan_csv(target_path, schema_overrides={"id": pl.Int64, "flag": pl.Int8})
    frame = features.join(target, on="id", how="inner")
    if max_rows:
        frame = frame.collect()
        frame = frame.sample(n=min(max_rows, frame.height), seed=seed, shuffle=True)
    else:
        frame = frame.collect()
    if frame["flag"].null_count() != 0:
        raise RuntimeError("Some feature rows have no target.")
    return frame


def take_rows(x, indices):
    if hasattr(x, "iloc"):
        return x.iloc[indices]
    return x[indices]


def split_train_valid(x, y, ids, valid_size: float, seed: int, strategy: str):
    if not 0 < valid_size < 1:
        raise ValueError("--valid-size must be between 0 and 1.")

    if strategy == "stratified":
        return train_test_split(
            x,
            y,
            ids,
            test_size=valid_size,
            random_state=seed,
            stratify=y,
        )

    order = np.argsort(ids)
    valid_count = max(1, int(round(len(order) * valid_size)))
    train_idx = order[:-valid_count]
    valid_idx = order[-valid_count:]
    return (
        take_rows(x, train_idx),
        take_rows(x, valid_idx),
        y[train_idx],
        y[valid_idx],
        ids[train_idx],
        ids[valid_idx],
    )


def split_summary(ids_train, ids_valid, y_train, y_valid, strategy: str) -> dict:
    return {
        "validation_strategy": strategy,
        "train_rows": int(len(y_train)),
        "valid_rows": int(len(y_valid)),
        "train_positive_rate": float(np.mean(y_train)),
        "valid_positive_rate": float(np.mean(y_valid)),
        "train_id_min": int(np.min(ids_train)),
        "train_id_max": int(np.max(ids_train)),
        "valid_id_min": int(np.min(ids_valid)),
        "valid_id_max": int(np.max(ids_valid)),
    }


def artifact_stem(model_name: str) -> str:
    return model_name.removesuffix(".joblib")


def materialize_split_arrays(
    frame: pl.DataFrame,
    feature_columns: list[str],
    valid_size: float,
    seed: int,
    strategy: str,
):
    if strategy == "time":
        frame = frame.sort("id")
        valid_count = max(1, int(round(frame.height * valid_size)))
        train_count = frame.height - valid_count
        train_frame = frame.slice(0, train_count)
        valid_frame = frame.slice(train_count, valid_count)

        ids_train = train_frame["id"].to_numpy()
        ids_valid = valid_frame["id"].to_numpy()
        y_train = train_frame["flag"].to_numpy()
        y_valid = valid_frame["flag"].to_numpy()
        x_train = train_frame.select(feature_columns).to_numpy()
        x_valid = valid_frame.select(feature_columns).to_numpy()
        del frame, train_frame, valid_frame
        gc.collect()
        return x_train, x_valid, y_train, y_valid, ids_train, ids_valid

    ids = frame["id"].to_numpy()
    y = frame["flag"].to_numpy()
    x = frame.select(feature_columns).to_numpy()
    del frame
    gc.collect()
    return split_train_valid(
        x,
        y,
        ids,
        valid_size=valid_size,
        seed=seed,
        strategy=strategy,
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.features_path}")
    frame = load_training_frame(args.features_path, args.target_path, args.max_train_rows, args.seed)
    feature_columns = [col for col in frame.columns if col not in {"id", "flag"}]
    print(f"rows={frame.height} features={len(feature_columns)} positives={int(frame['flag'].sum())}")

    frame = frame.with_columns(pl.col(feature_columns).fill_null(0).cast(pl.Float32))
    x_train, x_valid, y_train, y_valid, ids_train, ids_valid = materialize_split_arrays(
        frame,
        feature_columns,
        valid_size=args.valid_size,
        seed=args.seed,
        strategy=args.validation_strategy,
    )
    split_info = split_summary(ids_train, ids_valid, y_train, y_valid, args.validation_strategy)
    print("split", json.dumps(split_info, ensure_ascii=False))

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        bootstrap_type="Bernoulli",
        subsample=args.subsample,
        rsm=args.rsm,
        random_seed=args.seed,
        thread_count=args.thread_count,
        allow_writing_files=False,
        verbose=args.log_period,
    )

    print("training CatBoost")
    train_pool = Pool(x_train, y_train, feature_names=feature_columns)
    valid_pool = Pool(x_valid, y_valid, feature_names=feature_columns)
    model.fit(
        train_pool,
        eval_set=valid_pool,
        use_best_model=True,
        early_stopping_rounds=args.early_stopping_rounds,
    )

    valid_pred = model.predict_proba(valid_pool)[:, 1]
    auc = roc_auc_score(y_valid, valid_pred)
    best_iteration = int(model.get_best_iteration() or args.iterations)
    elapsed = time.perf_counter() - started
    print(f"valid_auc={auc:.6f} best_iteration={best_iteration} elapsed_sec={elapsed:.1f}")

    model_path = args.model_dir / args.model_name
    metadata = {
        "valid_auc": auc,
        "best_iteration": best_iteration,
        "feature_count": len(feature_columns),
        "features_path": str(args.features_path),
        "target_path": str(args.target_path),
        **split_info,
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

    stem = artifact_stem(args.model_name)
    metrics_path = args.model_dir / f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    valid_path = args.model_dir / f"{stem}_valid_predictions.parquet"
    pl.DataFrame({"id": ids_valid, "flag": y_valid, "prediction": valid_pred}).write_parquet(
        valid_path,
        compression="zstd",
    )

    print(f"saved model {model_path}")
    print(f"saved metrics {metrics_path}")
    print(f"saved validation predictions {valid_path}")


if __name__ == "__main__":
    main()
