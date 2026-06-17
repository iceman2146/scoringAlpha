from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "Zadacha" / "data_from_org"
DEFAULT_OUT_DIR = ROOT / "features"

ID_COL = "id"
RN_COL = "rn"
RN_FROM_LAST_COL = "rn_from_last"
PAYM_COLS = [f"enc_paym_{i}" for i in range(25)]

ZERO_LOAN_FLAG_COLS = [
    "is_zero_loans5",
    "is_zero_loans530",
    "is_zero_loans3060",
    "is_zero_loans6090",
    "is_zero_loans90",
]
ZERO_RATIO_FLAG_COLS = [
    "is_zero_util",
    "is_zero_over2limit",
    "is_zero_maxover2limit",
]

RECENT_AGG_COLS = [
    "pre_loans_credit_limit",
    "pre_loans_outstanding",
    "pre_loans_total_overdue",
    "pre_loans_max_overdue_sum",
    "pre_loans5",
    "pre_loans530",
    "pre_loans3060",
    "pre_loans6090",
    "pre_loans90",
    "pre_util",
    "pre_over2limit",
    "pre_maxover2limit",
    "enc_loans_credit_status",
    "enc_loans_credit_type",
    "paym_mean_0_24",
    "paym_max_0_24",
    "paym_bad_ge2_cnt_0_24",
    "paym_bad_ge3_cnt_0_24",
    "has_any_overdue",
]
RECENT_WINDOWS = (1, 2, 3, 5, 10)

FREQ_VALUES: dict[str, list[int]] = {
    "pre_loans_total_overdue": [0, 1],
    "pre_loans_max_overdue_sum": [0, 1, 2, 3],
    "pre_loans5": list(range(17)),
    "pre_loans530": list(range(20)),
    "pre_loans3060": list(range(10)),
    "pre_loans6090": list(range(5)),
    "pre_loans90": [2, 3, 8, 10, 13, 14, 19],
    "enc_loans_account_holder_type": list(range(7)),
    "enc_loans_credit_status": list(range(7)),
    "enc_loans_credit_type": list(range(8)),
    "enc_loans_account_cur": list(range(4)),
    "pclose_flag": [0, 1],
    "fclose_flag": [0, 1],
    **{col: [0, 1] for col in ZERO_LOAN_FLAG_COLS + ZERO_RATIO_FLAG_COLS},
    **{col: [0, 1, 2, 3, 4] for col in PAYM_COLS},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build id-level aggregate features.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-name", default="train_data.parquet")
    parser.add_argument("--test-name", default="test_data.parquet")
    parser.add_argument("--only", choices=["train", "test", "both"], default="both")
    parser.add_argument(
        "--debug-rows",
        type=int,
        default=None,
        help="Read only the first N parquet rows. Use only for quick syntax checks.",
    )
    return parser.parse_args()


def present(columns: Iterable[str], schema_names: set[str]) -> list[str]:
    return [col for col in columns if col in schema_names]


def add_row_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    paym_cols = present(PAYM_COLS, schema_names)
    zero_loan_cols = present(ZERO_LOAN_FLAG_COLS, schema_names)
    zero_ratio_cols = present(ZERO_RATIO_FLAG_COLS, schema_names)

    expressions: list[pl.Expr] = [
        (pl.col(RN_COL).max().over(ID_COL) - pl.col(RN_COL) + 1).alias(RN_FROM_LAST_COL)
    ]

    if paym_cols:
        expressions.extend(
            [
                pl.mean_horizontal([pl.col(col) for col in paym_cols]).alias("paym_mean_0_24"),
                pl.max_horizontal([pl.col(col) for col in paym_cols]).alias("paym_max_0_24"),
                pl.min_horizontal([pl.col(col) for col in paym_cols]).alias("paym_min_0_24"),
                pl.sum_horizontal([(pl.col(col) >= 2).cast(pl.Int8) for col in paym_cols]).alias(
                    "paym_bad_ge2_cnt_0_24"
                ),
                pl.sum_horizontal([(pl.col(col) >= 3).cast(pl.Int8) for col in paym_cols]).alias(
                    "paym_bad_ge3_cnt_0_24"
                ),
                pl.sum_horizontal([(pl.col(col) == 0).cast(pl.Int8) for col in paym_cols]).alias(
                    "paym_zero_cnt_0_24"
                ),
                (pl.col("enc_paym_0") - pl.col("enc_paym_24")).alias("paym_0_minus_24"),
            ]
        )

        recent_paym_cols = present([f"enc_paym_{i}" for i in range(6)], schema_names)
        old_paym_cols = present([f"enc_paym_{i}" for i in range(6, 25)], schema_names)
        if recent_paym_cols:
            expressions.extend(
                [
                    pl.mean_horizontal([pl.col(col) for col in recent_paym_cols]).alias(
                        "paym_mean_0_5"
                    ),
                    pl.sum_horizontal(
                        [(pl.col(col) >= 2).cast(pl.Int8) for col in recent_paym_cols]
                    ).alias("paym_bad_ge2_cnt_0_5"),
                ]
            )
        if old_paym_cols:
            expressions.extend(
                [
                    pl.mean_horizontal([pl.col(col) for col in old_paym_cols]).alias(
                        "paym_mean_6_24"
                    ),
                    pl.sum_horizontal(
                        [(pl.col(col) >= 2).cast(pl.Int8) for col in old_paym_cols]
                    ).alias("paym_bad_ge2_cnt_6_24"),
                ]
            )

    for col in zero_loan_cols:
        expressions.append((1 - pl.col(col)).cast(pl.Int8).alias(f"has_{col.removeprefix('is_zero_')}"))
    if zero_loan_cols:
        expressions.append(
            pl.max_horizontal([(1 - pl.col(col)).cast(pl.Int8) for col in zero_loan_cols]).alias(
                "has_any_overdue"
            )
        )

    for col in zero_ratio_cols:
        expressions.append((1 - pl.col(col)).cast(pl.Int8).alias(f"has_nonzero_{col.removeprefix('is_zero_')}"))

    return lf.with_columns(expressions)


def aggregate_expressions(schema_names: set[str]) -> list[pl.Expr]:
    helper_cols = {RN_FROM_LAST_COL}
    base_cols = [col for col in schema_names if col not in {ID_COL, *helper_cols}]
    derived_cols = [
        "paym_mean_0_24",
        "paym_max_0_24",
        "paym_min_0_24",
        "paym_bad_ge2_cnt_0_24",
        "paym_bad_ge3_cnt_0_24",
        "paym_zero_cnt_0_24",
        "paym_0_minus_24",
        "paym_mean_0_5",
        "paym_bad_ge2_cnt_0_5",
        "paym_mean_6_24",
        "paym_bad_ge2_cnt_6_24",
        "has_loans5",
        "has_loans530",
        "has_loans3060",
        "has_loans6090",
        "has_loans90",
        "has_any_overdue",
        "has_nonzero_util",
        "has_nonzero_over2limit",
        "has_nonzero_maxover2limit",
    ]
    agg_cols = sorted(set(base_cols + [col for col in derived_cols if col in schema_names]))

    exprs: list[pl.Expr] = [pl.len().alias("records_count")]
    for col in agg_cols:
        exprs.extend(
            [
                pl.col(col).min().alias(f"{col}__min"),
                pl.col(col).max().alias(f"{col}__max"),
                pl.col(col).mean().alias(f"{col}__mean"),
                pl.col(col).std().alias(f"{col}__std"),
                pl.col(col).n_unique().alias(f"{col}__nunique"),
            ]
        )

    last_cols = sorted(set(base_cols + [col for col in derived_cols if col in schema_names]))
    for col in last_cols:
        exprs.append(pl.col(col).sort_by(RN_COL).last().alias(f"{col}__last"))

    for col, values in FREQ_VALUES.items():
        if col not in schema_names:
            continue
        for value in values:
            exprs.append((pl.col(col) == value).cast(pl.Float32).mean().alias(f"{col}__freq_{value}"))

    for window in RECENT_WINDOWS:
        for col in RECENT_AGG_COLS:
            if col not in schema_names:
                continue
            recent_values = pl.col(col).filter(pl.col(RN_FROM_LAST_COL) <= window)
            last_col = pl.col(col).filter(pl.col(RN_FROM_LAST_COL) == 1).first()
            if window == 1:
                exprs.append(last_col.alias(f"{col}__last1"))
                continue
            recent_mean = recent_values.mean()
            exprs.extend(
                [
                    recent_mean.alias(f"{col}__last{window}_mean"),
                    recent_values.max().alias(f"{col}__last{window}_max"),
                    recent_values.min().alias(f"{col}__last{window}_min"),
                    recent_values.std().alias(f"{col}__last{window}_std"),
                    recent_values.n_unique().alias(f"{col}__last{window}_nunique"),
                    (last_col - recent_mean).alias(f"{col}__last_minus_last{window}_mean"),
                ]
            )

    return exprs


def build_one(input_path: Path, output_path: Path, debug_rows: int | None) -> list[str]:
    started = time.perf_counter()
    lf = pl.scan_parquet(input_path)
    if debug_rows:
        lf = lf.head(debug_rows)

    lf = add_row_features(lf)
    schema_names = set(lf.collect_schema().names())
    exprs = aggregate_expressions(schema_names)

    features = (
        lf.group_by(ID_COL)
        .agg(exprs)
        .sort(ID_COL)
        .with_columns(pl.exclude(ID_COL).fill_null(0))
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = features.collect()
    df.write_parquet(output_path, compression="zstd")

    elapsed = time.perf_counter() - started
    feature_columns = [col for col in df.columns if col != ID_COL]
    print(
        f"wrote {output_path} rows={df.height} cols={df.width} "
        f"features={len(feature_columns)} elapsed_sec={elapsed:.1f}"
    )
    return feature_columns


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    built: dict[str, list[str]] = {}
    if args.only in {"train", "both"}:
        built["train"] = build_one(
            args.data_dir / args.train_name,
            args.out_dir / "train_features.parquet",
            args.debug_rows,
        )
    if args.only in {"test", "both"}:
        built["test"] = build_one(
            args.data_dir / args.test_name,
            args.out_dir / "test_features.parquet",
            args.debug_rows,
        )

    if "train" in built and "test" in built and built["train"] != built["test"]:
        train_only = sorted(set(built["train"]) - set(built["test"]))
        test_only = sorted(set(built["test"]) - set(built["train"]))
        raise RuntimeError(f"Feature mismatch. train_only={train_only[:20]} test_only={test_only[:20]}")

    feature_columns = built.get("train") or built.get("test") or []
    metadata = {
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "debug_rows": args.debug_rows,
        "data_dir": str(args.data_dir),
    }
    (args.out_dir / "feature_columns.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
