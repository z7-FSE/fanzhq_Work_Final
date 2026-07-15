"""M1：数据加载、质量检查和清洗。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount",
]


def load_trip_data(parquet_path: str | Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """读取 parquet；路径或字段不对时直接给出容易看懂的提示。"""
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"没有找到数据文件：{parquet_path}")
    return pd.read_parquet(parquet_path, columns=list(columns) if columns else None)


def _anomaly_mask(df: pd.DataFrame, column: str) -> tuple[pd.Series, str]:
    """给质量报告提供统一的异常判断。缺失值单独统计，不重复算异常。"""
    s = df[column]
    if column == "tpep_pickup_datetime":
        mask, rule = (s < "2026-01-01") | (s >= "2026-02-01"), "不在2026年1月"
    elif column == "tpep_dropoff_datetime":
        mask, rule = (s < "2026-01-01") | (s >= "2026-02-02"), "不在合理月份范围"
    elif column == "passenger_count":
        mask, rule = (~s.between(0, 6)) & s.notna(), "不在0~6人"
    elif column == "trip_distance":
        mask, rule = (~s.between(0.01, 100)) & s.notna(), "不在0.01~100英里"
    elif column in {"PULocationID", "DOLocationID"}:
        mask, rule = (~s.between(1, 265)) & s.notna(), "区域编号不在1~265"
    elif column == "payment_type":
        mask, rule = (~s.between(1, 6)) & s.notna(), "付款类型不在1~6"
    elif column == "fare_amount":
        mask, rule = (~s.between(0, 500)) & s.notna(), "车费小于0或大于500美元"
    elif column == "tip_amount":
        mask, rule = (~s.between(0, 300)) & s.notna(), "小费小于0或大于300美元"
    elif column == "total_amount":
        mask, rule = (~s.between(0, 1000)) & s.notna(), "总金额小于0或大于1000美元"
    else:
        return pd.Series(False, index=df.index), "未设置业务异常规则"
    return mask.fillna(False), rule


def make_quality_report(df: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    """按字段统计缺失率和业务异常，保存题目指定的 CSV。"""
    rows = []
    row_count = len(df)
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        anomaly, rule = _anomaly_mask(df, column)
        anomaly_count = int(anomaly.sum())
        rows.append(
            {
                "字段": column,
                "数据类型": str(df[column].dtype),
                "缺失数量": missing_count,
                "缺失率(%)": round(missing_count / row_count * 100, 4),
                "异常数量": anomaly_count,
                "异常率(%)": round(anomaly_count / row_count * 100, 4),
                "异常判断规则": rule,
            }
        )
    report = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, encoding="utf-8-sig")
    return report


def clean_trip_data(df: pd.DataFrame, summary_path: str | Path | None = None) -> pd.DataFrame:
    """清洗数据并构造时间、效率和费用类特征。"""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError("数据缺少必要字段：" + ", ".join(missing_columns))

    # 后续分析只用这些字段，先缩小表能明显减少内存占用。
    trips = df[REQUIRED_COLUMNS].copy()
    before = len(trips)
    trips["tpep_pickup_datetime"] = pd.to_datetime(trips["tpep_pickup_datetime"], errors="coerce")
    trips["tpep_dropoff_datetime"] = pd.to_datetime(trips["tpep_dropoff_datetime"], errors="coerce")

    # 乘客数有一部分是设备未上报。用1人补齐比直接删掉整趟行程更合适。
    trips["passenger_count"] = trips["passenger_count"].fillna(1)
    trips["duration_min"] = (
        trips["tpep_dropoff_datetime"] - trips["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # 只保留1月内、时长和金额合理的正常载客行程；负车费通常是退款记录。
    valid = (
        trips["tpep_pickup_datetime"].between("2026-01-01", "2026-01-31 23:59:59")
        & trips["duration_min"].between(1, 180)
        & trips["trip_distance"].between(0.01, 100)
        & trips["fare_amount"].between(0.01, 500)
        & trips["total_amount"].between(0.01, 1000)
        & trips["tip_amount"].between(0, 300)
        & trips["passenger_count"].between(0, 6)
        & trips["PULocationID"].between(1, 265)
        & trips["DOLocationID"].between(1, 265)
    )
    trips = trips.loc[valid].copy()

    # 衍生特征1：平均速度，用来识别拥堵时段；超过80mph的记录仍视为异常。
    trips["avg_speed_mph"] = trips["trip_distance"] / (trips["duration_min"] / 60)
    trips = trips.loc[trips["avg_speed_mph"].between(0.1, 80)].copy()

    pickup = trips["tpep_pickup_datetime"]
    trips["pickup_date"] = pickup.dt.normalize()
    trips["hour"] = pickup.dt.hour.astype("int8")
    trips["weekday"] = pickup.dt.weekday.astype("int8")
    trips["is_weekend"] = trips["weekday"].ge(5).astype("int8")
    trips["is_peak"] = (
        (trips["weekday"] < 5)
        & (trips["hour"].between(7, 9) | trips["hour"].between(16, 19))
    ).astype("int8")

    # 衍生特征2：每英里车费，便于比较不同行程的计价效率。
    trips["fare_per_mile"] = trips["fare_amount"] / trips["trip_distance"]
    # 衍生特征3：小费率反映付款习惯；极端值只在分析时截尾，不改原始小费。
    trips["tip_rate"] = (trips["tip_amount"] / trips["fare_amount"]).clip(0, 2)

    if summary_path is not None:
        summary = pd.DataFrame(
            {
                "项目": ["原始记录", "清洗后记录", "删除记录", "保留比例(%)"],
                "数值": [before, len(trips), before - len(trips), round(len(trips) / before * 100, 2)],
            }
        )
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return trips.reset_index(drop=True)


def run_m1(data_path: str | Path, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行 M1，返回清洗数据和质量报告供后面模块直接使用。"""
    output_dir = Path(output_dir)
    print("[M1] 正在读取 parquet 数据……")
    raw = load_trip_data(data_path)
    print(f"[M1] 原始数据：{len(raw):,} 行，{len(raw.columns)} 列")
    report = make_quality_report(raw, output_dir / "data_quality_report.csv")
    cleaned = clean_trip_data(raw, output_dir / "m1_cleaning_summary.csv")
    print(f"[M1] 清洗后保留 {len(cleaned):,} 行")
    del raw
    return cleaned, report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_m1(root / "data/yellow_tripdata_2026-01.parquet", root / "outputs")
