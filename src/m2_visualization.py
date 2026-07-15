"""M2：四项分析和区域地图加分项。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns


def set_chinese_style() -> str:
    """从当前系统选择可用中文字体，避免图片出现方框。"""
    candidates = [
        "PingFang SC",
        "Arial Unicode MS",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
    ]
    installed = {item.name for item in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in installed), "DejaVu Sans")
    matplotlib.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font=selected)
    return selected


def load_zone_lookup(path: str | Path) -> pd.DataFrame:
    lookup = pd.read_csv(path)
    lookup["区域名称"] = lookup["Borough"].fillna("") + " / " + lookup["Zone"].fillna("")
    return lookup[["LocationID", "Borough", "Zone", "区域名称"]]


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_demand_pattern(trips: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    # 2026年1月有22个工作日、9个周末日。两类日期天数不同，直接画全月总量会夸大工作日差异，
    # 所以先统计“每天-每小时”的订单量，再分别计算工作日和周末的日均值，保证比较口径一致。
    daily_hourly = (
        trips.groupby(["pickup_date", "is_weekend", "hour"])
        .size()
        .rename("订单量")
        .reset_index()
    )
    hourly = daily_hourly.groupby(["is_weekend", "hour"])["订单量"].mean().reset_index()
    hourly["日期类型"] = hourly["is_weekend"].map({0: "工作日", 1: "周末"})
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(data=hourly, x="hour", y="订单量", hue="日期类型", marker="o", ax=ax)
    ax.set(title="工作日与周末分小时日均出租车订单量", xlabel="上车小时", ylabel="日均订单量（次）")
    ax.set_xticks(range(0, 24, 2))
    ax.ticklabel_format(style="plain", axis="y")
    _save(fig, output_path)
    return hourly


def plot_zone_hotspots(
    trips: pd.DataFrame, lookup: pd.DataFrame, output_path: Path
) -> pd.DataFrame:
    pu = trips["PULocationID"].value_counts().head(10).rename_axis("LocationID").rename("订单量").reset_index()
    do = trips["DOLocationID"].value_counts().head(10).rename_axis("LocationID").rename("订单量").reset_index()
    pu = pu.merge(lookup, on="LocationID", how="left")
    do = do.merge(lookup, on="LocationID", how="left")
    pu["区域名称"] = pu["区域名称"].fillna("区域" + pu["LocationID"].astype(str))
    do["区域名称"] = do["区域名称"].fillna("区域" + do["LocationID"].astype(str))

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    sns.barplot(data=pu.sort_values("订单量"), x="订单量", y="区域名称", color="#f4b942", ax=axes[0])
    sns.barplot(data=do.sort_values("订单量"), x="订单量", y="区域名称", color="#4c78a8", ax=axes[1])
    axes[0].set(title="上车量最高的 TOP 10 区域", xlabel="订单量（次）", ylabel="区域")
    axes[1].set(title="下车量最高的 TOP 10 区域", xlabel="订单量（次）", ylabel="区域")
    for ax in axes:
        ax.ticklabel_format(style="plain", axis="x")
    _save(fig, output_path)
    pu["类型"] = "上车"
    do["类型"] = "下车"
    return pd.concat([pu, do], ignore_index=True)


def plot_zone_map(trips: pd.DataFrame, shapefile: Path, output_path: Path) -> bool:
    """加分项：用 geopandas 绘制各区域上车量分级设色地图。"""
    try:
        import geopandas as gpd
    except ImportError:
        print("[M2] 未安装 geopandas，暂时跳过区域地图。")
        return False
    if not shapefile.exists():
        print(f"[M2] 没有找到 {shapefile}，暂时跳过区域地图。")
        return False
    zones = gpd.read_file(shapefile)
    counts = trips["PULocationID"].value_counts().rename_axis("LocationID").rename("订单量").reset_index()
    zones["LocationID"] = pd.to_numeric(zones["LocationID"], errors="coerce")
    zones = zones.merge(counts, on="LocationID", how="left")
    zones["订单量"] = zones["订单量"].fillna(0)
    fig, ax = plt.subplots(figsize=(10, 10))
    zones.plot(column="订单量", cmap="YlOrRd", linewidth=0.25, edgecolor="#666666", legend=True, ax=ax)
    ax.set_title("纽约市出租车上车需求区域分布", fontsize=16, pad=14)
    ax.axis("off")
    _save(fig, output_path)
    return True


def plot_fare_factors(trips: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    sample = trips.sample(n=min(50000, len(trips)), random_state=42)
    hourly = trips.groupby("hour")["fare_amount"].median().rename("中位车费").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].scatter(sample["trip_distance"], sample["fare_amount"], s=5, alpha=0.12, color="#4c78a8")
    axes[0].set_xlim(0, sample["trip_distance"].quantile(0.99))
    axes[0].set_ylim(0, sample["fare_amount"].quantile(0.99))
    axes[0].set(title="行程距离与车费关系（随机抽样5万条）", xlabel="行程距离（英里）", ylabel="车费（美元）")
    sns.barplot(data=hourly, x="hour", y="中位车费", color="#f58518", ax=axes[1])
    axes[1].set(title="不同时段的中位车费", xlabel="上车小时", ylabel="中位车费（美元）")
    _save(fig, output_path)
    return hourly


def plot_congestion_insight(trips: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """自选分析：速度比订单量更直接地反映道路拥堵及乘客时间成本。"""
    # 分析思路：订单量只能说明“有多少需求”，不能说明车辆是否能高效完成行程。因此按上车小时同时
    # 比较中位速度、中位时长与低于10mph的行程占比。中位数可以降低少数超长行程的影响；低速占比
    # 则能反映拥堵影响了多大比例的乘客。把这三项和订单高峰对照，可以判断调度是否会把车辆继续
    # 集中到已经拥堵的区域，为“需求预测 + 道路效率”联合调度提供依据。
    hourly = trips.groupby("hour").agg(
        中位速度=("avg_speed_mph", "median"),
        中位时长=("duration_min", "median"),
        订单量=("hour", "size"),
    ).reset_index()
    slow_share = trips["avg_speed_mph"].lt(10).groupby(trips["hour"]).mean().mul(100)
    hourly["低速行程占比"] = hourly["hour"].map(slow_share)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(hourly["hour"], hourly["中位速度"], marker="o", color="#2a9d8f", label="中位速度")
    axes[0].set(title="分小时行程速度与时长", ylabel="速度（英里/小时）")
    twin = axes[0].twinx()
    twin.plot(hourly["hour"], hourly["中位时长"], marker="s", color="#e76f51", label="中位时长")
    twin.set_ylabel("时长（分钟）")
    lines = axes[0].lines + twin.lines
    axes[0].legend(lines, [line.get_label() for line in lines], loc="upper left")
    sns.barplot(data=hourly, x="hour", y="低速行程占比", color="#8e6c8a", ax=axes[1])
    axes[1].set(title="各时段低于10英里/小时的行程占比", xlabel="上车小时", ylabel="低速行程占比（%）")
    _save(fig, output_path)
    return hourly


def run_m2(trips: pd.DataFrame, data_dir: str | Path, output_dir: str | Path) -> dict[str, Path]:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_font = set_chinese_style()
    print(f"[M2] 使用中文字体：{selected_font}")
    lookup = load_zone_lookup(data_dir / "taxi_zone_lookup.csv")
    paths = {
        "需求规律": output_dir / "m2_1_demand.png",
        "区域热度": output_dir / "m2_2_zone_hotspots.png",
        "区域地图": output_dir / "m2_2_zone_map.png",
        "车费因素": output_dir / "m2_3_fare_factors.png",
        "拥堵洞察": output_dir / "m2_4_congestion.png",
    }
    demand = plot_demand_pattern(trips, paths["需求规律"])
    hotspots = plot_zone_hotspots(trips, lookup, paths["区域热度"])
    shapefile = data_dir / "taxi_zones.shp"
    if not shapefile.exists():
        shapefile = data_dir / "taxi_zones/taxi_zones/taxi_zones.shp"
    plot_zone_map(trips, shapefile, paths["区域地图"])
    fare = plot_fare_factors(trips, paths["车费因素"])
    congestion = plot_congestion_insight(trips, paths["拥堵洞察"])
    demand.to_csv(output_dir / "m2_1_demand_data.csv", index=False, encoding="utf-8-sig")
    hotspots.to_csv(output_dir / "m2_2_zone_ranking.csv", index=False, encoding="utf-8-sig")
    fare.to_csv(output_dir / "m2_3_hourly_fare.csv", index=False, encoding="utf-8-sig")
    congestion.to_csv(output_dir / "m2_4_congestion_data.csv", index=False, encoding="utf-8-sig")
    print("[M2] 四项分析和区域地图已保存到 outputs/")
    return paths
