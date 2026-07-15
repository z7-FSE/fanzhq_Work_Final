"""M3：区域时段需求预测，比较 PyTorch 神经网络与随机森林。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEED = 42
# 输入特征的选择理由：
# 1. hour_sin/hour_cos：出租车需求有24小时周期，用正余弦避免把23点和0点误认为相距很远；
# 2. weekday_sin/weekday_cos：一周需求同样循环，周日和周一在时间上相邻；
# 3. is_weekend：周末的夜间出行结构与工作日通勤不同，单独标记便于模型学习这种整体差异；
# 4. is_peak：工作日早晚高峰是明确的交通机制，显式特征能帮助模型识别需求突增；
# 5. day_index：表示样本在1月内的位置，用来吸收月初、月末及短期趋势，但不把日期当类别硬编码。
# 区域编号另用 embedding 表示，因为 LocationID 只是标签，不存在数值大小关系。
NUMERIC_FEATURES = [
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "is_peak",
    "day_index",
]


def set_random_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def build_demand_samples(trips: pd.DataFrame, top_zone_count: int = 30) -> pd.DataFrame:
    """把行程变成“日期-小时-区域”的监督学习样本，并补上零需求组合。"""
    top_zones = trips["PULocationID"].value_counts().head(top_zone_count).index.sort_values()
    dates = pd.date_range(trips["pickup_date"].min(), trips["pickup_date"].max(), freq="D")
    grid = pd.MultiIndex.from_product(
        [dates, range(24), top_zones],
        names=["pickup_date", "hour", "PULocationID"],
    ).to_frame(index=False)
    counts = (
        trips.loc[trips["PULocationID"].isin(top_zones)]
        .groupby(["pickup_date", "hour", "PULocationID"])
        .size()
        .rename("demand")
        .reset_index()
    )
    samples = grid.merge(counts, on=["pickup_date", "hour", "PULocationID"], how="left")
    samples["demand"] = samples["demand"].fillna(0).astype("float32")
    samples["weekday"] = samples["pickup_date"].dt.weekday
    samples["is_weekend"] = samples["weekday"].ge(5).astype("int8")
    samples["is_peak"] = (
        (samples["weekday"] < 5)
        & (samples["hour"].between(7, 9) | samples["hour"].between(16, 19))
    ).astype("int8")
    samples["day_index"] = (samples["pickup_date"] - samples["pickup_date"].min()).dt.days

    # 与上面的特征设计一致，这里把两个周期变量转换为连续的二维圆周坐标。
    samples["hour_sin"] = np.sin(2 * np.pi * samples["hour"] / 24)
    samples["hour_cos"] = np.cos(2 * np.pi * samples["hour"] / 24)
    samples["weekday_sin"] = np.sin(2 * np.pi * samples["weekday"] / 7)
    samples["weekday_cos"] = np.cos(2 * np.pi * samples["weekday"] / 7)
    return samples


def _torch_classes():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("M3 需要 PyTorch，请先执行 pip install torch") from exc

    class DemandNet(nn.Module):
        def __init__(self, zone_count: int, numeric_count: int, embedding_dim: int = 10):
            super().__init__()
            # 区域编号本身没有大小关系，用 embedding 学每个区域独有的需求模式。
            self.zone_embedding = nn.Embedding(zone_count, embedding_dim)
            self.regressor = nn.Sequential(
                nn.Linear(embedding_dim + numeric_count, 64),
                nn.ReLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, zone_index, numeric):
            embedded = self.zone_embedding(zone_index)
            return self.regressor(torch.cat([embedded, numeric], dim=1)).squeeze(1)

    return torch, nn, DemandNet


@dataclass
class ModelBundle:
    neural_network: object
    random_forest: RandomForestRegressor
    zone_to_index: dict[int, int]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    target_mean: float
    target_scale: float
    date_start: pd.Timestamp

    def _one_row(self, zone_id: int, hour: int, weekday: int, day_index: int = 14):
        zone_index = self.zone_to_index.get(int(zone_id))
        if zone_index is None:
            raise ValueError(f"区域 {zone_id} 不在模型覆盖的高需求区域中")
        values = np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * weekday / 7),
                np.cos(2 * np.pi * weekday / 7),
                int(weekday >= 5),
                int(weekday < 5 and (7 <= hour <= 9 or 16 <= hour <= 19)),
                day_index,
            ],
            dtype="float32",
        )
        return zone_index, values

    def predict(self, zone_id: int, hour: int, weekday: int, day_index: int = 14) -> dict[str, float]:
        torch, _, _ = _torch_classes()
        zone_index, values = self._one_row(zone_id, hour, weekday, day_index)
        scaled = (values - self.scaler_mean) / self.scaler_scale
        self.neural_network.eval()
        with torch.no_grad():
            pred_scaled = self.neural_network(
                torch.tensor([zone_index], dtype=torch.long),
                torch.tensor(scaled[None, :], dtype=torch.float32),
            ).item()
        nn_log = pred_scaled * self.target_scale + self.target_mean
        nn_pred = max(0.0, float(np.expm1(nn_log)))
        rf_values = np.concatenate([[zone_index], values]).reshape(1, -1)
        rf_pred = max(0.0, float(self.random_forest.predict(rf_values)[0]))
        return {"神经网络": nn_pred, "随机森林": rf_pred}


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    return float(mean_absolute_error(y_true, y_pred)), float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_models(
    samples: pd.DataFrame,
    output_dir: str | Path,
    epochs: int = 70,
    batch_size: int = 512,
) -> tuple[ModelBundle, pd.DataFrame]:
    torch, nn, DemandNet = _torch_classes()
    from torch.utils.data import DataLoader, TensorDataset

    set_random_seed()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    zone_ids = sorted(int(value) for value in samples["PULocationID"].unique())
    zone_to_index = {zone_id: index for index, zone_id in enumerate(zone_ids)}
    zone_index = samples["PULocationID"].map(zone_to_index).to_numpy(dtype="int64")
    numeric = samples[NUMERIC_FEATURES].to_numpy(dtype="float32")
    target = samples["demand"].to_numpy(dtype="float32")

    indices = np.arange(len(samples))
    train_index, test_index = train_test_split(indices, test_size=0.20, random_state=SEED)
    scaler = StandardScaler().fit(numeric[train_index])
    scaled_numeric = scaler.transform(numeric).astype("float32")

    # 需求量右偏明显，log1p 后网络训练更稳定，预测时再换回订单数。
    log_target = np.log1p(target)
    target_mean = float(log_target[train_index].mean())
    target_scale = float(log_target[train_index].std() or 1.0)
    scaled_target = ((log_target - target_mean) / target_scale).astype("float32")

    train_dataset = TensorDataset(
        torch.tensor(zone_index[train_index], dtype=torch.long),
        torch.tensor(scaled_numeric[train_index], dtype=torch.float32),
        torch.tensor(scaled_target[train_index], dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)

    network = DemandNet(len(zone_ids), len(NUMERIC_FEATURES))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    losses = []
    for epoch in range(epochs):
        network.train()
        epoch_loss = 0.0
        for batch_zone, batch_numeric, batch_target in train_loader:
            optimizer.zero_grad()
            prediction = network(batch_zone, batch_numeric)
            loss = loss_fn(prediction, batch_target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_target)
        losses.append(epoch_loss / len(train_dataset))
        if epoch in {0, epochs - 1} or (epoch + 1) % 10 == 0:
            print(f"[M3] epoch {epoch + 1:02d}/{epochs}，loss={losses[-1]:.5f}")

    network.eval()
    with torch.no_grad():
        test_scaled = network(
            torch.tensor(zone_index[test_index], dtype=torch.long),
            torch.tensor(scaled_numeric[test_index], dtype=torch.float32),
        ).numpy()
    nn_prediction = np.expm1(test_scaled * target_scale + target_mean).clip(min=0)

    # 两种方法各有适合的场景：神经网络能用区域embedding和非线性层组合特征，数据继续增大时扩展性更好，
    # 但需要调学习率、轮数，结果也不如树模型直观；随机森林对这种两万多行的表格数据训练快、调参少，
    # 往往能直接得到较低误差，不过模型文件偏大，也不善于预测训练范围之外的新区域和未来日期。
    # 随机森林不需要标准化；同一训练/测试索引保证两种模型比较公平。
    rf_features = np.column_stack([zone_index, numeric])
    forest = RandomForestRegressor(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=SEED,
    )
    forest.fit(rf_features[train_index], target[train_index])
    rf_prediction = forest.predict(rf_features[test_index]).clip(min=0)

    nn_mae, nn_rmse = _metrics(target[test_index], nn_prediction)
    rf_mae, rf_rmse = _metrics(target[test_index], rf_prediction)
    metrics = pd.DataFrame(
        [
            {"模型": "PyTorch神经网络", "MAE": nn_mae, "RMSE": nn_rmse, "训练样本": len(train_index), "测试样本": len(test_index)},
            {"模型": "随机森林", "MAE": rf_mae, "RMSE": rf_rmse, "训练样本": len(train_index), "测试样本": len(test_index)},
        ]
    )
    metrics[["MAE", "RMSE"]] = metrics[["MAE", "RMSE"]].round(4)
    metrics.to_csv(output_dir / "m3_model_metrics.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(range(1, epochs + 1), losses, color="#4c78a8", linewidth=2)
    ax.set(title="PyTorch神经网络训练 Loss 曲线", xlabel="训练轮数（epoch）", ylabel="MSE Loss（标准化log需求）")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "m3_neural_network_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    bundle = ModelBundle(
        neural_network=network,
        random_forest=forest,
        zone_to_index=zone_to_index,
        scaler_mean=scaler.mean_.astype("float32"),
        scaler_scale=scaler.scale_.astype("float32"),
        target_mean=target_mean,
        target_scale=target_scale,
        date_start=pd.Timestamp(samples["pickup_date"].min()),
    )
    torch.save(
        {
            "state_dict": network.state_dict(),
            "zone_ids": zone_ids,
            "numeric_features": NUMERIC_FEATURES,
            "scaler_mean": bundle.scaler_mean,
            "scaler_scale": bundle.scaler_scale,
            "target_mean": target_mean,
            "target_scale": target_scale,
            "date_start": str(bundle.date_start.date()),
        },
        output_dir / "m3_neural_network.pt",
    )
    # 压缩后模型更适合放入作业压缩包和Git仓库，加载方式不变。
    joblib.dump(forest, output_dir / "m3_random_forest.joblib", compress=3)
    prediction_check = samples.iloc[test_index][["pickup_date", "hour", "PULocationID", "demand"]].copy()
    prediction_check["神经网络预测"] = nn_prediction
    prediction_check["随机森林预测"] = rf_prediction
    prediction_check.sample(n=min(100, len(prediction_check)), random_state=SEED).to_csv(
        output_dir / "m3_prediction_examples.csv", index=False, encoding="utf-8-sig"
    )
    metadata = {
        "random_seed": SEED,
        "split": "80%训练集 / 20%测试集，random_state=42",
        "top_zone_count": len(zone_ids),
        "sample_count": len(samples),
        "features": ["区域embedding"] + NUMERIC_FEATURES,
    }
    (output_dir / "m3_model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle, metrics


def load_model_bundle(output_dir: str | Path) -> ModelBundle:
    torch, _, DemandNet = _torch_classes()
    output_dir = Path(output_dir)
    state = torch.load(output_dir / "m3_neural_network.pt", map_location="cpu", weights_only=False)
    network = DemandNet(len(state["zone_ids"]), len(state["numeric_features"]))
    network.load_state_dict(state["state_dict"])
    forest = joblib.load(output_dir / "m3_random_forest.joblib")
    return ModelBundle(
        neural_network=network,
        random_forest=forest,
        zone_to_index={int(zone_id): index for index, zone_id in enumerate(state["zone_ids"])},
        scaler_mean=np.asarray(state["scaler_mean"], dtype="float32"),
        scaler_scale=np.asarray(state["scaler_scale"], dtype="float32"),
        target_mean=float(state["target_mean"]),
        target_scale=float(state["target_scale"]),
        date_start=pd.Timestamp(state["date_start"]),
    )


def run_m3(trips: pd.DataFrame, output_dir: str | Path, epochs: int = 70) -> tuple[ModelBundle, pd.DataFrame, pd.DataFrame]:
    print("[M3] 正在构造区域-日期-小时需求样本……")
    samples = build_demand_samples(trips)
    samples.to_csv(Path(output_dir) / "m3_demand_samples.csv", index=False, encoding="utf-8-sig")
    print(f"[M3] 共 {len(samples):,} 个样本，开始训练两种模型")
    bundle, metrics = train_models(samples, output_dir, epochs=epochs)
    print("[M3] 模型对比结果：")
    print(metrics.to_string(index=False))
    return bundle, metrics, samples
