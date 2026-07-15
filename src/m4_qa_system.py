"""M4：规则意图识别、统计问答、预测调用和大模型兜底。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

from src.m3_modeling import ModelBundle


WEEKDAY_MAP = {
    "周一": 0, "星期一": 0,
    "周二": 1, "星期二": 1,
    "周三": 2, "星期三": 2,
    "周四": 3, "星期四": 3,
    "周五": 4, "星期五": 4,
    "周六": 5, "星期六": 5,
    "周日": 6, "星期日": 6, "星期天": 6,
}
PAYMENT_NAMES = {0: "未上报", 1: "信用卡", 2: "现金", 3: "免费", 4: "争议", 5: "未知", 6: "作废"}


@dataclass
class QAResponse:
    number: str
    explanation: str
    artifact: str
    intent: str

    def format(self) -> str:
        return (
            f"数字结论：{self.number}\n"
            f"简要解释：{self.explanation}\n"
            f"相关文件：{self.artifact}"
        )


class TaxiQASystem:
    """一次计算常用统计量，之后每次提问直接查询，响应更快。"""

    def __init__(
        self,
        trips: pd.DataFrame,
        zone_lookup: pd.DataFrame,
        model_bundle: ModelBundle | None,
        output_dir: str | Path,
        system_prompt_path: str | Path | None = None,
    ):
        self.trips = trips
        self.lookup = zone_lookup.copy()
        self.model_bundle = model_bundle
        self.output_dir = Path(output_dir)
        self.zone_names = self.lookup.set_index("LocationID")["Zone"].to_dict()
        self.hourly = trips.groupby("hour").size()
        self.weekend_counts = trips.groupby("is_weekend").size()
        self.pickup_counts = trips["PULocationID"].value_counts()
        self.payment_counts = trips["payment_type"].value_counts()
        card = trips.loc[trips["payment_type"].eq(1), "tip_rate"]
        self.card_tip_rate = float(card.median()) if len(card) else 0.0
        fare_sample = trips.loc[trips["trip_distance"].between(0.2, 30), ["trip_distance", "fare_amount"]]
        if len(fare_sample) > 100000:
            fare_sample = fare_sample.sample(100000, random_state=42)
        if len(fare_sample) >= 2:
            self.fare_slope, self.fare_intercept = np.polyfit(
                fare_sample["trip_distance"], fare_sample["fare_amount"], 1
            )
        else:
            self.fare_slope, self.fare_intercept = 3.0, 3.0
        self.system_prompt_path = Path(system_prompt_path) if system_prompt_path else None

    def save_supporting_statistics(self) -> Path:
        """保存付款问答实际使用的统计表，确保回答给出的文件路径与问题直接相关。"""
        tip_median = self.trips.groupby("payment_type")["tip_rate"].median().mul(100)
        summary = self.payment_counts.rename_axis("payment_type").rename("订单量").reset_index()
        summary["付款方式"] = summary["payment_type"].map(PAYMENT_NAMES).fillna("其他")
        summary["订单占比(%)"] = (summary["订单量"] / len(self.trips) * 100).round(2)
        summary["小费率中位数(%)"] = summary["payment_type"].map(tip_median).round(2)
        path = self.output_dir / "m4_payment_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    @staticmethod
    def _top_n(question: str, default: int = 10) -> int:
        match = re.search(r"(?:top|前)\s*(\d+)", question, re.I)
        return min(20, max(1, int(match.group(1)))) if match else default

    def _prediction(self, question: str) -> QAResponse | None:
        if "预测" not in question or not self.model_bundle:
            return None
        zone_match = re.search(r"(?:区域|地区|LocationID|zone)\s*[为是:#：]?\s*(\d{1,3})", question, re.I)
        hour_match = re.search(r"(\d{1,2})\s*(?:点|时)", question)
        if not zone_match or not hour_match:
            return QAResponse(
                "需要区域编号和小时",
                "预测问题请写成“预测区域237周一8点需求”。",
                "outputs/m3_model_metrics.csv",
                "需求预测",
            )
        zone_id, hour = int(zone_match.group(1)), int(hour_match.group(1))
        weekday = next((value for key, value in WEEKDAY_MAP.items() if key in question), 0)
        if not 0 <= hour <= 23:
            return QAResponse("小时无效", "小时应在0到23之间。", "outputs/m3_model_metrics.csv", "需求预测")
        try:
            prediction = self.model_bundle.predict(zone_id, hour, weekday)
        except ValueError as exc:
            return QAResponse("无法预测", str(exc), "outputs/m3_model_metadata.json", "需求预测")
        average = (prediction["神经网络"] + prediction["随机森林"]) / 2
        return QAResponse(
            f"约 {average:.0f} 单/小时",
            f"区域{zone_id}在该时段的神经网络预测为{prediction['神经网络']:.1f}单，随机森林为{prediction['随机森林']:.1f}单。",
            "outputs/m3_model_metrics.csv",
            "需求预测",
        )

    def _fare_estimate(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["车费", "费用", "多少钱", "估价"]):
            return None
        match = re.search(r"(\d+(?:\.\d+)?)\s*(公里|千米|英里|mile)", question, re.I)
        if not match:
            return QAResponse("需要距离", "请在问题中给出英里或公里，例如“5英里车费多少”。", "outputs/m2_3_hourly_fare.csv", "费用估算")
        distance = float(match.group(1))
        unit = match.group(2).lower()
        miles = distance / 1.60934 if unit in {"公里", "千米"} else distance
        estimate = max(0.0, self.fare_intercept + self.fare_slope * miles)
        return QAResponse(
            f"约 ${estimate:.2f}",
            f"按清洗后样本的一元线性关系估算，{distance:g}{match.group(2)}约为{miles:.2f}英里；实际总支付还会受小费、过路费和拥堵附加费影响。",
            "outputs/m2_3_fare_factors.png",
            "费用估算",
        )

    def _zone_ranking(self, question: str) -> QAResponse | None:
        if not any(word in question.lower() for word in ["区域", "地区", "top", "热门"]):
            return None
        n = self._top_n(question)
        top = self.pickup_counts.head(n)
        text = "；".join(
            f"{index + 1}.{self.zone_names.get(int(zone), '区域' + str(zone))}({int(count):,}单)"
            for index, (zone, count) in enumerate(top.items())
        )
        first_zone, first_count = top.index[0], int(top.iloc[0])
        return QAResponse(
            f"第一名 {self.zone_names.get(int(first_zone), first_zone)}：{first_count:,} 单",
            f"上车量前{n}名为：{text}",
            "outputs/m2_2_zone_hotspots.png",
            "区域排名",
        )

    def _time_pattern(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["几点", "时段", "高峰", "小时", "最忙"]):
            return None
        peak_hour = int(self.hourly.idxmax())
        count = int(self.hourly.max())
        return QAResponse(
            f"{peak_hour:02d}:00-{(peak_hour + 1) % 24:02d}:00，共 {count:,} 单",
            "这是清洗后全月订单总量最大的上车小时；工作日和周末的完整曲线见图表。",
            "outputs/m2_1_demand.png",
            "时段查询",
        )

    def _weekend(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["周末", "工作日", "星期"]):
            return None
        weekday_days = int(self.trips.loc[self.trips["is_weekend"].eq(0), "pickup_date"].nunique())
        weekend_days = int(self.trips.loc[self.trips["is_weekend"].eq(1), "pickup_date"].nunique())
        weekday_avg = float(self.weekend_counts.get(0, 0) / max(weekday_days, 1))
        weekend_avg = float(self.weekend_counts.get(1, 0) / max(weekend_days, 1))
        change = (weekend_avg / weekday_avg - 1) * 100 if weekday_avg else 0
        return QAResponse(
            f"工作日 {weekday_avg:,.0f} 单/天，周末 {weekend_avg:,.0f} 单/天",
            f"按日均而不是全月总量比较，周末比工作日{'高' if change >= 0 else '低'}{abs(change):.1f}%。",
            "outputs/m2_1_demand.png",
            "周末对比",
        )

    def _payment(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["付款", "支付", "小费", "现金", "信用卡"]):
            return None
        top_type = int(self.payment_counts.index[0])
        top_count = int(self.payment_counts.iloc[0])
        share = top_count / len(self.trips) * 100
        return QAResponse(
            f"{PAYMENT_NAMES.get(top_type, str(top_type))}占 {share:.1f}%",
            f"最常见付款方式为{PAYMENT_NAMES.get(top_type, top_type)}；信用卡行程的小费率中位数为{self.card_tip_rate * 100:.1f}%。现金小费通常不会完整记录，不能直接横向解释。",
            "outputs/m4_payment_summary.csv",
            "付款方式",
        )

    def _quality(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["质量", "缺失", "异常", "清洗"]):
            return None
        report_path = self.output_dir / "data_quality_report.csv"
        summary_path = self.output_dir / "m1_cleaning_summary.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
            values = dict(zip(summary["项目"], summary["数值"]))
            number = f"保留 {int(values.get('清洗后记录', len(self.trips))):,} 条（{values.get('保留比例(%)', 0):.2f}%）"
        else:
            number = f"清洗后 {len(self.trips):,} 条"
        return QAResponse(number, "质量报告逐字段列出了缺失率、异常数量、判断规则，清洗摘要记录了删除数量。", "outputs/data_quality_report.csv", "数据质量")

    def _model_metrics(self, question: str) -> QAResponse | None:
        if not any(word in question for word in ["模型", "MAE", "RMSE", "准确", "效果"]):
            return None
        path = self.output_dir / "m3_model_metrics.csv"
        if not path.exists():
            return None
        metrics = pd.read_csv(path)
        best = metrics.sort_values("RMSE").iloc[0]
        return QAResponse(
            f"{best['模型']} RMSE={best['RMSE']:.2f}",
            "MAE表示平均绝对误差，RMSE会更重地惩罚高峰时段的大误差；两种方法使用相同的8:2划分。",
            "outputs/m3_model_metrics.csv",
            "模型效果",
        )

    def answer(self, question: str, allow_llm: bool = True) -> QAResponse:
        question = question.strip()
        if not question:
            return QAResponse("未输入问题", "请输入想查询的内容。", "README.md", "空问题")
        handlers = [
            self._prediction,
            self._fare_estimate,
            self._quality,
            self._model_metrics,
            self._weekend,
            self._payment,
            self._zone_ranking,
            self._time_pattern,
        ]
        for handler in handlers:
            response = handler(question)
            if response is not None:
                return response
        if allow_llm:
            llm_response = self._llm_fallback(question)
            if llm_response is not None:
                return llm_response
        return QAResponse(
            "未匹配到本地规则",
            "可以询问高峰时段、热门区域、周末对比、费用估算、需求预测、付款方式、数据质量或模型效果。",
            "README.md",
            "帮助",
        )

    def _llm_fallback(self, question: str) -> QAResponse | None:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            return None
        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
        endpoint = base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        model = os.getenv("LLM_MODEL", "deepseek-chat")
        if self.system_prompt_path and self.system_prompt_path.exists():
            system_prompt = self.system_prompt_path.read_text(encoding="utf-8")
        else:
            system_prompt = "你是出租车数据分析助手。只根据给定统计摘要回答，不编造数字。"
        context = {
            "清洗后记录数": len(self.trips),
            "最高峰小时": int(self.hourly.idxmax()),
            "热门区域编号": [int(value) for value in self.pickup_counts.head(5).index],
            "信用卡小费率中位数": round(self.card_tip_rate, 4),
        }
        try:
            response = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"统计摘要：{json.dumps(context, ensure_ascii=False)}\n问题：{question}"},
                    ],
                    "temperature": 0.2,
                },
                timeout=30,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return QAResponse("由大模型解释", content, "docs/LLM_SYSTEM_PROMPT.md", "大模型兜底")
        except (requests.RequestException, KeyError, ValueError) as exc:
            return QAResponse("API调用失败", f"大模型接口暂时不可用：{exc}", "docs/LLM_SYSTEM_PROMPT.md", "大模型兜底")


def run_cli(system: TaxiQASystem) -> None:
    print("\n进入出租车数据问答，输入 help 查看示例，输入 q 退出。")
    while True:
        question = input("\n请输入问题：").strip()
        if question.lower() in {"q", "quit", "exit", "退出"}:
            print("已退出问答系统。")
            break
        if question.lower() == "help":
            print("示例：几点订单最多 / 前5热门上车区域 / 5英里车费多少 / 预测区域237周一8点需求 / 周末和工作日谁更多")
            continue
        print(system.answer(question).format())
