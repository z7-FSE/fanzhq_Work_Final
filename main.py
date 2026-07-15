"""期末大作业1主入口：M1 -> M2 -> M3 -> M4。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from src.m1_data_processing import run_m1
from src.m2_visualization import load_zone_lookup, run_m2
from src.m3_modeling import run_m3
from src.m4_qa_system import TaxiQASystem, run_cli


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="纽约市出租车数据分析与智能问答系统")
    parser.add_argument("--epochs", type=int, default=70, help="PyTorch训练轮数，默认70")
    parser.add_argument("--no-qa", action="store_true", help="完成全流程后不进入交互问答")
    parser.add_argument("--ui", action="store_true", help="全流程结束后启动Gradio界面")
    return parser.parse_args()


def build_qa_system(trips: pd.DataFrame, model_bundle) -> TaxiQASystem:
    lookup = load_zone_lookup(ROOT / "data/taxi_zone_lookup.csv")
    return TaxiQASystem(
        trips,
        lookup,
        model_bundle,
        ROOT / "outputs",
        ROOT / "docs/LLM_SYSTEM_PROMPT.md",
    )


def save_qa_examples(system: TaxiQASystem) -> None:
    questions = [
        "几点订单最多？",
        "前5热门上车区域有哪些？",
        "周末和工作日哪一个日均订单更多？",
        "5英里车费大约多少？",
        "预测区域237周一8点的需求",
        "数据清洗后保留了多少记录？",
        "两个模型哪个效果更好？",
        "信用卡付款的小费情况怎么样？",
    ]
    lines = ["M4 问答运行示例", "=" * 40]
    for question in questions:
        lines.extend([f"\n问题：{question}", system.answer(question, allow_llm=False).format()])
    (ROOT / "outputs/m4_qa_examples.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = ROOT / "data/yellow_tripdata_2026-01.parquet"
    trips, _ = run_m1(data_path, ROOT / "outputs")
    run_m2(trips, ROOT / "data", ROOT / "outputs")
    model_bundle, _, _ = run_m3(trips, ROOT / "outputs", epochs=args.epochs)
    system = build_qa_system(trips, model_bundle)
    system.save_supporting_statistics()
    save_qa_examples(system)
    print("[M4] 已验证8类本地问题，示例保存在 outputs/m4_qa_examples.txt")
    print("\n全部模块执行完成。")

    if args.ui:
        from app import launch_app

        launch_app(system)
    elif not args.no_qa and sys.stdin.isatty():
        run_cli(system)


if __name__ == "__main__":
    main()
