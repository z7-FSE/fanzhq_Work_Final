"""Gradio 可视化问答界面（M4加分项）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.m1_data_processing import clean_trip_data, load_trip_data
from src.m2_visualization import load_zone_lookup
from src.m3_modeling import load_model_bundle
from src.m4_qa_system import TaxiQASystem


ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_system() -> TaxiQASystem:
    columns = [
        "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "PULocationID", "DOLocationID", "payment_type",
        "fare_amount", "tip_amount", "total_amount",
    ]
    raw = load_trip_data(ROOT / "data/yellow_tripdata_2026-01.parquet", columns=columns)
    trips = clean_trip_data(raw)
    model_bundle = load_model_bundle(ROOT / "outputs")
    lookup = load_zone_lookup(ROOT / "data/taxi_zone_lookup.csv")
    system = TaxiQASystem(trips, lookup, model_bundle, ROOT / "outputs", ROOT / "docs/LLM_SYSTEM_PROMPT.md")
    system.save_supporting_statistics()
    return system


def build_app(system: TaxiQASystem | None = None):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio或其依赖无法加载，请重新执行 pip install -r requirements.txt") from exc
    qa_system = system or load_system()

    def ask(question: str):
        response = qa_system.answer(question)
        file_path = ROOT / response.artifact
        return response.format(), str(file_path) if file_path.exists() else None

    with gr.Blocks(title="城市出租车出行智能问答") as demo:
        gr.Markdown("# 城市出租车出行数据智能问答\n输入自然语言问题，系统会返回数字、解释和对应文件。")
        question = gr.Textbox(
            label="问题",
            placeholder="例如：预测区域237周一8点的需求",
            lines=2,
        )
        with gr.Row():
            submit = gr.Button("开始查询", variant="primary")
            clear = gr.Button("清空")
        answer = gr.Textbox(label="回答", lines=7)
        artifact = gr.File(label="相关图表或统计文件")
        gr.Examples(
            [
                ["几点订单最多？"],
                ["前5热门上车区域有哪些？"],
                ["5英里车费大约多少？"],
                ["预测区域237周一8点需求"],
                ["数据质量怎么样？"],
            ],
            inputs=question,
        )
        submit.click(ask, inputs=question, outputs=[answer, artifact])
        question.submit(ask, inputs=question, outputs=[answer, artifact])
        clear.click(lambda: ("", "", None), outputs=[question, answer, artifact])
    return demo


def launch_app(system: TaxiQASystem | None = None) -> None:
    demo = build_app(system)
    demo.launch(inbrowser=True)


if __name__ == "__main__":
    launch_app()
