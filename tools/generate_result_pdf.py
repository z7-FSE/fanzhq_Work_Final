"""生成期末作业1运行结果说明 PDF。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "25361077-范哲齐-期末作业1运行结果说明.pdf"
FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
]
REPO_URL = "https://github.com/z7-FSE/fanzhq_Work_Final"

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2F6690")
LIGHT_BLUE = colors.HexColor("#EAF2F8")
GOLD = colors.HexColor("#E7B34A")
LIGHT_GRAY = colors.HexColor("#F4F6F7")
MID_GRAY = colors.HexColor("#6B7785")


def register_fonts() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.exists()), None)
    if font_path is None:
        raise FileNotFoundError("找不到 Arial Unicode、微软雅黑、黑体或 Noto Sans CJK 中文字体")
    pdfmetrics.registerFont(TTFont("CN", str(font_path), subfontIndex=0))


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCN", parent=base["Title"], fontName="CN", fontSize=25,
            leading=34, textColor=NAVY, alignment=TA_CENTER, spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleCN", parent=base["Normal"], fontName="CN", fontSize=13,
            leading=20, textColor=BLUE, alignment=TA_CENTER, spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1CN", parent=base["Heading1"], fontName="CN", fontSize=17,
            leading=23, textColor=NAVY, spaceBefore=3, spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "H2CN", parent=base["Heading2"], fontName="CN", fontSize=13,
            leading=19, textColor=BLUE, spaceBefore=5, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyCN", parent=base["BodyText"], fontName="CN", fontSize=10.2,
            leading=16, textColor=colors.HexColor("#20262E"), spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "SmallCN", parent=base["BodyText"], fontName="CN", fontSize=8.5,
            leading=13, textColor=MID_GRAY, spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "CaptionCN", parent=base["BodyText"], fontName="CN", fontSize=8.5,
            leading=12, textColor=MID_GRAY, alignment=TA_CENTER, spaceBefore=3, spaceAfter=7,
        ),
        "code": ParagraphStyle(
            "CodeCN", parent=base["Code"], fontName="CN", fontSize=8.3,
            leading=13, textColor=colors.white, leftIndent=4 * mm, rightIndent=4 * mm,
            borderPadding=7, backColor=colors.HexColor("#1E2630"), spaceAfter=8,
        ),
    }


def p(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def make_table(data, widths, header=True, font_size=8.8):
    table = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "CN"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CDD5DD")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ]
        for row in range(1, len(data)):
            if row % 2 == 0:
                commands.append(("BACKGROUND", (0, row), (-1, row), LIGHT_GRAY))
    table.setStyle(TableStyle(commands))
    return table


def image(path: str, max_width: float, max_height: float) -> Image:
    item = Image(str(ROOT / path))
    scale = min(max_width / item.imageWidth, max_height / item.imageHeight)
    item.drawWidth = item.imageWidth * scale
    item.drawHeight = item.imageHeight * scale
    return item


def header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7DEE5"))
    canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    canvas.setFont("CN", 8)
    canvas.setFillColor(MID_GRAY)
    canvas.drawString(18 * mm, 8.5 * mm, "25361077 范哲齐｜期末大作业1")
    canvas.drawRightString(A4[0] - 18 * mm, 8.5 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def build_story(s):
    story = []
    metrics = pd.read_csv(ROOT / "outputs/m3_model_metrics.csv")
    quality = pd.read_csv(ROOT / "outputs/data_quality_report.csv")
    congestion = pd.read_csv(ROOT / "outputs/m2_4_congestion_data.csv")
    report_chars = len((ROOT / "人机协作报告.md").read_text(encoding="utf-8"))

    # 第1页：封面和仓库地址
    story += [Spacer(1, 18 * mm)]
    story += [p("《人工智能编程语言》期末大作业1", s["subtitle"])]
    story += [p("城市出租车出行数据分析与<br/>智能问答系统", s["title"])]
    story += [Spacer(1, 4 * mm)]
    story += [p("运行结果截图与说明", s["subtitle"])]
    info = Table(
        [
            ["姓名", "范哲齐", "学号", "25361077"],
            ["数据月份", "2026年1月", "提交日期", "2026年7月15日"],
        ],
        colWidths=[25 * mm, 52 * mm, 25 * mm, 52 * mm],
        hAlign="CENTER",
    )
    info.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "CN"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C9D5DF")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [info, Spacer(1, 9 * mm)]
    repo = Table([[p("项目 GitHub 仓库", s["small"]), p(f'<link href="{REPO_URL}" color="#2F6690">{REPO_URL}</link>', s["body"]) ]], colWidths=[36 * mm, 118 * mm])
    repo.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "CN"),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7E2")),
        ("BOX", (0, 0), (-1, -1), 0.8, GOLD),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [repo, Spacer(1, 8 * mm)]
    overview = [
        ["模块", "已完成内容", "主要输出"],
        ["M1", "全量质量报告、清洗、时间与衍生特征", "3486579条有效行程"],
        ["M2", "四项分析、5张中文图、GeoPandas地图", "m2_1 至 m2_4"],
        ["M3", "PyTorch与随机森林8:2对比", "MAE / RMSE"],
        ["M4", "8类规则问答、Gradio、大模型兜底", "数字+解释+路径"],
    ]
    story += [make_table(overview, [20 * mm, 90 * mm, 44 * mm], font_size=9), Spacer(1, 6 * mm)]
    story += [p("说明：PDF 中的数字、图表和问答案例均由项目对官方 parquet 全量运行后生成。", s["small"])]

    # 第2页：VS Code真实运行截图与M1
    story += [PageBreak(), p("1　真实运行证据与数据质量（M1）", s["h1"])]
    story += [image("outputs/screenshots/vscode_full_run.png", 172 * mm, 88 * mm)]
    story += [p("图1　VS Code 集成终端实际执行全流程后的输出截图。可见M1-M4依次完成及两种模型的真实指标。", s["caption"])]
    story += [p("质量报告先统计原始数据，再执行清洗。乘客人数缺失约29.21%，按1人补齐；月份越界、非正距离、异常时长、负车费、区域编号越界等记录被删除。退款或明显异常金额不参与后续费用和需求分析。", s["body"])]
    picked = quality.loc[quality["字段"].isin(["tpep_pickup_datetime", "passenger_count", "trip_distance", "fare_amount", "total_amount"])]
    rows = [["字段", "缺失率", "异常数", "判断规则"]]
    for _, row in picked.iterrows():
        rows.append([row["字段"], f'{row["缺失率(%)"]:.4f}%', f'{int(row["异常数量"]):,}', row["异常判断规则"]])
    story += [make_table(rows, [43 * mm, 24 * mm, 27 * mm, 60 * mm]), Spacer(1, 5 * mm)]
    feature_rows = [
        ["特征", "计算方式", "用途"],
        ["duration_min", "下车时刻 - 上车时刻", "过滤异常时长、费用分析"],
        ["avg_speed_mph", "距离 / 时长", "识别拥堵和低速行程"],
        ["fare_per_mile", "基础车费 / 距离", "比较行程计价效率"],
        ["tip_rate", "小费 / 基础车费", "分析付款与小费习惯"],
    ]
    story += [p("衍生特征", s["h2"]), make_table(feature_rows, [36 * mm, 54 * mm, 64 * mm])]

    # 第3页：M2前两项
    story += [PageBreak(), p("2　需求规律与区域热度（M2-1、M2-2）", s["h1"])]
    story += [image("outputs/m2_1_demand.png", 172 * mm, 91 * mm)]
    story += [p("图2　工作日与周末分小时日均订单量。采用日均口径，避免两类日期天数不同造成误导。", s["caption"])]
    story += [image("outputs/m2_2_zone_hotspots.png", 172 * mm, 80 * mm)]
    story += [p("图3　上车与下车量最高的10个区域。上车首位为 Upper East Side South，共151889单；JFK Airport 进入上车前五。", s["caption"])]
    story += [p("工作日早晨7点以后需求快速增加；周末0点到4点的日均需求更高。两类日期在18点附近都处在高位，傍晚调度同样重要。", s["body"])]

    # 第4页：地图与费用
    story += [PageBreak(), p("3　区域地图与车费因素（M2-2加分、M2-3）", s["h1"])]
    map_item = image("outputs/m2_2_zone_map.png", 72 * mm, 96 * mm)
    map_text = p("GeoPandas 读取 TLC taxi_zones.shp，并按 PULocationID 汇总上车量。深色区域主要集中在曼哈顿核心区，JFK 机场也形成明显热点。地图不是简单散点，而是区域多边形分级设色。", s["body"])
    map_table = Table([[map_item, map_text]], colWidths=[82 * mm, 72 * mm])
    map_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    story += [map_table, p("图4　纽约市出租车上车需求区域分级设色地图", s["caption"])]
    story += [image("outputs/m2_3_fare_factors.png", 172 * mm, 69 * mm)]
    story += [p("图5　左图为随机抽样5万条的距离-车费散点图，右图为各小时中位基础车费。距离与车费总体正相关，清晨4点到6点中位车费较高。", s["caption"])]

    # 第5页：自选分析
    story += [PageBreak(), p("4　自选洞察：拥堵与行程效率（M2-4）", s["h1"])]
    story += [image("outputs/m2_4_congestion.png", 172 * mm, 130 * mm)]
    story += [p("图6　分小时中位速度、中位时长和低速行程占比", s["caption"])]
    slowest = congestion.loc[congestion["中位速度"].idxmin()]
    max_slow = congestion.loc[congestion["低速行程占比"].idxmax()]
    findings = [
        ["观察项", "实际结果", "交通含义"],
        ["中位速度最低", f'{int(slowest["hour"])}点，{slowest["中位速度"]:.2f} mph', "午后核心区运行效率较低"],
        ["低速占比最高", f'{int(max_slow["hour"])}点，{max_slow["低速行程占比"]:.2f}%', "调度不能只看订单量"],
        ["全月订单峰值", "18点，223235单", "晚高峰前应提前分配运力"],
    ]
    story += [make_table(findings, [39 * mm, 44 * mm, 71 * mm])]
    story += [p("分析结论：需求高与速度低在下午同时出现。后续调度评分应同时考虑预测需求、空驶距离和区域速度，避免车辆继续集中到已经拥堵的区域。", s["body"])]

    # 第6页：M3
    story += [PageBreak(), p("5　需求预测模型对比（M3）", s["h1"])]
    story += [p("样本定义为上车量最高30个区域的“日期-小时-区域”订单数，共22320条，并补齐零订单时段。输入包括区域 embedding、小时和星期正余弦、周末、高峰、月内日期位置。固定随机种子42，按8:2随机划分。", s["body"])]
    story += [image("outputs/m3_neural_network_loss.png", 150 * mm, 82 * mm)]
    story += [p("图7　PyTorch神经网络训练70轮，Loss 从0.61491下降到0.07377。", s["caption"])]
    metric_rows = [["模型", "MAE", "RMSE", "训练样本", "测试样本"]]
    for _, row in metrics.iterrows():
        metric_rows.append([row["模型"], f'{row["MAE"]:.4f}', f'{row["RMSE"]:.4f}', str(int(row["训练样本"])), str(int(row["测试样本"]))])
    story += [make_table(metric_rows, [45 * mm, 27 * mm, 27 * mm, 28 * mm, 27 * mm], font_size=9.2), Spacer(1, 5 * mm)]
    story += [p("随机森林的 MAE 和 RMSE 都更低，说明当前两万多条表格型样本更适合树模型。神经网络可以用 embedding 表示区域、便于继续加入天气或事件特征，但需要调学习率和训练轮数。本报告保留两种真实结果，没有只展示较好模型。", s["body"])]

    # 第7页：M4与附加项
    story += [PageBreak(), p("6　自然语言问答与附加功能（M4）", s["h1"])]
    qa_rows = [
        ["问题", "数字结论", "相关文件"],
        ["几点订单最多？", "18:00-19:00，223235单", "m2_1_demand.png"],
        ["前5热门上车区域？", "第一名151889单", "m2_2_zone_hotspots.png"],
        ["周末与工作日日均？", "112690 / 111933单", "m2_1_demand.png"],
        ["5英里车费？", "约$26.18", "m2_3_fare_factors.png"],
        ["区域237周一8点需求？", "两模型平均约240单", "m3_model_metrics.csv"],
        ["清洗保留多少？", "3486579条，93.60%", "data_quality_report.csv"],
        ["哪个模型更好？", "随机森林RMSE=24.48", "m3_model_metrics.csv"],
        ["信用卡小费？", "信用卡占62.7%", "m4_payment_summary.csv"],
    ]
    story += [make_table(qa_rows, [55 * mm, 52 * mm, 47 * mm], font_size=8.4), Spacer(1, 6 * mm)]
    story += [p("问答返回格式", s["h2"])]
    story += [p("数字结论：约 240 单/小时<br/>简要解释：区域237的神经网络预测为175.2单，随机森林为305.3单。<br/>相关文件：outputs/m3_model_metrics.csv", s["code"])]
    extras = [
        ["附加项", "实现情况"],
        ["Gradio界面", "文本框、示例问题、回答区、关联文件下载；与命令行共用同一问答类"],
        ["大模型API", "兼容DeepSeek/GLM/Qwen；Key从环境变量读取；Mock测试验证请求与响应链路"],
        ["System Prompt", "限制只用统计摘要，区分观察和推测，预测与费用必须说明边界"],
        ["智能交通需求", "分时段运力、拥堵提醒、机场单独建模，见docs/智能交通需求说明.md"],
    ]
    story += [make_table(extras, [40 * mm, 114 * mm], font_size=8.8)]

    # 第8页：Gradio真实界面和接口测试证据
    story += [PageBreak(), p("7　VS Code运行与Gradio界面证据", s["h1"])]
    story += [image("outputs/screenshots/gradio_interface.png", 172 * mm, 112 * mm)]
    story += [p("图8　由 VS Code 集成终端启动的 Gradio 页面。页面实际返回数字、解释和可下载的相关文件。", s["caption"])]
    evidence = [
        ["证据", "实际检查结果", "对应位置"],
        ["VS Code全流程", "M1-M4退出码0，8类问答完成", "图1"],
        ["付款问题", "信用卡占62.7%，路径指向付款统计表", "m4_payment_summary.csv"],
        ["Gradio界面", "文本框、示例、答案和关联文件均可见", "图8、app.py"],
        ["LLM接口", "5项单元测试通过，含OpenAI兼容请求Mock", "tests/test_project.py"],
    ]
    # “对应位置”列需要容纳完整的付款统计文件名，单独为该列多留一些宽度。
    story += [make_table(evidence, [32 * mm, 73 * mm, 49 * mm], font_size=8.5), Spacer(1, 5 * mm)]
    story += [p("说明：本次没有提交或使用真实商业API Key，因此报告只说明Mock测试通过，不把Mock响应写成真实线上调用。", s["body"])]

    # 第9页：提交清单
    story += [PageBreak(), p("8　复现方法与提交清单", s["h1"])]
    story += [p("安装和全流程运行", s["h2"])]
    story += [p("python3 -m venv .venv<br/>source .venv/bin/activate<br/>python -m pip install -r requirements.txt<br/>python main.py --no-qa", s["code"])]
    checklist = [
        ["检查项", "结果", "位置"],
        ["原始数据与区域边界", "已包含", "data/"],
        ["质量报告与清洗摘要", "已生成", "outputs/data_quality_report.csv"],
        ["M2四项分析图", "已生成5张", "outputs/m2_*.png"],
        ["模型Loss与指标", "已生成", "outputs/m3_*"],
        ["8类问答示例", "已生成", "outputs/m4_qa_examples.txt"],
        ["真实运行截图", "VS Code与Gradio各1张", "outputs/screenshots/"],
        ["Gradio与LLM附加功能", "已实现", "app.py、docs/"],
        ["单元测试", "5项通过", "tests/test_project.py"],
        ["人机协作报告", f"{report_chars}字", "人机协作报告.md"],
    ]
    story += [make_table(checklist, [58 * mm, 34 * mm, 62 * mm], font_size=9), Spacer(1, 7 * mm)]
    story += [p("数据来源", s["h2"])]
    story += [p('纽约市 Taxi &amp; Limousine Commission 官方 Trip Record Data 页面：<link href="https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page" color="#2F6690">https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page</link>', s["body"])]
    story += [p("本项目只分析2026年1月数据，不能代表全年季节变化；需求预测只覆盖上车量最高30个区域，实际运营前还需要跨月份验证和持续监控。", s["body"])]
    return story


def main() -> None:
    register_fonts()
    s = styles()
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=17 * mm, bottomMargin=18 * mm,
        title="25361077-范哲齐-期末作业1运行结果说明",
        author="范哲齐",
        subject="人工智能编程语言期末大作业1",
    )
    doc.build(build_story(s), onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
