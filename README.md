# 城市出租车出行数据分析与智能问答系统

姓名：范哲齐　学号：25361077  
GitHub：<https://github.com/z7-FSE/fanzhq_Work_Final>

## 项目说明

项目使用纽约市 TLC 2026年1月黄色出租车数据，完整实现 M1 数据处理、M2 分析可视化、M3 需求预测和 M4 自然语言问答。附加部分也做了：GeoPandas 区域地图、Gradio 页面、兼容 DeepSeek/GLM/Qwen 的大模型兜底接口，另外整理了智能交通需求说明。

全量数据有3724889条。清洗后保留3486579条，占93.60%。M3 把行程聚合为“日期-小时-上车区域”样本，只对上车量最高的30个区域建模，共22320个样本，按8:2划分训练集和测试集。

## 项目结构

```text
final_project/
├─ data/                         原始parquet、区域名称表和shapefile
├─ outputs/                      质量报告、图表、模型和问答示例
├─ src/
│  ├─ m1_data_processing.py
│  ├─ m2_visualization.py
│  ├─ m3_modeling.py
│  └─ m4_qa_system.py
├─ docs/                         智能交通需求和大模型Prompt记录
├─ tests/test_project.py
├─ app.py                        Gradio入口
├─ main.py                       全流程入口
├─ requirements.txt
└─ 人机协作报告.md
```

## 安装与运行

使用 Python 3.9 及以上版本；本项目已在 Python 3.9 环境完成全流程验证。在项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows使用 .venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py --no-qa
```

`main.py` 会依次完成数据加载、质量报告、清洗、五张分析图、两种模型训练和问答示例。默认训练70轮。正常交互运行可去掉 `--no-qa`：

```bash
python main.py
```

只启动已经训练好的 Gradio 页面：

```bash
python app.py
```

第一次启动页面仍需读取并清洗全量 parquet，大约需要几秒到几十秒，取决于电脑配置。

### 在 VS Code 中运行

1. 用 VS Code 打开 `final_project` 文件夹，在集成终端创建并安装 `.venv`。
2. 执行命令面板中的 `Python: Select Interpreter`，选择项目内 `.venv`。
3. 选择“终端 - 运行任务”，可直接运行“期末作业：运行M1-M4全流程”“期末作业：启动Gradio”或“期末作业：运行单元测试”。
4. `.vscode/launch.json` 还提供全流程与 Gradio 两个调试配置，断点和输出都留在 VS Code 中。

仓库中的 `.vscode/` 只保存任务和调试配置，不提交虚拟环境或本机绝对路径。

## 问答示例

本地规则目前支持8类问题：

```text
几点订单最多？
前5热门上车区域有哪些？
周末和工作日哪一个日均订单更多？
5英里车费大约多少？
预测区域237周一8点的需求
数据质量怎么样？
两个模型哪个效果更好？
信用卡付款的小费情况怎么样？
```

每次回答都包含数字结论、简要解释和相关文件相对路径。无法匹配规则时，如果没有 API Key 就显示可提问范围，不会中断程序。

## 大模型接口（附加功能）

接口采用 OpenAI 兼容格式，默认按 DeepSeek 配置。密钥只从环境变量读取，没有写入代码或提交文件。

```bash
export LLM_API_KEY="你的密钥"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-chat"
python app.py
```

GLM、Qwen 等服务如果提供兼容接口，只需更换后两个环境变量。最终 System Prompt 和迭代记录在 `docs/` 中。

## 实际运行结果

- 数据质量报告：`outputs/data_quality_report.csv`
- M2 图表：`outputs/m2_1_demand.png` 至 `outputs/m2_4_congestion.png`
- 区域分级设色地图：`outputs/m2_2_zone_map.png`
- PyTorch：MAE 19.5423，RMSE 33.4310
- 随机森林：MAE 16.0556，RMSE 24.4841
- 问答示例：`outputs/m4_qa_examples.txt`

随机森林在本次表格型样本上更好；神经网络的优势是能用 embedding 表示区域，并能继续扩展更复杂特征。两个结果都保留，没有只展示较好的一个。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试覆盖清洗与衍生特征、质量报告、零需求样本补齐、8类本地问答中的核心路径，以及大模型兼容接口的Mock请求与响应。Mock测试不会上传真实密钥，也不会产生API费用。

## 数据来源

数据来自纽约市 Taxi & Limousine Commission 官方页面：<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>。原始数据由 TLC 公布，数据本身可能存在设备未上报、退款和异常行程，因此 M1 先生成报告再清洗，没有把原始记录默认当成完全准确。
