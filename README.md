# Financial Extract — 本地中文股票行情抽取

从中文市场新闻、收盘综述或个股快讯中提取**同一交易日的一只股票**的名称、日期、开盘价、收盘价和成交量。项目用 Ollama 在本机运行 `qwen3.5:4b`，支持终端手动输入、JSONL 批量抽取，以及零样本和少样本提示词评测。

## 快速运行

准备 Git、Python 3.12 和 [Ollama](https://ollama.com/download)。启动 Ollama 后，将下面的命令逐行粘贴到 Windows CMD。

```cmd
git clone https://github.com/haishanle78/Financial_Extract.git
cd Financial_Extract
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
python main.py
```

已有 `ollama_env` 的用户可用 `conda activate ollama_env` 进入现有环境，再安装依赖和运行。模型由 Ollama 管理，程序通过 `http://127.0.0.1:11434/api/chat` 在本机调用它。首次下载模型需要联网，下载后可在本机推理。

## 手动输入示例

看到输入提示后，粘贴一行文本并按回车。原文可以同时包含盘中高点、涨跌幅和成交额等干扰数字。

```text
2025年9月1日，电子元件板块盘中回暖。凌霜科技当日以15.50元人民币开盘，最高触及16.80元人民币。截至收盘，该股报16.20元人民币，全天成交80万股，成交额约1260万元。公司另计划于9月8日召开业务说明会。
```

本机实测得到以下结果。

```json
{
  "result": "ok",
  "quote": {
    "status": "single_stock",
    "date": "2025-09-01",
    "stock_name": "凌霜科技",
    "open_price": {"amount": "15.5", "currency": "CNY"},
    "close_price": {"amount": "16.2", "currency": "CNY"},
    "volume_text": "80万股",
    "volume_shares": 800000
  }
}
```

| 状态 | 适用情况 |
| --- | --- |
| `single_stock` | 有单只股票的行情，未在原文明确给出的字段保留 `null` |
| `no_quote` | 没有单股价格或成交量行情，例如只有指数、板块或三市成交额的市场综述 |
| `needs_review` | 出现多只股票的行情，或无法确认数据属于同一股票、同一交易日 |

后两种状态的行情字段全部为 `null`。价格金额以十进制字符串写入 JSON，币种支持人民币、美元、港元、日元和欧元。Python 会把带有「股」「万股」或「亿股」的成交量换算成整数。原文以「手」为单位时保留 `volume_text`，`volume_shares` 留空。

## 批量抽取与评测

在仓库目录运行以下命令。

```cmd
python main.py extract --input data\sample_input.jsonl --output out\predictions.jsonl
python main.py eval --output out\report.json
```

- **批量抽取**读取 UTF-8 JSONL，每行包含唯一的 `id` 和一段 `text`。结果按相同 ID 写入 `out\predictions.jsonl`。默认使用零样本，加 `--prompt few-shot` 可切换到四条演示样本。
- **评测**用同一个模型、同一批 40 条带标准答案的样本、相同的 Schema 和推理参数跑两组提示词。报告包含逐条预测、标准答案、错项，以及模型摘要和数据、提示词的 SHA-256，便于比较不同实验版本。
- **指标**包括 JSON 解析率、结构校验通过率、各字段准确率、缺失字段误填率和整条准确率。整条准确率要求所有字段与标准答案一致。`result: "ok"` 只表示结果通过校验，仍需按原文核对抽取值。

## 评测结果

两轮均使用 Ollama `0.40.18`、`qwen3.5:4b`（模型摘要前缀 `d8b0f5e9760c`），温度为 `0`，种子为 `42`，关闭思考模式。每组跑同一批 40 条合成样本。当前版本的 Schema 按 `status` 约束其他字段，首轮基线使用独立的字段约束。

| 指标 | 首轮零样本 | 首轮少样本 | 当前零样本 | 当前少样本 |
| --- | ---: | ---: | ---: | ---: |
| JSON 解析率 | 100% | 100% | 100% | 100% |
| 结构校验通过率 | 85.0% | 77.5% | 100% | 100% |
| 整条准确率 | 77.5%（31/40） | 72.5%（29/40） | 85.0%（34/40） | 87.5%（35/40） |
| 缺失字段误填率 | 1/73（1.37%） | 0/52（0%） | 1/96（1.04%） | 0/96（0%） |

首轮中，两组分别有 6 条、9 条结果因状态与行情字段冲突而未通过校验。例如 `r01` 涉及两只股票，模型选了 `needs_review`，同时填入日期。当前版本把这条联动规则写进发给 Ollama 的 Schema，并保留 Python 侧校验。

当前版本的零样本组仍在 `m04`（原文只写「昨日」）补了具体日期，两组也都在 `m05` 为未说明币种的价格补了币种。缺失字段误填率在通过校验的样本中计算，所以表中各组的分母会随校验通过数变化。

## 程序怎么工作

```text
行情文字 → 组装 messages → Ollama + JSON Schema → Pydantic 校验 → 成交量换算 → JSON
```

`main.py` 将提示词、可选的演示样本和待抽取的文章放进 `messages`。Ollama 返回 JSON 后，Pydantic 校验字段类型及状态约束。对合法结果，Python 换算成交股数。手动模式遇到异常时会分开显示错误信息和模型原文，批量模式按 `request_error` 或 `schema_error` 记录失败条目。接口格式见 [Ollama 结构化输出文档](https://docs.ollama.com/capabilities/structured-outputs)。

| 文件 | 用途 |
| --- | --- |
| [`main.py`](main.py) | 手动抽取、批量抽取和评测的统一入口 |
| [`data/sample_input.jsonl`](data/sample_input.jsonl) | 两条批量输入样例 |
| [`data/examples.jsonl`](data/examples.jsonl) | 四条少样本演示及其标准答案 |
| [`data/eval.jsonl`](data/eval.jsonl) | 40 条独立评测样本及标准答案 |
| [`requirements.txt`](requirements.txt) | Python 依赖版本 |

样例和评测集使用合成文本。当前字段服务于单股票、单交易日行情抽取。指数点位、最高价、涨跌幅、成交额和公告日期可以出现在原文中，属于本项目用来考察字段区分能力的干扰信息。
