import argparse
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Literal
import unicodedata
from urllib.request import ProxyHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 384}
PROMPT = """从当前文本抽取一个交易日的一只股票行情。只使用原文明确给出的信息。
status 使用 single_stock、no_quote 或 needs_review。
原文含多只股票的行情，或者无法确认字段属于同一股票同一交易日时，使用 needs_review。
原文没有股票的价格或成交量行情时，使用 no_quote。以上两种状态的其余字段全部填 null。
单股行情使用 single_stock。缺失的字段填 null，日期仅填写可据原文确定的 YYYY-MM-DD。
stock_name 保留原文股票名称。open_price 只取开盘价，close_price 只取收盘价。
每个价格包括 amount 和 currency，币种用 CNY、USD、HKD、JPY 或 EUR，未说明填 null。
volume_text 只复制原文成交量的数值加单位，例如 52万股 或 80万手，不含“成交量”字样。
最高价、最低价、涨跌幅和成交额都不能替代要求的字段。"""


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    amount: Decimal = Field(ge=0, allow_inf_nan=False)
    currency: Literal["CNY", "USD", "HKD", "JPY", "EUR"] | None


class ExtractedQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["single_stock", "no_quote", "needs_review"]
    date: date | None
    stock_name: str | None
    open_price: Price | None
    close_price: Price | None
    volume_text: str | None

    @model_validator(mode="after")
    def check_status(self):
        fields = (self.date, self.stock_name, self.open_price, self.close_price, self.volume_text)
        if self.status != "single_stock" and any(value is not None for value in fields):
            raise ValueError("no_quote 和 needs_review 的行情字段必须全部为 null")
        return self


class Quote(ExtractedQuote):
    volume_shares: int | None = Field(ge=0)


class InputRow(BaseModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class EvalRow(InputRow):
    group: str
    expected: Quote


def build_output_schema():
    schema = ExtractedQuote.model_json_schema()
    definitions = schema.pop("$defs", {})
    properties = schema["properties"]

    # Pydantic validators do not appear in the generated JSON Schema.
    single_stock = dict(properties, status={"type": "string", "enum": ["single_stock"]})
    empty_quote = {field: {"type": "null"} for field in properties}
    empty_quote["status"] = {"type": "string", "enum": ["no_quote", "needs_review"]}
    return {
        "$defs": definitions,
        "anyOf": [
            dict(schema, properties=single_stock),
            dict(schema, properties=empty_quote),
        ],
    }


FIELDS = tuple(Quote.model_fields)
SCHEMA = build_output_schema()
SYSTEM_MESSAGE = {"role": "system", "content": PROMPT + "\n输出结构如下。\n" + json.dumps(SCHEMA, ensure_ascii=False)}
SHARE_VOLUME = re.compile(r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(?P<scale>[万亿]?)股")
OPENER = build_opener(ProxyHandler({}))


def normalize_shares(volume_text):
    if volume_text is None:
        return None
    text = "".join(unicodedata.normalize("NFKC", volume_text).split())
    match = SHARE_VOLUME.fullmatch(text)
    if match is None:
        return None
    amount = Decimal(match["number"].replace(",", ""))
    shares = amount * {"": 1, "万": 10_000, "亿": 100_000_000}[match["scale"]]
    return int(shares) if shares == shares.to_integral_value() else None


def read_rows(path, row_type):
    rows = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = row_type.model_validate_json(line)
        except ValidationError as error:
            raise ValueError(f"{path}:{number} 输入记录格式有误\n{error}") from error
        if row.id in ids:
            raise ValueError(f"{path}:{number} 重复 ID {row.id}")
        ids.add(row.id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} 没有输入记录")
    return rows


def ollama_request(path, payload=None):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = Request(OLLAMA_URL + path, data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=90) as response:
        return json.load(response)


def extract_one(text, model, examples):
    messages = [SYSTEM_MESSAGE]
    for example in examples:
        messages.extend([
            {"role": "user", "content": example.text},
            {"role": "assistant", "content": example.expected.model_dump_json(exclude={"volume_shares"})},
        ])
    messages.append({"role": "user", "content": text})

    try:
        reply = ollama_request("/api/chat", {
            "model": model, "messages": messages, "format": SCHEMA,
            "stream": False, "think": False, "options": OPTIONS,
        })
        raw = reply["message"]["content"]
        if not isinstance(raw, str):
            raise ValueError("Ollama 的 message.content 应为字符串")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"result": "request_error", "error": str(error)}

    try:
        extracted = ExtractedQuote.model_validate_json(raw)
    except ValidationError as error:
        return {"result": "schema_error", "raw_response": raw, "error": str(error)}
    quote = Quote(**extracted.model_dump(), volume_shares=normalize_shares(extracted.volume_text))
    return {"result": "ok", "quote": quote.model_dump(mode="json")}


def check_examples(examples, cases):
    for example in examples:
        if normalize_shares(example.expected.volume_text) != example.expected.volume_shares:
            raise ValueError(f"示例 {example.id} 的成交股数与原文单位不符")
    texts = {example.text for example in examples}
    if any(case.text in texts for case in cases):
        raise ValueError("评测文本与少样本示例重复")


def score(predictions, cases):
    correct = {field: 0 for field in FIELDS}
    json_valid = schema_valid = absent = filled = exact = 0
    details = []
    for prediction, case in zip(predictions, cases, strict=True):
        record = {"id": case.id, "group": case.group, "expected": case.expected.model_dump(mode="json"), **prediction}
        mismatches = list(FIELDS)
        if prediction["result"] == "ok":
            json_valid += 1
            schema_valid += 1
            quote = Quote.model_validate_json(json.dumps(prediction["quote"]))
            mismatches = []
            for field in FIELDS:
                actual, expected = getattr(quote, field), getattr(case.expected, field)
                if expected is None:
                    absent += 1
                    filled += actual is not None
                if actual == expected:
                    correct[field] += 1
                else:
                    mismatches.append(field)
            exact += not mismatches
        elif prediction["result"] == "schema_error":
            try:
                json.loads(prediction["raw_response"])
            except json.JSONDecodeError:
                pass
            else:
                json_valid += 1
        record["incorrect_fields"] = mismatches
        if mismatches:
            record["text"] = case.text
        details.append(record)

    total = len(cases)
    return {
        "samples": total,
        "json_valid": json_valid,
        "json_valid_rate": json_valid / total,
        "schema_valid": schema_valid,
        "schema_valid_rate": schema_valid / total,
        "exact_match_rate": exact / total,
        "field_accuracy": {field: correct[field] / total for field in FIELDS},
        "missing_field_false_fill": {"count": filled, "opportunities": absent, "rate": filled / absent if absent else None},
        "details": details,
    }


def model_info(model):
    available = ollama_request("/api/tags")["models"]
    match = next((item for item in available if item["name"] == model), None)
    if match is None:
        raise ValueError(f"本机 Ollama 找不到 {model}，请先运行 ollama pull {model}")
    return {"name": model, "digest": match["digest"], "ollama_version": ollama_request("/api/version")["version"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="用本地 Ollama 抽取中文股票行情并评测提示词")
    parser.add_argument("--model", default=MODEL)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask", help="在终端输入一段文字并抽取行情")
    extract = commands.add_parser("extract", help="批量抽取并写入 JSONL")
    extract.add_argument("--input", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--prompt", choices=["zero-shot", "few-shot"], default="zero-shot")
    evaluate = commands.add_parser("eval", help="对比零样本和少样本提示词")
    evaluate.add_argument("--dataset", type=Path, default=DATA / "eval.jsonl")
    evaluate.add_argument("--output", type=Path, required=True)
    arguments = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(arguments or ["ask"])
    if args.command == "ask":
        try:
            text = input("请输入一段股票行情，按回车提交：").strip()
        except EOFError:
            return 0
        if not text:
            return 0
        result = extract_one(text, args.model, [])
        if result["result"] == "ok":
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        print(f"抽取失败（{result['result']}）\n{result['error']}", file=sys.stderr)
        if "raw_response" in result:
            print(f"\n模型原始返回\n{result['raw_response']}", file=sys.stderr)
        return 1

    examples_file = DATA / "examples.jsonl"

    try:
        examples = read_rows(examples_file, EvalRow)
        if args.command == "extract":
            inputs = read_rows(args.input, InputRow)
        else:
            inputs = read_rows(args.dataset, EvalRow)
            check_examples(examples, inputs)
        info = model_info(args.model)
    except (OSError, ValueError, KeyError) as error:
        print(f"启动失败。{error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "extract":
        demonstrations = examples if args.prompt == "few-shot" else []
        results = [{"id": row.id, **extract_one(row.text, args.model, demonstrations)} for row in inputs]
        args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8")
        success = sum(row["result"] == "ok" for row in results)
        print(f"有效结果 {success}/{len(results)}，输出 {args.output.resolve()}")
        return int(success != len(results))

    report = {
        "model": info, "options": OPTIONS, "think": False,
        "data_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
        "examples_sha256": sha256(examples_file.read_bytes()).hexdigest(),
        "system_message_sha256": sha256(SYSTEM_MESSAGE["content"].encode("utf-8")).hexdigest(),
        "variants": {},
    }
    for variant, demonstrations in (("zero-shot", []), ("few-shot", examples)):
        predictions = []
        for index, case in enumerate(inputs, 1):
            predictions.append(extract_one(case.text, args.model, demonstrations))
            if index % 10 == 0 or index == len(inputs):
                print(f"{variant} {index}/{len(inputs)}", file=sys.stderr, flush=True)
        metrics = score(predictions, inputs)
        report["variants"][variant] = metrics
        print(f"{variant}: 结构校验 {metrics['schema_valid_rate']:.1%}，整条准确率 {metrics['exact_match_rate']:.1%}")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"评测报告 {args.output.resolve()}")
    return int(any(
        row["result"] == "request_error"
        for metrics in report["variants"].values()
        for row in metrics["details"]
    ))


if __name__ == "__main__":
    raise SystemExit(main())
