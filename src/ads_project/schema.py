"""Criteo Attribution 官方 TSV 的固定 schema。

官方原始 TSV 没有 header；当前 HF 副本带一行 header，由 dataset.yaml 的 has_header 控制。
本常量只描述字段顺序，不代表这些字段都允许作为模型输入；输入权限由
feature_contract.yaml 负责。
"""

OFFICIAL_COLUMNS = [
    "timestamp",
    "uid",
    "campaign",
    "conversion",
    "conversion_timestamp",
    "conversion_id",
    "attribution",
    "click",
    "click_pos",
    "click_nb",
    "cost",
    "cpo",
    "time_since_last_click",
    "cat1",
    "cat2",
    "cat3",
    "cat4",
    "cat5",
    "cat6",
    "cat7",
    "cat8",
    "cat9",
]

BINARY_COLUMNS = ["conversion", "attribution", "click"]
CATEGORICAL_CONTEXT_COLUMNS = ["campaign"] + [f"cat{i}" for i in range(1, 10)]
DERIVED_CONTEXT_COLUMNS = ["hour_of_day", "day_of_week"]


def assert_official_schema(columns: list[str], binary_columns: list[str]) -> None:
    """阻止因 YAML 拼写/顺序错误而把整列错位读入的高危情况。

    配置文件仍然保留字段顺序，便于审计和显式确认来源；这个断言只是要求当前项目
    处理的确实是官方 22 列版本。若官方 schema 未来变化，应先更新文档和测试，
    而不是悄悄继续训练。
    """

    if columns != OFFICIAL_COLUMNS:
        raise ValueError(
            "dataset.yaml 的 expected_columns 与当前确认的 Criteo 官方 22 列顺序不一致；"
            "请先核对来源/schema，再更新代码、测试和文档。"
        )
    if set(binary_columns) != set(BINARY_COLUMNS):
        raise ValueError(
            "dataset.yaml 的 binary_columns 必须恰为 conversion、attribution、click。"
        )
