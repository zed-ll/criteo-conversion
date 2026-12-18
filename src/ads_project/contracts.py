"""特征契约：把防泄漏规则变成可执行断言。"""

from __future__ import annotations

from collections.abc import Iterable


def validate_feature_contract(
    model_features: Iterable[str],
    contract: dict,
    available_columns: Iterable[str] | None = None,
) -> list[str]:
    """验证训练脚本真正输入的列。

    这里不信任调用方：即使 YAML 写得正确，训练代码也可能误把 DataFrame 的
    全部列喂入模型。因此每次训练前都调用该函数。
    """

    requested = list(model_features)
    allowed = set(contract.get("allowed_features", []))
    forbidden = set(contract.get("forbidden_features", []))
    labels = set(contract.get("labels", {}).values())
    actual = set(requested)

    forbidden_used = sorted(actual & forbidden)
    if forbidden_used:
        raise ValueError(
            "检测到禁止输入的后验字段，训练已停止："
            + ", ".join(forbidden_used)
        )
    label_used = sorted(actual & labels)
    if label_used:
        raise ValueError(
            "标签字段不能作为模型输入，训练已停止：" + ", ".join(label_used)
        )
    not_whitelisted = sorted(actual - allowed)
    if not_whitelisted:
        raise ValueError(
            "特征不在 allowed_features 白名单中："
            + ", ".join(not_whitelisted)
        )
    if available_columns is not None:
        missing = sorted(actual - set(available_columns))
        if missing:
            raise ValueError("处理后数据缺少所需特征：" + ", ".join(missing))
    return requested


def assert_no_overlap(left: Iterable[str], right: Iterable[str], description: str) -> None:
    """用于数据流程中的通用集合不相交检查。"""

    overlap = sorted(set(left) & set(right))
    if overlap:
        raise AssertionError(f"{description} 出现重叠：{overlap}")
