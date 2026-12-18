"""简洁且真实可训练的 Hash-Embedding DeepFM。

每个类别字段先通过稳定 hash 映射到统一 embedding table。模型由三部分组成：
1. 一阶线性项；
2. FM 二阶交叉项；
3. 拼接 embedding 后的 MLP 高阶项。

此实现用于可读性与项目训练，不追求复刻某个工业框架的所有性能优化。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class DeepFM(nn.Module):
    def __init__(
        self,
        num_buckets: int,
        field_count: int,
        embedding_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.field_count = field_count
        self.embedding_dim = embedding_dim
        self.linear = nn.Embedding(num_buckets, 1)
        self.embedding = nn.Embedding(num_buckets, embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.linear.weight)

        dims = [field_count * embedding_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:], strict=True):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(dims[-1], 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未经过 sigmoid 的 logit，供 BCEWithLogitsLoss 稳定训练。"""

        if x.ndim != 2 or x.shape[1] != self.field_count:
            raise ValueError(
                f"DeepFM 期望 [batch, {self.field_count}]，实际为 {tuple(x.shape)}"
            )
        first_order = self.linear(x).sum(dim=1).squeeze(-1)
        embed = self.embedding(x)
        summed = embed.sum(dim=1)
        fm = 0.5 * (summed.square() - embed.square().sum(dim=1)).sum(dim=1)
        deep = self.mlp(embed.flatten(start_dim=1)).squeeze(-1)
        return first_order + fm + deep
