"""按长行配方生成确定性合成交换包。

资料说明：长行配方记录控制面典型规模，分数和归属可用给定种子生成合成数据，
小包的字段语义适用于长行。该模块生成与 ``exchange.json`` 同构的交换包，
用于验证工作区口径下算子不会保留行乘词表/行乘目录的稠密表。
"""

from __future__ import annotations

import numpy as np

from .workspace import WorkspaceExceeded


def generate_recipe_bundle(recipe: dict) -> dict:
    """根据 ``large_recipe`` 生成单目录、多行的合成交换包。"""
    rng = np.random.default_rng(int(recipe["seed"]))
    n_intents = int(recipe["intents"])
    n_cols = int(recipe["columns"])
    shard_width = int(recipe["shard_width"])
    n_rows = int(recipe["rows"])

    # 内部列尽量均分给稳定意图（每列唯一归属一个意图）
    intent_names = [f"intent-{i:08d}" for i in range(n_intents)]
    boundaries = np.linspace(0, n_cols, n_intents + 1, dtype=np.int64)
    intents: dict[str, list[int]] = {}
    nodes: dict[str, list[str]] = {}
    for i, name in enumerate(intent_names):
        cols = list(range(int(boundaries[i]), int(boundaries[i + 1])))
        intents[name] = cols
        nodes[f"node-{i:08d}"] = [name]
    # 一个多意图大类，模拟旧标注的可重叠节点
    nodes["legacy-broad"] = intent_names[: max(2, n_intents // 100)]

    parameter_ids = [f"p-{i:08d}" for i in range(n_cols)]
    steps_rows: list[dict] = []
    events: list[dict] = []
    for r in range(n_rows):
        chunks: list[dict] = []
        first = 0
        while first < n_cols:
            length = min(shard_width, n_cols - first)
            logits = rng.normal(loc=float(r) * 0.01, scale=2.0, size=length).tolist()
            # 每个分片少量非活动列，保证仍有充足可用响应
            active = np.ones(length, dtype=bool)
            off = rng.choice(length, size=max(1, length // 32), replace=False)
            active[off] = False
            chunks.append(
                {"first": first, "logits": logits, "active": active.tolist()}
            )
            events.append({"op": "deliver", "row": f"long-{r}", "first": first})
            first += length
        target_node = f"node-{(r * 7919) % n_intents:08d}"
        steps_rows.append(
            {
                "id": f"long-{r}",
                "catalog": "synthetic",
                "targets": [target_node],
                "weight": 1.0 + 0.25 * r,
                "smoothing": 0.05,
                "chunks": chunks,
            }
        )

    bundle = {
        "catalogs": {
            "synthetic": {"intents": intents, "nodes": nodes},
        },
        "parameter_ids": parameter_ids,
        "limits": {
            "workspace_cells": int(recipe["workspace_cells"]),
            "absolute_tolerance": 1e-10,
            "relative_tolerance": 1e-9,
        },
        "steps": [
            {"id": "long-step", "rows": steps_rows, "events": events},
        ],
        "large_recipe": dict(recipe),
    }
    return bundle


def assert_streaming_within_workspace(recipe: dict, process_step) -> dict:
    """端到端跑长行配方，并断言活跃工作区始终不超过配方上限。"""
    bundle = generate_recipe_bundle(recipe)
    result = process_step(bundle, "long-step", k=int(recipe["k"]))
    limit = int(recipe["workspace_cells"])
    if result.workspace_peak > limit:
        raise WorkspaceExceeded(
            f"长行峰值工作区 {result.workspace_peak} 超过上限 {limit}"
        )
    return {
        "workspace_peak": result.workspace_peak,
        "workspace_limit": limit,
        "columns": int(recipe["columns"]),
        "intents": int(recipe["intents"]),
        "committed": result.committed,
        "rank_lengths": {
            row_id: len(report.ranking) for row_id, report in result.rows.items()
        },
    }


def dense_reference(bundle: dict, step_id: str) -> dict:
    """独立稠密参考实现（仅测试用，可接受稠密中间量）。

    返回每行的意图概率、目标概率、损失与按内部列的未加权梯度系数，
    用于与流式算子交叉核对。
    """
    from .catalog import CatalogView

    parameter_ids = bundle["parameter_ids"]
    width = len(parameter_ids)
    step = next(s for s in bundle["steps"] if s["id"] == step_id)
    out: dict[str, dict] = {}
    for row in step["rows"]:
        view = CatalogView.build(row["catalog"], bundle["catalogs"][row["catalog"]], parameter_ids)
        target = view.resolve_targets(row["targets"])
        # 与引擎同一事件重放口径：覆盖值优先，重复覆盖以最后一次为准
        effective: dict[int, np.ndarray] = {}
        for event in step.get("events", []):
            if event.get("op") != "deliver" or event.get("row") != row["id"]:
                continue
            first = event["first"]
            if "override_logits" in event:
                effective[first] = np.asarray(event["override_logits"], dtype=np.float64)
            elif first not in effective:
                chunk = next(c for c in row["chunks"] if c["first"] == first)
                effective[first] = np.asarray(chunk["logits"], dtype=np.float64)
        logits = np.full(width, -np.inf, dtype=np.float64)
        active = np.zeros(width, dtype=bool)
        for chunk in row["chunks"]:
            sl = slice(chunk["first"], chunk["first"] + len(chunk["logits"]))
            a = np.asarray(chunk["active"], dtype=bool)
            values = effective.get(chunk["first"], np.asarray(chunk["logits"], dtype=np.float64))
            logits[sl] = np.where(a, values, -np.inf)
            active[sl] = a
        p = np.zeros(width, dtype=np.float64)
        if active.any():
            z = logits[active]
            p[active] = np.exp(z - np.max(z)) / np.exp(z - np.max(z)).sum()
        q = np.zeros(len(view.intent_names), dtype=np.float64)
        for i, cols in enumerate(view.intent_columns):
            q[i] = sum(p[c] for c in cols)
        u = q > 0.0
        target_idx = set(target.intent_indices)
        p_target = float(sum(q[i] for i in target_idx))
        loss = None
        grad = np.zeros(width, dtype=np.float64)
        if p_target > 0.0 and u.any():
            s = float(row["smoothing"])
            u_count = int(u.sum())
            marginal = -np.log(p_target)
            uniform = float(-np.log(q[u]).sum() / u_count)
            loss = (1.0 - s) * marginal + s * uniform
            for c in range(width):
                if not active[c]:
                    continue
                i = view.column_intent[c]
                factor = (1.0 - s) / p_target if i in target_idx else 0.0
                grad[c] = p[c] * (1.0 - factor - s / u_count)
        out[row["id"]] = {
            "probs": p,
            "intent_mass": q,
            "target_probability": p_target,
            "loss": loss,
            "grad_coeff": grad,
            "active": active,
            "view": view,
            "target": target,
            "ranking": [
                (view.intent_names[i], float(q[i]))
                for i in sorted(
                    (i for i in range(len(q)) if q[i] > 0.0),
                    key=lambda i: (-q[i], view.intent_names[i].encode("utf-8")),
                )
            ],
        }
    return out
