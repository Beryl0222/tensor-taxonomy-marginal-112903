"""交接审计：把训练步结果整理成训练组与目录同事可核对的行级记录。

训练组关心：一行是否被排除、用了哪个解释范围（参与归一化的内部列）、
哪些共享模型列进入训练步、梯度分片绑定了哪次输入。

目录同事关心：同一行声明的目录版本、节点/别名展开后的稳定意图、
合并后概率与排序是否与该版本的归属一致。
"""

from __future__ import annotations

from dataclasses import asdict

from .engine import RowReport, StepResult


def row_handover(record: RowReport) -> dict:
    """单行交接字典（JSON 可序列化）。"""
    data = asdict(record)
    data["ranking"] = [
        {"intent": name, "probability": probability}
        for name, probability in record.ranking
    ]
    return data


def step_handover(result: StepResult) -> dict:
    """整个训练步的交接视图。"""
    return {
        "step_id": result.step_id,
        "committed": result.committed,
        "reason": result.reason,
        "weight_denominator": result.weight_denominator,
        "participating_rows": list(result.participating_rows),
        "workspace_peak": result.workspace_peak,
        "updated_parameter_ids": sorted(result.parameter_gradient),
        "rows": {row_id: row_handover(report) for row_id, report in result.rows.items()},
        "gradient_shards": [
            {
                "row_id": shard.row_id,
                "catalog_version": shard.catalog_version,
                "first": shard.first,
                "length": shard.length,
                "parameter_ids": list(shard.parameter_ids),
                "weight": shard.weight,
                "digest": shard.digest,
            }
            for shard in result.gradient_shards
        ],
    }


def catalog_crosscheck(result: StepResult) -> list[dict]:
    """目录同事视角：逐行核对版本、意图归属与合并概率口径。"""
    out: list[dict] = []
    for row_id, report in result.rows.items():
        out.append(
            {
                "row_id": row_id,
                "catalog_version": report.catalog_version,
                "status": report.status,
                "target_nodes": list(report.target_nodes),
                "target_intents": list(report.target_intents),
                "target_columns": list(report.target_columns),
                "available_intents": list(report.available_intents),
                "ranking": [
                    {"intent": name, "probability": probability}
                    for name, probability in report.ranking
                ],
                "probability_sum": sum(probability for _, probability in report.ranking),
            }
        )
    return out
