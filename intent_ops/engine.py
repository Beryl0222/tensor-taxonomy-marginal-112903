"""交换包校验、事件重放与训练步归并。

重放规则（见 ``交换格式.md``）：

* 每个训练步预先登记所有行与分片（块）。块以 ``first`` 开始，逻辑末端不含，
  登记范围须精确覆盖 ``[0, len(parameter_ids))`` 一次；
* ``events`` 按接收顺序处理。带 ``override_logits`` 的收取以覆盖值为准；
* 已登记块重发时，行头、范围、活动性与活动数值全部相同才算同一份数据
  （重复提交不增加训练权重）；除此之外的同范围重发属于冲突，使整个未确认
  训练步无法提交更新；
* 未齐分片或存在冲突的行不产生正式排序，整个步不产生训练更新；
* 标注目标在该行没有任何可用内部列时，该行不参与训练，目录合法且输入完整
  时仍可用于复核（排序为空或仅含可用意图）。

梯度归并按 ``parameter_ids`` 的模型参数身份相加；两个目录版本中碰巧同名的
稳定意图只在各自目录内解释，参数身份不同则不会被当成同一参数。
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .catalog import CatalogError, CatalogView
from .streaming import (
    DistributionResult,
    GradientShard,
    RowStream,
    canonical_fingerprint,
)
from .workspace import WorkspaceBudget, WorkspaceExceeded


class BundleError(ValueError):
    """交换包结构不合法。"""


@dataclass
class RowReport:
    """一行在某个训练步中的完整交接记录。"""

    row_id: str
    step_id: str
    catalog_version: str
    status: str  # ready | incomplete | conflict | invalid
    excluded: bool
    exclude_reason: str | None
    weight: float
    participates: bool
    target_nodes: tuple[str, ...]
    target_intents: tuple[str, ...]
    target_columns: tuple[int, ...]
    available_intents: tuple[str, ...]
    interpretation_scope: tuple[int, ...]  # 参与归一化的内部列（活动列）
    shared_parameter_ids: tuple[str, ...]
    # 参与归一化的内部列 -> 该行目录版本下的稳定意图响应归属
    column_ownership: tuple[tuple[int, str], ...]
    target_probability: float | None
    loss: float | None
    ranking: list[tuple[str, float]]
    shard_digests: tuple[str, ...]


@dataclass
class StepResult:
    """一个训练步重放与计算的结果。"""

    step_id: str
    committed: bool
    reason: str | None
    rows: dict[str, RowReport]
    # 参数身份 -> 聚合梯度（调用方已接收的结果，不占算子工作区）
    parameter_gradient: dict[str, float] = field(default_factory=dict)
    participating_rows: tuple[str, ...] = ()
    weight_denominator: float = 0.0
    gradient_shards: list[GradientShard] = field(default_factory=list)
    workspace_peak: int = 0


# --------------------------------------------------------------------------- #
# 解析与静态校验
# --------------------------------------------------------------------------- #


def parse_bundle(bundle: dict) -> tuple[dict[str, CatalogView], list[str], dict]:
    """校验目录、参数身份与工作区口径，返回目录视图、参数身份数组与限制。"""
    if not isinstance(bundle, dict):
        raise BundleError("交换包必须是 JSON 对象")
    parameter_ids = bundle.get("parameter_ids")
    if not isinstance(parameter_ids, list) or not parameter_ids:
        raise BundleError("parameter_ids 缺失或为空")
    if len(set(parameter_ids)) != len(parameter_ids):
        raise BundleError("parameter_ids 必须全局唯一")
    if not all(isinstance(p, str) and p for p in parameter_ids):
        raise BundleError("parameter_ids 必须是非空字符串")

    raw_catalogs = bundle.get("catalogs")
    if not isinstance(raw_catalogs, dict) or not raw_catalogs:
        raise BundleError("catalogs 缺失或为空")
    views: dict[str, CatalogView] = {}
    for version, catalog in raw_catalogs.items():
        views[version] = CatalogView.build(version, catalog, parameter_ids)

    limits = bundle.get("limits", {})
    if not isinstance(limits, dict):
        raise BundleError("limits 必须是对象")
    required = ("workspace_cells", "absolute_tolerance", "relative_tolerance")
    for key in required:
        if key not in limits or not isinstance(limits[key], (int, float)):
            raise BundleError(f"limits.{key} 缺失或非数值")
    if limits["workspace_cells"] < 0 or limits["absolute_tolerance"] < 0:
        raise BundleError("limits 容差/工作区不能为负")
    return views, list(parameter_ids), limits


def _validate_row_header(row: dict, width: int, view: CatalogView) -> tuple[list[dict], float]:
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise BundleError("存在缺少 id 的行")
    weight = row.get("weight")
    if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise BundleError(f"行 {row.get('id')} 权重非法")
    smoothing = row.get("smoothing")
    if not isinstance(smoothing, (int, float)) or not (0.0 <= smoothing <= 1.0):
        raise BundleError(f"行 {row['id']} smoothing 越界")
    chunks = row.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise BundleError(f"行 {row['id']} 缺少分片")
    covered: list[tuple[int, int]] = []
    for chunk in chunks:
        first = chunk.get("first")
        logits = chunk.get("logits")
        active = chunk.get("active")
        if not isinstance(first, int) or isinstance(first, bool) or first < 0 or first >= width:
            raise BundleError(f"行 {row['id']} 分片起点 {first!r} 越界")
        if not isinstance(logits, list) or not isinstance(active, list):
            raise BundleError(f"行 {row['id']} 分片 {first} 载荷非法")
        if len(logits) != len(active) or not logits:
            raise BundleError(f"行 {row['id']} 分片 {first} 长度非法")
        end = first + len(logits)
        if end > width:
            raise BundleError(f"行 {row['id']} 分片 {first} 逻辑末端越界")
        if not all(isinstance(a, bool) for a in active):
            raise BundleError(f"行 {row['id']} 分片 {first} active 必须是布尔数组")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in logits):
            raise BundleError(f"行 {row['id']} 分片 {first} 分数必须有限")
        covered.append((first, end))
    covered.sort()
    cursor = 0
    for first, end in covered:
        if first != cursor:
            raise BundleError(
                f"行 {row['id']} 登记范围未精确覆盖一次：{first} 与已覆盖末端 {cursor} 冲突"
            )
        cursor = end
    if cursor != width:
        raise BundleError(f"行 {row['id']} 登记范围未覆盖到 {width}，实际末端 {cursor}")
    return chunks, float(weight)


# --------------------------------------------------------------------------- #
# 事件重放
# --------------------------------------------------------------------------- #


@dataclass
class _Replayed:
    row_id: str
    catalog_version: str
    targets: list[str]
    weight: float
    smoothing: float
    # first -> (logits 数组, active 数组)，收取确认后的有效载荷
    payloads: dict[int, tuple[np.ndarray, np.ndarray]]
    registered: dict[int, tuple[np.ndarray, np.ndarray]]
    missing: tuple[int, ...]
    conflict: bool
    header_error: str | None


def _replay_step(step: dict, views: dict[str, CatalogView], width: int) -> tuple[list[_Replayed], bool]:
    rows = step.get("rows")
    if not isinstance(rows, list) or not rows:
        raise BundleError(f"步 {step.get('id')} 缺少行")
    row_ids = [r.get("id") for r in rows]
    if len(set(row_ids)) != len(row_ids):
        raise BundleError(f"步 {step.get('id')} 行 id 重复")

    replayed: list[_Replayed] = []
    step_conflict = False
    for row in rows:
        version = row.get("catalog")
        header_error: str | None = None
        raw_weight = row.get("weight")
        weight = float(raw_weight) if isinstance(raw_weight, (int, float)) and not isinstance(raw_weight, bool) else 0.0
        if version not in views:
            header_error = f"目录版本 {version!r} 不存在"
            chunks: list[dict] = []
        else:
            view = views[version]
            try:
                view.resolve_targets(row.get("targets", []))
            except CatalogError as exc:
                header_error = str(exc)
            # 分片登记结构属于输入完整性检查，范围/载荷非法直接抛出，
            # 不降级为行级排除（无法在错误范围上形成任何正式结果）
            chunks, weight = _validate_row_header(row, width, view)

        registered: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for chunk in chunks:
            first = chunk.get("first")
            if isinstance(first, int):
                registered[first] = (
                    np.asarray(chunk.get("logits", []), dtype=np.float64),
                    np.asarray(chunk.get("active", []), dtype=bool),
                )
        replayed.append(
            _Replayed(
                row_id=row["id"],
                catalog_version=version,
                targets=list(row.get("targets", [])),
                weight=weight,
                smoothing=float(row.get("smoothing", 0.0)),
                payloads={},
                registered=registered,
                missing=tuple(),
                conflict=False,
                header_error=header_error,
            )
        )

    by_row = {r.row_id: r for r in replayed}
    events = step.get("events", [])
    if not isinstance(events, list):
        raise BundleError(f"步 {step.get('id')} events 非法")
    for event in events:
        if event.get("op") != "deliver":
            step_conflict = True
            continue
        row_id = event.get("row")
        first = event.get("first")
        target_row = by_row.get(row_id)
        if target_row is None or not isinstance(first, int) or first not in target_row.registered:
            # 引用了未登记的行或范围：整个步冲突
            step_conflict = True
            continue
        reg_logits, reg_active = target_row.registered[first]
        override = event.get("override_logits")
        if override is not None:
            if not isinstance(override, list) or len(override) != reg_logits.size:
                target_row.conflict = True
                step_conflict = True
                continue
            payload = (np.asarray(override, dtype=np.float64), reg_active.copy())
            if not np.all(np.isfinite(payload[0][reg_active])):
                target_row.conflict = True
                step_conflict = True
                continue
        else:
            payload = (reg_logits.copy(), reg_active.copy())

        if first in target_row.payloads:
            if override is not None:
                # 带覆盖值的重收：以本次覆盖为准（仍只登记一次，不新增行权重）
                target_row.payloads[first] = payload
                continue
            # 无覆盖重发：与当前已确认载荷逐活动值比对（覆盖收取后确认值可能已变）
            confirmed_logits, confirmed_active = target_row.payloads[first]
            same = (
                np.array_equal(confirmed_active, payload[1])
                and confirmed_logits.size == payload[0].size
                and np.array_equal(
                    confirmed_logits[payload[1]], payload[0][payload[1]]
                )
            )
            if not same:
                # 未带覆盖且与已确认数据不一致：冲突重发，未确认训练步无法提交
                target_row.conflict = True
                step_conflict = True
                continue
            # 完全一致的重复：忽略，不改变已确认载荷，也不增加训练权重
            continue
        target_row.payloads[first] = payload

    for r in replayed:
        r.missing = tuple(sorted(set(r.registered) - set(r.payloads)))
    return replayed, step_conflict


# --------------------------------------------------------------------------- #
# 单行计算
# --------------------------------------------------------------------------- #


def _run_row(
    *,
    step_id: str,
    rp: _Replayed,
    view: CatalogView,
    parameter_ids: list[str],
    normalized_weight: float,
    k: int,
    ws: WorkspaceBudget,
    spool_dir: str,
    tolerances: tuple[float, float],
) -> tuple[DistributionResult, RowStream]:
    target = view.resolve_targets(rp.targets)
    order = sorted(rp.registered)

    def shard_source():
        for first in order:
            logits, active = rp.payloads[first]
            yield first, logits, active

    stream = RowStream(
        step_id=step_id,
        row_id=rp.row_id,
        view=view,
        parameter_ids=parameter_ids,
        shard_source=shard_source,
        target=target,
        weight=rp.weight,
        normalized_weight=normalized_weight,
        smoothing=rp.smoothing,
        k=k,
        workspace=ws,
        spool_dir=spool_dir,
        tolerances=tolerances,
    )
    stream.pass1()
    stream.pass2()
    stats = stream.merge_masses()
    loss = stream.row_loss()

    def digest_builder(first: int, length: int, eff_weight: float) -> str:
        logits, active = rp.payloads[first]
        return canonical_fingerprint(
            step_id=step_id,
            row_id=rp.row_id,
            catalog_version=view.version,
            first=first,
            logits=logits,
            active=active,
            weight=eff_weight,
            smoothing=rp.smoothing,
        )

    shards = stream.build_gradient_shards(digest_builder)
    active_cols = tuple(
        first + j
        for first in order
        for j, ok in enumerate(rp.payloads[first][1])
        if ok
    )
    if stats["u_count"] == 0:
        exclude_reason = "没有任何可用响应（全部内部列非活动）"
    elif stats["target_probability"] <= 0.0:
        exclude_reason = "标注目标没有任何可用内部列"
    else:
        exclude_reason = None
    result = DistributionResult(
        row_id=rp.row_id,
        catalog_version=view.version,
        complete=True,
        conflict=False,
        excluded=exclude_reason is not None,
        exclude_reason=exclude_reason,
        available_intents=stats["available_intents"],
        target_intents=target.intents,
        target_probability=stats["target_probability"],
        loss=loss,
        ranking=stats["ranking"],
        gradient_shards=shards,
    )
    report_meta = {
        "target_columns": sorted(target.columns),
        "active_cols": active_cols,
    }
    return result, stream, report_meta


# --------------------------------------------------------------------------- #
# 训练步入口
# --------------------------------------------------------------------------- #


def process_step(
    bundle: dict,
    step_id: str,
    *,
    k: int = 10,
    spool_dir: str | None = None,
    cleanup: bool = True,
    keep_spools: bool = False,
) -> StepResult:
    """重放并计算单个训练步。

    ``cleanup=False`` 时保留磁盘假脱机（梯度分片可继续按分片回看），
    调用方负责自行清理目录；``spool_dir`` 给定时不会删除该目录本身。
    """
    views, parameter_ids, limits = parse_bundle(bundle)
    width = len(parameter_ids)
    tolerances = (float(limits["absolute_tolerance"]), float(limits["relative_tolerance"]))
    step = next((s for s in bundle.get("steps", []) if s.get("id") == step_id), None)
    if step is None:
        raise BundleError(f"训练步 {step_id} 不存在")

    replayed, step_conflict = _replay_step(step, views, width)
    own_dir = spool_dir is None
    spool_dir = spool_dir or tempfile.mkdtemp(prefix=f"intent_ops_{step_id}_")
    os.makedirs(spool_dir, exist_ok=True)
    ws = WorkspaceBudget(int(limits["workspace_cells"]))

    reports: dict[str, RowReport] = {}
    usable: list[_Replayed] = []
    for rp in replayed:
        if rp.header_error is not None:
            reports[rp.row_id] = _invalid_report(step_id, rp, rp.header_error)
            continue
        view = views[rp.catalog_version]
        if rp.conflict:
            reports[rp.row_id] = _blocked_report(step_id, rp, view, "分片重发冲突")
            continue
        if rp.missing:
            reports[rp.row_id] = _blocked_report(
                step_id, rp, view, f"未齐分片：{list(rp.missing)}"
            )
            continue
        usable.append(rp)

    # 监督行：完整无冲突、正权重、且目标在该目录解释下至少有一个可用列
    participates: list[_Replayed] = []
    precomputed: dict[str, tuple[DistributionResult, RowStream, dict]] = {}
    # 先做零工作区的可用性预判，确定归一化分母
    availability: dict[str, tuple[bool, tuple[int, ...]]] = {}
    for rp in usable:
        view = views[rp.catalog_version]
        target = view.resolve_targets(rp.targets)
        active_cols = tuple(
            first + j
            for first in sorted(rp.payloads)
            for j, ok in enumerate(rp.payloads[first][1])
            if ok
        )
        active_set = set(active_cols)
        has_target = any(c in active_set for c in target.columns)
        availability[rp.row_id] = (has_target, active_cols)
        if has_target and rp.weight > 0.0:
            participates.append(rp)

    denominator = sum(rp.weight for rp in participates)
    all_shards: list[GradientShard] = []
    try:
        for rp in usable:
            view = views[rp.catalog_version]
            target = view.resolve_targets(rp.targets)
            has_target, active_cols = availability[rp.row_id]
            norm_w = rp.weight / denominator if (has_target and denominator > 0.0) else 0.0
            try:
                result, stream, meta = _run_row(
                    step_id=step_id,
                    rp=rp,
                    view=view,
                    parameter_ids=parameter_ids,
                    normalized_weight=norm_w,
                    k=k,
                    ws=ws,
                    spool_dir=spool_dir,
                    tolerances=tolerances,
                )
            except WorkspaceExceeded:
                raise
            precomputed[rp.row_id] = (result, stream, meta)
            if result.gradient_shards:
                all_shards.extend(result.gradient_shards)
            shared_pids = tuple(
                parameter_ids[c] for c in meta["active_cols"]
            )
            # 该行参与归一化的每个内部列在指定目录版本下的响应归属
            column_ownership = tuple(
                (col, view.intent_names[view.column_intent[col]])
                for col in meta["active_cols"]
            )
            reports[rp.row_id] = RowReport(
                row_id=rp.row_id,
                step_id=step_id,
                catalog_version=rp.catalog_version,
                status="ready",
                excluded=result.excluded,
                exclude_reason=result.exclude_reason,
                weight=rp.weight,
                participates=has_target and rp.weight > 0.0,
                target_nodes=tuple(rp.targets),
                target_intents=result.target_intents,
                target_columns=tuple(meta["target_columns"]),
                available_intents=result.available_intents,
                interpretation_scope=meta["active_cols"],
                shared_parameter_ids=shared_pids,
                column_ownership=column_ownership,
                target_probability=result.target_probability,
                loss=result.loss,
                ranking=result.ranking,
                shard_digests=tuple(sh.digest for sh in result.gradient_shards),
            )

        committed = not step_conflict and bool(participates) and denominator > 0.0
        reason = None
        parameter_gradient: dict[str, float] = {}
        if not committed:
            if step_conflict:
                reason = "存在冲突重发，未确认训练步不提交"
            elif not participates:
                reason = "空训练步：没有参与监督的正权行"
        else:
            # 按模型参数身份聚合；同名意图跨目录不共享参数，只有同 parameter_id 才相加
            for shard in all_shards:
                for column, grad in shard.read():
                    pid = shard.parameter_ids[column - shard.first]
                    parameter_gradient[pid] = parameter_gradient.get(pid, 0.0) + grad
    finally:
        if cleanup and not keep_spools:
            for _, stream, _ in precomputed.values():
                stream.cleanup()
            if own_dir:
                try:
                    os.rmdir(spool_dir)
                except OSError:
                    pass
        elif not committed:
            # 未提交步的梯度分片不会交付调用方，及时清理避免磁盘残留
            for _, stream, _ in precomputed.values():
                stream.cleanup()

    return StepResult(
        step_id=step_id,
        committed=committed,
        reason=reason,
        rows=reports,
        parameter_gradient=parameter_gradient if committed else {},
        participating_rows=tuple(rp.row_id for rp in participates),
        weight_denominator=denominator,
        gradient_shards=all_shards if committed else [],
        workspace_peak=ws.peak,
    )


def process_bundle(bundle: dict, *, k: int = 10, spool_root: str | None = None) -> dict[str, StepResult]:
    """处理交换包内全部训练步。"""
    steps = bundle.get("steps", [])
    out: dict[str, StepResult] = {}
    for step in steps:
        spool_dir = None
        if spool_root is not None:
            spool_dir = tempfile.mkdtemp(prefix=f"{step['id']}_", dir=spool_root)
        out[step["id"]] = process_step(bundle, step["id"], k=k, spool_dir=spool_dir)
    return out


def rank_row(bundle: dict, step_id: str, row_id: str, *, k: int = 10) -> list[tuple[str, float]]:
    """行级复核排序：仅当该行完整且无冲突、通过输入完整性检查时才给出。

    返回按合并概率降序的 ``(稳定意图, 概率)`` 列表，严格同分按 UTF-8 字节序；
    无可用响应或行被阻断时返回空列表。
    """
    result = process_step(bundle, step_id, k=k)
    report = result.rows.get(row_id)
    if report is None or report.status != "ready":
        return []
    return list(report.ranking)


def _invalid_report(step_id: str, rp: _Replayed, reason: str) -> RowReport:
    return RowReport(
        row_id=rp.row_id,
        step_id=step_id,
        catalog_version=rp.catalog_version,
        status="invalid",
        excluded=True,
        exclude_reason=reason,
        weight=rp.weight,
        participates=False,
        target_nodes=tuple(rp.targets),
        target_intents=(),
        target_columns=(),
        available_intents=(),
        interpretation_scope=(),
        shared_parameter_ids=(),
        column_ownership=(),
        target_probability=None,
        loss=None,
        ranking=[],
        shard_digests=(),
    )


def _blocked_report(step_id: str, rp: _Replayed, view: CatalogView, reason: str) -> RowReport:
    target_intents: tuple[str, ...] = ()
    target_columns: tuple[int, ...] = ()
    try:
        target = view.resolve_targets(rp.targets)
        target_intents = target.intents
        target_columns = tuple(sorted(target.columns))
    except CatalogError:
        pass
    return RowReport(
        row_id=rp.row_id,
        step_id=step_id,
        catalog_version=rp.catalog_version,
        status="conflict" if rp.conflict else "incomplete",
        excluded=True,
        exclude_reason=reason,
        weight=rp.weight,
        participates=False,
        target_nodes=tuple(rp.targets),
        target_intents=target_intents,
        target_columns=target_columns,
        available_intents=(),
        interpretation_scope=(),
        shared_parameter_ids=(),
        column_ownership=(),
        target_probability=None,
        loss=None,
        ranking=[],
        shard_digests=(),
    )
