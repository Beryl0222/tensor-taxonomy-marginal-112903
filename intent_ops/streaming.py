"""CPU 分片流式 softmax、意图合并、TopK 排序与内部列梯度。

设计约束（对应交换资料的工作区口径）：

* 不保留行乘词表/行乘目录的稠密表。每个分片独立做两遍：第一遍求该片
  稳定化最大值与指数和，第二遍在全局 log-sum-exp 下求逐列概率；
* 逐列概率与意图部分质量立刻写入磁盘假脱机，意图质量在多轮之间用堆流式
  归并；必须先按意图合并再排序，绝不先截内部列再合并；
* 排序在合并后的意图概率流上维护大小为 K 的堆，严格同分按稳定意图的
  UTF-8 字节序（目录意图下标）破同分；
* 梯度按内部列产出、按分片落盘，分片身份与行权重由引擎绑定到产生损失的
  同一次输入（见 :mod:`intent_ops.engine`）。

数学口径（p_c 为活动列 c 的 softmax 概率，q_i 为意图 i 合并后的概率，
T 为标注目标意图集合，U 为可用稳定意图集合，s 为 smoothing）：

* 行损失 L = -(1-s) * log(sum_{i in T} q_i) - (s/|U|) * sum_{i in U} log q_i；
* 内部列梯度 g_c = w * p_c * (1 - (1-s)/q_T * [i(c) in T] - s/|U|)，
  非活动列不参与归一化，梯度为 0，不写分片。
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass, field

import numpy as np

from .catalog import CatalogView, TargetSet
from .workspace import (
    SpoolReader,
    SpoolWriter,
    WorkspaceBudget,
    heapq,
    merge_records,
)

_COL_FMT = "<IId"    # 意图下标, 内部列, 概率
_MASS_FMT = "<Id"    # 意图下标, 概率质量
_GRAD_FMT = "<Id"    # 内部列, 梯度
_GRAD_STRUCT = struct.Struct(_GRAD_FMT)


@dataclass(frozen=True)
class GradientShard:
    """一个行一个分片的稀疏梯度，绑定产生它的那次输入。"""

    step_id: str
    row_id: str
    catalog_version: str
    first: int
    length: int
    parameter_ids: tuple[str, ...]
    weight: float
    digest: str
    path: str
    absolute_tolerance: float
    relative_tolerance: float

    def read(self) -> list[tuple[int, float]]:
        """按分片回看读取 ``(内部列, 梯度)``，仅含活动列（非活动列梯度为 0）。"""
        out: list[tuple[int, float]] = []
        with open(self.path, "rb") as fh:
            while True:
                chunk = fh.read(_GRAD_STRUCT.size)
                if not chunk:
                    break
                if len(chunk) != _GRAD_STRUCT.size:
                    raise EOFError(f"梯度分片 {self.path} 记录截断")
                column, grad = _GRAD_STRUCT.unpack(chunk)
                out.append((column, grad))
        return out


@dataclass
class DistributionResult:
    """一行概率分布形成后的结构化结论（复核与交接口径）。"""

    row_id: str
    catalog_version: str
    complete: bool
    conflict: bool
    excluded: bool
    exclude_reason: str | None
    available_intents: tuple[str, ...]
    target_intents: tuple[str, ...]
    target_probability: float
    loss: float | None
    ranking: list[tuple[str, float]]
    gradient_shards: list[GradientShard] = field(default_factory=list)


class RowStream:
    """单行的分片流处理器。

    ``shard_source`` 是无参可调用，每次调用返回同一登记分片的新一轮可迭代
    对象，元素为 ``(first, logits, active)``——对应资料允许的“回看分片”。
    目录给定的分片顺序可以调整，但每遍回看必须使用同一顺序。
    """

    def __init__(
        self,
        *,
        step_id: str,
        row_id: str,
        view: CatalogView,
        parameter_ids: list[str],
        shard_source,
        target: TargetSet,
        weight: float,
        normalized_weight: float,
        smoothing: float,
        k: int,
        workspace: WorkspaceBudget,
        spool_dir: str,
        tolerances: tuple[float, float],
    ):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"行 {row_id} 权重非法：{weight!r}")
        if not math.isfinite(normalized_weight) or normalized_weight < 0:
            raise ValueError(f"行 {row_id} 归一化权重非法：{normalized_weight!r}")
        if not (0.0 <= smoothing <= 1.0):
            raise ValueError(f"行 {row_id} smoothing 越界：{smoothing!r}")
        if k <= 0:
            raise ValueError("K 必须为正整数")
        self.step_id = step_id
        self.row_id = row_id
        self.view = view
        self.parameter_ids = list(parameter_ids)
        self.shard_source = shard_source
        self.target = target
        self.weight = float(weight)
        # 训练步内按正权监督行权重和归一化后的权重；读取排序不受影响
        self.normalized_weight = float(normalized_weight)
        self.smoothing = float(smoothing)
        self.k = int(k)
        self.ws = workspace
        self.dir = spool_dir
        self.tolerances = tolerances

        self._shard_meta: list[tuple[int, int]] = []
        self._col_paths: list[str] = []
        self._mass_paths: list[str] = []
        self._grad_paths: list[str] = []
        self._final_mass_path = os.path.join(spool_dir, f"{row_id}.mass.final.bin")
        self._lse: float | None = None
        self._stats: dict | None = None
        self._pass1_token: int | None = None

    # ------------------------------------------------------------------ #
    # 第一遍：逐分片稳定化最大值与指数和（每片只留两个标量）。
    # ------------------------------------------------------------------ #
    def pass1(self) -> None:
        maxima: list[float] = []
        sums: list[float] = []
        metas: list[tuple[int, int]] = []
        for first, logits, active in self.shard_source():
            logits = np.asarray(logits, dtype=np.float64)
            active = np.asarray(active, dtype=bool)
            if logits.shape != active.shape or logits.ndim != 1:
                raise ValueError(f"行 {self.row_id} 分片 {first} 形状不一致")
            if not np.all(np.isfinite(logits[active])):
                raise ValueError(f"行 {self.row_id} 分片 {first} 活动分数含非有限值")
            metas.append((int(first), int(logits.size)))
            if active.any():
                m = float(np.max(logits[active]))
                s = float(np.exp(logits[active] - m).sum(dtype=np.float64))
            else:
                m = -math.inf
                s = 0.0
            maxima.append(m)
            sums.append(s)
        self._shard_meta = metas
        self._pass1_token = self.ws.retain(2 * len(metas), "pass1 分片最大值/指数和")
        m_arr = np.asarray(maxima, dtype=np.float64)
        s_arr = np.asarray(sums, dtype=np.float64)
        finite = m_arr[np.isfinite(m_arr)]
        if finite.size == 0:
            self._lse = -math.inf
            return
        global_max = float(finite.max())
        self._lse = global_max + math.log(
            float(np.sum(s_arr * np.exp(m_arr - global_max), dtype=np.float64))
        )

    # ------------------------------------------------------------------ #
    # 第二遍：全局 LSE 下求逐列概率，按意图排序写列假脱机，
    # 同时在片内累加意图部分质量并落盘。
    # ------------------------------------------------------------------ #
    def pass2(self) -> None:
        if self._lse is None:
            raise RuntimeError("必须先完成 pass1")
        shards = list(self.shard_source())
        if len(shards) != len(self._shard_meta):
            raise ValueError(f"行 {self.row_id} 回看分片数与首遍不一致")
        for shard_idx, ((first, length), (first_got, logits, active)) in enumerate(
            zip(self._shard_meta, shards)
        ):
            if first_got != first:
                raise ValueError(f"行 {self.row_id} 回看分片次序与首遍不一致")
            logits = np.asarray(logits, dtype=np.float64)
            active = np.asarray(active, dtype=bool)
            if logits.size != length:
                raise ValueError(f"行 {self.row_id} 分片 {first} 回看长度不一致")
            col_path = os.path.join(self.dir, f"{self.row_id}.col.{shard_idx}.bin")
            mass_path = os.path.join(self.dir, f"{self.row_id}.mass.{shard_idx}.bin")
            self._col_paths.append(col_path)
            self._mass_paths.append(mass_path)
            if not active.any():
                SpoolWriter(col_path, _COL_FMT).close()
                SpoolWriter(mass_path, _MASS_FMT).close()
                continue

            token = self.ws.retain(int(active.sum()) * 3, "pass2 概率工作数组")
            try:
                probs = np.exp(logits[active] - self._lse, dtype=np.float64)
                active_cols = np.nonzero(active)[0] + first
                intent_idx = np.fromiter(
                    (self.view.column_intent[int(c)] for c in active_cols),
                    dtype=np.int64,
                    count=active_cols.size,
                )
                order = np.argsort(intent_idx, kind="stable")
                with SpoolWriter(col_path, _COL_FMT) as cw:
                    for pos in order:
                        cw.write(
                            int(intent_idx[pos]),
                            int(active_cols[pos]),
                            float(probs[pos]),
                        )
            finally:
                self.ws.release(token)

            dict_token = self.ws.retain(
                int(np.unique(intent_idx).size) * 2, "片内意图质量字典"
            )
            try:
                partial: dict[int, float] = {}
                for ii, p in zip(intent_idx, probs):
                    key = int(ii)
                    partial[key] = partial.get(key, 0.0) + float(p)
                with SpoolWriter(mass_path, _MASS_FMT) as mw:
                    for key in sorted(partial):
                        mw.write(key, partial[key])
            finally:
                self.ws.release(dict_token)

    # ------------------------------------------------------------------ #
    # 流式归并各分片意图质量：写最终质量流，同时算损失口径与 TopK 堆。
    # ------------------------------------------------------------------ #
    def merge_masses(self) -> dict:
        readers = [SpoolReader(p, _MASS_FMT) for p in self._mass_paths]
        target_set = set(self.target.intent_indices)
        heap: list[tuple[float, int]] = []
        available: list[str] = []
        target_prob = 0.0
        sum_log = 0.0
        u_count = 0
        try:
            merged = merge_records(readers, key_index=0)
            with open(self._final_mass_path, "wb") as out:
                for intent_idx, mass in _group_sum(merged):
                    out.write(struct.Struct(_MASS_FMT).pack(intent_idx, mass))
                    u_count += 1
                    available.append(self.view.intent_names[intent_idx])
                    sum_log += math.log(mass)
                    if intent_idx in target_set:
                        target_prob += mass
                    # 留概率最高的 K 个；同分意图下标（UTF-8 字节序）小的优先。
                    # 堆键 (质量, -下标)，被淘汰的是质量最低、同分下标最大者。
                    entry = (mass, -intent_idx)
                    if len(heap) < self.k:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
        finally:
            for r in readers:
                r.close()
        if self._pass1_token is not None:
            self.ws.release(self._pass1_token)
            self._pass1_token = None

        ranking = [
            (self.view.intent_names[-neg_idx], mass)
            for mass, neg_idx in sorted(heap, key=lambda e: (-e[0], -e[1]))
        ]
        self._stats = {
            "available_intents": tuple(available),
            "u_count": u_count,
            "target_probability": target_prob,
            "sum_log_available": sum_log,
            "ranking": ranking,
        }
        return self._stats

    def row_loss(self) -> float | None:
        """边际交叉熵 + 可选均匀意图平滑；无可用目标列时返回 None（不参与训练）。"""
        if self._stats is None:
            raise RuntimeError("必须先完成 merge_masses")
        p_target = self._stats["target_probability"]
        u_count = self._stats["u_count"]
        if p_target <= 0.0 or u_count == 0:
            return None
        marginal = -math.log(p_target)
        if self.smoothing == 0.0:
            return marginal
        uniform = -self._stats["sum_log_available"] / u_count
        return (1.0 - self.smoothing) * marginal + self.smoothing * uniform

    # ------------------------------------------------------------------ #
    # 第三遍：逐分片回看列假脱机与最终意图质量流，按内部列产梯度。
    # ------------------------------------------------------------------ #
    def build_gradient_shards(self, digest_builder) -> list[GradientShard]:
        """``digest_builder(first, length, normalized_weight)`` 返回输入摘要。"""
        if self._stats is None:
            raise RuntimeError("必须先完成 merge_masses")
        if self._stats["target_probability"] <= 0.0 or self._stats["u_count"] == 0:
            return []
        p_target = self._stats["target_probability"]
        u_count = self._stats["u_count"]
        s = self.smoothing
        target_set = set(self.target.intent_indices)
        shards: list[GradientShard] = []

        for shard_idx, (first, length) in enumerate(self._shard_meta):
            col = SpoolReader(self._col_paths[shard_idx], _COL_FMT)
            mass = SpoolReader(self._final_mass_path, _MASS_FMT)
            grad_path = os.path.join(self.dir, f"{self.row_id}.grad.{shard_idx}.bin")
            self._grad_paths.append(grad_path)
            token = self.ws.retain(length * 2, "pass3 分片梯度装配")
            try:
                mass_iter = iter(mass)
                next_mass = next(mass_iter, None)
                grads: list[tuple[int, float]] = []
                for intent_idx, column, prob in col:
                    while next_mass is not None and next_mass[0] < intent_idx:
                        next_mass = next(mass_iter, None)
                    if next_mass is None or next_mass[0] != intent_idx:
                        raise RuntimeError("意图质量流与列假脱机不一致")
                    mass_value = next_mass[1]
                    target_factor = (1.0 - s) / p_target if intent_idx in target_set else 0.0
                    grad = self.normalized_weight * prob * (
                        1.0 - target_factor - s / u_count
                    )
                    grads.append((column, grad))
                grads.sort(key=lambda x: x[0])
                with SpoolWriter(grad_path, _GRAD_FMT) as gw:
                    for column, grad in grads:
                        gw.write(column, grad)
            finally:
                col.close()
                mass.close()
                self.ws.release(token)

            shards.append(
                GradientShard(
                    step_id=self.step_id,
                    row_id=self.row_id,
                    catalog_version=self.view.version,
                    first=first,
                    length=length,
                    parameter_ids=tuple(self.parameter_ids[first : first + length]),
                    weight=self.normalized_weight,
                    digest=digest_builder(first, length, self.normalized_weight),
                    path=grad_path,
                    absolute_tolerance=self.tolerances[0],
                    relative_tolerance=self.tolerances[1],
                )
            )
        return shards

    def cleanup(self) -> None:
        from .workspace import remove_quiet

        remove_quiet(
            self._col_paths
            + self._mass_paths
            + self._grad_paths
            + [self._final_mass_path]
        )


def _group_sum(records):
    """对按键有序的 ``(key, value)`` 流做相邻求和。"""
    current_key = None
    acc = 0.0
    for key, value in records:
        if current_key is None:
            current_key = key
            acc = value
        elif key == current_key:
            acc += value
        else:
            yield current_key, acc
            current_key = key
            acc = value
    if current_key is not None:
        yield current_key, acc


def canonical_fingerprint(
    *,
    step_id: str,
    row_id: str,
    catalog_version: str,
    first: int,
    logits: np.ndarray,
    active: np.ndarray,
    weight: float,
    smoothing: float,
) -> str:
    """对“产生损失的同一次输入”计算确定性摘要，用于梯度分片绑定。"""
    logits = np.asarray(logits, dtype=np.float64)
    active = np.asarray(active, dtype=bool)
    h = hashlib.sha256()
    for part in (step_id, row_id, catalog_version):
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")
    h.update(struct.pack("<I", int(first)))
    h.update(logits.astype("<f8").tobytes())
    h.update(active.tobytes())
    h.update(struct.pack("<dd", float(weight), float(smoothing)))
    return h.hexdigest()
