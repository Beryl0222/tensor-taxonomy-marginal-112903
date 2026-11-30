"""CPU 分片交叉熵与排序算子。

模块划分：

* ``catalog``   —— 目录版本解析、节点/别名到稳定意图与内部列的去重解释；
* ``workspace`` —— 活跃浮点工作区预算与磁盘假脱机记录读写；
* ``streaming`` —— 按分片流式 softmax、意图概率合并、TopK 与内部列梯度；
* ``engine``    —— 交换包校验、事件重放（重复/覆盖/冲突/未齐）、训练步归并；
* ``recipe``    —— 按长行配方生成确定性合成数据，用于工作区口径验证。

所有数值均为二进制 64 位浮点（``numpy.float64``）。
"""

from .catalog import CatalogView, TargetSet
from .engine import (
    GradientShard,
    RowReport,
    StepResult,
    parse_bundle,
    process_bundle,
    process_step,
    rank_row,
)
from .streaming import RowStream
from .workspace import WorkspaceBudget, WorkspaceExceeded

__all__ = [
    "CatalogView",
    "GradientShard",
    "RowReport",
    "RowStream",
    "StepResult",
    "TargetSet",
    "WorkspaceBudget",
    "WorkspaceExceeded",
    "parse_bundle",
    "process_bundle",
    "process_step",
    "rank_row",
]
