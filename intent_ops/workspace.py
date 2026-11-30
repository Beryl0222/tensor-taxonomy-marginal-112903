"""活跃浮点工作区预算与磁盘假脱机。

交换资料规定 ``workspace_cells`` 是“活动的额外数值与索引单元数，每个逻辑项
占一单元”，外部分片、只读目录与调用方已接收的结果不计；允许磁盘中间资料，
但不得把整份中间资料载入内存。

实现约定：

* :class:`WorkspaceBudget` 按逻辑项数记账（一个单元一项，无论位宽），
  记录同时存活单元的峰值，超预算的申请立即失败；
* 输入分片载荷、只读目录与已交付调用方的结果不登记；
* 中间记录（逐列概率、意图部分质量、分片梯度）通过 :class:`SpoolWriter`
  写入磁盘，磁盘文件不占工作区，只有归并堆与活动工作数组计入。
"""

from __future__ import annotations

import heapq
import os
import struct


class WorkspaceExceeded(RuntimeError):
    """活跃工作区单元数超过交换资料给定的上限。"""


class WorkspaceBudget:
    """按当前存活单元数记账的工作区预算。"""

    def __init__(self, limit: int):
        if limit < 0:
            raise ValueError("workspace limit 不能为负")
        self.limit = int(limit)
        self.used = 0
        self.peak = 0
        self._leases: dict[int, int] = {}

    def retain(self, items: int, note: str = "") -> int:
        """登记 ``items`` 个活动单元，返回用于 :meth:`release` 的租约句柄。"""
        items = int(items)
        if items < 0:
            raise ValueError("单元数不能为负")
        if self.used + items > self.limit:
            raise WorkspaceExceeded(
                f"工作区超上限：需要 {items}（{note or 'work'}），已用 {self.used}，"
                f"上限 {self.limit}"
            )
        token = id(object())
        self._leases[token] = items
        self.used += items
        self.peak = max(self.peak, self.used)
        return token

    def release(self, token: int) -> None:
        items = self._leases.pop(token, None)
        if items is not None:
            self.used -= items


class SpoolWriter:
    """顺序写出定长二进制记录的缓冲文件。"""

    def __init__(self, path: str, fmt: str):
        self.path = path
        self._struct = struct.Struct(fmt)
        self._file = open(path, "wb", buffering=1 << 16)
        self.count = 0

    def write(self, *values: object) -> None:
        self._file.write(self._struct.pack(*values))
        self.count += 1

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "SpoolWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SpoolReader:
    """逐记录顺序读取，可配合 :func:`heapq.merge` 做多路有序归并。"""

    def __init__(self, path: str, fmt: str):
        self.path = path
        self._struct = struct.Struct(fmt)
        self._file = open(path, "rb", buffering=1 << 16)

    def __iter__(self) -> "SpoolReader":
        return self

    def __next__(self) -> tuple:
        chunk = self._file.read(self._struct.size)
        if not chunk:
            self._file.close()
            raise StopIteration
        if len(chunk) != self._struct.size:
            self._file.close()
            raise EOFError(f"假脱机文件 {self.path} 记录截断")
        return self._struct.unpack(chunk)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def merge_records(readers: list[SpoolReader], key_index: int = 0):
    """对多路有序记录做流式归并；调用方负责关闭 reader。"""
    return heapq.merge(*(iter(r) for r in readers), key=lambda rec: rec[key_index])


def remove_quiet(paths: list[str]) -> None:
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
