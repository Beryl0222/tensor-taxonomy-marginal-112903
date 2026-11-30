"""服务目录版本解析。

一个目录版本描述两类从属关系：

* ``intents``：稳定意图名 -> 该意图可返回的模型内部列；同一版本内每列只属于
  一个意图，且全部内部列恰好被覆盖一次；
* ``nodes``：标注使用的节点或别名 -> 稳定意图身份数组；多个节点可以重叠指向
  同一意图。

旧标注只给节点/别名或大类。求目标集合时先把节点展开为稳定意图并集，再展开
为内部列并集——同一内部列即使被多个节点/意图覆盖也只计算一次。
"""

from __future__ import annotations

from dataclasses import dataclass


class CatalogError(ValueError):
    """目录结构或引用不合法。"""


@dataclass(frozen=True)
class CatalogView:
    """单个目录版本的只读解释结果。"""

    version: str
    width: int
    # 稳定意图按 UTF-8 字节序排列后的下标 -> 意图名（也是严格同分的破同分次序）
    intent_names: tuple[str, ...]
    intent_index: dict[str, int]
    intent_columns: tuple[tuple[int, ...], ...]
    # 每个内部列唯一归属的稳定意图下标
    column_intent: tuple[int, ...]
    nodes: dict[str, tuple[str, ...]]

    @classmethod
    def build(cls, version: str, catalog: dict, parameter_ids: list[str]) -> "CatalogView":
        width = len(parameter_ids)
        raw_intents = catalog.get("intents", {})
        if not isinstance(raw_intents, dict) or not raw_intents:
            raise CatalogError(f"目录 {version} 缺少 intents")

        seen: list[int | None] = [None] * width
        intent_columns: dict[str, list[int]] = {}
        for name, cols in raw_intents.items():
            if not isinstance(name, str) or not name:
                raise CatalogError(f"目录 {version} 存在非法意图名")
            if not isinstance(cols, list) or not cols:
                raise CatalogError(f"意图 {version}/{name} 没有内部列")
            owned: list[int] = []
            for col in cols:
                if not isinstance(col, int) or isinstance(col, bool) or not (0 <= col < width):
                    raise CatalogError(f"意图 {version}/{name} 的内部列 {col!r} 越界")
                if seen[col] is not None:
                    raise CatalogError(
                        f"目录 {version} 内部列 {col} 同时属于 "
                        f"{seen[col]} 与 {name}，一列只允许一个稳定意图"
                    )
                seen[col] = name
                owned.append(col)
            intent_columns[name] = sorted(owned)

        missing = [c for c, owner in enumerate(seen) if owner is None]
        if missing:
            raise CatalogError(f"目录 {version} 的内部列 {missing} 没有任何意图归属")

        # 稳定意图的规范次序：UTF-8 字节序（用于严格同分与意图下标）
        names = tuple(sorted(intent_columns, key=lambda n: n.encode("utf-8")))
        index = {name: i for i, name in enumerate(names)}
        columns = tuple(tuple(intent_columns[name]) for name in names)
        column_intent = tuple(index[seen[c]] for c in range(width))  # type: ignore[arg-type]

        raw_nodes = catalog.get("nodes", {})
        if not isinstance(raw_nodes, dict):
            raise CatalogError(f"目录 {version} 的 nodes 必须是对象")
        nodes: dict[str, tuple[str, ...]] = {}
        for node, intent_names in raw_nodes.items():
            if not isinstance(node, str) or not node:
                raise CatalogError(f"目录 {version} 存在非法节点名")
            if not isinstance(intent_names, list) or not intent_names:
                raise CatalogError(f"节点 {version}/{node} 没有意图引用")
            uniq: list[str] = []
            for name in intent_names:
                if name not in index:
                    raise CatalogError(f"节点 {version}/{node} 引用了不存在的意图 {name}")
                if name not in uniq:
                    uniq.append(name)
            nodes[node] = tuple(uniq)

        return cls(
            version=version,
            width=width,
            intent_names=names,
            intent_index=index,
            intent_columns=columns,
            column_intent=column_intent,
            nodes=nodes,
        )

    def resolve_targets(self, targets: list[str]) -> "TargetSet":
        """把标注目标（节点/别名列表）展开为去重的意图与内部列集合。"""
        if not isinstance(targets, list) or not targets:
            raise CatalogError(f"目录 {self.version} 的行标注目标为空或非法")
        intent_idx: set[int] = set()
        for node in targets:
            if node not in self.nodes:
                raise CatalogError(f"目录 {self.version} 中没有节点/别名 {node!r}")
            intent_idx.update(self.intent_index[name] for name in self.nodes[node])
        ordered = sorted(intent_idx)
        columns = {c for i in ordered for c in self.intent_columns[i]}
        return TargetSet(
            intents=tuple(self.intent_names[i] for i in ordered),
            intent_indices=tuple(ordered),
            columns=frozenset(columns),
        )

    def available_intents(self, active: tuple[bool, ...]) -> tuple[int, ...]:
        """在给定活动性下，至少拥有一个活动内部列的稳定意图下标。"""
        live: set[int] = set()
        for col, ok in enumerate(active):
            if ok:
                live.add(self.column_intent[col])
        return tuple(sorted(live))


@dataclass(frozen=True)
class TargetSet:
    """一行标注解释后的去重目标。"""

    intents: tuple[str, ...]
    intent_indices: tuple[int, ...]
    columns: frozenset[int]
