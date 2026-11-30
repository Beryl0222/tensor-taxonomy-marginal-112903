"""训练步归并、参数身份聚合与梯度分片绑定测试。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from intent_ops import process_step

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.atol = self.bundle["limits"]["absolute_tolerance"]
        self.rtol = self.bundle["limits"]["relative_tolerance"]

    def _run(self, step_id):
        spool = tempfile.mkdtemp(prefix=step_id + "_")
        return process_step(
            self.bundle, step_id, k=10, spool_dir=spool, keep_spools=True
        )

    def test_gradient_aggregation_by_parameter_identity(self):
        r41 = self._run("step-41")
        r42 = self._run("step-42")
        merged: dict[str, float] = {}
        for result in (r41, r42):
            for shard in result.gradient_shards:
                for col, grad in shard.read():
                    pid = shard.parameter_ids[col - shard.first]
                    merged[pid] = merged.get(pid, 0.0) + grad
        # 与引擎自身的按参数身份聚合一致（两个目录同名意图不共享参数）
        for pid, value in merged.items():
            expected = r41.parameter_gradient.get(pid, 0.0) + r42.parameter_gradient.get(
                pid, 0.0
            )
            self.assertTrue(math.isclose(value, expected, abs_tol=self.atol, rel_tol=self.rtol))
        # 只有实际产生梯度的参数出现
        self.assertEqual(
            set(r41.parameter_gradient) | set(r42.parameter_gradient), set(merged)
        )

    def test_same_named_intent_across_catalogs_not_treated_as_parameter(self):
        # autumn 与 winter 都有 visit，但列归属不同；聚合键始终是 parameter_ids
        r41 = self._run("step-41")
        for shard in r41.gradient_shards:
            for offset, pid in enumerate(shard.parameter_ids):
                self.assertEqual(
                    pid, self.bundle["parameter_ids"][shard.first + offset]
                )
            self.assertEqual(shard.catalog_version, "autumn")

    def test_shard_identity_and_weight_bound_to_input_digest(self):
        r41 = self._run("step-41")
        digests = set()
        for shard in r41.gradient_shards:
            self.assertEqual(shard.step_id, "step-41")
            self.assertIn(shard.row_id, ("r-cn", "r-th"))
            self.assertEqual(len(shard.parameter_ids), shard.length)
            self.assertIsInstance(shard.digest, str)
            self.assertEqual(len(shard.digest), 64)  # sha256 hex
            digests.add(shard.digest)
        # 不同 (行, 范围, 载荷) 的摘要互不相同
        self.assertEqual(len(digests), len(r41.gradient_shards))
        # 摘要随输入变化
        import copy

        changed = copy.deepcopy(self.bundle)
        chunk = changed["steps"][0]["rows"][0]["chunks"][0]
        chunk["logits"][0] += 0.5
        r_changed = process_step(changed, "step-41", k=10)
        self.assertNotEqual(
            {s.digest for s in r_changed.gradient_shards},
            {s.digest for s in r41.gradient_shards},
        )

    def test_shards_can_be_read_back_per_shard(self):
        r42 = self._run("step-42")
        for shard in r42.gradient_shards:
            records = shard.read()
            self.assertTrue(records)
            cols = [c for c, _ in records]
            self.assertEqual(cols, sorted(cols))
            for col, _ in records:
                self.assertGreaterEqual(col, shard.first)
                self.assertLess(col, shard.first + shard.length)

    def test_empty_supervised_set_does_not_commit(self):
        import copy

        bad = copy.deepcopy(self.bundle)
        # 让 r-cn 的目标意图在所有活动列上都不可用
        row = bad["steps"][0]["rows"][0]
        visit_book = set(bad["catalogs"]["autumn"]["intents"]["visit"]) | set(
            bad["catalogs"]["autumn"]["intents"]["book"]
        )
        for chunk in row["chunks"]:
            chunk["active"] = [
                active and (chunk["first"] + j) not in visit_book
                for j, active in enumerate(chunk["active"])
            ]
        result = process_step(bad, "step-41", k=5)
        self.assertFalse(result.committed)
        self.assertIn("空训练步", result.reason)
        self.assertEqual(result.parameter_gradient, {})

    def test_shared_columns_merged_once_per_parameter_identity(self):
        # 同一步内两行共享同一模型列：按参数身份在一次训练步里完整归并
        import copy

        bundle = copy.deepcopy(self.bundle)
        step = bundle["steps"][0]
        r_th = next(r for r in step["rows"] if r["id"] == "r-th")
        for chunk in r_th["chunks"]:
            chunk["active"] = [True] * len(chunk["active"])  # 激活 visit 列
        r2 = copy.deepcopy(r_th)
        r2["id"] = "r-th-2"
        step["rows"].append(r2)
        step["events"] = list(step["events"]) + [
            {"op": "deliver", "row": "r-th-2", "first": 0},
            {"op": "deliver", "row": "r-th-2", "first": 4},
        ]
        spool = tempfile.mkdtemp(prefix="shared_")
        result = process_step(
            bundle, "step-41", k=5, spool_dir=spool, keep_spools=True
        )
        self.assertTrue(result.committed)
        self.assertEqual(
            set(result.participating_rows), {"r-cn", "r-th", "r-th-2"}
        )
        manual: dict[str, float] = {}
        for shard in result.gradient_shards:
            for col, grad in shard.read():
                pid = shard.parameter_ids[col - shard.first]
                manual[pid] = manual.get(pid, 0.0) + grad
        self.assertEqual(set(manual), set(bundle["parameter_ids"]))
        for pid, value in manual.items():
            self.assertTrue(
                math.isclose(
                    value,
                    result.parameter_gradient[pid],
                    abs_tol=self.atol,
                    rel_tol=self.rtol,
                )
            )

    def test_report_explains_exclusion_scope_and_shared_columns(self):
        r41 = self._run("step-41")
        cn = r41.rows["r-cn"]
        self.assertEqual(cn.target_nodes, ("old-trip", "booking"))
        self.assertEqual(set(cn.target_intents), {"visit", "book"})
        # 解释范围是参与归一化的活动内部列
        self.assertEqual(cn.interpretation_scope, tuple(range(8)))
        # 共享列按参数身份登记，供训练步核对
        self.assertEqual(cn.shared_parameter_ids, tuple(self.bundle["parameter_ids"]))
        th = r41.rows["r-th"]
        self.assertTrue(th.excluded)
        self.assertIsNotNone(th.exclude_reason)
        self.assertFalse(th.participates)


if __name__ == "__main__":
    unittest.main()
