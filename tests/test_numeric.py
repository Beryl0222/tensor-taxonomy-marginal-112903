"""数值口径测试：概率、边际损失、平滑、梯度与稠密参考一致。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from intent_ops import process_step
from intent_ops.recipe import dense_reference

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class NumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()
        cls.atol = cls.bundle["limits"]["absolute_tolerance"]
        cls.rtol = cls.bundle["limits"]["relative_tolerance"]
        cls.root = tempfile.mkdtemp(prefix="numeric_")
        cls.results = {}
        for step in cls.bundle["steps"]:
            spool = tempfile.mkdtemp(prefix=step["id"] + "_", dir=cls.root)
            cls.results[step["id"]] = process_step(
                cls.bundle, step["id"], k=10, spool_dir=spool, keep_spools=True
            )

    def _close(self, a, b):
        self.assertTrue(math.isclose(a, b, abs_tol=self.atol, rel_tol=self.rtol), (a, b))

    def test_probabilities_losses_and_gradients_match_dense_reference(self):
        for step_id, result in self.results.items():
            self.assertTrue(result.committed, result.reason)
            ref = dense_reference(self.bundle, step_id)
            shard_grads: dict[str, dict[int, float]] = {}
            for shard in result.gradient_shards:
                shard_grads.setdefault(shard.row_id, {})
                for col, grad in shard.read():
                    shard_grads[shard.row_id][col] = grad
            step_obj = next(s for s in self.bundle["steps"] if s["id"] == step_id)
            for row_id, report in result.rows.items():
                r = ref[row_id]
                # 排序：合并后意图概率的次序与破同分
                self.assertEqual(
                    [n for n, _ in report.ranking], [n for n, _ in r["ranking"]]
                )
                for (n1, p1), (n2, p2) in zip(report.ranking, r["ranking"]):
                    self.assertEqual(n1, n2)
                    self._close(p1, p2)
                self._close(report.target_probability, r["target_probability"])
                if r["loss"] is None:
                    self.assertIsNone(report.loss)
                    self.assertTrue(report.excluded)
                else:
                    self._close(report.loss, r["loss"])
                # 梯度：流式输出 = 行权重/步分母 × 参考未加权系数
                row_weight = next(
                    row["weight"] for row in step_obj["rows"] if row["id"] == row_id
                )
                scale = (
                    row_weight / result.weight_denominator
                    if report.participates
                    else 0.0
                )
                grads = shard_grads.get(row_id, {})
                for col in range(len(self.bundle["parameter_ids"])):
                    expected = (
                        scale * r["grad_coeff"][col] if r["active"][col] else 0.0
                    )
                    self._close(grads.get(col, 0.0), expected)
                # 概率归一
                self._close(sum(p for _, p in r["ranking"]), 1.0)

    def test_inactive_columns_have_no_gradient(self):
        for result in self.results.values():
            active_by_row: dict[str, set[int]] = {}
            for row in next(
                s for s in self.bundle["steps"] if s["id"] == result.step_id
            )["rows"]:
                live = {
                    c["first"] + j
                    for c in row["chunks"]
                    for j, ok in enumerate(c["active"])
                    if ok
                }
                active_by_row[row["id"]] = live
            for shard in result.gradient_shards:
                for col, _ in shard.read():
                    self.assertIn(col, active_by_row[shard.row_id])

    def test_gradient_sum_closed_form(self):
        # g_c = w·p_c·(1 - 目标因子 - s/U)。对活动列求和：
        #   sum p_c = 1；目标因子列的概率加权和 = (1-s)；
        #   均匀项贡献 -s/U·sum p_c = -s/U（按列共 A 个活动列，但 sum p_c=1）。
        # 故总和 = w·(1 - (1-s) - s/U) = w·s·(1 - 1/U)；s=0 时为 0。
        for result in self.results.values():
            smoothing_by_row = {
                row["id"]: row["smoothing"]
                for step in self.bundle["steps"]
                if step["id"] == result.step_id
                for row in step["rows"]
            }
            row_totals: dict[str, float] = {}
            row_weight: dict[str, float] = {}
            for shard in result.gradient_shards:
                row_totals[shard.row_id] = row_totals.get(shard.row_id, 0.0) + sum(
                    g for _, g in shard.read()
                )
                row_weight[shard.row_id] = shard.weight
            for row_id, total in row_totals.items():
                u_count = len(result.rows[row_id].available_intents)
                expected = (
                    row_weight[row_id] * smoothing_by_row[row_id] * (1.0 - 1.0 / u_count)
                )
                self._close(total, expected)

    def test_weight_denominator_uses_supervised_positive_rows_only(self):
        result = self.results["step-41"]
        # r-cn 权重 2 参与；r-th 无可用目标列被排除；分母只有 2
        self.assertEqual(result.weight_denominator, 2.0)
        self.assertEqual(result.participating_rows, ("r-cn",))
        r_th = result.rows["r-th"]
        self.assertTrue(r_th.excluded)
        self.assertFalse(r_th.participates)
        self.assertIsNone(r_th.loss)
        # 但目录合法且输入完整，复核排序仍然给出可用意图
        self.assertEqual([n for n, _ in r_th.ranking], ["cancel", "book"])

    def test_smoothing_uniform_over_available_intents(self):
        # r-jp: smoothing=0.2，三个可用意图；均匀项对全部可用意图一视同仁
        result = self.results["step-42"]
        report = result.rows["r-jp"]
        masses = dict(report.ranking)
        p_target = report.target_probability
        u_count = len(masses)
        marginal = -math.log(p_target)
        uniform = -sum(math.log(p) for p in masses.values()) / u_count
        expected = 0.8 * marginal + 0.2 * uniform
        self._close(report.loss, expected)
        # 均匀项的权重恰好是 smoothing 指定的比例
        pure_marginal = -math.log(p_target)
        self.assertGreater(abs(report.loss - pure_marginal), 1e-3)

    def test_override_event_takes_effect_and_duplicate_no_extra_weight(self):
        result = self.results["step-42"]
        self.assertTrue(result.committed)
        self.assertEqual(result.weight_denominator, 1.0)
        # 覆盖值仅把 col1 抬高 0.01：cancel 意图质量因此略高于 book
        ranking = result.rows["r-jp"].ranking
        self.assertEqual(ranking[0][0], "cancel")
        self.assertGreater(ranking[0][1], ranking[1][1])
        # 三个意图质量仍归一
        self._close(sum(p for _, p in ranking), 1.0)


if __name__ == "__main__":
    unittest.main()
