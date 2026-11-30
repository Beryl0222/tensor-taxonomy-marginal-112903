"""工作区预算、磁盘假脱机与分片顺序无关性测试。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from intent_ops import process_step
from intent_ops.recipe import (
    assert_streaming_within_workspace,
    dense_reference,
    generate_recipe_bundle,
)
from intent_ops.workspace import WorkspaceBudget, WorkspaceExceeded

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class WorkspaceTests(unittest.TestCase):
    def test_budget_rejects_oversized_allocation(self):
        ws = WorkspaceBudget(8)
        ws.retain(5)
        with self.assertRaises(WorkspaceExceeded):
            ws.retain(4)
        token = ws.retain(3)
        self.assertEqual(ws.used, 8)
        ws.release(token)
        self.assertEqual(ws.used, 5)

    def test_long_recipe_runs_within_workspace_cap(self):
        bundle = load_bundle()
        recipe = bundle["large_recipe"]
        # 控制面规模远大于工作区：131101 列、32771 意图 vs 16384 单元
        self.assertGreater(recipe["columns"], recipe["workspace_cells"] * 8)
        summary = assert_streaming_within_workspace(recipe, process_step)
        self.assertLessEqual(summary["workspace_peak"], summary["workspace_limit"])
        self.assertTrue(summary["committed"])
        self.assertTrue(all(length == recipe["k"] for length in summary["rank_lengths"].values()))

    def test_generated_bundle_is_self_consistent(self):
        bundle = load_bundle()
        generated = generate_recipe_bundle(bundle["large_recipe"])
        width = len(generated["parameter_ids"])
        for catalog in generated["catalogs"].values():
            covered = sorted(sum(catalog["intents"].values(), []))
            self.assertEqual(covered, list(range(width)))
        for row in generated["steps"][0]["rows"]:
            ranges = sorted((c["first"], c["first"] + len(c["logits"])) for c in row["chunks"])
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], width)
            for (_, end), (nxt, _) in zip(ranges, ranges[1:]):
                self.assertEqual(end, nxt)

    def test_shard_order_does_not_change_outputs(self):
        bundle = load_bundle()
        ref = process_step(bundle, "step-41", k=10)
        reordered = json.loads(json.dumps(bundle))
        for row in reordered["steps"][0]["rows"]:
            row["chunks"] = list(reversed(row["chunks"]))
        reordered["steps"][0]["events"] = list(
            reversed(reordered["steps"][0]["events"])
        )
        got = process_step(reordered, "step-41", k=10)
        atol, rtol = (
            bundle["limits"]["absolute_tolerance"],
            bundle["limits"]["relative_tolerance"],
        )
        for row_id, report in ref.rows.items():
            other = got.rows[row_id]
            self.assertEqual(
                [n for n, _ in report.ranking], [n for n, _ in other.ranking]
            )
            for (_, p1), (_, p2) in zip(report.ranking, other.ranking):
                self.assertTrue(math.isclose(p1, p2, abs_tol=atol, rel_tol=rtol))
            if report.loss is not None:
                self.assertTrue(
                    math.isclose(report.loss, other.loss, abs_tol=atol, rel_tol=rtol)
                )
        for pid, grad in ref.parameter_gradient.items():
            self.assertTrue(
                math.isclose(
                    grad, got.parameter_gradient[pid], abs_tol=atol, rel_tol=rtol
                )
            )

    def test_long_recipe_matches_dense_reference_on_smaller_recipe(self):
        # 用缩小版长配方跑稠密参考，验证流式数值在多分片多意图下仍然正确
        small_recipe = {
            "rows": 2,
            "intents": 13,
            "columns": 257,
            "shard_width": 32,
            "seed": 7,
            "workspace_cells": 2048,
            "k": 5,
        }
        bundle = generate_recipe_bundle(small_recipe)
        spool = tempfile.mkdtemp(prefix="small_recipe_")
        result = process_step(
            bundle, "long-step", k=small_recipe["k"], spool_dir=spool, keep_spools=True
        )
        self.assertTrue(result.committed)
        ref = dense_reference(bundle, "long-step")
        atol, rtol = 1e-10, 1e-9
        shard_grads: dict[str, dict[int, float]] = {}
        for shard in result.gradient_shards:
            shard_grads.setdefault(shard.row_id, {})
            for col, grad in shard.read():
                shard_grads[shard.row_id][col] = grad
        for row_id, report in result.rows.items():
            r = ref[row_id]
            self.assertEqual(
                [n for n, _ in report.ranking], [n for n, _ in r["ranking"]][: small_recipe["k"]]
            )
            self.assertTrue(
                math.isclose(
                    report.target_probability,
                    r["target_probability"],
                    abs_tol=atol,
                    rel_tol=rtol,
                )
            )
            self.assertTrue(
                math.isclose(report.loss, r["loss"], abs_tol=atol, rel_tol=rtol)
            )
            row_weight = next(
                row["weight"] for row in bundle["steps"][0]["rows"] if row["id"] == row_id
            )
            scale = row_weight / result.weight_denominator
            for col in range(small_recipe["columns"]):
                expected = scale * r["grad_coeff"][col] if r["active"][col] else 0.0
                self.assertTrue(
                    math.isclose(
                        shard_grads[row_id].get(col, 0.0),
                        expected,
                        abs_tol=atol,
                        rel_tol=rtol,
                    )
                )


if __name__ == "__main__":
    unittest.main()
