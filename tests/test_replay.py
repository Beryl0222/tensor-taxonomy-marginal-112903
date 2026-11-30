"""事件重放、冲突、未齐分片与输入完整性检查测试。"""

import copy
import json
import unittest
from pathlib import Path

from intent_ops import process_step, rank_row
from intent_ops.engine import BundleError

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()

    def test_duplicate_delivery_is_same_data_no_extra_weight(self):
        # step-41 中 r-cn 的 first=4 被交付两次且完全一致
        result = process_step(self.bundle, "step-41", k=5)
        self.assertTrue(result.committed)
        self.assertEqual(result.weight_denominator, 2.0)  # r-cn=2, r-th 被排除
        self.assertEqual(result.rows["r-cn"].status, "ready")

    def test_conflicting_redelivery_blocks_step_and_ranking(self):
        bad = copy.deepcopy(self.bundle)
        row_th = next(r for r in bad["steps"][0]["rows"] if r["id"] == "r-th")
        chunk0 = next(c for c in row_th["chunks"] if c["first"] == 0)
        original = list(chunk0["logits"])
        # 登记块保持原始载荷；重放序列里先确认一次原始交付，
        # 再以覆盖值改写，最后追加一次无覆盖重发——与已确认载荷不一致即冲突
        bad["steps"][0]["events"] = [
            {"op": "deliver", "row": "r-th", "first": 0},
            {
                "op": "deliver",
                "row": "r-th",
                "first": 0,
                "override_logits": [v + 0.7 for v in original],
            },
            {"op": "deliver", "row": "r-th", "first": 0},
            {"op": "deliver", "row": "r-th", "first": 4},
            {"op": "deliver", "row": "r-cn", "first": 0},
            {"op": "deliver", "row": "r-cn", "first": 4},
        ]
        result = process_step(bad, "step-41", k=5)
        self.assertFalse(result.committed)
        self.assertIn("冲突", result.reason)
        self.assertEqual(result.rows["r-th"].status, "conflict")
        self.assertEqual(rank_row(bad, "step-41", "r-th", k=5), [])
        self.assertEqual(result.parameter_gradient, {})

    def test_missing_shard_is_incomplete_and_not_ranked(self):
        bad = copy.deepcopy(self.bundle)
        events = bad["steps"][0]["events"]
        bad["steps"][0]["events"] = [
            e for e in events if not (e["row"] == "r-cn" and e["first"] == 0)
        ]
        result = process_step(bad, "step-41", k=5)
        self.assertFalse(result.committed)
        self.assertEqual(result.rows["r-cn"].status, "incomplete")
        self.assertEqual(rank_row(bad, "step-41", "r-cn", k=5), [])
        # 完整无冲突的 r-th 仍可独立复核（但无训练更新，因为步未提交）
        self.assertEqual(result.rows["r-th"].status, "ready")

    def test_event_for_unknown_range_conflicts_step(self):
        bad = copy.deepcopy(self.bundle)
        bad["steps"][0]["events"].append(
            {"op": "deliver", "row": "r-cn", "first": 99}
        )
        result = process_step(bad, "step-41", k=5)
        self.assertFalse(result.committed)

    def test_unknown_catalog_row_is_invalid(self):
        bad = copy.deepcopy(self.bundle)
        bad["steps"][0]["rows"][0]["catalog"] = "spring"
        result = process_step(bad, "step-41", k=5)
        self.assertEqual(result.rows["r-cn"].status, "invalid")
        self.assertFalse(result.committed)

    def test_header_range_gap_rejected(self):
        bad = copy.deepcopy(self.bundle)
        row = bad["steps"][0]["rows"][0]
        row["chunks"][0]["first"] = 5  # 与 first=0 的块出现缺口/重叠
        with self.assertRaises(BundleError):
            process_step(bad, "step-41", k=5)

    def test_non_finite_active_logit_rejected(self):
        bad = copy.deepcopy(self.bundle)
        bad["steps"][0]["rows"][0]["chunks"][0]["logits"][0] = float("nan")
        with self.assertRaises(BundleError):
            process_step(bad, "step-41", k=5)

    def test_override_then_plain_redelivery_uses_registered_payload(self):
        # 覆盖收取后又来一次无覆盖重发：与登记载荷一致即视为重复，不冲突
        result = process_step(self.bundle, "step-42", k=5)
        self.assertTrue(result.committed)
        self.assertEqual(result.rows["r-jp"].status, "ready")


if __name__ == "__main__":
    unittest.main()
