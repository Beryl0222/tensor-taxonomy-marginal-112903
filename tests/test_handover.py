"""交接审计视图测试。"""

import json
import math
import unittest
from pathlib import Path

from intent_ops import process_step
from intent_ops.handover import catalog_crosscheck, row_handover, step_handover

ROOT = Path(__file__).resolve().parents[1]


class HandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))
        cls.result = process_step(cls.bundle, "step-41", k=5)

    def test_row_handover_carries_exclusion_scope_and_shared_columns(self):
        record = row_handover(self.result.rows["r-cn"])
        self.assertFalse(record["excluded"])
        self.assertEqual(list(record["interpretation_scope"]), list(range(8)))
        self.assertEqual(
            list(record["shared_parameter_ids"]), self.bundle["parameter_ids"]
        )
        # 每个参与归一化的内部列都有且仅有一个稳定意图响应归属
        ownership = {col: intent for col, intent in record["column_ownership"]}
        self.assertEqual(sorted(ownership), list(range(8)))
        autumn = self.bundle["catalogs"]["autumn"]["intents"]
        for col, intent in ownership.items():
            self.assertIn(col, autumn[intent])
        # 去重目标列：old-trip 与 booking 重叠的 book 列只出现一次
        self.assertEqual(
            len(record["target_columns"]), len(set(record["target_columns"]))
        )
        self.assertEqual(
            set(record["target_intents"]), {"visit", "book"}
        )

    def test_excluded_row_still_auditable_when_catalog_valid(self):
        record = row_handover(self.result.rows["r-th"])
        self.assertTrue(record["excluded"])
        self.assertIsNotNone(record["exclude_reason"])
        self.assertFalse(record["participates"])
        # 目录合法且输入完整：复核排序仍在
        self.assertTrue(record["ranking"])
        self.assertTrue(
            math.isclose(sum(item["probability"] for item in record["ranking"]), 1.0)
        )

    def test_step_handover_lists_parameter_identity_updates(self):
        view = step_handover(self.result)
        self.assertTrue(view["committed"])
        self.assertEqual(view["participating_rows"], ["r-cn"])
        self.assertEqual(
            sorted(view["updated_parameter_ids"]),
            sorted(self.result.parameter_gradient),
        )
        for shard in view["gradient_shards"]:
            self.assertEqual(len(shard["digest"]), 64)
            self.assertEqual(len(shard["parameter_ids"]), shard["length"])

    def test_catalog_crosscheck_uses_row_catalog_version(self):
        rows = {item["row_id"]: item for item in catalog_crosscheck(self.result)}
        self.assertEqual(rows["r-cn"]["catalog_version"], "autumn")
        self.assertEqual(rows["r-th"]["catalog_version"], "winter")
        # 同一意图名在两个版本下各自解释，不跨版本合并
        self.assertIn("visit", [r["intent"] for r in rows["r-cn"]["ranking"]])
        self.assertNotIn("visit", [r["intent"] for r in rows["r-th"]["ranking"]])


if __name__ == "__main__":
    unittest.main()
