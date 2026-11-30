"""目录解释与交换包静态校验测试。"""

import json
import unittest
from pathlib import Path

from intent_ops import CatalogView, parse_bundle
from intent_ops.catalog import CatalogError
from intent_ops.engine import BundleError

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.views, self.parameter_ids, self.limits = parse_bundle(self.bundle)

    def test_parse_returns_two_versions(self):
        self.assertEqual(set(self.views), {"autumn", "winter"})
        for view in self.views.values():
            self.assertEqual(len(view.column_intent), len(self.parameter_ids))

    def test_utf8_byte_order_is_intent_index_order(self):
        for view in self.views.values():
            encoded = [n.encode("utf-8") for n in view.intent_names]
            self.assertEqual(encoded, sorted(encoded))

    def test_node_aliases_dedup_to_unique_columns(self):
        # old-trip -> {visit, book}，booking -> {book}：book 的列只算一次
        autumn = self.views["autumn"]
        merged = autumn.resolve_targets(["old-trip", "booking"])
        only_legacy = autumn.resolve_targets(["old-trip"])
        booking = autumn.resolve_targets(["booking"])
        self.assertEqual(
            merged.columns, only_legacy.columns | booking.columns
        )
        self.assertEqual(len(merged.columns), len(set(merged.columns)))
        # 目标意图同样去重
        self.assertEqual(sorted(merged.intents), ["book", "visit"])

    def test_unknown_node_rejected(self):
        with self.assertRaises(CatalogError):
            self.views["winter"].resolve_targets(["void"])

    def test_column_has_single_intent_owner(self):
        for version, raw in self.bundle["catalogs"].items():
            view = self.views[version]
            for col in range(len(self.parameter_ids)):
                owner = view.intent_names[view.column_intent[col]]
                self.assertIn(col, raw["intents"][owner])

    def test_catalogs_same_intent_name_but_different_columns(self):
        # 同名意图在两个目录里的内部列不同——参数身份不会因此混淆
        self.assertNotEqual(
            self.views["autumn"].intent_columns[self.views["autumn"].intent_index["visit"]],
            self.views["winter"].intent_columns[self.views["winter"].intent_index["visit"]],
        )

    def test_bundle_rejects_duplicate_parameter_ids(self):
        bad = json.loads(json.dumps(self.bundle))
        bad["parameter_ids"][1] = bad["parameter_ids"][0]
        with self.assertRaises(BundleError):
            parse_bundle(bad)

    def test_catalog_rejects_column_in_two_intents(self):
        bad = json.loads(json.dumps(self.bundle))
        bad["catalogs"]["autumn"]["intents"]["cancel"].append(0)
        with self.assertRaises(CatalogError):
            CatalogView.build("autumn", bad["catalogs"]["autumn"], bad["parameter_ids"])


if __name__ == "__main__":
    unittest.main()
