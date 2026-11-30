"""排序合并、TopK 截断与 UTF-8 字节序破同分测试。"""

import copy
import json
import unittest
from pathlib import Path

from intent_ops import process_step, rank_row

ROOT = Path(__file__).resolve().parents[1]


def load_bundle():
    return json.loads((ROOT / "inputs" / "exchange.json").read_text(encoding="utf-8"))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()

    def test_ranking_merges_intents_before_cut(self):
        # r-cn 每个意图由多个内部列组成，排序结果必须只有三个稳定意图
        result = process_step(self.bundle, "step-41", k=2)
        names = [n for n, _ in result.rows["r-cn"].ranking]
        self.assertEqual(len(names), 2)  # K 作用在合并后的意图上
        self.assertEqual(len(set(names)), 2)
        full = process_step(self.bundle, "step-41", k=10)
        full_names = [n for n, _ in full.rows["r-cn"].ranking]
        self.assertEqual(names, full_names[:2])

    def test_tie_break_uses_utf8_identity_order(self):
        # r-jp 覆盖后 cancel 与 book 概率接近：次序仍由概率决定，cancel 在前
        result = process_step(self.bundle, "step-42", k=10)
        ranking = result.rows["r-jp"].ranking
        self.assertEqual([n for n, _ in ranking[:2]], ["cancel", "book"])

        # 构造严格等分：所有活动列同分时，意图概率相等，按 UTF-8 字节序排列
        import copy

        tied = copy.deepcopy(self.bundle)
        row = next(r for r in tied["steps"][1]["rows"] if r["id"] == "r-jp")
        for chunk in row["chunks"]:
            chunk["logits"] = [0.0] * len(chunk["logits"])
        tied["steps"][1]["events"] = [
            {"op": "deliver", "row": "r-jp", "first": 0},
            {"op": "deliver", "row": "r-jp", "first": 4},
        ]
        tied_result = process_step(tied, "step-42", k=10)
        tied_ranking = tied_result.rows["r-jp"].ranking
        masses = [p for _, p in tied_ranking]
        self.assertTrue(all(abs(p - masses[0]) < 1e-12 for p in masses[:2]))
        self.assertEqual(
            [n for n, _ in tied_ranking],
            sorted((n for n, _ in tied_ranking), key=lambda n: n.encode("utf-8")),
        )
        self.assertEqual([n for n, _ in tied_ranking], ["book", "cancel", "visit"])

    def test_non_ascii_utf8_tie_break(self):
        from intent_ops.catalog import CatalogView

        catalog = {
            "intents": {
                "游览": [0, 1],
                "预订": [2, 3],
                "取消": [4, 5],
            },
            "nodes": {"n": ["游览", "预订", "取消"]},
        }
        view = CatalogView.build("zh", catalog, ["p0", "p1", "p2", "p3", "p4", "p5"])
        # UTF-8: 取(0xE5 8F 96)、 预(0xE9 A2 84)、游(0xE6 B8 B8)
        self.assertEqual(
            view.intent_names,
            tuple(sorted(view.intent_names, key=lambda n: n.encode("utf-8"))),
        )
        self.assertEqual(view.intent_names[0], "取消")

    def test_rank_row_empty_for_blocked_and_unknown(self):
        self.assertEqual(rank_row(self.bundle, "step-41", "missing-row"), [])
        bad = copy.deepcopy(self.bundle)
        bad["steps"][0]["events"] = [
            e for e in bad["steps"][0]["events"]
            if not (e["row"] == "r-cn" and e["first"] == 4)
        ]
        self.assertEqual(rank_row(bad, "step-41", "r-cn"), [])

    def test_no_available_response_returns_empty_ranking(self):
        bad = copy.deepcopy(self.bundle)
        row = bad["steps"][0]["rows"][1]  # r-th
        for chunk in row["chunks"]:
            chunk["active"] = [False] * len(chunk["active"])
        result = process_step(bad, "step-41", k=5)
        self.assertEqual(result.rows["r-th"].ranking, [])
        self.assertTrue(result.rows["r-th"].excluded)


if __name__ == "__main__":
    unittest.main()
