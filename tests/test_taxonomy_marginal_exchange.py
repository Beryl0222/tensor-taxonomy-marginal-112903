from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        catalogs = bundle["catalogs"]
        width = len(bundle["parameter_ids"])
        self.assertEqual(len(set(bundle["parameter_ids"])), width)
        for catalog in catalogs.values():
            self.assertEqual(sorted(sum(catalog["intents"].values(), [])), list(range(width)))
            self.assertTrue(all(group in catalog["intents"] for node in catalog["nodes"].values() for group in node))
        rows = bundle["steps"][0]["rows"]
        for row in rows:
            cols = [c["first"] + j for c in row["chunks"] for j in range(len(c["logits"]))]
            self.assertEqual(sorted(cols), list(range(width)))
            self.assertTrue(all(len(c["active"]) == len(c["logits"]) and all(np.isfinite(c["logits"])) for c in row["chunks"]))
        first, second = rows
        old, new = catalogs[first["catalog"]], catalogs[second["catalog"]]
        self.assertNotEqual(old["intents"]["visit"], new["intents"]["visit"])
        self.assertTrue(set(old["nodes"]["old-trip"]) & set(old["nodes"]["booking"]))
        live = {c["first"] + j for c in second["chunks"] for j, active in enumerate(c["active"]) if active}
        self.assertFalse(live & set(new["intents"]["visit"]))
        events = bundle["steps"][1]["events"]
        self.assertEqual((events[0]["row"], events[0]["first"]), (events[1]["row"], events[1]["first"]))
        self.assertNotEqual(bundle["steps"][1]["rows"][0]["chunks"][0]["logits"], events[1]["override_logits"])
        self.assertLess(bundle["large_recipe"]["workspace_cells"], bundle["large_recipe"]["columns"])
