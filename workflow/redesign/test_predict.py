"""Check both layers against the MAP2 example with only the released files."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


class ReleaseTest(unittest.TestCase):
    def test_map2(self):
        script = Path(__file__).with_name("predict.py")
        result = json.loads(subprocess.check_output([sys.executable, str(script), "--example"]))
        self.assertEqual(result["model"], "ECASP")
        self.assertAlmostEqual(result["sequence_score"], 0.874582, delta=2e-5)
        events = {e["event"]: e for e in result["events"]}
        self.assertEqual(set(events), {"DG", "DL"})
        self.assertEqual(events["DG"]["baseline"], "calibrated")
        loss = events["DL"]
        self.assertEqual(loss["baseline"], "observed")
        self.assertEqual(loss["pos_ref"], 209696350)
        self.assertEqual(len(loss["usage_ref"]), 15)
        self.assertAlmostEqual(loss["usage_ref"]["neuron"], 0.073482, delta=2e-6)
        self.assertAlmostEqual(loss["usage_alt"]["neuron"], 0.00002128, delta=2e-7)
        self.assertAlmostEqual(loss["signed_change"]["neuron"], 0.073461, delta=2e-6)


if __name__ == "__main__":
    unittest.main()
