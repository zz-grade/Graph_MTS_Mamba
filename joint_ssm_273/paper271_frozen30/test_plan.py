"""Offline tests. Synthetic receipts exist only in memory and never enter the ledger."""
import csv
from pathlib import Path
import unittest

import plan


def example(row):
    """A synthetic record for validator tests. The numbers are not measurements."""
    base = {k: row[k] for k in ("dataset", "core", "n", "seed", "members_sha", "base_config_sha256")}
    base.update(scope=plan.SCOPE, verified=True, resolution="test fixture",
                selection="author_double_test_patience10",
                pure={"n": row["n"], "correct": 0, "accuracy": 0.0},
                pure_sha=plan.digest(["test Pure", row]), arm="pure")
    for field in ("code_sha256", "config_sha256", "data_sha256", "init_sha256", "train_order_sha256"):
        base[field] = plan.digest(field)
    if row["groups"]:
        base.update(arm="no_feedback", dims=[16, 32, 128],
                    baseline="2"*64, pure_state="2"*64, final_frozen_state="2"*64,
                    graph_init_sha256="4"*64, zero_replay=True, common_order=True,
                    original271={"n": row["n"], "correct": 0, "accuracy": 0.0},
                    original_sha=plan.digest(["test 271", row]))
    return base


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.queue, cls.report = plan.build()
        cls.todo = [r for r in cls.records if r["status"] == "pending"]
        cls.error = next(r for r in cls.todo if r["snapshot_status"] == "回写数值核验失败")
        cls.empty = next(r for r in cls.todo if not r["groups"])

    def test_existing(self):
        self.assertEqual(len(self.records), 750)
        self.assertEqual(self.report["by_seed"][2021]["win_tie_loss"], [82, 49, 19])
        self.assertEqual(self.report["by_seed"][2021]["delta_pp"], 2.684574)
        self.assertEqual(len(self.queue), 24)
        self.assertEqual(sum(q["action"] == "audit_first" for q in self.queue), 3)
        self.assertNotIn("all_30", self.report)
        self.assertEqual(sum(r["original271"] is not None for r in self.records), 702)
        with Path(__file__).with_name("queue.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(list(csv.DictReader(f)), [{k: str(v) for k,v in q.items()} for q in self.queue])

    def test_complete_fixture(self):
        rows, pending, result = plan.build([example(r) for r in self.todo])
        self.assertFalse(pending)
        self.assertEqual(result["all_30"]["fallback"], 25)
        self.assertEqual(result["nonempty_29"]["positions"], 725)
        self.assertEqual(len(result["by_dataset"]), 30)
        self.assertTrue(all(r["original271"] is None for r in rows if r["dataset"] == "Libras"))

    def test_reject(self):
        for change in ({"arm": "interaction8"}, {"arm": "joint"}, {"resolution": ""},
                       {"final_frozen_state": "3"*64}, {"common_order": False}, {"zero_replay": False},
                       {"dims": [16,8,128]}, {"verified": False}, {"n": 1}, {"selection": "best"},
                       {"members_sha": "e"*64}, {"base_config_sha256": "e"*64},
                       {"original271":{"n":263,"correct":264,"accuracy":264/263}}):
            with self.subTest(fields=change), self.assertRaises(ValueError):
                plan.receipt(dict(self.error), {**example(self.error), **change})
        with self.assertRaises(ValueError):
            plan.receipt(dict(self.empty), {**example(self.empty), "arm":"no_feedback"})
        with self.assertRaises(ValueError):
            plan.receipt(dict(self.empty), {**example(self.empty), "original271":{"correct":0}})

    def test_duplicate(self):
        rec = example(self.error)
        with self.assertRaises(ValueError):
            plan.build([rec, rec])
        with self.assertRaises(ValueError):
            plan.build([example(next(r for r in self.records if r["status"] == "paired"))])

    def test_lane_stability(self):
        _, pending, result = plan.build([example(self.error)])
        self.assertEqual(pending, [j for j in self.queue if not
                                  all(j[k] == self.error[k] for k in ("dataset","seed","core"))])
        self.assertNotIn("all_30", result)

    def test_cross_seed_copy(self):
        obj = example(next(r for r in self.todo if r["core"] == "lru" and r["seed"] == 1))
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
            plan.build([obj, {**obj, "seed": 2}])
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
            copied = next(r["pure_sha"] for r in self.records if r["pure_sha"])
            plan.build([{**obj, "pure_sha": copied}])

    def test_scope(self):
        self.assertEqual({r["dataset"] for r in self.todo},
                         {"EthanolConcentration", "InsectWingbeat", "Libras"})
        self.assertFalse(any(r["seed"] == 2021 for r in self.todo))
        self.assertEqual(sum(1 for r in self.todo if not r["groups"]), 1)
        with self.assertRaises(ValueError):
            plan.summary(self.records)


if __name__ == "__main__":
    unittest.main()
