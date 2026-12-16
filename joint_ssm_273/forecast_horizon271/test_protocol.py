"""Offline checks. Synthetic metrics are built under TemporaryDirectory only."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import protocol as p
import queue271 as q
import report
import sync_progress as progress


def example(c, split, value):
    size = c.spec()["counts"][split] * c.spec()["variables"]
    ends = p.cuts(c.h)
    return dict(count=size*c.h, mse=value, mae=value**.5, bands={
        str(hi): dict(mse=value, mae=value**.5, count=size*(hi-lo))
        for lo, hi in zip([0]+ends, ends)})


def fixture(c, split, win):
    # Deliberately attractive paper96. It must never enter the selector.
    return {arm: example(c, split, v)
            for arm, v in zip(p.ARMS, [1., .99, .93 if win or c.panel == "paper96" else 1.1])}


def val_example(c, win):
    arms = {}
    for a, scores in fixture(c, 1, win).items():
        arms[a] = dict(sha="fake-"+a, epochs=11, epoch=1, val=scores, test=None,
                       parent_sha="fake-pure", branch_init="a", frozen_hash="b",
                       entry_audit=dict(zero_read_exact=True, tail_replay_exact=True,
                                        initial_graph_read_gradient=.1))
    return dict(spec=c.spec(), code=p.code_id(), native_init="n", base_init="n",
                epoch1_ids="x", arms=arms)


class Design(unittest.TestCase):
    def test_plan(self):
        p.check_parent()
        cases = p.discovery()
        self.assertEqual(len(set(cases)), 100)
        self.assertEqual(len(p.followup(24)), 40)
        self.assertEqual(len(p.followup(96)), 20)
        self.assertFalse(p.followup(None))
        with (p.HERE/"screen.csv").open(encoding="utf-8") as stream:
            self.assertEqual([r["case"] for r in csv.DictReader(stream)], [c.key for c in cases])
        self.assertEqual(cases[0].spec()["counts"], [7825, 2161, 2161])
        self.assertEqual(cases[-1].spec()["counts"], [8449, 2785, 2785])

    def test_no_candidate_and_duplicates(self):
        rows = [p.paired(c, fixture(c, 1, False)) for c in p.discovery()]
        self.assertIsNone(p.decide(rows)["chosen"])
        with self.assertRaises(ValueError):
            p.decide(rows[1:])
        with self.assertRaises(ValueError):
            p.decide(rows + rows[:1])

    def test_no_pooled_win_or_memory_claim(self):
        # 720 improves one dataset; 336 wins on 2 cores in each. Only 12 and 24 qualify.
        rows = []
        for c in p.discovery():
            win = c.h in (12, 24) or (c.h == 720 and c.name == "ETTh1") or (
                c.h == 336 and c.core in p.CORES[:2])
            metrics = fixture(c, 1, win)
            metrics["instant"]["mse"] = .9
            rows.append(p.paired(c, metrics))
        r = p.decide(rows)
        self.assertEqual(r["whole_pass"], [12, 24])
        self.assertEqual(r["chosen"], 24)
        self.assertEqual(r["both_pass"], [])

    def test_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            c = p.discovery()[0]
            for mutation in ("badcount", "differentparent", "test_unsealed"):
                rec = val_example(c, True)
                m = rec["arms"]["memory"]
                if mutation == "badcount":
                    m["val"]["count"] -= 1
                if mutation == "differentparent":
                    m["parent_sha"] = "wrong"
                if mutation == "test_unsealed":
                    m["test"] = m["val"]
                p.save(c.path(out)/"val.json", rec)
                with self.assertRaises(ValueError):
                    p.validation(out, c)

    def test_weighted_prefix(self):
        c = p.Case("ETTh1", "lru", 6)
        s = example(c, 1, 1.)
        s["bands"]["6"]["mse"] = 3.
        self.assertAlmostEqual(report.prefixes(s)[6]["mse"], 16/6)
        with self.assertRaises(ValueError):
            p.validate_metrics(s, c, 1)

    def test_blind_lock_recovery_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for c in p.discovery():
                p.save(c.path(out)/"val.json", val_example(c, c.h in (6, 48)))
            lock = p.decision_lock(out)
            self.assertEqual(lock["chosen"], 48)
            with self.assertRaises(FileNotFoundError):
                p.test_lock(out, lock)
            for c in p.followup(48):
                p.save(c.path(out)/"val.json", val_example(c, True))
            cases = p.test_lock(out, lock)
            for c in cases:
                rec = p.validation(out, c)
                p.check_lock(out, c, rec)
                # TEST would prefer 720. It must have no influence on selection.
                p.save(c.path(out)/"test.json", dict(val_sha256=p.digest(rec),
                                                    scores=fixture(c, 2, c.h == 720)))
            report.write_reports(out, cases, lock)
            self.assertEqual(p.decision_lock(out)["chosen"], 48)
            self.assertIn("48", (out/"summary/report.md").read_text(encoding="utf-8"))
            self.assertTrue(q.done("test", cases[0], out))
            p.save(out/"run.json", dict(code=p.code_id(), commit="example"))
            body = progress.progress(out, "h271-test")
            self.assertIn("140/140", body)
            doc = progress.merge("prior data\n", "h271-test", body)
            self.assertEqual(progress.merge(doc, "h271-test", body), doc)
            self.assertTrue(doc.startswith("prior data\n"))
            rec["native_init"] = "changed"
            with self.assertRaises(ValueError):
                p.check_lock(out, c, rec)

    def test_queues(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "1,3"}):
            self.assertEqual(q.devices("3,1"), ["3", "1"])
            for invalid in ("2", "3,3", "3,", "all"):
                with self.assertRaises(ValueError):
                    q.devices(invalid)

    def test_report_without_external_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for c in p.discovery():
                p.save(c.path(out)/"val.json", val_example(c, False))
            lock = p.decision_lock(out)
            self.assertIsNone(lock["chosen"])
            cases = p.test_lock(out, lock)
            for c in cases:
                rec = p.validation(out, c)
                p.save(c.path(out)/"test.json", dict(val_sha256=p.digest(rec),
                                                    scores=fixture(c, 2, True)))
            report.write_reports(out, cases, lock)
            self.assertIn("跨度为 无", (out/"summary/report.md").read_text(encoding="utf-8"))
            self.assertFalse((out/"summary/test_replication.csv").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch tensor layout check")
    def test_all_boundaries(self):
        import torch
        torch.set_num_threads(1)
        for name in p.DISCOVERY + p.FOLLOWUP:
            spec = p.Case(name, "lru", 96).spec()
            series = torch.arange(spec["borders"][-1])[:, None].expand(-1, spec["variables"])
            for h in p.HORIZONS:
                c = p.Case(name, "lru", h)
                blocks = p.windows(series, c)
                for i, block in enumerate(blocks):
                    lo = max(p.L, spec["borders"][i])
                    hi = spec["borders"][i+1]
                    self.assertEqual(block[0, 0, 0], lo-p.L)
                    self.assertEqual(block[0, p.L, 0], lo)
                    self.assertEqual(block[-1, -1, 0], hi-720+h-1)
                    self.assertEqual(len(block), hi-lo-720+1)
                    self.assertEqual(block[1, p.L, 0], lo+1)
                self.assertIsNone(p.windows(series[:spec["borders"][2]], c, (0, 1))[2])
            if name in p.DISCOVERY:
                paper = p.windows(series, p.Case(name, "lru", 96, "paper96"))
                self.assertEqual([b[-1, -1, 0].item()+1 for b in paper], spec["borders"][1:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
