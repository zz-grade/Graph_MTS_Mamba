"""CPU checks for the TRAIN-only selector and the frozen reference table."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from .readout import Centers, fit_pair, fit_single


class SelectorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.a, self.b = rng.normal(size=(2, 67, 12))
        self.ids = np.arange(len(self.a))

    def fit(self, a, b, ids=None):
        return fit_pair(a, b, ids21=self.ids, ids46=self.ids if ids is None else ids, k=4)

    def test_reject_unpaired_inputs(self):
        with self.assertRaises(ValueError):
            self.fit(self.a, self.b, self.ids[::-1])
        with self.assertRaises(ValueError):
            self.fit(self.a, self.b[:-1])
        with self.assertRaises(ValueError):
            fit_pair(self.a, self.b, ids21=self.ids * 0, ids46=self.ids * 0, k=4)

    def test_equal_views(self):
        c, diag = self.fit(self.a, self.a)
        self.assertEqual(diag["start"], "21")
        np.testing.assert_array_equal(c.predict(self.a), fit_single(self.a, 4).predict(self.a))

    def test_original_partition_and_46_only_deployment(self):
        # Independently reconstruct both initial partitions and the two Lloyd stages.
        with threadpool_limits(limits=1):
            for a, b in [(self.a, self.b), (self.b, self.a)]:
                x, y = [normalize(StandardScaler().fit_transform(v)) for v in (a, b)]
                z = np.column_stack((x, y)) / np.sqrt(2.0)

                def lloyd(v, labels=None):
                    init = (
                        "k-means++"
                        if labels is None
                        else np.array([v[labels == i].mean(0) for i in range(4)])
                    )
                    return KMeans(
                        4,
                        algorithm="lloyd",
                        random_state=2021,
                        init=init,
                        n_init=50 if labels is None else 1,
                    ).fit(v)

                original = [lloyd(v).labels_ for v in (x, y)]
                objectives = [lloyd(z, labels).inertia_ for labels in original]
                win = int(np.argmin(objectives))
                expected = lloyd(y, original[win])
                fitted, diag = self.fit(a, b)
                self.assertEqual(diag["start"], ("21", "46")[win])
                np.testing.assert_allclose(fitted.centers, expected.cluster_centers_, atol=1e-12)
                with TemporaryDirectory() as d:
                    path = Path(d) / "centers.npz"
                    fitted.save(path)
                    restored = Centers.load(path)
                    np.testing.assert_array_equal(restored.predict(b), expected.predict(y))
                    np.testing.assert_array_equal(restored.predict(b[:1]), expected.predict(y[:1]))

    def test_reference(self):
        with Path(__file__).with_name("reference.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({(r["dataset"], r["backbone"]) for r in rows}), 30)
        self.assertEqual(sum(int(r["n"]) for r in rows), 4720)
        self.assertEqual(sum(r["start"] == "21" for r in rows), 20)
        for r in rows:
            self.assertEqual(
                r["start"],
                "21" if float(r["train_inertia_21"]) <= float(r["train_inertia_46"]) else "46",
            )
        a = np.array([float(r["selected46_ari"]) for r in rows])
        b = np.array([float(r["pure_ari"]) for r in rows])
        self.assertAlmostEqual(a.mean(), 0.286032, places=6)
        self.assertAlmostEqual(b.mean(), 0.257239, places=6)
        self.assertEqual((sum(a - b > 1e-10), sum(b - a > 1e-10)), (18, 8))


if __name__ == "__main__":
    unittest.main()
