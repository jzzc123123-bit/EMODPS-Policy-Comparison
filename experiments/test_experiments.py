"""Integration tests. Run from a compiled source checkout with the pinned dependencies."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from eps_engine import run
from lake_problem import model as lake
from susquehanna import model as water
from run import plan, resume_path
from runtime_helpers import CONTROL, FAMILIES
from dps_policylib import hard_schedule


class Reproduction(unittest.TestCase):
    def test_tasks(self):
        counts = {"main": 300, "radius": 50, "all": 350}
        for suite, count in counts.items():
            args = argparse.Namespace(case=None, inputs=None, seed=None, smoke=False, suite=suite)
            tasks = list(plan(args, FAMILIES, CONTROL))
            self.assertEqual(len(tasks), count)
            self.assertEqual(len(set(tasks)), count)
            args.smoke = True
            self.assertEqual(len(list(plan(args, FAMILIES, CONTROL))), count // 10)

    def test_endpoints(self):
        for name, cls, module, dims, seed in [
                ("lake", lake.Lake, lake, (1, 5), 10),
                ("reservoir", water.Reservoir, water, (2, 6, 12), 110)]:
            for nfe, hard, tau in module.HARD:
                self.assertEqual(hard_schedule(name, nfe), (hard, tau))
            for d in dims:
                for family in FAMILIES + (CONTROL,):
                    with self.subTest(name=name, d=d, family=family):
                        case = cls(d, family, seed)
                        np.random.seed(seed)
                        x = case.initial(3)
                        np.testing.assert_array_equal(x, case.policy.sample(3, seed))
                        original = x.copy()
                        f = case.train(x, family.endswith("hard"), 0.04)
                        np.testing.assert_array_equal(x, original)
                        self.assertTrue(np.isfinite(f).all())
                        self.assertEqual(f.shape, (3, len(case.signs)))

    def test_data_partition(self):
        a = lake.Lake(1, "Cubic_BSpline", 10)
        b = lake.Lake(5, "Wendland_C2", 10)
        c = lake.Lake(5, "Gaussian_RBF", 20)
        self.assertEqual(a.flows.shape, (100, 100))
        self.assertEqual(a.test_flows.shape, (1000, 100))
        np.testing.assert_array_equal(a.flows, b.flows)
        self.assertFalse(np.array_equal(a.flows, c.flows))
        np.testing.assert_array_equal(a.test_flows, c.test_flows)
        for d in (1, 5):
            for seed in range(10, 101, 10):
                generated = lake.generate_inflows(100, seed=1000 + seed)
                for family in FAMILIES + (CONTROL,):
                    flows, test = lake.frozen_inflows(f"d{d:02d}_{family}_s{seed:03d}")
                    np.testing.assert_allclose(flows, generated, rtol=1e-13, atol=0)
                    np.testing.assert_array_equal(test, a.test_flows)
        np.testing.assert_allclose(a.test_flows, lake.generate_inflows(1000, seed=99999), rtol=1e-13, atol=0)
        data, stencil = water.load_assets()
        self.assertEqual(stencil.shape, (131072, 6))
        self.assertEqual(len(data["inflow_co_hist"]), 67 * 365)
        self.assertEqual(water.Reservoir(12, "Cubic_BSpline", 110).extra.shape, (2190, 6))

    def test_restart_and_csv(self):
        case = lake.Lake(5, "Sparse_SGPWA_hard", 10)
        phases = ((100, False, 0.04), (200, False, 0.015), (300, True, 0.015))
        with TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "full", Path(tmp) / "split"
            def run_to(out, nfe, resume=None):
                args = argparse.Namespace(profile="test", output=out, target_nfe=nfe, resume=resume)
                return run(case, args, phases)
            direct = run_to(first, 1000)
            middle = run_to(second, 200)
            checkpoint = second / "checkpoints" / case.key / middle["checkpoint"]
            restarted = run_to(second, 1000, checkpoint)
            self.assertEqual(direct["hv_trace"], restarted["hv_trace"])
            self.assertEqual(direct["switches"], restarted["switches"])
            self.assertTrue(restarted["hard"])
            self.assertEqual(len(restarted["switches"]), 3)
            self.assertTrue(resume_path(second, case, 1000, "test")[0])
            file = Path("archives") / f"{case.key}_final.npz"
            with np.load(first / file) as ref, np.load(second / file) as obs:
                for k in ref.files:
                    np.testing.assert_array_equal(ref[k], obs[k])
                for suffix, key in [("variables", "epsilon_x"), ("solution", "epsilon_f"), ("test", "oos_objs")]:
                    csv = second / "csv" / "B05" / case.family / f"10_{suffix}.csv"
                    rows = np.loadtxt(csv, skiprows=1, delimiter=",", ndmin=2)
                    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
                    np.testing.assert_array_equal(rows[:, 1:], obs[key])
            with self.assertRaises(FileExistsError):
                run_to(second, 1000)
            csv.write_text("damaged", encoding="utf-8")
            with self.assertRaises(ValueError):
                resume_path(second, case, 1000, "test")


if __name__ == "__main__":
    unittest.main()
