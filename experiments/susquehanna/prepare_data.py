"""Prepare the exact subset of MUSEH2O data used for reservoir optimization and testing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

DATA = Path(__file__).resolve().parent / "data"
BUNDLE = DATA / "reservoir.npz"
EXPECTED = json.loads((DATA / "checksums.json").read_text(encoding="utf-8"))


def checked(key, array):
    array = np.ascontiguousarray(array, dtype="<f8")
    shape, digest = EXPECTED[key]
    if list(array.shape) != shape or hashlib.sha256(array).hexdigest() != digest:
        raise ValueError(f"{key}: shape or input checksum differs from the experiment")
    return array


def load_assets():
    with np.load(BUNDLE, allow_pickle=False) as z:
        bundle = {k: checked(k, z[k]) for k in EXPECTED if k != "sobol"}
    # Reuse the same 2^17 points in [0, 1.05)^6 for every archive so that
    # comparisons of hypervolume use a common sample.
    points = qmc.Sobol(d=6, scramble=True, seed=20261130).random_base2(17) * 1.05
    return bundle, checked("sobol", points)


def prepare(root):
    d99 = root / "susquehanna/data1999"
    hist_v = root / "susquehanna/data_historical/vectors"
    p_raw = np.loadtxt(d99 / "Pavg99.txt", dtype=np.float64)
    # The simulator repeats a 365-day schedule for prices, demands and
    # targets while the five historical series advance through the record.
    payload = {
        "lsv_co": np.ascontiguousarray(np.loadtxt(d99 / "lsv_rel_Conowingo.txt"), dtype=np.float64),
        "lsv_mr": np.ascontiguousarray(np.loadtxt(d99 / "lsv_rel_Muddy.txt"), dtype=np.float64),
        "turb_co": np.ascontiguousarray(np.loadtxt(d99 / "turbines_Conowingo2.txt"), dtype=np.float64),
        "tailw": np.ascontiguousarray(np.loadtxt(d99 / "tailwater.txt"), dtype=np.float64),
        "spillw": np.ascontiguousarray(np.loadtxt(d99 / "spillways_Conowingo.txt"), dtype=np.float64),
        "turb_mr": np.ascontiguousarray(np.loadtxt(d99 / "turbines_Muddy.txt"), dtype=np.float64),
        "prices": np.ascontiguousarray(p_raw.reshape(24, 365), dtype=np.float64),
        "min_flow": np.ascontiguousarray(np.loadtxt(d99 / "min_flow_req.txt", max_rows=365), dtype=np.float64),
        "h_ref_rec": np.ascontiguousarray(np.loadtxt(d99 / "h_rec99.txt", max_rows=365), dtype=np.float64),
        "w_atom": np.ascontiguousarray(np.loadtxt(d99 / "wAtomic.txt", max_rows=365), dtype=np.float64),
        "w_balt": np.ascontiguousarray(np.loadtxt(d99 / "wBaltimore.txt", max_rows=365), dtype=np.float64),
        "w_ches": np.ascontiguousarray(np.loadtxt(d99 / "wChester.txt", max_rows=365), dtype=np.float64),
        "inflow_co_hist": np.ascontiguousarray(np.loadtxt(hist_v / "MariettaFlows_history.txt"), dtype=np.float64),
        "inflow_lat_hist": np.ascontiguousarray(np.loadtxt(hist_v / "nLat_history.txt"), dtype=np.float64),
        "inflow_mr_hist": np.ascontiguousarray(np.loadtxt(hist_v / "nMR_history.txt"), dtype=np.float64),
        "evap_co_hist": np.ascontiguousarray(np.loadtxt(hist_v / "evapCO_history.txt"), dtype=np.float64),
        "evap_mr_hist": np.ascontiguousarray(np.loadtxt(hist_v / "evapMR_history.txt"), dtype=np.float64),
    }
    # Retain the training year and the next 66 years only.
    arrays = {k: checked(k, v[:67 * 365] if k.endswith("_hist") else v)
              for k, v in payload.items()}
    np.savez_compressed(BUNDLE, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="MUSEH2O root containing susquehanna/")
    args = parser.parse_args()
    if args.source:
        prepare(args.source)
    load_assets()
    print("Verified reservoir arrays and 6-dimensional Sobol points.")
