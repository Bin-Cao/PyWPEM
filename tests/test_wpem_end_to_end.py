"""End-to-end verification tests for PyXplore WPEM workflows on Tutorial datasets."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_benchmarks import run_live_mn2o3_benchmark  # noqa: E402


def test_live_mn2o3_end_to_end_refinement_and_iucr_diagnostics():
    """Run BackgroundFit -> CIFpreprocess -> XRDfit(plot=False) on Tutorial/class_2 Mn2O3."""
    result = run_live_mn2o3_benchmark(iter_max=5)
    metrics = result["wpem_metrics"]
    audit = result["iucr_audit"]
    profile = audit["profile"]
    final_cell = result["final_lattice"][0]

    # Cubic Mn2O3 symmetry & physical lattice constant near 9.41 A
    assert math.isclose(final_cell[0], final_cell[1], rel_tol=1e-6)
    assert math.isclose(final_cell[0], final_cell[2], rel_tol=1e-6)
    assert 9.35 <= final_cell[0] <= 9.47
    assert final_cell[3:] == [90.0, 90.0, 90.0]

    # Goodness-of-fit quality gates
    assert metrics["Rp"] < 3.0
    assert metrics["Rwp"] < 5.0
    assert metrics["Rsquare"] > 0.97

    # Independent audit of exported WPEMfittingProfile agrees with XRDfit return_metrics
    assert math.isclose(profile["rp"], metrics["Rp"], abs_tol=0.05)
    assert math.isclose(profile["rwp"], metrics["Rwp"], abs_tol=0.05)
    assert 0.0 < profile["durbin_watson"] < 4.0

    # Bragg-law consistency and physical admissibility of decomposed peaks
    assert len(audit["phases_bragg"]) == 1
    assert audit["phases_bragg"][0]["rms_delta_two_theta_deg"] < 0.05
    assert audit["phases_peaks"][0]["is_physically_admissible"] is True


def test_xrd_simulation_is_deterministic_on_pso_cif(tmp_path):
    """WPEM.XRDSimulation produces reproducible profiles with fixed seed on Tutorial PSO.cif."""
    from PyXplore import WPEM

    pso_cif = REPO_ROOT / "Tutorial" / "class_4_simulation" / "data" / "PSO.cif"
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    run1.mkdir()
    run2.mkdir()
    shutil.copy2(pso_cif, run1 / "PSO.cif")
    shutil.copy2(pso_cif, run2 / "PSO.cif")

    prev = os.getcwd()
    try:
        os.chdir(run1)
        WPEM.XRDSimulation(
            filepath="PSO.cif",
            two_theta_range=(15, 60, 0.05),
            seed=42,
            plot=False,
        )
        os.chdir(run2)
        WPEM.XRDSimulation(
            filepath="PSO.cif",
            two_theta_range=(15, 60, 0.05),
            seed=42,
            plot=False,
        )
    finally:
        os.chdir(prev)

    csvs1 = sorted(run1.rglob("*.csv"))
    csvs2 = sorted(run2.rglob("*.csv"))
    assert csvs1 and len(csvs1) == len(csvs2)
    for f1, f2 in zip(csvs1, csvs2):
        df1 = pd.read_csv(f1)
        df2 = pd.read_csv(f2)
        assert list(df1.columns) == list(df2.columns)
        for col in df1.columns:
            if pd.api.types.is_numeric_dtype(df1[col]):
                assert np.allclose(df1[col].to_numpy(float), df2[col].to_numpy(float), equal_nan=True)
