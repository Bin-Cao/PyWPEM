"""Analytical & cross-validated unit tests for benchmarks.wpem_diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.wpem_diagnostics import (  # noqa: E402
    CU_KA1_ANGSTROM,
    bragg_consistency_report,
    bragg_two_theta,
    cell_volume,
    d_spacing_general,
    durbin_watson,
    fwhm_pseudo_voigt,
    parse_crystal_system_header,
    peak_admissibility_report,
    profile_diagnostics,
)

# Representative cells for all 7 crystal systems:
# (PyXplore system_id, name, (a, b, c, alpha, beta, gamma))
SEVEN_SYSTEMS = [
    (1, "cubic", (5.431, 5.431, 5.431, 90.0, 90.0, 90.0)),
    (2, "hexagonal", (3.250, 3.250, 5.207, 90.0, 90.0, 120.0)),
    (3, "tetragonal", (4.593, 4.593, 2.959, 90.0, 90.0, 90.0)),
    (4, "orthorhombic", (8.480, 5.398, 6.958, 90.0, 90.0, 90.0)),
    (5, "rhombohedral", (5.128, 5.128, 5.128, 55.28, 55.28, 55.28)),
    (6, "monoclinic", (5.680, 15.214, 6.530, 90.0, 118.48, 90.0)),
    (7, "triclinic", (6.120, 7.340, 8.210, 78.5, 83.2, 69.4)),
]


@pytest.mark.parametrize("sys_id,name,cell", SEVEN_SYSTEMS)
def test_d_spacing_matches_pyxplore_all_seven_crystal_systems(sys_id, name, cell):
    """Exact metric-tensor d_hkl agrees with PyXplore BraggLawDerivation across all 7 systems."""
    from PyXplore.EMBraggOpt.BraggLawDerivation import BraggLawDerivation

    hkls = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [2, 1, 3]], dtype=float)
    ours = d_spacing_general(hkls, cell)
    ref_list, _, _ = BraggLawDerivation().get_d_space(
        sys_id, hkls[:, 0], hkls[:, 1], hkls[:, 2], *cell
    )
    assert np.allclose(ours, np.asarray(ref_list, dtype=float), rtol=1e-11, atol=1e-12), name


def test_cell_volume_matches_pyxplore_and_rejects_invalid_cells():
    from PyXplore._diffraction import cell_volume as pyx_vol

    for _, _, cell in SEVEN_SYSTEMS:
        assert math.isclose(cell_volume(cell), pyx_vol(cell), rel_tol=1e-12)

    with pytest.raises(ValueError):
        cell_volume((0.0, 5.0, 5.0, 90.0, 90.0, 90.0))
    with pytest.raises(ValueError):
        cell_volume((5.0, 5.0, 5.0, 120.0, 120.0, 130.0))  # violates spherical triangle inequality


def test_bragg_two_theta_inverse_relation():
    cell = (9.41, 9.41, 9.41, 90.0, 90.0, 90.0)
    hkl = (2, 2, 2)
    d = d_spacing_general(hkl, cell)
    two_theta = bragg_two_theta(hkl, cell, wavelength=CU_KA1_ANGSTROM)
    # 2 d sin(theta) == lambda
    assert math.isclose(2.0 * d * math.sin(math.radians(two_theta / 2.0)), CU_KA1_ANGSTROM, rel_tol=1e-12)


def test_profile_diagnostics_matches_pyxplore_metrics():
    from PyXplore._profile_metrics import calculate_xrd_factors

    rng = np.random.default_rng(42)
    two_theta = np.linspace(15.0, 75.0, 1201)
    y_calc = 120.0 + 4000.0 * np.exp(-0.5 * ((two_theta - 32.9) / 0.15) ** 2)
    y_obs = y_calc + rng.normal(0.0, 12.0, size=two_theta.size)

    diag = profile_diagnostics(two_theta, y_obs, y_calc, n_parameters=24, n_phases=1)
    rp_ref, rwp_ref, rexp_ref, chi2_ref = calculate_xrd_factors(
        y_calc, y_obs, n_parameters=24, n_phases=1
    )

    assert math.isclose(diag.rp, rp_ref, rel_tol=1e-11)
    assert math.isclose(diag.rwp, rwp_ref, rel_tol=1e-11)
    assert math.isclose(diag.rexp, rexp_ref, rel_tol=1e-11)
    assert math.isclose(diag.chi2, chi2_ref, rel_tol=1e-11)
    assert math.isclose(diag.gof, math.sqrt(chi2_ref), rel_tol=1e-11)
    # Uncorrelated white-noise residuals yield Durbin-Watson close to 2.0
    assert 1.8 < diag.durbin_watson < 2.2
    assert 1.8 < diag.weighted_durbin_watson < 2.2


def test_durbin_watson_analytical_limits():
    # Constant residual -> diff = 0 -> d = 0.0 (maximal positive autocorrelation)
    assert durbin_watson(np.ones(200)) == pytest.approx(0.0, abs=1e-12)
    # Alternating +1, -1 -> maximal negative autocorrelation -> d -> 4.0
    alt = np.where(np.arange(200) % 2 == 0, 1.0, -1.0)
    assert durbin_watson(alt) == pytest.approx(4.0 * 199 / 200, rel=1e-12)
    # Zero residual vector -> nan
    assert math.isnan(durbin_watson(np.zeros(20)))


def test_fwhm_pseudo_voigt_pure_gaussian_and_lorentzian_limits():
    # Pure Lorentzian (sigma2 = 0): FWHM = 2 * gamma
    assert fwhm_pseudo_voigt(0.15, 0.0) == pytest.approx(0.30, rel=1e-12)
    # Pure Gaussian (gamma = 0): FWHM = 2 * sqrt(2 ln 2 * sigma2)
    sigma2 = 0.04
    expected_g = 2.0 * math.sqrt(2.0 * math.log(2.0) * sigma2)
    assert fwhm_pseudo_voigt(0.0, sigma2) == pytest.approx(expected_g, rel=1e-12)


def test_peak_admissibility_and_bragg_consistency_detect_violations(tmp_path):
    csv_path = tmp_path / "CrystalSystem0_WPEMout_test.csv"
    cell = (9.41, 9.41, 9.41, 90.0, 90.0, 90.0)
    mu_222 = bragg_two_theta((2, 2, 2), cell, CU_KA1_ANGSTROM)
    mu_400 = bragg_two_theta((4, 0, 0), cell, CU_KA1_ANGSTROM)
    csv_path.write_text(
        "code,H,K,L,Mult,wi,Ai,mu_i,intensity,L_gamma_i,G_sigma2_i,"
        "a=9.410000,b=9.410000,c=9.410000,alpha=90.000000,beta=90.000000,gamma=90.000000\n"
        f"0,2,2,2,8,100.0,0.5,{mu_222:.6f},5000.0,0.05,0.004\n"
        f"0,4,0,0,6,-5.0,1.2,{mu_400 + 0.02:.6f},1200.0,0.0,0.004\n",
        encoding="utf-8",
    )

    parsed = parse_crystal_system_header(csv_path.read_text(encoding="utf-8").splitlines()[0].split(","))
    assert parsed == cell

    br = bragg_consistency_report(csv_path)
    assert br.n_matched == 2
    assert br.max_abs_delta_two_theta_deg == pytest.approx(0.02, abs=1e-5)

    pk = peak_admissibility_report(csv_path)
    assert not pk.is_physically_admissible
    assert pk.n_negative_weights == 1
    assert pk.n_invalid_mixing_fraction == 1
    assert pk.n_nonpositive_lorentz_gamma == 1
