"""Regression audit across all committed experimental CASES/ in PyWPEM."""

from __future__ import annotations

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.wpem_diagnostics import audit_all_cases  # noqa: E402


def test_all_committed_cases_pass_iucr_profile_and_bragg_audit():
    reports = audit_all_cases(REPO_ROOT / "CASES")
    case_names = {r.case_name for r in reports}

    # Verify core benchmark datasets are discovered and audited
    expected_core = {
        "PbSO4",
        "Mn-Ru2O3",
        "Tb2BaCoO5",
        "NCM/bare622",
        "NCM/bare811",
        "Ti-15Nb_three phase",
    }
    assert expected_core <= case_names, f"Missing core cases: {expected_core - case_names}"
    assert len(reports) >= 10

    for report in reports:
        p = report.profile
        assert p.n_points > 1000, report.case_name
        assert 0.0 < p.rp < 30.0, (report.case_name, p.rp)
        assert 0.0 < p.rwp < 40.0, (report.case_name, p.rwp)
        assert p.r_square > 0.70, (report.case_name, p.r_square)
        assert 0.0 < p.durbin_watson < 4.0, (report.case_name, p.durbin_watson)
        assert 0.0 < p.weighted_durbin_watson < 4.0, (report.case_name, p.weighted_durbin_watson)
        assert len(report.phases_bragg) >= 1, report.case_name
        for br in report.phases_bragg:
            assert br.cell_volume_a3 > 0.0
            assert br.n_matched > 0
            assert math.isfinite(br.rms_delta_two_theta_deg)
        for pk in report.phases_peaks:
            assert pk.n_peaks > 0
            assert pk.n_nonfinite_rows == 0
            assert pk.n_negative_weights == 0
            assert pk.n_invalid_mixing_fraction == 0
            assert pk.n_nonpositive_lorentz_gamma == 0
            assert pk.n_nonpositive_gauss_sigma2 == 0
            assert pk.is_physically_admissible
