"""IUCr crystallographic refinement diagnostics and admissibility checks for PyWPEM.

Implements publication-grade whole-pattern powder-diffraction diagnostics aligned with
IUCr Commission on Powder Diffraction guidelines (McCusker et al., 1999; Hill & Flack,
1987; Toby, 2006) and compatible with PyXplore / PyWPEM fitting outputs:

1. Whole-pattern profile goodness-of-fit and residual autocorrelation:
   - Rp (%), Rwp (%), Rexp (%), Chi2, GoF = sqrt(Chi2), and Rsquare (matching
     ``PyXplore._profile_metrics`` conventions).
   - Unweighted and Poisson-weighted Durbin-Watson d-statistics (Hill & Flack, 1987)
     for detecting systematic peak-shape / background / phase misfit.
   - Residual bias, RMS residual, normalized max residual, and 2-theta position of the
     largest absolute discrepancy.
2. Exact general triclinic reciprocal metric-tensor d-spacing and Bragg-law consistency:
   - Valid uniformly across all 7 crystal systems (cubic, hexagonal, tetragonal,
     orthorhombic, rhombohedral, monoclinic, triclinic).
   - Evaluates RMS |Delta 2-theta|, max |Delta 2-theta|, mean signed shift, and angular
     drift slope on ``CrystalSystem*_WPEMout_*.csv`` phase tables.
3. Pseudo-Voigt peak-parameter physical admissibility and FWHM summary:
   - Checks non-negative weights, valid Lorentzian/Gaussian mixing fractions, positive
     widths, and finite positions/intensities.
   - Computes Thompson-Cox-Hastings pseudo-Voigt FWHM per reflection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

CU_KA1_ANGSTROM = 1.540593
CU_KA2_ANGSTROM = 1.544414

_LATTICE_HEADER_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")
_LATTICE_KV_RE = re.compile(r"^\s*(a|b|c|alpha|beta|gamma)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")


@dataclass(frozen=True)
class ProfileDiagnostics:
    """Whole-pattern goodness-of-fit and residual diagnostics."""

    n_points: int
    two_theta_min: float
    two_theta_max: float
    rp: float
    rwp: float
    rexp: float
    chi2: float
    gof: float
    r_square: float
    durbin_watson: float
    weighted_durbin_watson: float
    mean_residual: float
    rms_residual: float
    max_abs_residual: float
    normalized_max_residual: float
    max_residual_two_theta: float


@dataclass(frozen=True)
class BraggConsistencyReport:
    """Bragg-law consistency diagnostics for one refined phase."""

    phase_index: int
    n_reflections: int
    n_matched: int
    lattice_constants: tuple[float, float, float, float, float, float]
    cell_volume_a3: float
    wavelengths: tuple[float, ...]
    mean_delta_two_theta_deg: float
    rms_delta_two_theta_deg: float
    max_abs_delta_two_theta_deg: float
    angular_drift_slope: float


@dataclass(frozen=True)
class PeakAdmissibilityReport:
    """Physical admissibility and FWHM summary for decomposed pseudo-Voigt peaks."""

    phase_index: int
    n_peaks: int
    n_negative_weights: int
    n_invalid_mixing_fraction: int
    n_nonpositive_lorentz_gamma: int
    n_nonpositive_gauss_sigma2: int
    n_nonfinite_rows: int
    median_fwhm_deg: float
    iqr_fwhm_deg: float

    @property
    def is_physically_admissible(self) -> bool:
        return (
            self.n_peaks > 0
            and self.n_negative_weights == 0
            and self.n_invalid_mixing_fraction == 0
            and self.n_nonpositive_lorentz_gamma == 0
            and self.n_nonpositive_gauss_sigma2 == 0
            and self.n_nonfinite_rows == 0
        )


@dataclass(frozen=True)
class CaseAuditReport:
    """Aggregated audit report for a PyWPEM refinement directory."""

    case_name: str
    profile_file: str
    profile: ProfileDiagnostics
    phases_bragg: tuple[BraggConsistencyReport, ...]
    phases_peaks: tuple[PeakAdmissibilityReport, ...]

    def to_dict(self) -> dict:
        return {
            "case_name": self.case_name,
            "profile_file": self.profile_file,
            "profile": asdict(self.profile),
            "phases_bragg": [asdict(p) for p in self.phases_bragg],
            "phases_peaks": [
                {**asdict(p), "is_physically_admissible": p.is_physically_admissible}
                for p in self.phases_peaks
            ],
        }


def cell_volume(cell: Sequence[float]) -> float:
    """Return unit-cell volume in A^3 from (a, b, c, alpha, beta, gamma)."""
    arr = np.asarray(cell, dtype=float).reshape(-1)
    if arr.size != 6 or not np.all(np.isfinite(arr)):
        raise ValueError("cell must contain 6 finite floats: (a, b, c, alpha, beta, gamma)")
    a, b, c, alpha, beta, gamma = arr
    if min(a, b, c, alpha, beta, gamma) <= 0 or max(alpha, beta, gamma) >= 180:
        raise ValueError(f"Invalid unit-cell dimensions or angles: {arr.tolist()}")
    ca, cb, cg = np.cos(np.deg2rad([alpha, beta, gamma]))
    det = 1.0 + 2.0 * ca * cb * cg - ca * ca - cb * cb - cg * cg
    if det <= 0:
        raise ValueError(f"Unit-cell metric tensor is not positive definite (det={det})")
    return float(a * b * c * np.sqrt(det))


def _reciprocal_metric_tensor(cell: Sequence[float]) -> np.ndarray:
    """Return the exact 3x3 reciprocal metric tensor G* = G^{-1} in A^{-2}."""
    cell_volume(cell)  # validates finite positive-definite cell
    a, b, c, alpha, beta, gamma = np.asarray(cell, dtype=float)
    ca, cb, cg = np.cos(np.deg2rad([alpha, beta, gamma]))
    g = np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ],
        dtype=float,
    )
    return np.linalg.inv(g)


def d_spacing_general(hkl: np.ndarray | Sequence[Sequence[float]], cell: Sequence[float]) -> np.ndarray:
    """Compute exact interplanar spacings d_hkl (in Angstrom) for any crystal system.

    Uses the general triclinic reciprocal metric tensor G* = G^{-1}:
        1 / d_hkl^2 = h^T G* h.
    This reduces identically to all 7 crystal-system formulas (cubic, hexagonal,
    tetragonal, orthorhombic, rhombohedral, monoclinic, triclinic).
    """
    hkl_arr = np.asarray(hkl, dtype=float)
    if hkl_arr.ndim == 1:
        if hkl_arr.size != 3:
            raise ValueError("Single HKL must have 3 elements (h, k, l)")
        hkl_2d = hkl_arr.reshape(1, 3)
        scalar = True
    elif hkl_arr.ndim == 2 and hkl_arr.shape[1] == 3:
        hkl_2d = hkl_arr
        scalar = False
    else:
        raise ValueError(f"hkl must have shape (3,) or (N, 3), got {hkl_arr.shape}")

    g_star = _reciprocal_metric_tensor(cell)
    inv_d2 = np.einsum("ni,ij,nj->n", hkl_2d, g_star, hkl_2d)
    if np.any(inv_d2 <= 0):
        raise ValueError("HKL=(0, 0, 0) or non-positive reciprocal vector norm encountered")
    d = 1.0 / np.sqrt(inv_d2)
    return float(d[0]) if scalar else d


def bragg_two_theta(
    hkl: np.ndarray | Sequence[Sequence[float]],
    cell: Sequence[float],
    wavelength: float = CU_KA1_ANGSTROM,
) -> np.ndarray:
    """Compute Bragg diffraction angles 2-theta (degrees) from HKL, cell, and wavelength."""
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be a positive finite number")
    d = d_spacing_general(hkl, cell)
    sin_theta = np.asarray(wavelength / (2.0 * np.asarray(d, dtype=float)), dtype=float)
    with np.errstate(invalid="ignore"):
        two_theta = np.where(
            (sin_theta > 0.0) & (sin_theta <= 1.0),
            2.0 * np.rad2deg(np.arcsin(np.clip(sin_theta, -1.0, 1.0))),
            np.nan,
        )
    return float(two_theta) if np.ndim(d) == 0 else two_theta


def durbin_watson(residuals: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Compute the Durbin-Watson d-statistic for residual serial autocorrelation.

    For residual vector e_i (or weighted residual z_i = sqrt(w_i) * e_i):
        d = sum_{i=2}^N (z_i - z_{i-1})^2 / sum_{i=1}^N z_i^2.

    Follows Hill & Flack (1987, J. Appl. Cryst. 20, 356-361). Values near 2.0 indicate
    uncorrelated residuals; values << 2.0 indicate positive serial autocorrelation
    (systematic peak-shape, background, or unmodeled-phase misfit).
    """
    r = np.asarray(residuals, dtype=float).reshape(-1)
    if r.size < 2 or not np.all(np.isfinite(r)):
        return float("nan")
    if weights is not None:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != r.size or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be non-negative, finite, and match residuals length")
        r = np.sqrt(w) * r
    denom = float(np.dot(r, r))
    if denom == 0.0:
        return float("nan")
    diff = np.diff(r)
    return float(np.dot(diff, diff) / denom)


def fwhm_pseudo_voigt(lorentz_gamma: np.ndarray | float, gauss_sigma2: np.ndarray | float) -> np.ndarray | float:
    """Compute pseudo-Voigt FWHM (degrees) via Thompson-Cox-Hastings (1987).

    In PyWPEM's parameterization:
      - Lorentzian HWHM is ``L_gamma_i`` -> FWHM_L = 2 * L_gamma_i
      - Gaussian variance is ``G_sigma2_i`` -> FWHM_G = 2 * sqrt(2 * ln(2) * G_sigma2_i)

    Thompson-Cox-Hastings fifth-order polynomial approximation:
      FWHM_V = (f_G^5 + 2.69269 f_G^4 f_L + 2.42843 f_G^3 f_L^2
                + 4.47163 f_G^2 f_L^3 + 0.07842 f_G f_L^4 + f_L^5)^(1/5).
    """
    scalar = np.ndim(lorentz_gamma) == 0 and np.ndim(gauss_sigma2) == 0
    g = np.asarray(lorentz_gamma, dtype=float)
    s2 = np.asarray(gauss_sigma2, dtype=float)
    f_l = 2.0 * np.maximum(g, 0.0)
    f_g = 2.0 * np.sqrt(2.0 * np.log(2.0) * np.maximum(s2, 0.0))
    poly = (
        f_g ** 5
        + 2.69269 * (f_g ** 4) * f_l
        + 2.42843 * (f_g ** 3) * (f_l ** 2)
        + 4.47163 * (f_g ** 2) * (f_l ** 3)
        + 0.07842 * f_g * (f_l ** 4)
        + f_l ** 5
    )
    out = np.power(poly, 0.2)
    return float(out) if scalar else out


def profile_diagnostics(
    two_theta: Sequence[float],
    observed: Sequence[float],
    calculated: Sequence[float],
    *,
    n_parameters: int = 0,
    n_phases: int = 1,
) -> ProfileDiagnostics:
    """Compute whole-pattern goodness-of-fit and Durbin-Watson residual diagnostics.

    Rp, Rwp, Rexp, and Chi2 follow the exact weighting and scaling convention of
    ``PyXplore._profile_metrics.calculate_xrd_factors``.
    """
    x = np.asarray(two_theta, dtype=float).reshape(-1)
    y_obs = np.asarray(observed, dtype=float).reshape(-1)
    y_calc = np.asarray(calculated, dtype=float).reshape(-1)

    if not (x.size == y_obs.size == y_calc.size):
        raise ValueError("two_theta, observed, and calculated must have identical length")
    if x.size == 0:
        raise ValueError("profile arrays must be non-empty")
    if n_parameters < 0:
        raise ValueError("n_parameters must be nonnegative")
    if n_phases < 1:
        raise ValueError("n_phases must be >= 1")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y_obs)) and np.all(np.isfinite(y_calc))):
        raise ValueError("profile arrays must contain only finite values")

    positive = y_obs > 0
    if not np.any(positive):
        raise ValueError("observed profile must contain at least one positive intensity")

    scale = float(np.max(np.abs(y_obs)))
    obs_s = y_obs / scale
    calc_s = y_calc / scale
    res_s = calc_s - obs_s

    rp = float(100.0 * np.sum(np.abs(res_s)) / np.sum(np.abs(obs_s)))

    min_pos_s = float(np.min(obs_s[positive]))
    sigma_s = np.sqrt(np.where(positive, obs_s, min_pos_s))
    norm = float(np.linalg.norm(obs_s / sigma_s))
    rwp = float(100.0 * np.linalg.norm(res_s / sigma_s) / norm)

    weighted_norm = norm * math.sqrt(scale)
    dof = x.size - int(n_parameters) / int(n_phases)
    if dof > 0 and np.isfinite(weighted_norm) and weighted_norm > 0:
        rexp = float(100.0 * math.sqrt(dof) / weighted_norm)
        chi2 = float((rwp / rexp) ** 2)
        gof = float(rwp / rexp)
    else:
        rexp = float("nan")
        chi2 = float("nan")
        gof = float("nan")

    raw_res = y_calc - y_obs
    ss_res = float(np.dot(raw_res, raw_res))
    centered = y_obs - float(np.mean(y_obs))
    ss_tot = float(np.dot(centered, centered))
    r_square = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # Sort along 2-theta before serial-correlation statistics
    order = np.argsort(x, kind="stable")
    res_sorted = raw_res[order]
    weights_sorted = 1.0 / np.where(positive[order], y_obs[order], float(np.min(y_obs[positive])))

    dw = durbin_watson(res_sorted)
    dw_w = durbin_watson(res_sorted, weights=weights_sorted)

    abs_res = np.abs(raw_res)
    max_idx = int(np.argmax(abs_res))
    max_abs = float(abs_res[max_idx])

    return ProfileDiagnostics(
        n_points=int(x.size),
        two_theta_min=float(np.min(x)),
        two_theta_max=float(np.max(x)),
        rp=rp,
        rwp=rwp,
        rexp=rexp,
        chi2=chi2,
        gof=gof,
        r_square=r_square,
        durbin_watson=dw,
        weighted_durbin_watson=dw_w,
        mean_residual=float(np.mean(raw_res)),
        rms_residual=float(np.sqrt(np.mean(raw_res ** 2))),
        max_abs_residual=max_abs,
        normalized_max_residual=float(max_abs / scale),
        max_residual_two_theta=float(x[max_idx]),
    )


def parse_crystal_system_header(columns: Iterable[str]) -> tuple[float, float, float, float, float, float]:
    """Extract (a, b, c, alpha, beta, gamma) encoded in a CrystalSystem*_WPEMout_*.csv header."""
    found: dict[str, float] = {}
    for col in columns:
        m = _LATTICE_KV_RE.match(str(col))
        if m:
            found[m.group(1)] = float(m.group(2))
    missing = [k for k in _LATTICE_HEADER_KEYS if k not in found]
    if missing:
        raise ValueError(f"Missing lattice parameters in WPEMout header: {missing}")
    return tuple(found[k] for k in _LATTICE_HEADER_KEYS)  # type: ignore[return-value]


def _read_wpemout_table(csv_path: Path) -> tuple[pd.DataFrame, tuple[float, float, float, float, float, float]]:
    """Read a CrystalSystem*_WPEMout_*.csv file safely despite trailing header metadata columns."""
    with csv_path.open("r", encoding="utf-8") as fh:
        header_line = fh.readline().strip()
    raw_cols = [c.strip() for c in header_line.split(",")]
    lattice = parse_crystal_system_header(raw_cols)
    data_cols = [c for c in raw_cols if not _LATTICE_KV_RE.match(c)]
    df = pd.read_csv(csv_path, skiprows=1, header=None, usecols=range(len(data_cols)))
    df.columns = data_cols
    return df, lattice


def bragg_consistency_report(
    wpemout_csv: Path,
    *,
    phase_index: int = 0,
    wavelengths: Sequence[float] = (CU_KA1_ANGSTROM, CU_KA2_ANGSTROM),
) -> BraggConsistencyReport:
    """Audit Bragg-law consistency between refined lattice constants and fitted peak centers mu_i."""
    df, lattice = _read_wpemout_table(Path(wpemout_csv))
    vol = cell_volume(lattice)
    hkl = df[["H", "K", "L"]].to_numpy(dtype=float)
    mu = df["mu_i"].to_numpy(dtype=float)

    wl_tuple = tuple(float(w) for w in wavelengths)
    if "code" in df.columns and len(wl_tuple) > 1:
        codes = df["code"].to_numpy(dtype=int)
        used_wl = np.array([wl_tuple[min(max(c, 0), len(wl_tuple) - 1)] for c in codes], dtype=float)
    else:
        used_wl = np.full(len(df), wl_tuple[0], dtype=float)

    d_vals = d_spacing_general(hkl, lattice)
    sin_theta = used_wl / (2.0 * d_vals)
    valid = np.isfinite(mu) & (sin_theta > 0.0) & (sin_theta <= 1.0)
    if not np.any(valid):
        return BraggConsistencyReport(
            phase_index=phase_index,
            n_reflections=len(df),
            n_matched=0,
            lattice_constants=lattice,
            cell_volume_a3=vol,
            wavelengths=wl_tuple,
            mean_delta_two_theta_deg=float("nan"),
            rms_delta_two_theta_deg=float("nan"),
            max_abs_delta_two_theta_deg=float("nan"),
            angular_drift_slope=float("nan"),
        )

    bragg_2th = 2.0 * np.rad2deg(np.arcsin(sin_theta[valid]))
    delta = mu[valid] - bragg_2th

    if delta.size >= 2 and np.std(bragg_2th) > 0:
        slope = float(np.polyfit(bragg_2th, delta, 1)[0])
    else:
        slope = 0.0

    return BraggConsistencyReport(
        phase_index=phase_index,
        n_reflections=len(df),
        n_matched=int(np.sum(valid)),
        lattice_constants=lattice,
        cell_volume_a3=vol,
        wavelengths=wl_tuple,
        mean_delta_two_theta_deg=float(np.mean(delta)),
        rms_delta_two_theta_deg=float(np.sqrt(np.mean(delta ** 2))),
        max_abs_delta_two_theta_deg=float(np.max(np.abs(delta))),
        angular_drift_slope=slope,
    )


def peak_admissibility_report(wpemout_csv: Path, *, phase_index: int = 0) -> PeakAdmissibilityReport:
    """Check physical admissibility and FWHM statistics on a CrystalSystem*_WPEMout_*.csv table."""
    df, _ = _read_wpemout_table(Path(wpemout_csv))
    wi = pd.to_numeric(df["wi"], errors="coerce").to_numpy(dtype=float)
    ai = pd.to_numeric(df["Ai"], errors="coerce").to_numpy(dtype=float)
    mu = pd.to_numeric(df["mu_i"], errors="coerce").to_numpy(dtype=float)
    lg = pd.to_numeric(df["L_gamma_i"], errors="coerce").to_numpy(dtype=float)
    gs2 = pd.to_numeric(df["G_sigma2_i"], errors="coerce").to_numpy(dtype=float)

    finite_mask = np.isfinite(wi) & np.isfinite(ai) & np.isfinite(mu) & np.isfinite(lg) & np.isfinite(gs2)
    valid_widths = finite_mask & (lg > 0) & (gs2 > 0)
    if np.any(valid_widths):
        fwhms = np.asarray(fwhm_pseudo_voigt(lg[valid_widths], gs2[valid_widths]), dtype=float)
        q25, q50, q75 = np.percentile(fwhms, [25.0, 50.0, 75.0])
        median_fwhm = float(q50)
        iqr_fwhm = float(q75 - q25)
    else:
        median_fwhm = float("nan")
        iqr_fwhm = float("nan")

    return PeakAdmissibilityReport(
        phase_index=phase_index,
        n_peaks=len(df),
        n_negative_weights=int(np.sum(wi[finite_mask] < 0.0)),
        n_invalid_mixing_fraction=int(np.sum((ai[finite_mask] < 0.0) | (ai[finite_mask] > 1.0))),
        n_nonpositive_lorentz_gamma=int(np.sum(lg[finite_mask] <= 0.0)),
        n_nonpositive_gauss_sigma2=int(np.sum(gs2[finite_mask] <= 0.0)),
        n_nonfinite_rows=int(np.sum(~finite_mask)),
        median_fwhm_deg=median_fwhm,
        iqr_fwhm_deg=iqr_fwhm,
    )


def _latest_timestamped_file(results_dir: Path, prefix: str) -> Path | None:
    matches = sorted(results_dir.glob(f"{prefix}*.csv"))
    return matches[-1] if matches else None


def audit_case_dir(
    case_dir: Path,
    *,
    case_name: str | None = None,
    wavelengths: Sequence[float] = (CU_KA1_ANGSTROM, CU_KA2_ANGSTROM),
) -> CaseAuditReport:
    """Run complete IUCr profile, Bragg, and peak admissibility audit on one case directory."""
    case_path = Path(case_dir)
    results_dir = case_path / "WPEMFittingResults"
    obs_path = case_path / "intensity.csv"
    if not obs_path.is_file():
        raise FileNotFoundError(f"Missing observed intensity.csv in {case_path}")
    prof_path = _latest_timestamped_file(results_dir, "WPEMfittingProfile_")
    if prof_path is None:
        raise FileNotFoundError(f"No WPEMfittingProfile_*.csv found in {results_dir}")

    # Match timestamp suffix so phase files belong to the same run as the profile
    stamp = prof_path.stem.removeprefix("WPEMfittingProfile_")
    phase_files = sorted(results_dir.glob(f"CrystalSystem*_WPEMout_{stamp}.csv"))
    if not phase_files:
        phase_files = sorted(results_dir.glob("CrystalSystem*_WPEMout_*.csv"))

    obs_df = pd.read_csv(obs_path, header=None)
    calc_df = pd.read_csv(prof_path, header=None)
    x_obs, y_obs = obs_df.iloc[:, 0].to_numpy(float), obs_df.iloc[:, 1].to_numpy(float)
    x_calc, y_calc = calc_df.iloc[:, 0].to_numpy(float), calc_df.iloc[:, 1].to_numpy(float)
    if x_obs.size != x_calc.size or not np.allclose(x_obs, x_calc, atol=1e-3):
        raise ValueError(
            f"2-theta grid mismatch between {obs_path.name} (N={x_obs.size}) and {prof_path.name} (N={x_calc.size})"
        )

    bragg_reports: list[BraggConsistencyReport] = []
    peak_reports: list[PeakAdmissibilityReport] = []
    total_peaks = 0
    for idx, pfile in enumerate(phase_files):
        br = bragg_consistency_report(pfile, phase_index=idx, wavelengths=wavelengths)
        pr = peak_admissibility_report(pfile, phase_index=idx)
        bragg_reports.append(br)
        peak_reports.append(pr)
        total_peaks += pr.n_peaks

    # PyXplore estimates 2 width params + weight + center per reflection across phases
    est_params = 2 * total_peaks if total_peaks > 0 else 0
    prof_diag = profile_diagnostics(
        x_obs,
        y_obs,
        y_calc,
        n_parameters=est_params,
        n_phases=max(1, len(phase_files)),
    )

    return CaseAuditReport(
        case_name=case_name or case_path.name,
        profile_file=prof_path.name,
        profile=prof_diag,
        phases_bragg=tuple(bragg_reports),
        phases_peaks=tuple(peak_reports),
    )


def audit_all_cases(cases_root: Path) -> list[CaseAuditReport]:
    """Discover and audit every case under ``cases_root`` that holds intensity.csv + WPEMFittingResults."""
    root = Path(cases_root)
    reports: list[CaseAuditReport] = []
    for results_dir in sorted(root.rglob("WPEMFittingResults")):
        if not results_dir.is_dir():
            continue
        case_dir = results_dir.parent
        if not (case_dir / "intensity.csv").is_file():
            continue
        if _latest_timestamped_file(results_dir, "WPEMfittingProfile_") is None:
            continue
        rel_name = case_dir.relative_to(root).as_posix()
        reports.append(audit_case_dir(case_dir, case_name=rel_name))
    return reports
