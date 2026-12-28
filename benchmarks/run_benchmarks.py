#!/usr/bin/env python3
"""Deterministic CLI runner for PyWPEM IUCr diagnostics and reproducible benchmarks.

Examples:
    python benchmarks/run_benchmarks.py --audit-cases
    python benchmarks/run_benchmarks.py --audit-cases --json-out report.json
    python benchmarks/run_benchmarks.py --run-live
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.wpem_diagnostics import (  # noqa: E402
    CaseAuditReport,
    audit_all_cases,
    audit_case_dir,
)


def format_markdown_table(reports: list[CaseAuditReport]) -> str:
    """Format case audit reports as a GitHub-flavored Markdown table."""
    lines = [
        "| Case | Points | Phases | Rp (%) | Rwp (%) | R^2 | DW d | DW d_w | Max |res|/Imax @ 2theta | Peaks Admissible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in reports:
        p = r.profile
        admissible = all(pk.is_physically_admissible for pk in r.phases_peaks)
        status = "PASS" if admissible else "WARN"
        lines.append(
            f"| `{r.case_name}` | {p.n_points} | {len(r.phases_peaks)} | "
            f"{p.rp:.3f} | {p.rwp:.3f} | {p.r_square:.5f} | "
            f"{p.durbin_watson:.3f} | {p.weighted_durbin_watson:.3f} | "
            f"{p.normalized_max_residual:.4f} @ {p.max_residual_two_theta:.2f}° | {status} |"
        )
    return "\n".join(lines)


def run_live_mn2o3_benchmark(iter_max: int = 5) -> dict:
    """Run an isolated end-to-end PyXplore WPEM refinement on Tutorial/class_2 Mn2O3."""
    from PyXplore import WPEM

    src_dir = REPO_ROOT / "Tutorial" / "class_2_basic_structure" / "data"
    with tempfile.TemporaryDirectory(prefix="pywpem_bench_") as tmp:
        tmp_path = Path(tmp)
        for fn in ("intensity.csv", "Mn2O3.cif"):
            shutil.copy2(src_dir / fn, tmp_path / fn)

        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)
            intensity_df = pd.read_csv("intensity.csv", header=None)
            var = WPEM.BackgroundFit(
                intensity_df,
                lowAngleRange=17,
                poly_n=13,
                bac_split=16,
                bac_num=300,
                plot=False,
            )
            latt, _coords, density = WPEM.CIFpreprocess(
                filepath="Mn2O3.cif",
                two_theta_range=(15, 75),
            )
            shutil.copy2("output_xrd/Mn2O3HKL.csv", "peak0.csv")
            elapsed, final_latt, metrics = WPEM.XRDfit(
                [1.540593, 1.544414],
                var,
                [latt],
                "ConvertedDocuments/no_bac_intensity.csv",
                "intensity.csv",
                "ConvertedDocuments/bac.csv",
                subset_number=11,
                low_bound=20,
                up_bound=70,
                bta=0.85,
                iter_max=iter_max,
                asy_C=0,
                InitializationEpoch=0,
                plot=False,
                return_metrics=True,
            )
            audit = audit_case_dir(tmp_path, case_name="Tutorial/class_2_Mn2O3_live")
        finally:
            os.chdir(prev_cwd)

    return {
        "elapsed": elapsed,
        "initial_lattice": [float(x) for x in latt],
        "final_lattice": [[float(x) for x in phase] for phase in final_latt],
        "density": float(density),
        "wpem_metrics": {k: float(v) for k, v in metrics.items()},
        "iucr_audit": audit.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyWPEM IUCr diagnostics & benchmark runner.")
    parser.add_argument("--audit-cases", action="store_true", help="Audit all committed CASES/ outputs.")
    parser.add_argument("--run-live", action="store_true", help="Run live end-to-end Mn2O3 benchmark via PyXplore.")
    parser.add_argument("--iter-max", type=int, default=5, help="Max EM iterations for --run-live (default: 5).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    if not args.audit_cases and not args.run_live:
        args.audit_cases = True

    payload: dict = {}

    if args.audit_cases:
        reports = audit_all_cases(REPO_ROOT / "CASES")
        print(f"Audited {len(reports)} reference cases under CASES/:\n")
        print(format_markdown_table(reports))
        payload["cases_audit"] = [r.to_dict() for r in reports]

    if args.run_live:
        live = run_live_mn2o3_benchmark(iter_max=args.iter_max)
        p = live["iucr_audit"]["profile"]
        print(
            f"\nLive Mn2O3 benchmark ({args.iter_max} iters, {live['elapsed']}): "
            f"Rp={p['rp']:.3f}% Rwp={p['rwp']:.3f}% R^2={p['r_square']:.6f} "
            f"DW_d={p['durbin_watson']:.3f} a={live['final_lattice'][0][0]:.5f} A"
        )
        payload["live_mn2o3"] = live

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
