#!/usr/bin/env python3
"""Parse ezcdm_design_matrix large-n simulation logs into a CSV table."""
import argparse
import re
import sys
from pathlib import Path

PARAM_MAP = {
    "Drift angle": "drift_angle",
    "Drift magnitude": "drift_magnitude",
    "Boundary radius": "boundary_radius",
    "NDT": "ndt",
}

N_GRID = (100, 500, 1000, 2000)


def parse_file(path: Path, n: int):
    text = path.read_text()
    seed_m = re.search(r"Random seed: (\d+)", text)
    reps_m = re.search(r"Simulation repetitions: (\d+)", text)
    boot_m = re.search(r"Bootstrap repetitions: (\d+)", text)
    retry_m = re.search(r"Bootstrap retry rejections: (\d+)", text)
    seed = int(seed_m.group(1)) if seed_m else 1
    reps = int(reps_m.group(1)) if reps_m else 2000
    bootstrap = int(boot_m.group(1)) if boot_m else 1000
    retry = int(retry_m.group(1)) if retry_m else 0

    rows = []
    current_param = None
    for line in text.splitlines():
        for label, pname in PARAM_MAP.items():
            if line.startswith(label + " weights:"):
                current_param = pname
                break
        else:
            if current_param and line.strip().startswith("Weight "):
                m = re.match(
                    r"\s*Weight (\d+): ([0-9.]+)% \(± ([0-9.]+)% MCSE\)",
                    line,
                )
                if m:
                    widx, cov, mcse = m.groups()
                    rows.append(
                        {
                            "n": n,
                            "reps": reps,
                            "bootstrap": bootstrap,
                            "seed": seed,
                            "parameter": current_param,
                            "weight_idx": int(widx),
                            "coverage_pct": float(cov),
                            "mcse_pct": float(mcse),
                            "retry_rejections": retry,
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Build sbc_cdm_design_matrix_large_n.csv from simulation logs."
    )
    parser.add_argument(
        "--tmpdir",
        default="/tmp",
        help="Directory containing sbc_dm_n{N}.txt log files",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path (e.g. results/tables/sbc_cdm_design_matrix_large_n.csv)",
    )
    args = parser.parse_args()

    tmpdir = Path(args.tmpdir)
    all_rows = []
    for n in N_GRID:
        path = tmpdir / f"sbc_dm_n{n}.txt"
        if not path.exists():
            print(f"missing {path}", file=sys.stderr)
            sys.exit(1)
        all_rows.extend(parse_file(path, n))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "n,reps,bootstrap,seed,parameter,weight_idx,coverage_pct,mcse_pct,retry_rejections"
    )
    lines = [header]
    for r in all_rows:
        lines.append(
            f"{r['n']},{r['reps']},{r['bootstrap']},{r['seed']},"
            f"{r['parameter']},{r['weight_idx']},{r['coverage_pct']},"
            f"{r['mcse_pct']},{r['retry_rejections']}"
        )
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()