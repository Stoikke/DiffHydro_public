"""Build compact, versionable summaries from raw RT validation artefacts.

Raw fields, figures and time histories can be large.  This utility extracts
the small CSV/JSON summaries needed for review while retaining a relative path
to the full local archive.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows available for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(raw: Path, archive: Path, label: str, gpu_status: str) -> dict[str, Any]:
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    archive.mkdir(parents=True, exist_ok=True)

    stromgren_rows: list[dict[str, Any]] = []
    for metrics_path in sorted(raw.glob("stromgren*/metrics.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["raw_artifact"] = str(metrics_path.parent)
        stromgren_rows.append(metrics)
    write_csv(archive / f"stromgren_cpu_{label}.csv", stromgren_rows)

    chemistry_path = raw / "chemistry_cpu" / "summary" / "validation_summary.csv"
    with chemistry_path.open(newline="", encoding="utf-8") as handle:
        chemistry_rows = list(csv.DictReader(handle))
    for row in chemistry_rows:
        row["backend"] = "cpu"
        row["raw_artifact"] = str(chemistry_path.parent.parent)
    write_csv(archive / f"chemistry_cpu_{label}.csv", chemistry_rows)

    rhd_path = raw / "rhd_nonhomogeneous_cpu" / "diagnostics.csv"
    with rhd_path.open(newline="", encoding="utf-8") as handle:
        rhd_rows = list(csv.DictReader(handle))
    summary: list[dict[str, Any]] = []
    for metric in rhd_rows[0]:
        if metric == "step":
            continue
        values = [float(row[metric]) for row in rhd_rows]
        summary.append({
            "metric": metric,
            "minimum": min(values),
            "maximum": max(values),
            "final": values[-1],
            "raw_artifact": str(rhd_path.parent),
        })
    write_csv(archive / f"rhd_nonhomogeneous_cpu_{label}.csv", summary)

    manifest = {
        "label": label,
        "raw_root": str(raw),
        "chemistry": {"backend": "cpu", "tests": len(chemistry_rows), "failed": sum(row["status"] == "FAIL" for row in chemistry_rows)},
        "stromgren": {"backend": "cpu", "campaigns": len(stromgren_rows)},
        "rhd": {"backend": "cpu", "steps": len(rhd_rows), "non_homogeneous": True},
        "gpu": {"status": gpu_status},
    }
    with (archive / f"manifest_{label}.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("validation_results"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu-status", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.raw, args.archive, args.label, args.gpu_status), sort_keys=True))


if __name__ == "__main__":
    main()
