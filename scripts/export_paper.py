"""Create the small, deterministic analysis deposit from the verified study package."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("STK33", "MAP2K4")
TABLES = ("1", "S1", "S2", "S3", "S4", "S5", "S6")


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def export(base, dest):
    checked = {
        k: v for v, k in (s.split("  ", 1) for s in (base / "SHA256SUMS").read_text().splitlines())
    }
    data = [
        "cluster_members",
        "embedding",
        "failures",
        "nominations_by_round",
        "pairwise_similarity",
        "phases",
        "population",
        "projection",
        "ranks",
        "reference_contacts",
        "reference_production",
        "rounds",
        "similarity",
        "size_strata",
        "standardized",
        "summary",
    ]
    paths = [f"03_data/{f}.csv" for f in data]
    paths += [
        f"03_data/records/{t}_{kind}.csv.gz" for t in TARGETS for kind in ("requests", "poses")
    ]
    paths += [
        "03_data/records/" + s for s in ("acquisition.csv", "round_checks.csv", "settings.json")
    ]
    paths += [f"03_data/tables/Table_{i}.csv" for i in TABLES]
    paths += [
        f"03_data/selection/{s}.csv"
        for s in ("method_comparison", "method_members", "method_pairs", "top10_union")
    ]
    paths += [f"04_candidates/{t}_poses.sdf" for t in TARGETS]
    paths += [
        "04_candidates/" + s
        for s in (
            "assay_candidates.csv",
            "frozen_order.json",
            "01_priority/priority_20.csv",
            "forms/screen_form.csv",
            "forms/kd_form.csv",
            "forms/response_form.csv",
        )
    ]
    members = {"DATA_DICTIONARY.md": (ROOT / "paper/DATA_DICTIONARY.md").read_bytes()}
    for name in paths:
        content = (base / name).read_bytes()
        if checksum(content) != checked[name]:
            raise ValueError(f"Changed data in {name}")
        text = gzip.decompress(content) if name.endswith(".gz") else content
        if re.search(rb"(/home/|/data2/|/tmp/|file:///|github_pat_|PRIVATE KEY)", text):
            raise ValueError(f"Unexpected private path or key in {name}")
        members[name] = content
    members["dataset.json"] = (
        json.dumps(
            {
                "schema": "aldock-paper/1",
                "software": "https://github.com/jyryu3161/al_code",
                "targets": list(TARGETS),
                "initial": 4096,
                "acquisitions": 15,
                "schedule_length": 20,
                "requests_per_round": 4096,
                "top": 1000,
                "clusters": 30,
                "priority_per_target": 10,
                "historical_activity_used": False,
                "experimental_results": False,
                "figure_png_sha256": {
                    f"Figure_{i}.png": checked[f"02_figures/Figure_{i}.png"] for i in range(1, 5)
                },
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()
    members["SHA256SUMS"] = "".join(
        f"{checksum(v)}  {k}\n" for k, v in sorted(members.items())
    ).encode()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / dest.name
        with ZipFile(out, "w") as z:
            for name, content in sorted(members.items()):
                info = ZipInfo(name)
                info.external_attr = 0o100644 << 16
                z.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=6)
        with ZipFile(out) as z:
            if z.testzip() is not None or any(z.read(k) != v for k, v in members.items()):
                raise ValueError("Archive verification failed")
        out.rename(dest)
    print(dest.name, len(members), dest.stat().st_size, checksum(dest.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    export(args.analysis_directory, args.output_zip)
