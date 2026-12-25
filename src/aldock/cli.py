"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

from . import __version__
from .audit import verify
from .config import read_config
from .ranking import rank_table
from .run import provenance, run

STUDY_COMMANDS = {
    "init": ("screen", "Create a new single-target YAML project"),
    "screen": ("screen", "Plan, check, prepare, run or audit a YAML study"),
    "prioritize": ("prioritize", "Export purchase tiers from a frozen assignment list"),
    "reference": ("reference", "Restore reference bond orders and verify ligand identity"),
    "demo": ("demo", "Run a CPU D-MPNN trial on synthetic scores"),
    "catalogue": ("catalogue", "Reconstruct the full supplier catalogue"),
    "graphs": ("graph_store", "Cache and check native Chemprop molecular graphs"),
    "study": ("workflow", "Run template-guided D-MPNN active learning with Vina and GNINA"),
    "cohort": ("cohort", "Export the complete random initialization from one target"),
    "sensitivity": ("sensitivity", "Analyze initial scores and tolerance to contact thresholds"),
    "contrasts": ("comparisons", "Write matched prospective comparison configurations"),
    "outcomes": ("outcomes", "Analyze completed matched policy or model comparisons"),
    "assays": ("assays", "Verify locked assignments, generate blank forms or reconcile assay data"),
    "share-initial": (
        "shared",
        "Check and reuse matched random initial packets within the same experiment",
    ),
    "ablate": ("ablation", "Compare paired acquisition and template policies in a labelled cohort"),
    "benchmark": ("surrogates", "Cross-validate the five prespecified models"),
    "evaluate": ("validation", "Verify the five-fold comparison and estimate paired differences"),
    "replay": ("replay_affinity", "Run an independent finite-pool diagnostic"),
    "audit-study": ("audit", "Reconstruct nomination and prediction checks from disk"),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aldock", description="Pool-based molecular screening")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    for name, (_, help_text) in STUDY_COMMANDS.items():
        sub.add_parser(name, help=help_text)
    if argv and argv[0] in STUDY_COMMANDS:
        module = STUDY_COMMANDS[argv[0]][0]
        try:
            handler = import_module(f"aldock.study.{module}")
            (handler.initialize if argv[0] == "init" else handler.main)(argv[1:])
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            parser.exit(2, f"aldock {argv[0]}: {exc}\n")
        return
    p = sub.add_parser("run", help="Run a separate baseline or educational example")
    p.add_argument("config", type=Path)
    p.add_argument("--resume", action="store_true", help="Resume a matching campaign")
    p = sub.add_parser("check", help="Validate parameters and hash inputs without starting a run")
    p.add_argument("config", type=Path)
    p = sub.add_parser(
        "rank", help="Rank prequalified ligands by maximum CNNaffinity and report comparison ranks"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("verify", help="Check a completed run and recompute acquisition rankings")
    p.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify(args.directory)
        elif args.command == "rank":
            result = rank_table(args.input, args.output)
        else:
            spec = read_config(args.config)
            result = provenance(spec) if args.command == "check" else run(spec, resume=args.resume)
    except (OSError, ValueError, ImportError, RuntimeError) as e:
        parser.exit(2, f"aldock: {e}\n")
    print(json.dumps(result, indent=2))
