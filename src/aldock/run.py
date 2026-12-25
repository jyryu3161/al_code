"""Round-level transactions, deterministic selection and separate query/label ledgers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
from contextlib import ExitStack, closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from . import __version__
from .acquisition import linear_weight, top_indices, utilities
from .config import Docking, Replay, Run, VinaGNINA
from .library import Pool, initial_indices, prepare
from .models import Fit, fit_model, initialize
from .oracles import QuickVinaOracle, ReplayOracle, seed_for
from .pose import reference_molecule

EVENT_FIELDS = [
    "cycle",
    "position",
    "index",
    "cid",
    "mean",
    "spread",
    "exploitation",
    "exploration",
    "utility",
    "alpha",
    "smiles",
    "score",
    "vina_min",
    "vina_energy",
    "CNNaffinity",
    "CNNscore",
    "CNNaffinity_variance",
    "n_modes",
    "pose_rank",
    "status",
    "detail",
    "eligible",
    "exclusion",
    "pose_atoms",
    "pose_coverage",
    "pose_rmsd",
    "pose_contact_jaccard",
    "pose_passed",
    "pose_reason",
    "pose_residues",
    "in_update",
]


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def _checksums(folder: Path, exclude: set[str] | None = None) -> dict:
    excluded = exclude or set()
    return {
        str(p.relative_to(folder)): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and str(p.relative_to(folder)) not in excluded
    }


def _seal(folder: Path):
    save_json(folder / "checksums.json", _checksums(folder, {"checksums.json"}))


def _verify(folder: Path):
    manifest = folder / "checksums.json"
    if not manifest.is_file() or _checksums(folder, {"checksums.json"}) != json.loads(
        manifest.read_text(encoding="utf-8")
    ):
        raise ValueError(f"Archived files changed in {folder.name}")


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def provenance(spec: Run) -> dict:
    inputs = [spec.library.csv]
    if spec.library.initial_csv:
        inputs.append(spec.library.initial_csv)
    packages = [
        "numpy",
        "scipy",
        "pydantic",
        "scikit-learn",
        "rdkit",
        "torch",
        "PyYAML",
        "filelock",
    ]
    if isinstance(spec.oracle, Docking):
        inputs.extend([spec.oracle.executable, spec.oracle.receptor, spec.oracle.reference_sdf])
        packages.extend(["meeko", "gemmi"])
    if isinstance(spec.oracle, VinaGNINA):
        inputs.append(spec.oracle.gnina)
        if spec.oracle.gnina_binary is not None:
            inputs.append(spec.oracle.gnina_binary)
    info = {
        "package": __version__,
        "config": spec.model_dump(mode="json"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: version(name) for name in packages},
        "inputs": {str(p): digest(p) for p in inputs},
        "source": {f.name: digest(f) for f in Path(__file__).parent.glob("*.py")},
    }
    if spec.model.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    return info


def _pipeline_files(root: Path) -> dict:
    return {
        file: digest(root / file) for file in ("pool.sqlite", "fingerprints.bin", "exclusions.csv")
    }


def _prepare(spec: Run, resume: bool, reference) -> None:
    out = spec.output
    if out.exists() and not resume:
        raise FileExistsError("Output already exists. Use a fresh path or --resume")
    provenance_file = out / "manifest.json"
    manifest = provenance(spec)
    if resume:
        if not provenance_file.exists() or manifest != json.loads(provenance_file.read_text()):
            raise ValueError("Run metadata changed or missing. Refusing unsafe resume")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_json(provenance_file, manifest)
    target = out / "library"
    if not target.exists():
        temp = out / ".library"
        # Only known scratch files from a failed prep may be replaced.
        if temp.exists():
            for name in (
                "pool.sqlite",
                "pool.sqlite-journal",
                "fingerprints.bin",
                "exclusions.csv",
                "statistics.json",
                "statistics.tmp",
            ):
                (temp / name).unlink(missing_ok=True)
        stats = prepare(
            spec.library, temp, spec.oracle if isinstance(spec.oracle, Replay) else None, reference
        )
        save_json(temp / "statistics.json", {"counts": stats, "hashes": _pipeline_files(temp)})
        temp.rename(target)
    elif _pipeline_files(target) != json.loads((target / "statistics.json").read_text())["hashes"]:
        raise ValueError("Library cache changed")


def _fit(spec: Run, pool: Pool, records: list[dict], cycle: int, target: Path) -> Fit:
    train = [r for r in records if r["in_update"]]
    if len(train) < 2:
        raise ValueError(
            f"Only {len(train)} training labels. Inspect observations before continuing"
        )
    rows = np.asarray([r["index"] for r in train])
    labels = np.asarray([r["score"] for r in train])
    seed = seed_for(spec.seed, str(cycle), "fit")
    groups = pool.scaffolds(rows) if spec.model.validation_split == "scaffold" else None
    fit = fit_model(pool.features(rows), labels, spec.model, seed, groups=groups)
    info = {
        "training_indices": rows.tolist(),
        "validation_indices": rows[fit.validation].tolist(),
        "seed": seed,
        "model": spec.model.name,
        **fit.summary,
    }
    save_json(target / "fit.json", info)
    if isinstance(fit.model, torch.nn.Module):
        fit.save(target / "model.pt")
    return fit


def _select(spec: Run, pool: Pool, previous: list[dict], cycle: int, stage: Path) -> list[dict]:
    if cycle == 0:
        chosen = initial_indices(len(pool.ids), pool.initial, spec.initial_size, spec.seed)
        return [
            dict(
                cycle=0,
                position=j + 1,
                index=int(i),
                cid=str(pool.ids[i]),
                mean=None,
                spread=None,
                exploitation=None,
                exploration=None,
                utility=None,
                alpha=None,
            )
            for j, i in enumerate(chosen)
        ]
    remaining = np.ones(len(pool.ids), dtype=bool)
    if previous:
        remaining[[r["index"] for r in previous]] = False
    idx = np.flatnonzero(remaining)
    a = spec.acquisition
    weight = linear_weight(cycle, spec.cycles, a.start, a.end)
    mu, sd = np.zeros(len(idx)), np.zeros(len(idx))
    if a.name != "random":
        predictor = _fit(spec, pool, previous, cycle, stage)
        size = spec.model.prediction_chunk
        for start in range(0, len(idx), size):
            sl = slice(start, start + size)
            mu[sl], sd[sl] = predictor.predict(pool.features(idx[sl]))
    rng = np.random.default_rng(seed_for(spec.seed, str(cycle), "acquisition"))
    u = utilities(
        mu, sd, policy=a.name, objective=spec.oracle.objective, alpha=weight, beta=a.beta, rng=rng
    )
    count = min(spec.batch_size * spec.oversample, spec.budget - len(previous))
    chosen = top_indices(u.acquisition, pool.ids[idx], count)
    if spec.save_pool_predictions:
        np.savez(
            stage / "predictions.npz",
            indices=idx,
            mean=mu if a.name != "random" else [],
            spread=sd if a.name != "random" else [],
            utility=u.acquisition,
        )

    def at(arr, i):
        return None if a.name == "random" else float(arr[i])

    return [
        dict(
            cycle=cycle,
            position=j + 1,
            index=int(idx[i]),
            cid=str(pool.ids[idx[i]]),
            mean=at(mu, i),
            spread=at(sd, i),
            exploitation=at(u.exploitation, i),
            exploration=at(u.exploration, i),
            utility=float(u.acquisition[i]),
            alpha=weight if a.name == "weighted" else None,
        )
        for j, i in enumerate(chosen)
    ]


def _journal(path: Path) -> list[dict]:
    """Ignore only an incomplete final write after interruption."""
    rows = []
    if path.exists():
        with path.open("r+b") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    file.truncate(offset)
                    break
                record = json.loads(line)
                checksum = record.pop("_sha256", None)
                payload = json.dumps(record, allow_nan=False, sort_keys=True)
                if hashlib.sha256(payload.encode()).hexdigest() != checksum:
                    raise ValueError("Observation journal checksum mismatch")
                rows.append(record)
    return rows


def _query(spec: Run, pool: Pool, oracle, choices: list[dict], stage: Path) -> list[dict]:
    journal = stage / "observations.jsonl"
    rows = _journal(journal)
    if len(rows) > len(choices) or any(
        any(row[k] != choice[k] for k in choice)
        for row, choice in zip(rows, choices[: len(rows)], strict=True)
    ):
        raise ValueError("Observation journal is inconsistent with the saved selection")
    with journal.open("a", encoding="utf-8", newline="\n") as file:
        pending = choices[len(rows) :]
        if isinstance(spec.oracle, VinaGNINA):
            jobs = [(item["index"], item["cid"], pool.structure(item["index"])) for item in pending]
            answers = oracle.batch(jobs, stage)
        else:
            answers = (
                oracle.observe(item["index"], item["cid"], pool.structure(item["index"]), stage)
                for item in pending
            )
        for choice, result in zip(pending, answers, strict=True):
            idx = choice["index"]
            smi = pool.structure(idx)
            if result.score is not None and not np.isfinite(result.score):
                raise ValueError("Non-finite oracle response")
            eligible = result.score is not None
            reason = "" if eligible else result.status
            if eligible and not spec.accepts(result.score):
                eligible = False
                reason = "nonnegative_score"
            if eligible and spec.pose.mode == "filter" and not (result.pose and result.pose.passed):
                eligible = False
                reason = "pose_filter"
            record = {
                **choice,
                "smiles": smi,
                "score": result.score,
                "vina_min": None,
                "vina_energy": None,
                "CNNaffinity": None,
                "CNNscore": None,
                "CNNaffinity_variance": None,
                "n_modes": None,
                "pose_rank": None,
                **(result.components or {}),
                "status": result.status,
                "detail": result.detail,
                "eligible": eligible,
                "exclusion": reason,
                "pose_atoms": None,
                "pose_coverage": None,
                "pose_rmsd": None,
                "pose_contact_jaccard": None,
                "pose_passed": None,
                "pose_reason": None,
                "pose_residues": None,
            }
            if result.pose is not None:
                record.update({"pose_" + k: v for k, v in asdict(result.pose).items()})
            payload = json.dumps(record, allow_nan=False, sort_keys=True)
            file.write(
                json.dumps(
                    {**record, "_sha256": hashlib.sha256(payload.encode()).hexdigest()},
                    allow_nan=False,
                    sort_keys=True,
                )
                + "\n"
            )
            file.flush()
            os.fsync(file.fileno())
            rows.append(record)
    valid = sorted((r for r in rows if r["eligible"]), key=spec.rank_key)
    update = {r["index"] for r in valid[: spec.batch_size if rows[0]["cycle"] else len(valid)]}
    for row in rows:
        row["in_update"] = row["index"] in update
    return rows


def _round(spec: Run, pool: Pool, oracle, previous: list[dict], cycle: int) -> list[dict]:
    dest = spec.output / f"cycle_{cycle:03}"
    if dest.exists():
        _verify(dest)
        return json.loads((dest / "events.json").read_text())
    stage = spec.output / f".cycle_{cycle:03}"
    stage.mkdir(exist_ok=True)
    selected = stage / "selection.json"
    lock = stage / "selection.sha256"
    if lock.exists():
        if not selected.is_file() or digest(selected) != lock.read_text().strip():
            raise ValueError("Pending selection checksum mismatch")
        choices = json.loads(selected.read_text())
    else:
        if (stage / "observations.jsonl").exists():
            raise ValueError("Unlinked observations in pending round")
        choices = _select(spec, pool, previous, cycle, stage)
        save_json(selected, choices)
        tmp = lock.with_suffix(".partial")
        tmp.write_text(digest(selected) + "\n")
        tmp.replace(lock)
    prior = {r["index"] for r in previous}
    indices = {r["index"] for r in choices}
    if (
        not choices
        or len(indices) != len(choices)
        or prior & indices
        or any(
            r["cycle"] != cycle
            or not 0 <= r["index"] < len(pool.ids)
            or r["cid"] != pool.ids[r["index"]]
            or r["position"] != j
            for j, r in enumerate(choices, 1)
        )
    ):
        raise ValueError("Selection contains invalid or repeated indices")
    if len(prior) + len(indices) > spec.budget:
        raise ValueError("Selection exceeds the specified query budget")
    rows = _query(spec, pool, oracle, choices, stage)
    save_json(stage / "events.json", rows)
    _seal(stage)
    stage.rename(dest)
    return rows


def _summarize(spec: Run, records: list[dict], pool: Pool, cycles: list[dict]) -> dict:
    dest = spec.output
    fields = EVENT_FIELDS
    training = [r for r in records if r["in_update"]]
    ranked = sorted((r for r in records if r["eligible"]), key=spec.rank_key)
    _write_csv(dest / "observations.csv", records, fields)
    _write_csv(dest / "training.csv", training, fields)
    _write_csv(dest / "ranked.csv", ranked, fields)
    _write_csv(dest / "cycles.csv", cycles, list(cycles[0]))
    if len({r["index"] for r in records}) != len(records) or len(records) > spec.budget:
        raise RuntimeError("Unique-query budget invariant violated")
    report = {
        "objective": spec.oracle.objective,
        "pool": len(pool.ids),
        "attempts": len(records),
        "budget": spec.budget,
        "scored": sum(r["score"] is not None for r in records),
        "eligible": len(ranked),
        "in_training": len(training),
        "completed_cycles": len(cycles) - 1,
        "stop": "budget"
        if len(records) == spec.budget
        else ("empty_pool" if len(records) == len(pool.ids) else "cycle_limit"),
        "best_cid": ranked[0]["cid"] if ranked else None,
        "final_refit": False,
    }
    if not ranked:
        raise ValueError("No eligible observations. Inspect observations.csv")
    if spec.refit_final and spec.acquisition.name != "random":
        final = dest / "final"
        if final.exists():
            _verify(final)
        else:
            stage = dest / ".final"
            stage.mkdir(exist_ok=True)
            _fit(spec, pool, records, spec.cycles + 1, stage)
            _seal(stage)
            stage.rename(final)
        report["final_refit"] = True
    save_json(dest / "summary.json", report)
    outputs = (
        "observations.csv",
        "training.csv",
        "ranked.csv",
        "cycles.csv",
        "summary.json",
        "manifest.json",
    )
    save_json(dest / "outputs.json", {k: digest(dest / k) for k in outputs})
    return report


def run(spec: Run, *, resume: bool = False) -> dict:
    """Execute a campaign. All attempts consume the budget, including failures."""
    spec.output.parent.mkdir(parents=True, exist_ok=True)
    guard = spec.output.with_name(f".{spec.output.name}.lock")
    with FileLock(str(guard), timeout=0):
        return _execute(spec, resume)


def _execute(spec: Run, resume: bool) -> dict:
    initialize(spec.seed, spec.cpu_threads)
    ref = (
        reference_molecule(spec.oracle.reference_sdf) if isinstance(spec.oracle, Docking) else None
    )
    _prepare(spec, resume, ref)
    with ExitStack() as stack:
        pool = stack.enter_context(closing(Pool(spec.output / "library", spec.library)))
        if isinstance(spec.oracle, Replay):
            backend = ReplayOracle(pool.path)
        elif isinstance(spec.oracle, VinaGNINA):
            from .vina_gnina import VinaGNINAOracle

            backend = VinaGNINAOracle(spec.oracle, ref, spec.pose, spec.seed)
        else:
            backend = QuickVinaOracle(spec.oracle, ref, spec.pose, spec.seed)
        oracle = stack.enter_context(closing(backend))
        records = []
        cycles = []
        for i in range(spec.cycles + 1):
            if len(records) >= min(spec.budget, len(pool.ids)):
                break
            rows = _round(spec, pool, oracle, records, i)
            expected = (
                spec.initial_size
                if i == 0
                else min(
                    spec.batch_size * spec.oversample,
                    spec.budget - len(records),
                    len(pool.ids) - len(records),
                )
            )
            if len(rows) != expected or any(
                set(r) != set(EVENT_FIELDS)
                or r["cycle"] != i
                or r["position"] != j
                or not 0 <= r["index"] < len(pool.ids)
                or pool.ids[r["index"]] != r["cid"]
                or (r["in_update"] and not r["eligible"])
                for j, r in enumerate(rows, 1)
            ):
                raise ValueError("Inconsistent archived round or pool order")
            records.extend(rows)
            n = sum(r["score"] is not None for r in rows)
            errors = [
                abs(r["mean"] - r["score"])
                for r in rows
                if r["score"] is not None and r["mean"] is not None
            ]
            cycles.append(
                dict(
                    cycle=i,
                    attempted=len(rows),
                    scored=n,
                    eligible=sum(r["eligible"] for r in rows),
                    added=sum(r["in_update"] for r in rows),
                    cumulative_attempts=len(records),
                    cumulative_training=sum(r["in_update"] for r in records),
                    selected_mae=float(np.mean(errors)) if errors else None,
                )
            )
            if not n and not i:
                raise ValueError(
                    "No initial scores. Inspect cycle_000/events.json and the input files"
                )
        return _summarize(spec, records, pool, cycles)
