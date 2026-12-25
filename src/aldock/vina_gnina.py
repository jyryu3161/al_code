"""AutoDock Vina pose sampling and fixed-coordinate GNINA CNNaffinity scoring.

All functions keep energy (kcal/mol), CNN pose score, and the affinity head
as separate measurements. The primary label is maximum affinity per ligand.
"""

from __future__ import annotations

import gzip
import io
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .library import canonical, molecule
from .oracles import parse_modes, restore, seed_for


@dataclass(frozen=True)
class Sampling:
    engine: Path
    receptor: Path
    center: tuple[float, float, float]
    seed: int
    size: tuple[float, float, float] = (20.0, 20.0, 20.0)
    exhaustiveness: int = 4
    modes: int = 30
    energy_range: float = 100.0
    cpu: int = 1
    timeout_s: int = 2700

    def __post_init__(self):
        if (
            len(self.center) != 3
            or len(self.size) != 3
            or not np.isfinite([*self.center, *self.size, self.energy_range]).all()
        ):
            raise ValueError("Expected a finite search box and energy range")
        if (
            min(
                *self.size,
                self.exhaustiveness,
                self.modes,
                self.energy_range,
                self.cpu,
                self.timeout_s,
            )
            <= 0
        ):
            raise ValueError("Invalid search parameters")
        if (
            not self.receptor.is_file()
            or not self.engine.is_file()
            or not os.access(self.engine, os.X_OK)
        ):
            raise ValueError("Vina executable or prepared receptor missing")

    def command(self, ligand: Path, out: Path, engine_seed: int) -> list[str]:
        args = [
            str(self.engine.resolve()),
            "--receptor",
            str(self.receptor.resolve()),
            "--ligand",
            str(ligand.resolve()),
            "--out",
            str(out.resolve()),
            "--cpu",
            str(self.cpu),
            "--scoring",
            "vina",
            "--seed",
            str(engine_seed),
            "--exhaustiveness",
            str(self.exhaustiveness),
            "--num_modes",
            str(self.modes),
            "--energy_range",
            str(self.energy_range),
        ]
        for i, c in enumerate("xyz"):
            args.extend([f"--center_{c}", str(self.center[i]), f"--size_{c}", str(self.size[i])])
        return args


def ligand_pdbqt(smiles: str, embed_seed: int) -> tuple[str, str]:
    """Generate a single conformer of the supplied molecular graph and charge state."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = molecule(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected a valid single-component ligand")
    key = canonical(mol)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.numThreads = 1
    params.randomSeed = embed_seed
    if AllChem.EmbedMolecule(mol, params) < 0:
        raise ValueError("ETKDG embedding failed")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF parameters unavailable")
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
        raise ValueError("MMFF failed to converge")
    setups = MoleculePreparation(rigid_macrocycles=True).prepare(mol)
    if len(setups) != 1:
        raise ValueError("Unexpected number of molecule setups")
    pdbqt, ok, detail = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(f"Ligand preparation failed. {detail}")
    return pdbqt, key


def sdf_bytes(mols) -> bytes:
    buf = io.StringIO()
    with Chem.SDWriter(buf) as writer:
        for m in mols:
            writer.write(m)
    return buf.getvalue().encode()


def atomic_write(path: Path, data: bytes):
    """Publish an output only after the complete byte stream was written."""
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def sample_poses(cfg: Sampling, index: int, cid: str, smiles: str, directory: Path):
    """Archive all valid Vina modes with preserved atom mappings, in energy order."""
    if index < 0 or not cid:
        raise ValueError("Missing or invalid index or ID")
    directory.mkdir(parents=True, exist_ok=True)
    e = seed_for(cfg.seed, cid, "embed")
    r = seed_for(cfg.seed, cid, "vina")
    block, expected = ligand_pdbqt(smiles, e)
    with tempfile.TemporaryDirectory(dir=directory) as subdir:
        ligand = Path(subdir) / "ligand.pdbqt"
        ligand.write_text(block)
        out = Path(subdir) / "sampled.pdbqt"
        subprocess.run(
            cfg.command(ligand, out, r),
            cwd=subdir,
            check=True,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_s,
        )
        if not out.is_file():
            raise ValueError("Vina did not return modes")
        raw = out.read_text()
        poses = parse_modes(raw)
    if not 1 <= len(poses) <= cfg.modes:
        raise ValueError("Unexpected number of Vina modes")
    mols = []
    for j, (energy, coords) in enumerate(poses, 1):
        m = restore(coords, expected)
        m.SetProp("_Name", f"m{index:08d}p{j:03d}")
        m.SetIntProp("sample_index", index)
        m.SetIntProp("pose_rank", j)
        m.SetDoubleProp("vina_energy", energy)
        mols.append(m)
    atomic_write(
        directory / f"{index}.pdbqt.gz", gzip.compress(raw.encode(), compresslevel=3, mtime=0)
    )
    atomic_write(
        directory / f"{index}.sdf.gz", gzip.compress(sdf_bytes(mols), compresslevel=3, mtime=0)
    )
    return dict(n_modes=len(poses), vina_min=min(x for x, _ in poses), embed_seed=e, vina_seed=r)


def molecules_from_sdf(data: bytes, *, sanitize=True):
    from rdkit import rdBase

    # Some GNINA builds emit an incorrect dimensionality header. Coordinate
    # validity and heavy atom preservation are checked independently below.
    with rdBase.BlockLogs():
        mols = list(
            Chem.ForwardSDMolSupplier(io.BytesIO(data), sanitize=sanitize, removeHs=sanitize)
        )
    if not mols or any(m is None for m in mols):
        raise ValueError("Malformed or empty pose file")
    return mols


def _heavy(m):
    atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    numbers = np.array([m.GetAtomWithIdx(i).GetAtomicNum() for i in atoms])
    xyz = m.GetConformer().GetPositions()[atoms]
    if not len(atoms) or not np.isfinite(xyz).all():
        raise ValueError("Invalid heavy atom coordinates")
    return numbers, xyz


def coordinate_error(source, rescored) -> float:
    """Maximum displacement under an element-preserving atom permutation.

    Open Babel may reorder atoms or add explicit hydrogens. Do not align
    structures. Require a bijection in the supplied receptor frame.
    """
    from scipy.spatial.distance import cdist

    za, a = _heavy(source)
    zb, b = _heavy(rescored)
    if len(za) != len(zb):
        raise ValueError("GNINA changed the heavy atom count")
    d = cdist(a, b)
    d[za[:, None] != zb[None, :]] = np.inf
    loc = d.argmin(axis=1)
    if len(np.unique(loc)) != len(za) or not np.isfinite(d[np.arange(len(za)), loc]).all():
        raise ValueError("Ambiguous or missing heavy atom match")
    return float(d[np.arange(len(za)), loc].max())


def _field(m, name):
    if not m.HasProp(name):
        raise ValueError(f"Missing {name} in GNINA output")
    result = float(m.GetProp(name))
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {name}")
    return result


def read_rescore(original: bytes, result: bytes) -> list[dict]:
    """Validate one-to-one identity and coordinates before accepting any scores."""
    before = molecules_from_sdf(original)
    after = molecules_from_sdf(result, sanitize=False)
    lookup = {m.GetProp("_Name"): m for m in after}
    names = [m.GetProp("_Name") for m in before]
    if (
        len(before) != len(after)
        or len(lookup) != len(before)
        or set(names) != set(lookup)
        or "" in lookup
    ):
        raise ValueError("Missing, repeated or unexpected pose IDs")
    rows = []
    for m, name in zip(before, names, strict=True):
        y = lookup[name]
        shift = coordinate_error(m, y)
        if shift > 0.002:
            raise ValueError(f"GNINA moved heavy atoms in {name}")
        cnn = _field(y, "CNNscore")
        aff = _field(y, "CNNaffinity")
        if not 0 <= cnn <= 1:
            raise ValueError("CNNscore out of range")
        var = _field(y, "CNNaffinity_variance") if y.HasProp("CNNaffinity_variance") else None
        if var is not None and var < 0:
            raise ValueError("Negative affinity variance")
        rows.append(
            dict(
                name=name,
                index=int(m.GetProp("sample_index")),
                pose=int(m.GetProp("pose_rank")),
                vina_energy=_field(m, "vina_energy"),
                CNNaffinity=aff,
                CNNscore=cnn,
                CNNaffinity_variance=var,
                coordinate_error_A=shift,
            )
        )
    if len(set((r["index"], r["pose"]) for r in rows)) != len(rows):
        raise ValueError("Repeated sample and mode")
    return rows


def best_affinity(rows):
    """Choose the maximum CNNaffinity, breaking ties by Vina pose number."""
    if not rows or len(set(r["index"] for r in rows)) != 1:
        raise ValueError("Expected exactly one ligand")
    if not all(math.isfinite(r["CNNaffinity"]) for r in rows):
        raise ValueError("Non-finite affinity")
    return min(rows, key=lambda r: (-r["CNNaffinity"], r["pose"]))


def score_poses(
    engine: Path,
    receptor: Path,
    sdf: bytes,
    *,
    seed: int = 1742,
    device: int | None = 0,
    timeout_s: int = 3600,
    workdir: Path | None = None,
):
    """GNINA directly scores input coordinates without minimization or pose generation."""
    if not engine.is_file() or not os.access(engine, os.X_OK) or not receptor.is_file():
        raise ValueError("Scoring executable or prepared receptor missing")
    with tempfile.TemporaryDirectory(dir=workdir) as sub:
        ligand = Path(sub) / "vina.sdf"
        ligand.write_bytes(sdf)
        out = Path(sub) / "gnina.sdf"
        cmd = [
            str(engine.resolve()),
            "-r",
            str(receptor.resolve()),
            "-l",
            str(ligand.resolve()),
            "-o",
            str(out.resolve()),
            "--score_only",
            "--cnn_scoring",
            "rescore",
            "--cpu",
            "1",
            "--seed",
            str(seed),
        ]
        cmd += ["--no_gpu"] if device is None else ["--device", str(device)]
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout_s, cwd=sub)
        if not out.is_file():
            raise ValueError("No GNINA output")
        result = out.read_bytes()
    return read_rescore(sdf, result)


def annotate(mol, row):
    """Keep Vina's mapped molecule and original coordinates, adding GNINA fields."""
    if mol.GetProp("_Name") != row["name"]:
        raise ValueError("Score and pose ID differ")
    out = Chem.Mol(mol)
    for k in ("CNNaffinity", "CNNscore", "CNNaffinity_variance", "coordinate_error_A"):
        if row[k] is not None:
            out.SetDoubleProp(k, row[k])
    return out


class VinaGNINAOracle:
    """Batch the CNN calls while keeping a durable, molecule-level Vina cache."""

    def __init__(self, cfg, reference, pose, seed):
        from .pose import PoseEvaluator, coordinates

        center = cfg.center or tuple(coordinates(reference).mean(axis=0))
        self.cfg = cfg
        if not cfg.gnina.is_file() or not os.access(cfg.gnina, os.X_OK):
            raise ValueError("Missing GNINA executable")
        self.sampling = Sampling(
            cfg.executable,
            cfg.receptor,
            center,
            seed,
            cfg.size,
            cfg.exhaustiveness,
            cfg.modes,
            cfg.energy_range,
            cfg.cpu,
            cfg.timeout_s,
        )
        self.evaluator = (
            PoseEvaluator(cfg.receptor, reference, pose) if pose.mode != "off" else None
        )

    def _get_modes(self, job, folder):
        import json
        from hashlib import sha256

        from .oracles import Observation

        i, cid, smiles = job
        record = folder / f"{i}.json"
        path = folder / f"{i}.sdf.gz"
        raw = folder / f"{i}.pdbqt.gz"
        if record.exists():
            info = json.loads(record.read_text())
            if info["cid"] != cid or info["smiles"] != smiles:
                raise ValueError("Stale ligand cache")
            if info["status"] != "docked":
                return Observation(None, info["status"], info["detail"])
            if (
                info["sdf_hash"] != sha256(path.read_bytes()).hexdigest()
                or info["pdbqt_hash"] != sha256(raw.read_bytes()).hexdigest()
            ):
                raise ValueError("Cached poses were modified")
            return gzip.decompress(path.read_bytes())
        info = dict(cid=cid, smiles=smiles)
        try:
            result = sample_poses(self.sampling, i, cid, smiles, folder)
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError, OverflowError) as e:
            info.update(status="invalid_ligand_or_pose", detail=str(e)[:500])
        except subprocess.TimeoutExpired:
            info.update(status="timeout", detail="Vina time limit exceeded")
        except subprocess.CalledProcessError as e:
            info.update(status="engine_failed", detail=(e.stderr or e.stdout or str(e))[-800:])
        else:
            info.update(
                **result,
                status="docked",
                sdf_hash=sha256(path.read_bytes()).hexdigest(),
                pdbqt_hash=sha256(raw.read_bytes()).hexdigest(),
            )
        atomic_write(record, json.dumps(info, allow_nan=False, sort_keys=True).encode())
        if info["status"] != "docked":
            return Observation(None, info["status"], info["detail"])
        return gzip.decompress(path.read_bytes())

    def batch(self, jobs, stage):
        import json
        from collections import defaultdict
        from concurrent.futures import ThreadPoolExecutor

        from .oracles import Observation

        saved = stage / "poses"
        folder = stage / "vina"
        for p in (folder, saved):
            p.mkdir(exist_ok=True)
        step = self.cfg.score_batch
        with ThreadPoolExecutor(max_workers=self.cfg.jobs) as executor:
            for k in range(0, len(jobs), step):
                group = jobs[k : k + step]
                inputs = list(executor.map(self._get_modes, group, [folder] * len(group)))
                payload = b"".join(d for d in inputs if isinstance(d, bytes))
                rows = defaultdict(list)
                if payload:
                    try:
                        values = score_poses(
                            self.cfg.gnina,
                            self.cfg.receptor,
                            payload,
                            seed=self.cfg.cnn_seed,
                            device=self.cfg.gpu,
                            timeout_s=self.cfg.cnn_timeout_s,
                            workdir=stage,
                        )
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                        raise RuntimeError(
                            "GNINA failed. Cached Vina poses retained for resume."
                        ) from e
                    for row in values:
                        rows[row["index"]].append(row)
                for data, (i, cid, _) in zip(inputs, group, strict=True):
                    if isinstance(data, Observation):
                        yield data
                        continue
                    values = rows[i]
                    best = best_affinity(values)
                    ligands = molecules_from_sdf(data)
                    if len(ligands) != len(values):
                        raise ValueError("Incomplete affinity results")
                    selected = annotate(ligands[best["pose"] - 1], best)
                    selected.SetProp("_Name", cid)
                    metrics = dict(
                        vina_min=min(r["vina_energy"] for r in values),
                        n_modes=len(values),
                        pose_rank=best["pose"],
                        **{
                            name: best[name]
                            for name in (
                                "CNNaffinity",
                                "CNNscore",
                                "CNNaffinity_variance",
                                "vina_energy",
                            )
                        },
                    )
                    selected.SetDoubleProp("vina_min", metrics["vina_min"])
                    atomic_write(saved / f"{i}.sdf", sdf_bytes([selected]))
                    atomic_write(saved / f"{i}.json", json.dumps(values, allow_nan=False).encode())
                    diagnosis = self.evaluator.evaluate(selected) if self.evaluator else None
                    yield Observation(
                        best["CNNaffinity"], "scored", pose=diagnosis, components=metrics
                    )

    def close(self):
        pass
