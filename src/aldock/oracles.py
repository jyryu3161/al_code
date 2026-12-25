"""Reveal one precomputed score or run seeded QuickVina with Meeko ligand I/O."""

from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from .config import PoseSpec, QuickVina
from .library import canonical
from .pose import PoseEvaluator, PoseResult, coordinates


@dataclass(frozen=True)
class Observation:
    score: float | None
    status: str
    detail: str = ""
    pose: PoseResult | None = None
    components: dict | None = None


class ReplayOracle:
    def __init__(self, path: Path):
        self.con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)

    def observe(self, index: int, cid: str, smi: str, stage: Path) -> Observation:
        score = self.con.execute(
            "SELECT label FROM pool WHERE idx=? AND cid=?", (int(index), cid)
        ).fetchone()
        if score is None:
            raise ValueError("Invalid index/CID association")
        if score[0] is None:
            return Observation(None, "missing_label")
        return Observation(float(score[0]), "scored")

    def close(self):
        self.con.close()


def seed_for(seed: int, cid: str, tag: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{cid}\0{tag}".encode()).digest()
    return (int.from_bytes(digest[:8], "big") % (2**31 - 2)) + 1


def parse_modes(text: str) -> list[tuple[float, str]]:
    """Split the output into independent poses, retaining Meeko atom mappings."""
    models = re.findall(r"^MODEL\b[^\n]*\n(.*?)^ENDMDL\b", text, flags=re.M | re.S)
    if not models and not re.search(r"^MODEL\b", text, flags=re.M):
        models = [text]
    if not models or (
        len(models) != len(re.findall(r"^MODEL\b", text, re.M))
        and re.search(r"^MODEL\b", text, flags=re.M)
    ):
        raise ValueError("Incomplete docking output")
    poses = []
    for model in models:
        matches = re.findall(r"^REMARK VINA RESULT:\s*(\S+)", model, flags=re.M)
        if len(matches) != 1 or not math.isfinite(float(matches[0])):
            raise ValueError("Invalid energy record")
        if not re.search(r"^(?:ATOM  |HETATM)", model, re.M):
            raise ValueError("Missing pose atoms")
        poses.append((float(matches[0]), model))
    return poses


def restore(block: str, expected: str) -> Chem.Mol:
    from meeko import PDBQTMolecule, RDKitMolCreate

    docked = PDBQTMolecule(block, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(docked)
    if len(mols) != 1 or mols[0] is None:
        raise ValueError("Missing SMILES or atom map in docking output")
    mol = Chem.RemoveHs(mols[0])
    if canonical(mol) != expected:
        raise ValueError("Pose and source structures differ")
    coordinates(mol)
    return mol


class QuickVinaOracle:
    def __init__(self, cfg: QuickVina, reference: Chem.Mol, pose: PoseSpec, seed: int):
        if not cfg.executable.is_file() or not os.access(cfg.executable, os.X_OK):
            raise ValueError("Provide a local executable with execution permission")
        if cfg.receptor.suffix.lower() != ".pdbqt" or not any(
            line.startswith("ATOM  ") for line in cfg.receptor.read_text().splitlines()
        ):
            raise ValueError("Expected a prepared protein receptor in PDBQT format")
        try:
            from meeko import MoleculePreparation
        except ImportError as e:
            raise ImportError("Install the dock extra to use the qvina oracle") from e
        self.preparer = MoleculePreparation(rigid_macrocycles=True)
        self.seed = seed
        self.cfg = cfg
        self.center = cfg.center or tuple(coordinates(reference).mean(axis=0))
        self.evaluator = (
            PoseEvaluator(cfg.receptor, reference, pose) if pose.mode != "off" else None
        )

    def _command(self, ligand: Path, output: Path, seed: int) -> list[str]:
        cfg = self.cfg
        cmd = [
            str(cfg.executable),
            "--receptor",
            str(cfg.receptor),
            "--ligand",
            str(ligand),
            "--out",
            str(output),
            "--cpu",
            str(cfg.cpu),
            "--seed",
            str(seed),
            "--exhaustiveness",
            str(cfg.exhaustiveness),
            "--num_modes",
            str(cfg.modes),
            "--energy_range",
            str(cfg.energy_range),
        ]
        for i, axis in enumerate("xyz"):
            cmd.extend(
                [f"--center_{axis}", str(self.center[i]), f"--size_{axis}", str(cfg.size[i])]
            )
        return cmd

    def _dock(self, mol: Chem.Mol, work: Path, seed: int) -> list[tuple[float, str]]:
        from meeko import PDBQTWriterLegacy

        setups = self.preparer.prepare(mol)
        if len(setups) != 1:
            raise ValueError("Expected one prepared ligand per conformer")
        block, ok, message = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            raise ValueError(message)
        ligand = work / "ligand.pdbqt"
        output = work / "docked.pdbqt"
        ligand.write_text(block)
        output.unlink(missing_ok=True)
        subprocess.run(
            self._command(ligand, output, seed),
            cwd=work,
            check=True,
            timeout=self.cfg.timeout_s,
            capture_output=True,
            text=True,
        )
        if not output.exists():
            raise ValueError("No docking output")
        return parse_modes(output.read_text())

    def observe(self, index: int, cid: str, smi: str, stage: Path) -> Observation:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = seed_for(self.seed, cid, "embed")
        parameters.numThreads = 1
        ids = AllChem.EmbedMultipleConfs(m, numConfs=self.cfg.conformers, params=parameters)
        if not ids:
            return Observation(None, "embedding_failed")
        if not AllChem.MMFFHasAllMoleculeParams(m):
            return Observation(None, "mmff_parameters_missing")
        fits = AllChem.MMFFOptimizeMoleculeConfs(m, numThreads=1, maxIters=1000)
        candidates = []
        try:
            with tempfile.TemporaryDirectory(dir=stage) as tmp:
                for conf, (status, _) in zip(ids, fits, strict=True):
                    if status != 0:
                        continue
                    ligand = Chem.Mol(m, False, conf)
                    candidates.extend(
                        self._dock(ligand, Path(tmp), seed_for(self.seed, cid, str(conf)))
                    )
            if not candidates:
                return Observation(None, "minimization_failed")
            energy, block = min(candidates, key=lambda x: x[0])
            best = restore(block, smi)
            diagnosis = self.evaluator.evaluate(best) if self.evaluator else None
        except subprocess.TimeoutExpired:
            return Observation(None, "timeout")
        except subprocess.CalledProcessError as e:
            return Observation(None, "engine_failed", (e.stderr or e.stdout or str(e))[-1000:])
        except (RuntimeError, ValueError, IndexError, KeyError) as e:
            return Observation(None, "invalid_pose_or_ligand", str(e)[:1000])
        poses = stage / "poses"
        poses.mkdir(exist_ok=True)
        # Numeric indices, never raw IDs, are used in output paths.
        (poses / f"{index}.pdbqt").write_text(block)
        best.SetProp("_Name", cid)
        best.SetDoubleProp("score", energy)
        with Chem.SDWriter(str(poses / f"{index}.sdf")) as target:
            target.write(best)
        return Observation(energy, "scored", pose=diagnosis)

    def close(self):
        pass
