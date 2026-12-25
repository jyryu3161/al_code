"""Generate a small software test, using artificial sites and no biological structures."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from aldock.study.directional import Partner, reference_pdbqt
from aldock.study.parameters import Diversity, Network, Settings, Thresholds
from aldock.study.protocol import (
    Design,
    Engines,
    Execution,
    Protocol,
    Sampling,
    Target,
    dump_protocol,
)


def generate(destination: Path, tools: Path, gpu: bool = False):
    """Create inputs and a screen protocol only. Real binaries must be installed separately."""
    destination.mkdir(parents=True, exist_ok=False)
    ref = Chem.AddHs(Chem.MolFromSmiles("Oc1ccccc1"))
    if AllChem.EmbedMolecule(ref, randomSeed=73) != 0:
        raise ValueError("Could not generate a test conformer")
    sdf = destination / "reference.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(Chem.RemoveHs(ref))
    ligand = Partner.parse(reference_pdbqt(Chem.SDMolSupplier(str(sdf))[0]))
    d = ligand.xyz[ligand.donors[0]]
    v = ligand.xyz[ligand.hydrogens[0]] - d
    oxygen = d + v * 2.8 / np.linalg.norm(v)
    # One acceptor plus six carbon atoms on an octahedron. This is not a protein.
    with (destination / "receptor.pdbqt").open("w") as out:
        for i, xyz in enumerate([oxygen, *(np.eye(3) * 6), *(np.eye(3) * -6)], 1):
            a, q, kind = ("O", -0.4, "OA") if i == 1 else ("C", 0.0, "C")
            coords = "".join(f"{x:8.3f}" for x in xyz)
            out.write(
                f"ATOM  {i:5d} {a:^4} GLY A{i:4d}    {coords}  1.00  0.00    {q:6.3f} {kind}\n"
            )
    with (destination / "library.csv").open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(["Catalog ID", "smiles"])
        for i, group in enumerate(
            ("C", "CC", "CCC", "F", "Cl", "C#N", "O", "N", "OC", "OCC", "C(=O)O", "C(=O)N")
        ):
            for j, ring in enumerate(("Oc1ccccc1", "Oc1cccc({})c1", "Oc1ccc({})cc1")):
                smi = ring.format(group) if j else ring + group
                table.writerow([f"SYN_{i:02d}_{j}", smi])

    def tool(name):
        return os.path.relpath((tools / name).resolve(), destination.resolve())

    protocol = Protocol(
        format_version=1,
        library="library.csv",
        workspace="results",
        targets={"SYNTHETIC": Target(reference="reference.sdf", receptor="receptor.pdbqt")},
        engines=Engines(
            vina=tool("vina"),
            gnina=tool("gnina-launch"),
            gnina_binary=tool("gnina"),
            cnn_device=0 if gpu else None,
        ),
        execution=Execution(workers=2, graph_jobs=1, graph_batch_size=8),
        design=Design(
            initial=12,
            training_cap=2,
            acquisitions=2,
            schedule_cycles=3,
            members=2,
            top=12,
            clusters=3,
            priority_per_target=2,
        ),
        docking=Sampling(exhaustiveness=1, modes=2, box_angstrom=14.0, cnn_chunk=12),
        parameters=Settings(
            similarity_min=0.0,
            exploration_start=0.7,
            exploration_end=0.1,
            network=Network(
                hidden_size=32,
                depth=2,
                batch_size=4,
                epochs=3,
                patience=2,
                warmup_epochs=1,
                dropout=0.1,
            ),
            thresholds=Thresholds(residue_jaccard=0.0, rmsd_angstrom=5.0),
            diversity=Diversity(dimensions=3, neighbors=4),
        ),
    )
    path = destination / "screen.yml"
    path.write_text(
        "# Artificial test only. Thresholds relaxed for software testing.\n"
        + dump_protocol(protocol)
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tools", type=Path, default=Path("tools"))
    parser.add_argument("--gpu", action="store_true", help="Use GNINA on the first visible GPU")
    args = parser.parse_args()
    print(generate(args.directory, args.tools, args.gpu))
