"""Contracts for the portable study CLI, including non-default parameters."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aldock.cli import main
from aldock.study.campaign import choose
from aldock.study.design import ConfiguredPlan, Plan, parse_plan
from aldock.study.parameters import Settings
from aldock.study.prioritize import annotate
from aldock.study.protocol import Design, Protocol, dump_protocol, read_protocol, scaffold
from aldock.study.screen import Screen, file_info, input_count, probe

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "configs/primary.yml"
TARGET = ROOT / "configs/target.yml"


def test_schema_and_primary_plan_identity():
    assert Protocol.model_json_schema() == json.loads(
        (PRIMARY.parent / "screen.schema.json").read_text()
    )
    config = read_protocol(PRIMARY)
    assert config.overview()["total_requests"] == 131072
    assert config.overview()["total_priority_assignments"] == 20
    assert list(config.targets) == ["STK33", "MAP2K4"]
    for target in config.targets:
        expected = json.loads((ROOT / "examples/study" / f"{target}.json").read_text())
        assert asdict(config.plan(target)) == expected
        assert config.plan(target).cycles == 20 and config.design.acquisitions == 15
        assert type(config.plan(target)) is Plan
    assert config.targets["MAP2K4"].panel is None
    assert config.targets["STK33"].panel is not None
    assert config.execution.device == "cuda"
    pilot = read_protocol(TARGET)
    assert pilot.engines.cnn_device is None and pilot.execution.device == "cpu"
    assert pilot.overview()["total_requests"] == 320


def test_init_and_plan_without_inputs(tmp_path, monkeypatch, capsys):
    project = tmp_path / "my study"
    monkeypatch.chdir(tmp_path)
    main(["init", str(project), "--target", "TARGET_2"])
    cfg = project / "screen.yml"
    assert not list((project / "inputs").iterdir())
    assert "cnn_device: null" in cfg.read_text()
    before = cfg.read_bytes()
    with pytest.raises(SystemExit):
        main(["init", str(project), "--target", "OTHER"])
    assert cfg.read_bytes() == before
    capsys.readouterr()
    main(["screen", str(cfg), "plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["targets"] == ["TARGET_2"] and plan["total_requests"] == 320
    assert not (project / "results").exists()
    screen = Screen(cfg)
    assert screen.resolve(screen.cfg.engines.vina) == tmp_path / "tools/vina"
    with pytest.raises(ValueError, match="Missing or empty"):
        screen.execute("check", inputs_only=True)
    for kwargs in (dict(deep=True), dict(inputs_only=True), dict(through=1)):
        with pytest.raises(ValueError):
            screen.execute("plan", **kwargs)
    for end in (-1, 4):
        with pytest.raises(ValueError):
            screen.execute("run", through=end)


@pytest.mark.parametrize(
    "label",
    [
        "../T",
        "9T",
        "A-B",
        "",
        "Features",
        "graphs",
        "FROZEN_SET",
        "Study",
        "prepared",
        "engines",
        "contract",
        "T" * 41,
    ],
)
def test_reserved_and_unsafe_target_names_fail_before_writes(tmp_path, label):
    with pytest.raises(ValueError):
        scaffold(tmp_path / "new", label, tmp_path)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    "update",
    [
        {"acquisitions": 21},
        {"initial": False},
        {"training_cap": 0},
        {"clusters": 1},
        {"members": 1},
        {"priority_per_target": 31},
        {"top": 29},
        {"training_capp": 34},
        {"members": "2"},
        {"initial": 3, "training_cap": 2, "acquisitions": 1},
    ],
)
def test_design_guards(update):
    with pytest.raises(ValueError):
        Design(**update)


@pytest.mark.parametrize(
    "settings",
    [
        {"network": {"warmup_epochs": 30}},
        {"network": {"epochs": 1}},
        {"network": {"max_lr": 0.00001}},
        {"network": {"validation_fraction": 0.0}},
        {"network": {"validation_split": "rows"}},
        {"network": {"dropout": 1.0}},
        {"thresholds": {"min_angle_degrees": 181}},
        {"thresholds": {"rmsd_angstrom": float("nan")}},
        {"thresholds": {"mcs_timeout_s": 0}},
        {"similarity_min": 1.1},
        {"diversity": {"dimensions": 1}},
        {"exploration_end": -0.1},
    ],
)
def test_parameter_guards(settings):
    with pytest.raises(ValueError):
        Settings(**settings)


def test_duplicate_keys_wrong_schema_and_unsafe_workspace(tmp_path):
    cfg = tmp_path / "dup.yml"
    source = TARGET.read_text()
    for other in [
        source + "\nformat_version: 1\n",
        source.replace("  workers:", "  workers: 1\n  workers:"),
    ]:
        cfg.write_text(other)
        with pytest.raises(ValueError, match="Repeated YAML key"):
            read_protocol(cfg)
    for other in (
        source.replace("version: 1", "version: 2"),
        source.replace("library:", "lib:"),
        "key: [",
    ):
        cfg.write_text(other)
        with pytest.raises(ValueError):
            read_protocol(cfg)
    for folder in (".", ".."):
        cfg.write_text(source.replace("../runs/example-target", folder))
        with pytest.raises(ValueError, match="workspace"):
            Screen(cfg)
    data = read_protocol(TARGET).model_dump()
    data["targets"]["kinase_x"] = data["targets"]["KINASE_X"]
    with pytest.raises(ValueError, match="case-insensitive"):
        Protocol.model_validate(data)


@pytest.mark.parametrize(
    "rows",
    [
        "wrong,smiles\n1,C\n",
        "Catalog ID,smiles\n",
        "Catalog ID,smiles\nA,C\nA,O\n",
        "Catalog ID,smiles\nA, \n",
        "Catalog ID,smiles\n,C\n",
        "Catalog ID,smiles\n A,C\n",
        "Catalog ID,smiles\nA,C,1\n",
        "Catalog ID,smiles\nA\t1,C\n",
    ],
)
def test_invalid_catalogues(tmp_path, rows):
    src = tmp_path / "test.csv"
    src.write_text(rows)
    with pytest.raises(ValueError):
        input_count(src)


def test_table_preflight_and_executable_verification(tmp_path):
    f = tmp_path / "file"
    f.write_text("\ufeffCatalog ID,smiles\r\n0001,C\r\n1,CC\r\n")
    assert input_count(f) == 2
    assert file_info(f, file_info(f)) == file_info(f)
    with pytest.raises(ValueError, match="checksum"):
        file_info(f, "f" * 64)
    with pytest.raises(ValueError, match="executable"):
        probe(f)
    f.write_text("#!/bin/sh\necho failure >&2\nexit 1\n")
    f.chmod(0o755)
    with pytest.raises(ValueError, match="failure"):
        probe(f)


def test_alpha_and_plan_round_trip(tmp_path):
    cfg = tmp_path / "alpha.yml"
    cfg.write_text(
        TARGET.read_text()
        .replace("exploration_start: 0.8", "exploration_start: 0.0")
        .replace("exploration_end: 0.2", "exploration_end: 1.0")
    )
    proto = read_protocol(cfg)
    cfg.write_text(dump_protocol(proto))
    assert read_protocol(cfg) == proto
    plan = proto.plan("KINASE_X")
    assert isinstance(plan, ConfiguredPlan) and parse_plan(asdict(plan)) == plan
    n = 2 * plan.batch + 5
    data = pd.DataFrame(
        {"CID": [f"T{i:04d}" for i in range(n)], "mu": np.arange(n), "sigma": np.arange(n)[::-1]}
    )
    first, a = choose(data.copy(), plan, 1)
    last, b = choose(data.copy(), plan, 3)
    assert a == 0 and b == 1 and first[0] == n - 1 and last[0] == 0


def test_purchase_order_and_unchanged_clusters():
    d = pd.DataFrame(
        dict(
            target=["A"] * 3 + ["B"] * 3,
            selection_rank=[1, 2, 3] * 2,
            cluster=[2, 0, 1, 0, 1, 2],
            CID=["0002", "0001", "0003"] * 2,
            CNNaffinity=[6, 5, 5] * 2,
        )
    )
    a = annotate(d, 2)
    assert a.purchase_priority.tolist() == [True, True, False] * 2 and "purchase_priority" not in d
    for count in (True, 0, 4):
        with pytest.raises(ValueError):
            annotate(d, count)
    with pytest.raises(ValueError, match="repeated"):
        annotate(d.assign(cluster=0), 2)
    with pytest.raises(ValueError, match="order"):
        annotate(d.assign(CID=["2", "3", "1"] * 2), 2)
