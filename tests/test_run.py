import csv
import json
from pathlib import Path

import numpy as np
import pytest
from filelock import FileLock

from aldock.acquisition import utilities
from aldock.cli import main
from aldock.config import Run, read_config
from aldock.oracles import ReplayOracle
from aldock.run import digest, run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture()
def cfg(tmp_path):
    opts = read_config(EXAMPLES / "demo.yml").model_dump()
    opts.update(output=tmp_path / "run", budget=19, cycles=2, initial_size=10, batch_size=6)
    opts["model"].update(epochs=5)
    return Run.model_validate(opts)


def test_replay_full_pool_direction_final_refit_and_byte_stable_resume(cfg):
    report = run(cfg)
    assert (
        report["attempts"] == 19 and report["completed_cycles"] == 2 and report["stop"] == "budget"
    )
    root = cfg.output
    rows = read(root / "observations.csv")
    assert len({r["cid"] for r in rows}) == len(rows) == 19
    assert {r["CID"] for r in read(cfg.library.initial_csv)} <= {r["cid"] for r in rows[:10]}
    assert [int(r["attempted"]) for r in read(root / "cycles.csv")] == [10, 6, 3]
    previous = set()
    for cycle, alpha in ((0, None), (1, 0.8), (2, 0.2)):
        batch = [r for r in rows if int(r["cycle"]) == cycle]
        if cycle:
            arr = np.load(root / f"cycle_{cycle:03}" / "predictions.npz")
            assert len(arr["indices"]) == report["pool"] - len(previous)
            assert not set(arr["indices"]) & previous
            u = utilities(arr["mean"], arr["spread"], alpha=alpha)
            np.testing.assert_allclose(u.acquisition, arr["utility"])
            np.testing.assert_allclose(
                sorted(u.acquisition, reverse=True)[: len(batch)],
                [float(r["utility"]) for r in batch],
            )
            trained = json.loads((root / f"cycle_{cycle:03}" / "fit.json").read_text())
            assert set(trained["training_indices"]) == previous
        previous.update(int(r["index"]) for r in batch)
    assert set(json.loads((root / "final/fit.json").read_text())["training_indices"]) == previous
    files = list(root.rglob("*.csv")) + [root / "summary.json", root / "final/model.pt"]
    original = [digest(f) for f in files]
    with pytest.raises(FileExistsError):
        run(cfg)
    assert run(cfg, resume=True) == report
    assert original == [digest(f) for f in files]


def test_resumed_journal_ignores_only_partial_last_write(cfg, monkeypatch):
    seen = []
    real = ReplayOracle.observe

    def broken(self, idx, cid, smi, stage):
        if len(seen) == 12:
            raise KeyboardInterrupt
        seen.append(idx)
        return real(self, idx, cid, smi, stage)

    monkeypatch.setattr(ReplayOracle, "observe", broken)
    with pytest.raises(KeyboardInterrupt):
        run(cfg)
    journal = cfg.output / ".cycle_001/observations.jsonl"
    with journal.open("ab") as f:
        f.write(b'{"score": -1')

    def resume(self, idx, cid, smi, stage):
        assert idx not in seen
        seen.append(idx)
        return real(self, idx, cid, smi, stage)

    monkeypatch.setattr(ReplayOracle, "observe", resume)
    run(cfg, resume=True)
    assert len(set(seen)) == cfg.budget
    monkeypatch.setattr(ReplayOracle, "observe", real)
    second = cfg.model_copy(update={"output": cfg.output.with_name("other")})
    run(second)
    assert digest(second.output / "observations.csv") == digest(cfg.output / "observations.csv")


@pytest.mark.parametrize(
    "file",
    [
        "cycle_001/selection.json",
        "cycle_001/predictions.npz",
        "cycle_001/events.json",
        "library/fingerprints.bin",
        "final/model.pt",
    ],
)
def test_rejects_changed_run_files(cfg, file):
    run(cfg)
    with (cfg.output / file).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="changed"):
        run(cfg, resume=True)


def test_rejects_changed_config_and_parallel_writers(cfg):
    run(cfg)
    with pytest.raises(ValueError, match="metadata"):
        run(cfg.model_copy(update={"seed": 201}), resume=True)
    with FileLock(str(cfg.output.with_name(".run.lock"))), pytest.raises(TimeoutError):
        run(cfg, resume=True)


@pytest.mark.parametrize("what", ["selection", "journal"])
def test_rejects_tampered_partial_round(cfg, monkeypatch, what):
    real = ReplayOracle.observe

    def interrupted(self, idx, cid, smi, stage):
        if (stage / "observations.jsonl").stat().st_size:
            raise KeyboardInterrupt
        return real(self, idx, cid, smi, stage)

    monkeypatch.setattr(ReplayOracle, "observe", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(cfg)
    stage = cfg.output / ".cycle_000"
    p = stage / ("selection.json" if what == "selection" else "observations.jsonl")
    p.write_text(p.read_text().replace('"position": 1', '"position": 90', 1))
    with pytest.raises(ValueError, match="checksum"):
        run(cfg, resume=True)


def test_failures_duplicates_nonnegative_and_extra_queries_consume_budget(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text(
        "CID,SMILES,score\na,CO,-2\nb,CC,-3\nc,CCC,\nd,CCl,2\ne,CN,-4\nf,CCN,-3\ng,COC,-4\nh,OC,-2\n"
    )
    spec = Run(
        library={"csv": f},
        output=tmp_path / "test",
        acquisition={"name": "random"},
        batch_size=1,
        oversample=3,
        initial_size=2,
        cycles=8,
        budget=10,
        seed=2,
    )
    report = run(spec)
    assert report["pool"] == 7 and report["attempts"] == 7 and report["stop"] == "empty_pool"
    assert report["scored"] == 6 and report["eligible"] == 5
    rows = read(spec.output / "observations.csv")
    assert len(set(r["cid"] for r in rows)) == 7
    assert {r["exclusion"] for r in rows} == {"", "nonnegative_score", "missing_label"}
    assert all(r["mean"] == "" for r in rows)
    for c in [1, 2]:
        valid = [r for r in rows if int(r["cycle"]) == c and r["eligible"] == "True"]
        added = [r for r in valid if r["in_update"] == "True"]
        assert added == sorted(valid, key=lambda r: (float(r["score"]), r["cid"]))[:1]


def test_can_check_without_running(cfg, tmp_path, capsys):
    f = tmp_path / "check.yml"
    f.write_text(cfg.model_dump_json())
    main(["check", str(f)])
    manifest = json.loads(capsys.readouterr().out)
    assert str(cfg.library.csv) in manifest["inputs"] and not cfg.output.exists()
    main(["run", str(f)])
    assert json.loads(capsys.readouterr().out)["attempts"] == 19
    with pytest.raises(SystemExit) as e:
        main(["run", str(f)])
    assert e.value.code == 2


def test_unrevealed_labels_cannot_influence_selection(cfg, tmp_path):
    report = run(cfg)
    assert report["completed_cycles"] == 2
    ids_seen = {r["cid"] for r in read(cfg.output / "observations.csv") if r["cycle"] == "0"}
    hidden = read(cfg.library.csv)
    for row in hidden:
        if row["CID"] not in ids_seen:
            row["score"] = "-25.0"
    path = tmp_path / "altered.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(hidden[0]))
        writer.writeheader()
        writer.writerows(hidden)
    modified = cfg.model_copy(
        update={
            "library": cfg.library.model_copy(update={"csv": path}),
            "output": tmp_path / "altered",
        }
    )
    run(modified)

    def read_choices(root):
        return json.loads((root / "cycle_001/selection.json").read_text())

    assert read_choices(cfg.output) == read_choices(modified.output)


@pytest.mark.parametrize(
    "policy", ["weighted", "lcb", "random", "gaussian", "uncertainty", "greedy"]
)
def test_read_only_audit_reconstructs_priorities(cfg, policy, capsys):
    cfg = cfg.model_copy(
        update={"acquisition": cfg.acquisition.model_copy(update={"name": policy})}
    )
    run(cfg)
    main(["verify", str(cfg.output)])
    stats = json.loads(capsys.readouterr().out)
    assert stats["verified"] and stats["rounds_with_priorities_checked"] == 2
    (cfg.output / "ranked.csv").write_text("changed")
    with pytest.raises(SystemExit):
        main(["verify", str(cfg.output)])


def test_rejects_signed_but_inconsistent_utility(cfg):
    from aldock.audit import verify
    from aldock.run import _seal

    run(cfg)
    folder = cfg.output / "cycle_001"
    path = folder / "predictions.npz"
    with np.load(path) as arr:
        fields = dict(arr)
    fields["utility"] *= -1
    np.savez(path, **fields)
    _seal(folder)
    with pytest.raises(ValueError, match="Utility mismatch"):
        verify(cfg.output)


def test_audit_explicitly_reports_missing_priorities(cfg):
    from aldock.audit import verify

    cfg = cfg.model_copy(update={"save_pool_predictions": False})
    run(cfg)
    assert verify(cfg.output)["rounds_with_priorities_checked"] == 0
