"""Independent Vina workers must see disjoint, restart-stable queues."""

# ruff: noqa: E402
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("meeko")

from aldock.study.dock_batch import execute, file_hash, pending, validate_shard
from aldock.study.workflow import main
from aldock.vina_gnina import Sampling


@pytest.fixture
def job(tmp_path: Path):
    engine = tmp_path / "vina"
    rec = tmp_path / "target"
    engine.write_bytes(b"test binary")
    engine.chmod(0o700)
    rec.write_bytes(b"test protein")
    cfg = Sampling(engine=engine, receptor=rec, center=(1, 2, 3), seed=1)
    queue = tmp_path / "queue.parquet"
    d = pd.DataFrame(
        dict(
            index=[70, 451, 5, 13, 22, 463, 805, 24, 900, 32, 77],
            CID=[f"m{i}" for i in range(11)],
            SMILES=["CCC"] * 11,
        )
    )
    d.to_parquet(queue, index=False)
    return ("target", cfg, queue, tmp_path / "poses")


def test_shard_membership_is_frozen_before_resume(job):
    full = pending(*job)
    folder = job[-1]
    digest = file_hash(folder / "design.json")
    first = [pending(*job, shard=(i, 3)) for i in range(3)]
    assert [len(x) for x in first] == [4, 4, 3]
    for i, x in enumerate(first):
        assert x == full[i::3]
    status = dict(index=451, CID="m1", status="timeout", target="target")
    (folder / "451.json").write_text(json.dumps(status))
    assert pending(*job, shard=(0, 3)) == first[0]
    assert pending(*job, shard=(1, 3)) == first[1][1:]
    assert pending(*job, shard=(2, 3)) == first[2]
    assert pending(*job) == [full[0], *full[2:]]
    assert file_hash(folder / "design.json") == digest
    assert pending(*job, shard=(11, 12)) == []
    execute([job], 1, shard=(11, 12))


def test_parallel_first_read_and_tampering(job):
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(lambda i: pending(*job, shard=(i, 4)), range(4)))
    flat = [t[-1] for tasks in result for t in tasks]
    assert len(flat) == len(set(flat)) == 11
    assert sorted(flat) == sorted(t[-1] for t in pending(*job))
    job[1].receptor.write_bytes(b"unexpected change")
    with pytest.raises(ValueError, match="Design mismatch"):
        pending(*job, shard=(2, 4))


def test_recheck_status_and_pose(job):
    tasks = pending(*job)
    _, _, folder, cid, _, idx = tasks[0]
    status = dict(target="target", CID=cid, index=idx, status="unknown")
    file = folder / f"{idx}.json"
    file.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="status"):
        pending(*job)
    status.update(status="docked", sdf_sha256="0" * 64)
    file.write_text(json.dumps(status))
    (folder / f"{idx}.sdf.gz").write_bytes(b"changed pose")
    with pytest.raises(ValueError, match="Pose hash"):
        pending(*job, shard=(0, 3))


@pytest.mark.parametrize(
    "shard", [(1, 1), (0, 0), (-1, 2), (2, -1), (2, 2), (True, 3), (1.0, 2), (0,)]
)
def test_invalid_shard(shard):
    with pytest.raises(ValueError, match="shard"):
        validate_shard(shard)


@pytest.mark.parametrize(
    "args",
    [
        ["select", "--shard", "0", "3"],
        ["run", "--shard", "1", "2"],
        ["dock", "--shard", "4", "4"],
        ["check", "--through", "1"],
        ["dock", "--workers", "0"],
        ["run", "--partial"],
    ],
)
def test_reject_invalid_cli_combinations_before_reading_design(args):
    with pytest.raises(SystemExit) as error:
        main(["absent.json", *args])
    assert error.value.code == 2


def test_no_worker():
    with pytest.raises(ValueError, match="worker"):
        execute([], 0)
