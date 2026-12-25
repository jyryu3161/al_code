"""Small offline tests for data integrity, acquisition replay and engine provisioning."""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

from scripts import fetch_engines
from scripts.synthetic_study import generate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def paper(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "paper"))
    import archives
    import pools

    return archives, pools


def zip_data(tmp_path, filename="table.csv", contents=b"hello", digest=None, symlink=False):
    dest = tmp_path / "test.zip"
    with ZipFile(dest, "w") as z:
        item = ZipInfo(filename)
        if symlink:
            item.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(item, contents)
        if not digest:
            digest = hashlib.sha256(contents).hexdigest()
        z.writestr("SHA256SUMS", f"{digest}  {filename}\n")
    return dest


def test_outer_and_inner_checks(paper, tmp_path, monkeypatch):
    a, _ = paper
    archive = zip_data(tmp_path)
    dest = tmp_path / "new"
    with pytest.raises(ValueError, match="does not match"):
        a.authenticate(archive, "data")
    lock = tmp_path / "auth"
    monkeypatch.setattr(a, "LOCK", lock)
    lock.write_text(f"{a.sha256(archive)}  ALDock-data-v1.zip\n")
    assert a.authenticate(archive, "data") == a.sha256(archive)
    a.unpack_data(archive, dest)
    assert (dest / "table.csv").read_bytes() == b"hello"
    with ZipFile(archive) as z:
        entries = a.Contents(z, 2048)
        with pytest.raises(ValueError, match="Unchecked"):
            entries.finish()
        with pytest.raises(ValueError, match="size"):
            a.Contents(z, 1)
    bad = zip_data(tmp_path, digest="c" * 64)
    with pytest.raises(ValueError, match="Checksum"):
        a.unpack_data(bad, tmp_path / "changed")
    with pytest.raises(ValueError, match="Corrupt"):
        a.parse(lock.read_text() * 2)


@pytest.mark.parametrize(
    "name,link",
    [
        ("../bad", False),
        ("/bad", False),
        ("bad/link", True),
        ("p\\name", False),
        ("a/../b", False),
        ("./f", False),
    ],
)
def test_bad_archive_names(paper, tmp_path, name, link):
    a, _ = paper
    with pytest.raises(ValueError, match="Invalid archive path"):
        a.unpack_data(zip_data(tmp_path, filename=name, symlink=link), tmp_path / "extracted")
    assert not (tmp_path / "extracted").exists()


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.8, 1.0])
def test_full_pool_top_ties(paper, alpha):
    _, p = paper
    m = np.array([[2.0, 2.0, 9.0, 5.5, 5.5], [4.0, 4.0, 9.0, 7.5, 7.5]], dtype=np.float32)
    ids = np.array([4, 3, 2, 1, 0])

    def scale(x):
        return (x - x.min()) / (np.ptp(x) or 1)

    expected = scale(m.mean(0, dtype=float)) * (1 - alpha) + scale(m.std(0, dtype=float)) * alpha
    order, score, _ = p.winners(m, alpha, ids, 3)
    np.testing.assert_array_equal(order, np.lexsort((ids, -expected))[:3])
    np.testing.assert_array_equal(score, expected[order])
    order, score, _ = p.winners(np.ones_like(m), alpha, ids, 2)
    np.testing.assert_array_equal(order, [4, 3])
    np.testing.assert_array_equal(score, [0, 0])
    m[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        p.winners(m, alpha, ids, 2)


def test_synthetic_input_has_reference_contacts_and_does_not_run(tmp_path):
    from aldock.study.screen import Screen

    path = generate(tmp_path / "synth", tmp_path / "missing")
    screen = Screen(path)
    report = screen.execute("check", inputs_only=True)
    assert report["engines"] is None and report["inputs"]["library_rows"] == 36
    assert len(report["inputs"]["targets"]["SYNTHETIC"]["reference_hbond_residues"]) == 1
    assert not screen.workspace.exists()
    with pytest.raises(FileExistsError):
        generate(tmp_path / "synth", tmp_path)


def test_fetch_offline_reject_corruption_and_do_not_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "tools"
    content = b"local test"
    asset = fetch_engines.Asset(
        "https://example.invalid/test", len(content), hashlib.sha256(content).hexdigest()
    )
    monkeypatch.setattr(fetch_engines, "ASSETS", {"vina": asset})
    f = source / "vina"
    f.write_bytes(b"x" * len(content))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_engines.install(dest, source)
    assert not (dest / "vina").exists()
    f.write_bytes(content)
    fetch_engines.install(dest, source)
    fetch_engines.install(dest, verify_only=True)
    assert (dest / "vina").stat().st_mode & stat.S_IXUSR
    (dest / "vina").write_bytes(b"pre-existing")
    with pytest.raises(ValueError, match="wrong-sized"):
        fetch_engines.install(dest, source)
    assert (dest / "vina").read_bytes() == b"pre-existing"


def test_install_never_repurposes_user_directory(tmp_path):
    file = tmp_path / "marker"
    file.write_text("keep")
    result = subprocess.run(
        ["bash", str(ROOT / "install.sh"), "--venv", str(tmp_path)], capture_output=True, text=True
    )
    assert result.returncode != 0 and "unrelated directory" in result.stderr
    assert list(tmp_path.iterdir()) == [file]


def test_consistent_engine_digests_and_pin_files():
    from aldock.study.protocol import read_protocol

    engines = read_protocol(ROOT / "configs/primary.yml").engines
    for name, asset in fetch_engines.ASSETS.items():
        assert asset.sha256 == getattr(engines, f"{name}_sha256")
    for profile in ("cpu", "paper", "cuda", "build"):
        locked = (ROOT / "constraints" / f"{profile}.txt").read_text().splitlines()
        assert all("==" in s for s in locked if s.strip() and not s.startswith("#"))
    assert (
        json.loads((ROOT / "configs/screen.schema.json").read_text())["additionalProperties"]
        is False
    )


def test_model_archive_only_accepts_numeric_native_tensors(paper):
    import io

    from check_models import restore
    from chemprop.models import MoleculeModel

    from aldock.study.chemprop_fit import Graphs, native_config

    original = MoleculeModel(native_config("cpu")).eval()
    state = {k: v.detach().numpy() for k, v in original.state_dict().items()}

    def reader(weights):
        stream = io.BytesIO()
        np.savez(stream, **weights)
        return {"weights": stream.getvalue()}

    class Source:
        def __init__(self, weights):
            self.files = reader(weights)

        def read(self, key):
            return self.files[key]

    member = dict(file="weights", center=0.0, scale=1.0, seed=6, epoch=3, validation_mse=0.3)
    split = dict(validation=[2], split_seed=6)
    restored = restore(Source(state), member, split)
    graph = Graphs(["CO", "CCC", "CCO"])
    expected = original([graph.pack(np.arange(3))]).flatten().detach().numpy()
    np.testing.assert_array_equal(restored.predict(graph, np.arange(3)), expected)
    with pytest.raises(ValueError, match="tensor names"):
        restore(Source({"unrecognized": np.zeros(2)}), member, split)
    key = next(iter(state))
    with pytest.raises(ValueError, match="tensor contract"):
        restore(Source({**state, key: state[key].astype("float64")}), member, split)
