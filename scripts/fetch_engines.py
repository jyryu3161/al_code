"""Install the two upstream executables, with a fixed length and SHA-256 for each."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    url: str
    size: int
    sha256: str


ASSETS = {
    "vina": Asset(
        "https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64",
        4056088,
        "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644",
    ),
    "gnina": Asset(
        "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static",
        2056131000,
        "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172",
    ),
}
LAUNCHER = Path(__file__).with_name("gnina-launch")


def verify(path: Path, asset: Asset):
    if not path.is_file() or path.stat().st_size != asset.size:
        raise ValueError(f"Missing or wrong-sized file for {asset.url}: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != asset.sha256:
        raise ValueError(f"Unexpected SHA-256 for {path} (expected {asset.sha256})")


def install(directory, source_dir=None, verify_only=False):
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    for name, asset in ASSETS.items():
        dest = directory / name
        if verify_only or dest.exists() or dest.is_symlink():
            verify(dest, asset)
        else:
            print(f"Installing {name} ({asset.size:,} bytes)", flush=True)
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                partial = Path(temp) / name
                if source_dir is None:
                    with (
                        urllib.request.urlopen(asset.url, timeout=180) as stream,
                        partial.open("xb") as f,
                    ):
                        if not stream.geturl().startswith("https://"):
                            raise ValueError("An HTTPS download is required")
                        while data := stream.read(1 << 20):
                            if f.tell() + len(data) > asset.size:
                                raise ValueError(f"Oversized download for {name}")
                            f.write(data)
                else:
                    shutil.copyfile(source_dir / name, partial)
                verify(partial, asset)
                partial.chmod(0o755)
                os.link(partial, dest)
        if not os.access(dest, os.X_OK):
            raise ValueError(f"Check execute permission for {dest}")
        print(f"{name}  {asset.sha256}  OK", flush=True)
    launch = directory / LAUNCHER.name
    if not verify_only and not (launch.exists() or launch.is_symlink()):
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            partial = Path(temp) / LAUNCHER.name
            shutil.copyfile(LAUNCHER, partial)
            partial.chmod(0o755)
            os.link(partial, launch)
    if (
        not launch.is_file()
        or launch.read_bytes() != LAUNCHER.read_bytes()
        or not os.access(launch, os.X_OK)
    ):
        raise ValueError(f"Missing, modified or non-executable launcher at {launch}")
    print("gnina-launch  OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "tools"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true")
    group.add_argument(
        "--source-dir", type=Path, help="Use verified local copies named vina and gnina"
    )
    a = p.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        p.error("These release assets require Linux x86-64.")
    try:
        install(a.directory, a.source_dir, a.verify_only)
    except (OSError, ValueError) as exc:
        p.exit(
            1, f"Installation stopped: {exc}\nSee docs/installation.md for offline installation.\n"
        )


if __name__ == "__main__":
    main()
