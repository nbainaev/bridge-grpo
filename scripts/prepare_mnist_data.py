"""Restore the original MNIST subsets from the v2 handoff into ignored local paths."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DESTINATIONS = {
    "mnist15": "experiments/mnist15/vendor/mnist_sb_light/data",
    "mnist_dsbm": "experiments/mnist_dsbm/data/mnist",
}
HASHES = {
    "mnist_train.npz": "463a0439adb1ce0bbe1acd5d9fea6e5f509e983080c85637d5aaa245c5ff4658",
    "mnist_test.npz": "aa2ae2b9d184a54aeb901c5f8adc008c4e385e606f3ce0b8655b197e5f467fc6",
}


def read_subsets(archive: ZipFile) -> dict[str, bytes]:
    prefix = f"bridge-grpo/{DESTINATIONS['mnist15']}/"
    arrays = {name: archive.read(prefix + name) for name in HASHES}
    for name, data in arrays.items():
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError(f"Archive checksum mismatch for {name}")
    return arrays


def restore(root: Path, projects: list[str], arrays: dict[str, bytes]) -> None:
    targets = [(root / DESTINATIONS[project] / name, data)
               for project in projects for name, data in arrays.items()]
    for path, data in targets:
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different data at {path}")
    for path, data in targets:
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(data)
        pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original bridge-grpo-v2.zip handoff")
    parser.add_argument("--project", choices=("both", *DESTINATIONS), default="both")
    parser.add_argument("--check", action="store_true", help="Verify archive only")
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        arrays = read_subsets(source)
    if not args.check:
        projects = list(DESTINATIONS) if args.project == "both" else [args.project]
        restore(ROOT, projects, arrays)
    print("Verified original MNIST train and test SHA-256 digests.")


if __name__ == "__main__":
    main()
