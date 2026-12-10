"""Export trained artifacts on Colab, or fetch the bundle during a Render build."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
import zipfile
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent / "artifacts_vn_8models"
FILES = ("models.joblib", "metrics.json", "constraints.txt", "runtime.json")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")


def export_bundle(artifacts: Path, output: Path) -> None:
    for name in FILES[:2]:
        if not (artifacts / name).is_file():
            raise ValueError(f"Missing {artifacts / name}. Train the model first.")
    constraints = "".join(f"{name}=={importlib.metadata.version(name)}\n" for name in PACKAGES)
    runtime = {"python": platform.python_version()}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in FILES[:2]:
            bundle.write(artifacts / name, name)
        bundle.writestr("constraints.txt", constraints)
        bundle.writestr("runtime.json", json.dumps(runtime))
    print(f"Created {output.resolve()}")
    print(f"Set Render PYTHON_VERSION to {runtime['python']}")


def unpack_bundle(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != set(FILES) or len(bundle.namelist()) != len(FILES):
            raise ValueError("Invalid bundle. Export it with render_deploy.py export.")
        runtime = json.loads(bundle.read("runtime.json"))
        if runtime["python"].split(".")[:2] != platform.python_version().split(".")[:2]:
            raise ValueError(f"Set Render PYTHON_VERSION to {runtime['python']} and rebuild.")
        json.loads(bundle.read("metrics.json"))
        if bundle.getinfo("models.joblib").file_size == 0:
            raise ValueError("models.joblib is empty.")
        destination.mkdir(parents=True, exist_ok=True)
        # Chỉ giải nén các file đã kiểm tra.
        for name in FILES:
            with bundle.open(name) as source, (destination / name).open("wb") as target:
                shutil.copyfileobj(source, target)


def fetch_bundle(destination: Path) -> None:
    url = os.environ.get("IE105_DRIVE_BUNDLE_URL", "").strip()
    if not url:
        raise ValueError("Set IE105_DRIVE_BUNDLE_URL to your Google Drive bundle sharing link.")
    import gdown
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "bundle.zip"
        if not gdown.download(url=url, output=str(archive), fuzzy=True, quiet=False):
            raise ValueError("Download failed. Check the Drive file sharing permission/quota.")
        unpack_bundle(archive, destination)
    print(f"Artifacts ready in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "fetch"))
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--output", type=Path, default=Path("ie105-render-bundle.zip"))
    args = parser.parse_args()
    try:
        if args.action == "export":
            export_bundle(args.artifacts_dir, args.output)
        else:
            fetch_bundle(args.artifacts_dir)
    except (ValueError, OSError, zipfile.BadZipFile, importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"Render setup failed: {exc}\n")


if __name__ == "__main__":
    main()
