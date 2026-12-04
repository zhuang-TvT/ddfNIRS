"""Convert an approved VFT cohort manifest into the arrays expected by train.py."""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat


N_CHANNELS = 53
N_SAMPLES = 3000


def load_manifest(path: Path, input_root: Path) -> list[tuple[Path, Path, int]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = {"hbo_path", "hbr_path", "label"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError("The manifest needs hbo_path, hbr_path, and label columns.")
        entries = []
        for line, row in enumerate(reader, start=2):
            try:
                hbo, hbr = (row[key].strip() for key in ("hbo_path", "hbr_path"))
                label = int(row["label"])
                if not hbo or not hbr or label not in range(4):
                    raise ValueError
            except (AttributeError, ValueError, TypeError):
                raise ValueError(f"Invalid VFT record on manifest line {line}.") from None
            entries.append(((input_root / hbo).resolve(), (input_root / hbr).resolve(), label))
    if not entries:
        raise ValueError("The manifest has no subjects.")
    paths = [path for hbo, hbr, _ in entries for path in (hbo, hbr)]
    if len(set(paths)) != len(paths):
        raise ValueError("A waveform file occurs more than once in the manifest.")
    return entries


def read_view(path: Path, variable: str) -> np.ndarray:
    mat = loadmat(path, variable_names=[variable])
    if variable not in mat:
        raise ValueError(f"{path} does not contain {variable}.")
    signal = np.asarray(mat[variable], dtype=np.float32)
    if signal.ndim != 2 or signal.shape[1] != N_CHANNELS or signal.shape[0] < N_SAMPLES:
        raise ValueError(f"{path} has shape {signal.shape}; expected [T, 53] with T >= 3000.")
    if not np.isfinite(signal).all():
        raise ValueError(f"{path} contains non-finite values.")
    if np.max(np.abs(signal)) > 1e-3:
        signal = signal * 1e-6
    return signal[:N_SAMPLES].T


def prepare(manifest: Path, input_root: Path, output: Path) -> None:
    records = load_manifest(manifest, input_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    with tempfile.TemporaryDirectory(prefix=".vft-", dir=output.parent) as tmp:
        staging = Path(tmp) / "arrays"
        staging.mkdir()
        features = np.lib.format.open_memmap(
            staging / "features.npy", mode="w+", dtype=np.float32,
            shape=(len(records), 2, N_CHANNELS, N_SAMPLES),
        )
        labels = np.empty(len(records), dtype=np.int64)
        for idx, (hbo, hbr, label) in enumerate(records):
            features[idx, 0] = read_view(hbo, "oxydata")
            features[idx, 1] = read_view(hbr, "dxydata")
            labels[idx] = label
            if (idx + 1) % 200 == 0 or idx + 1 == len(records):
                print(f"Converted {idx + 1}/{len(records)} subjects", flush=True)
        features.flush()
        del features
        np.save(staging / "labels.npy", labels)
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, help="Defaults to the manifest's directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.manifest, args.input_root or args.manifest.parent, args.output_dir)


if __name__ == "__main__":
    main()
