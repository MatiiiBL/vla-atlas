"""LIBERO's raw HDF5 demos -> one NPZ per task with the MuJoCo state and action of every kept step.

The policy was fine-tuned on LIBERO data with "no-op" steps removed (OpenVLA's regenerated LIBERO, which
lerobot's HuggingFaceVLA/libero is built from). The same filter is applied here: a step is dropped when its
arm action is ~zero and its gripper command equals the last kept step's. What is kept per step is the full
flattened MuJoCo state, so render.py can redraw the exact scene from any camera.

This module needs only numpy and h5py. h5py is not in the project's venv (that venv is shared with the
overnight sweeps and is not changed), so it runs in a throwaway uv environment:

  uv run --no-project --with h5py --with numpy python -m atlas.finetune.demos SRC_DIR OUT_DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NOOP_THRESHOLD = 1e-4


def keep_mask(actions: np.ndarray, threshold: float = NOOP_THRESHOLD) -> np.ndarray:
    """True for the steps OpenVLA's LIBERO regeneration keeps (its `is_noop`, with prev = last kept action)."""
    keep = np.zeros(len(actions), bool)
    prev = None
    for t, a in enumerate(actions):
        small = np.linalg.norm(a[:-1]) < threshold
        noop = small if prev is None else (small and a[-1] == prev[-1])
        if not noop:
            keep[t] = True
            prev = a
    return keep


def task_name(path: Path) -> str:
    """'pick_up_the_..._demo.hdf5' -> 'pick_up_the_...' (LIBERO's task name, the BDDL file stem)."""
    return path.stem.removesuffix("_demo")


def extract_file(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        data = f["data"]
        problem = json.loads(data.attrs.get("problem_info", "{}") or "{}")
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))
        states, actions, lengths_raw = [], [], []
        for k in demos:
            s = np.asarray(data[k]["states"], np.float64)
            a = np.asarray(data[k]["actions"], np.float32)
            m = keep_mask(a)
            states.append(s[m])
            actions.append(a[m])
            lengths_raw.append(len(a))
    lengths = np.array([len(a) for a in actions])
    return {
        "task_name": task_name(path),
        "language": problem.get("language_instruction", ""),
        "demo_keys": np.array(demos),
        "lengths": lengths,
        "lengths_raw": np.array(lengths_raw),
        "offsets": np.concatenate([[0], np.cumsum(lengths)]),
        "states": np.concatenate(states),
        "actions": np.concatenate(actions),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="folder of *_demo.hdf5 (e.g. ~/vla-atlas-data/libero_datasets/libero_spatial)")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in sorted(a.src.glob("*_demo.hdf5")):
        out = a.out / f"{task_name(path)}.npz"
        if out.exists():
            print("have", out.name)
            z = np.load(out)
            summary[str(z["task_name"])] = {"demos": len(z["lengths"]), "steps_kept": int(z["lengths"].sum()),
                                            "steps_raw": int(z["lengths_raw"].sum())}
            continue
        d = extract_file(path)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **d)
        tmp.rename(out)
        summary[d["task_name"]] = {"demos": len(d["lengths"]), "steps_kept": int(d["lengths"].sum()),
                                   "steps_raw": int(d["lengths_raw"].sum())}
        print(d["task_name"], summary[d["task_name"]])
    if summary:
        (a.out / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
