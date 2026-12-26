"""A torch Dataset over render.py's output, in the batch format SmolVLA's training forward pass takes.

One item is one step of one demo: both camera images (uint8, CHW), the 8-D state, the next CHUNK actions
(padded with the last action past the demo's end, and flagged in `action_is_pad`, as lerobot's datasets do)
and the instruction. Which agentview image is used depends on the mode:

  render  a rendered slot: the stock view with probability p_stock, otherwise one of the rotated slots
  stock   always the stock view: the control (fine-tuning with no camera augmentation)
  image   the stock view, with an image-space warp (random perspective + affine) with probability 1 - p_stock:
          the cheap baseline, which needs no re-rendering but cannot show parallax or newly visible surfaces

Demos whose index is 9 mod 10 (5 of 50 per task) are held out as the validation split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from atlas.finetune.jpeg import decode

CHUNK = 50  # SmolVLA's chunk_size in the checkpoint
MODES = ("render", "stock", "image")


def is_val(demo: int) -> bool:
    return demo % 10 == 9


class ImageWarp:
    """Image-space stand-in for a camera move: perspective + rotation + shift + scale, on a uint8 CHW tensor."""

    def __init__(self, distortion: float = 0.25, degrees: float = 8.0, translate: float = 0.08,
                 scale: tuple[float, float] = (0.9, 1.1)):
        from torchvision.transforms import v2

        self.t = v2.Compose([v2.RandomPerspective(distortion_scale=distortion, p=1.0),
                             v2.RandomAffine(degrees=degrees, translate=(translate, translate), scale=scale)])

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return self.t(img)


class RenderedDemos(Dataset):
    def __init__(self, root: Path, split: str = "train", mode: str = "render", p_stock: float = 0.25,
                 tasks: list[int] | None = None, fixed_slot: int | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.root, self.mode, self.p_stock, self.fixed_slot = Path(root), mode, p_stock, fixed_slot
        self.demos: list[dict] = []
        items = []
        for task_dir in sorted(self.root.glob("task*"), key=lambda p: int(p.name[4:])):
            task = int(task_dir.name[4:])
            if tasks is not None and task not in tasks:
                continue
            for idx in sorted(task_dir.glob("demo[0-9][0-9][0-9].npz")):
                j = int(idx.stem[4:])
                if is_val(j) != (split == "val"):
                    continue
                z = np.load(idx)
                d = {"bin": idx.with_suffix(".bin"), "index": z["index"], "state": z["state"],
                     "action": z["action"], "angles": z["angles"], "language": str(z["language"]),
                     "task": task, "demo": j}
                self.demos.append(d)
                items += [(len(self.demos) - 1, t) for t in range(len(d["state"]))]
        if not items:
            raise FileNotFoundError(f"no rendered demos for split {split!r} under {root}")
        self.items = np.array(items, np.int64)
        self.warp = ImageWarp() if mode == "image" else None
        self._maps: dict[int, np.memmap] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _bytes(self, di: int, stream: int, t: int) -> memoryview:
        if di not in self._maps:  # opened lazily, so each DataLoader worker has its own maps
            self._maps[di] = np.memmap(self.demos[di]["bin"], dtype=np.uint8, mode="r")
        off, n = self.demos[di]["index"][stream, t]
        return memoryview(self._maps[di][off:off + n])

    def pick_slot(self, rng: np.random.Generator | None, n_slots: int) -> int:
        if self.fixed_slot is not None:
            return self.fixed_slot
        if self.mode != "render" or n_slots == 1 or rng.random() < self.p_stock:
            return 0
        return int(rng.integers(1, n_slots))

    def __getitem__(self, i: int) -> dict:
        di, t = (int(x) for x in self.items[i])
        d = self.demos[di]
        # Augmentation draws, seeded from torch's generator: train.py seeds it, and with it every DataLoader worker.
        # Views without augmentation (validation, in the main process) must leave the training noise stream alone.
        augment = self.mode != "stock" and self.fixed_slot is None
        rng = np.random.default_rng(int(torch.randint(2**63 - 1, ()))) if augment else None
        n_slots = d["index"].shape[0] - 1
        slot = self.pick_slot(rng, n_slots)
        agent = torch.from_numpy(decode(self._bytes(di, 1 + slot, t))).permute(2, 0, 1).contiguous()
        warped = False
        if self.warp is not None and augment and rng.random() >= self.p_stock:
            agent = self.warp(agent)
            warped = True
        wrist = torch.from_numpy(decode(self._bytes(di, 0, t))).permute(2, 0, 1).contiguous()
        T = len(d["action"])
        steps = np.arange(t, t + CHUNK)
        pad = steps >= T
        actions = d["action"][np.minimum(steps, T - 1)]
        return {
            "observation.images.image": agent,
            "observation.images.image2": wrist,
            "observation.state": torch.from_numpy(d["state"][t]),
            "action": torch.from_numpy(np.ascontiguousarray(actions, np.float32)),
            "action_is_pad": torch.from_numpy(pad),
            "task": d["language"],
            "angle": float(d["angles"][slot]),
            "warped": warped,
        }

    def summary(self) -> dict:
        angles = np.concatenate([d["angles"][1:] for d in self.demos]) if self.demos else np.zeros(0)
        return {"demos": len(self.demos), "frames": len(self.items),
                "tasks": sorted({d["task"] for d in self.demos}),
                "rotated_angles_deg": {"min": float(angles.min()), "max": float(angles.max())} if angles.size else {}}


def write_summary(ds: RenderedDemos, path: Path) -> None:
    path.write_text(json.dumps(ds.summary(), indent=2) + "\n")
