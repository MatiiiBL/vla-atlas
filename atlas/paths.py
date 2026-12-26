"""Where large, untracked things live, and LIBERO's config.

Everything big (assets, checkpoints, HF cache, raw rollouts) lives outside git,
under VLA_ATLAS_DATA (default ~/vla-atlas-data). Import this module before
anything that imports `libero`: LIBERO asks an interactive question on first
import if it finds no config file, and otherwise writes ~/.libero.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

DATA = Path(os.environ.get("VLA_ATLAS_DATA", Path.home() / "vla-atlas-data")).expanduser()
HF_HOME = DATA / "hf"
LIBERO_ASSETS = DATA / "libero_assets"
LIBERO_CONFIG_DIR = DATA / "libero_config"
MODELS = DATA / "models"
SMOLVLA_LIBERO = MODELS / "smolvla_libero"
GENERATED_BDDL = DATA / "generated_bddl"

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _write_libero_config() -> None:
    import importlib.util

    spec = importlib.util.find_spec("libero")
    if spec is None or spec.submodule_search_locations is None:
        return
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    cfg = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(DATA / "libero_datasets"),
        "assets": str(LIBERO_ASSETS),
    }
    LIBERO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = LIBERO_CONFIG_DIR / "config.yaml"
    if not path.exists() or yaml.safe_load(path.read_text()) != cfg:
        path.write_text(yaml.safe_dump(cfg))


_write_libero_config()


def point_libero_at_assets() -> None:
    """Make LIBERO use our downloaded assets instead of downloading to ~/.cache."""
    import libero.libero as L

    if not (LIBERO_ASSETS / "scenes").exists():
        raise FileNotFoundError(f"LIBERO assets missing at {LIBERO_ASSETS}; download the Hugging Face dataset "
                                "lerobot/libero-assets there (the snapshot_download command in README.md, \"Run it\")")
    L._assets_path_cache = str(LIBERO_ASSETS)
