"""Tests for atlas/paths.py: where the data lives, and the LIBERO config it writes. Needs only pyyaml.

Imports that read the environment run in a subprocess with HOME and VLA_ATLAS_DATA under tmp_path, so
nothing here reads or writes the real ~/vla-atlas-data.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import atlas.paths as P  # noqa: E402

ENV_KEYS = ("VLA_ATLAS_DATA", "HF_HOME", "LIBERO_CONFIG_PATH", "TOKENIZERS_PARALLELISM")


def _fresh_import(tmp_path: Path, code: str = "", **env: str) -> dict:
    """Import atlas.paths in a new interpreter with HOME=tmp_path; return what it set."""
    base = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    base |= {"HOME": str(tmp_path), "PYTHONPATH": str(REPO)} | env
    prog = ("import json, os, atlas.paths as P\n" + code + "\n"
            "print(json.dumps({'DATA': str(P.DATA), 'MODELS': str(P.SMOLVLA_LIBERO), 'ASSETS': str(P.LIBERO_ASSETS),"
            " **{k: os.environ.get(k) for k in %r}}))" % (ENV_KEYS,))
    out = subprocess.run([sys.executable, "-c", prog], env=base, cwd=tmp_path, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_data_dir_comes_from_the_environment_with_home_expanded(tmp_path):
    got = _fresh_import(tmp_path, VLA_ATLAS_DATA="~/elsewhere")
    data = tmp_path / "elsewhere"
    assert got["DATA"] == str(data)
    assert got["MODELS"] == str(data / "models" / "smolvla_libero")
    assert got["ASSETS"] == str(data / "libero_assets")
    # Big caches follow the data dir unless the user set them.
    assert got["HF_HOME"] == str(data / "hf")
    assert got["LIBERO_CONFIG_PATH"] == str(data / "libero_config")
    assert got["TOKENIZERS_PARALLELISM"] == "false"


def test_defaults_to_home_and_keeps_what_the_user_set(tmp_path):
    got = _fresh_import(tmp_path, HF_HOME="/some/hf", TOKENIZERS_PARALLELISM="true")
    assert got["DATA"] == str(tmp_path / "vla-atlas-data")
    assert got["HF_HOME"] == "/some/hf"
    assert got["TOKENIZERS_PARALLELISM"] == "true"
    assert got["LIBERO_CONFIG_PATH"] == str(tmp_path / "vla-atlas-data" / "libero_config")


def test_libero_imported_after_paths_neither_prompts_nor_downloads(tmp_path):
    if importlib.util.find_spec("libero") is None:
        pytest.skip("libero not installed")
    # stdin is closed: if LIBERO found no config it would call input() and fail with EOFError.
    got = _fresh_import(tmp_path, "import libero.libero as L\nassert L.get_libero_path('assets') == str(P.LIBERO_ASSETS)",
                        VLA_ATLAS_DATA=str(tmp_path / "d"))
    assert (Path(got["LIBERO_CONFIG_PATH"]) / "config.yaml").exists()


def test_every_package_under_atlas_is_installed():
    """pyproject lists the packages: one left out is missing from a wheel or a non-editable install."""
    listed = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
    on_disk = {".".join(p.parent.relative_to(REPO).parts) for p in (REPO / "atlas").rglob("__init__.py")}
    assert set(listed) == on_disk


# --- _write_libero_config, in process, against a fake installed `libero` ---------------------------------------
@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setattr(P, "DATA", d)
    monkeypatch.setattr(P, "LIBERO_CONFIG_DIR", d / "libero_config")
    monkeypatch.setattr(P, "LIBERO_ASSETS", d / "libero_assets")
    return d


def _libero_installed_at(monkeypatch, spec):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: spec if name == "libero" else real(name, *a, **k))


@pytest.mark.parametrize("spec", [None, SimpleNamespace(submodule_search_locations=None)])  # absent; not a package
def test_no_config_without_an_installed_libero_package(data, monkeypatch, spec):
    _libero_installed_at(monkeypatch, spec)
    P._write_libero_config()
    assert not data.exists()


def test_config_points_libero_at_its_package_and_our_data(data, tmp_path, monkeypatch):
    pkg = tmp_path / "site-packages" / "libero"
    _libero_installed_at(monkeypatch, SimpleNamespace(submodule_search_locations=[str(pkg)]))
    P._write_libero_config()
    cfg = yaml.safe_load((data / "libero_config" / "config.yaml").read_text())
    assert cfg == {
        "benchmark_root": str(pkg / "libero"),
        "bddl_files": str(pkg / "libero" / "bddl_files"),
        "init_states": str(pkg / "libero" / "init_files"),
        "datasets": str(data / "libero_datasets"),
        "assets": str(data / "libero_assets"),
    }
    try:  # the same keys LIBERO writes into its own default config
        import libero.libero as L
    except ImportError:
        return
    assert set(cfg) == set(L.get_default_path_dict())


def test_config_is_rewritten_only_when_it_changed(data, tmp_path, monkeypatch):
    pkg = tmp_path / "venv-a" / "libero"
    _libero_installed_at(monkeypatch, SimpleNamespace(submodule_search_locations=[str(pkg)]))
    P._write_libero_config()
    path = data / "libero_config" / "config.yaml"
    os.utime(path, ns=(10**9, 10**9))
    P._write_libero_config()
    assert path.stat().st_mtime_ns == 10**9  # unchanged: left alone

    other = tmp_path / "venv-b" / "libero"  # another checkout's venv imported atlas.paths
    _libero_installed_at(monkeypatch, SimpleNamespace(submodule_search_locations=[str(other)]))
    P._write_libero_config()
    assert yaml.safe_load(path.read_text())["benchmark_root"] == str(other / "libero")


# --- point_libero_at_assets, against a fake libero.libero ------------------------------------------------------
@pytest.fixture
def fake_libero(monkeypatch):
    inner = types.ModuleType("libero.libero")
    inner._assets_path_cache = None
    outer = types.ModuleType("libero")
    outer.libero = inner
    monkeypatch.setitem(sys.modules, "libero", outer)
    monkeypatch.setitem(sys.modules, "libero.libero", inner)
    return inner


def test_assets_missing_is_an_error_that_says_how_to_fetch_them(data, fake_libero):
    with pytest.raises(FileNotFoundError) as e:
        P.point_libero_at_assets()
    msg = str(e.value)
    assert str(data / "libero_assets") in msg
    assert "lerobot/libero-assets" in msg and "lerobot/libero-assets" in (REPO / "README.md").read_text()
    assert all((REPO / f).exists() for f in re.findall(r"[\w/]+\.py", msg))  # names no script that does not exist
    assert fake_libero._assets_path_cache is None


def test_assets_present_are_used_instead_of_a_download(data, fake_libero):
    (data / "libero_assets" / "scenes").mkdir(parents=True)
    P.point_libero_at_assets()
    assert fake_libero._assets_path_cache == str(data / "libero_assets")
