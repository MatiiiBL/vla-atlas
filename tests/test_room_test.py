"""scripts/room_test.py convert: README.md's "Run it" reaches it with nothing downloaded. It must say what to download and
where, and refuse any file but the pinned one (room.json records the pinned source next to the result).

  PYTHONPATH=.:scripts python -m pytest tests/test_room_test.py -q
"""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture
def R(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["room_test.py"])
    import room_test

    monkeypatch.setattr(room_test, "GLB", tmp_path / "source" / "scan.glb")
    done = []
    info = {k: None for k in ("triangles", "vertices", "texture", "alignment", "bbox", "walls")}
    monkeypatch.setattr(room_test.room, "convert_scan", lambda glb, name, source: done.append(glb) or info
                        | {"collision": {"boxes": []}})
    return SimpleNamespace(m=room_test, done=done, glb=room_test.GLB)


def test_a_missing_scan_says_what_to_download_and_where(R):
    with pytest.raises(SystemExit) as e:
        R.m.cmd_convert(None)
    assert R.m.SOURCE["download"] in str(e.value) and str(R.glb) in str(e.value)


def test_only_the_pinned_scan_is_converted(R, monkeypatch):
    R.glb.parent.mkdir(parents=True)
    R.glb.write_bytes(b"another room")
    with pytest.raises(SystemExit, match="sha256"):
        R.m.cmd_convert(None)
    assert R.done == []
    monkeypatch.setitem(R.m.SOURCE, "sha256", hashlib.sha256(b"another room").hexdigest())
    R.m.cmd_convert(None)
    assert R.done == [R.glb]


def test_the_readme_downloads_the_pinned_file_to_where_convert_looks(R):
    import room_test

    readme = (REPO / "README.md").read_text()
    assert room_test.SOURCE["download"] in readme and "room_test/source/living_room_1scanaday.glb" in readme
