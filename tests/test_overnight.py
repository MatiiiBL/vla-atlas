"""scripts/overnight.sh and after_overnight.sh, run for real in a copy of the repo's layout with stand-ins for python,
pgrep, caffeinate and sleep (so nothing waits, sweeps or needs macOS), and scripts/levels_strip.py.

  PYTHONPATH=.:scripts python -m pytest tests/test_overnight.py -q
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

PYTHON = """#!/bin/bash
echo "$*" >> "$CALLS"
runs=$VLA_ATLAS_DATA/runs
case "$1" in
  */run_sweep.py) mkdir -p "$runs/$3"; echo '{}' > "$runs/$3/run.json"; echo '{}' > "$runs/$3/episodes.jsonl" ;;
  *summarize.py) for r in "${@:2}"; do case "$r" in --*) break ;; esac
                 [ -f "$runs/$r/run.json" ] || { echo "no run $r" >&2; exit 1; }; done ;;
esac
"""
# One process is running, whose command line is $RUNNING, until something has slept.
PGREP = """#!/bin/bash
[ -n "$RUNNING" ] && [ ! -f "$SLEPT" ] && echo "$RUNNING" | grep -qE -- "${@: -1}"
"""


@pytest.fixture
def wrapper(tmp_path):
    """run(script): one episode planned, everything a stand-in; returns the exit code, python's calls and the log."""
    repo, bin_, data = tmp_path / "repo", tmp_path / "bin", tmp_path / "data"
    for d in (repo / "scripts", repo / ".venv" / "bin", bin_):
        d.mkdir(parents=True)
    for path, text in ((repo / ".venv" / "bin" / "python", PYTHON), (bin_ / "pgrep", PGREP),
                       (bin_ / "caffeinate", '#!/bin/bash\nshift; exec "$@"\n'), (bin_ / "sleep", '#!/bin/bash\n: > "$SLEPT"\n')):
        path.write_text(text)
        path.chmod(0o755)

    def run(script, **env):
        shutil.copy(REPO / "scripts" / script, repo / "scripts" / script)
        env = {"PATH": f"{bin_}{os.pathsep}/usr/bin:/bin", "HOME": str(tmp_path), "VLA_ATLAS_DATA": str(data), "RUNNING": "",
               "CALLS": str(tmp_path / "calls"), "SLEPT": str(tmp_path / "slept"), "RUN_ID": "new", "LEVELS": "1.0",
               "INITS": "0", "REPEATS": "1", "RESULTS_DIR": str(tmp_path / "results"), "VIEWER_DIR": str(tmp_path / "v")} | env
        r = subprocess.run(["bash", str(repo / "scripts" / script), "run", "now"], env=env, capture_output=True, text=True,
                           timeout=60)
        return SimpleNamespace(code=r.returncode, calls=(tmp_path / "calls").read_text().splitlines(),
                               log=(data / "runs" / "new" / "sweep.log").read_text(), waited=(tmp_path / "slept").exists())
    return run


@needs_bash
def test_a_finished_sweep_is_summarised_without_the_older_runs(wrapper):
    """The viewer export lists three older runs by default. Where one was missing, summarize.py stopped at it and the
    sweep that had just run all night got no summary, so no figures either."""
    r = wrapper("overnight.sh")
    summaries = [c for c in r.calls if c.startswith("scripts/summarize.py")]
    assert summaries[0].split()[1:3] == ["new", "--results-dir"]
    assert summaries[1].split()[1:3] == ["new", "--viewer"]  # only the runs there are
    assert "slice1-lighting" in r.log and "finished: results in" in r.log and "had errors" not in r.log


@needs_bash
@pytest.mark.parametrize("script", ["overnight.sh", "after_overnight.sh"])
@pytest.mark.parametrize("running, waits", [
    ("python -m atlas.finetune.train --config configs/finetune/render.yaml", True),
    ("python -m atlas.finetune.render demos renders", True),
    ("python scripts/run_sweep.py --run-id other", True),
    ("python scripts/quant_fidelity.py", True),
    ("vim atlas/finetune/train.py", False),
])
def test_a_sweep_waits_for_any_other_policy_process(wrapper, script, running, waits):
    """Two policies at once do not fit in 16 GB: fine-tuning counts too."""
    r = wrapper(script, RUNNING=running)
    assert r.waited is waits
    assert any("run_sweep.py" in c for c in r.calls)  # and then it starts


# --- levels_strip.py: the last step of both wrappers ----------------------------------------------------------
@pytest.fixture
def strip(monkeypatch, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import atlas.paths as P
    import levels_strip

    monkeypatch.setattr(P, "DATA", tmp_path / "data")
    monkeypatch.setattr(levels_strip, "first_frame", lambda mp4, size: Image.new("RGB", (size, size)))
    run = tmp_path / "data" / "runs" / "r"
    run.mkdir(parents=True)
    rows = [{"episode_id": f"{lv}-{i}", "factor": "lighting", "level": lv, "init_state": i, "repeat": 0, "success": True}
            for i in (21, 20) for lv in (1.0, 0.6)]
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def main(*args):
        monkeypatch.setattr(sys, "argv", ["levels_strip.py", "r", "--results-dir", str(tmp_path / "results"), *args])
        levels_strip.main()
        return Image.open(tmp_path / "results" / "r" / "levels.jpg").size
    return main


def test_strip_of_a_run_without_initial_state_0(strip):
    assert strip() == (2 * 206 - 6, 222)  # both levels of the lowest initial state there is
    with pytest.raises(SystemExit, match="20, 21"):
        strip("--init-state", "0")
