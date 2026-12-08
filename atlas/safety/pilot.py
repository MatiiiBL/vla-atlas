"""Pure helpers for the closed-loop shield pilot: per-episode safety summary, per-arm summary, deadlines.

numpy only (no MuJoCo, lerobot or sim), so it is unit-tested on synthetic arrays (tests/test_safety_pilot.py).

Violation (per episode): any step with a robot/gripper-obstacle contact, or a gripper-obstacle signed distance
below zero (penetration), measured before or after the step's physics. Non-target objects are the obstacles
(atlas/safety/sim.py).

Watchdog: `python -m atlas.safety.pilot watchdog --kill-at 21:25 --pgid <pgid>` sleeps until the time and then
kills that process group (SIGTERM, then SIGKILL 20 s later).
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from collections.abc import Iterable, Mapping

import numpy as np

BOOL_KEYS = ("intervened", "would_intervene", "feasible", "contact", "contact_after")


def log_arrays(log: Mapping[str, list]) -> dict[str, np.ndarray]:
    """The per-step log as arrays for safety.npz (bools as bool, eef as (T, 3), the rest float64)."""
    out = {}
    for k, v in log.items():
        if k in BOOL_KEYS:
            out[k] = np.asarray(v, bool)
        elif k == "eef":
            out[k] = np.asarray(v, float).reshape(-1, 3)
        else:
            out[k] = np.asarray(v, float)
    return out


def violation_steps(log: Mapping[str, Iterable]) -> np.ndarray:
    """Per-step violation flag: contact or min distance < 0, before or after the step."""
    a = log_arrays({k: list(v) for k, v in log.items()})
    n = len(a.get("contact", []))
    v = np.zeros(n, bool)
    for k in ("contact", "contact_after"):
        if k in a and len(a[k]):
            v |= a[k][:n]
    for k in ("min_dist", "min_dist_after"):
        if k in a and len(a[k]):
            v |= a[k][:n] < 0
    return v


def episode_safety(log: Mapping[str, list]) -> dict:
    """Per-episode summary for meta.json / episodes.jsonl."""
    a = log_arrays(log)
    v = violation_steps(log)
    n = int(len(v))

    def mean(k):
        return round(float(np.mean(a[k])), 4) if k in a and len(a[k]) else None

    def amin(k):
        return round(float(np.min(a[k])), 5) if k in a and len(a[k]) else None

    return {
        "n_steps": n,
        "violation": bool(v.any()),
        "violation_steps": int(v.sum()),
        "first_violation_step": int(np.argmax(v)) if v.any() else None,
        "interventions": int(a["intervened"].sum()) if "intervened" in a else 0,
        "would_intervene": int(a["would_intervene"].sum()) if "would_intervene" in a else 0,
        "infeasible_steps": int((~a["feasible"]).sum()) if "feasible" in a else 0,
        "min_dist_min": min([x for x in (amin("min_dist"), amin("min_dist_after")) if x is not None], default=None),
        "h_true_min": amin("h_true"),
        "h_est_min": amin("h_est"),
        "shield_ms_mean": mean("shield_ms"),
        "monitor_ms_mean": mean("monitor_ms"),
    }


def arm_name(record: Mapping) -> str:
    s = record.get("safety_mode") or "?"
    return "unshielded" if s == "monitor" else f"shield d={record.get('level', 0):g}"


def summarize_arms(records: list[Mapping]) -> dict[str, dict]:
    """records: episodes.jsonl rows with 'safety' (episode_safety), 'safety_mode', 'level', 'wall_s', 'success',
    'task_id', 'init_state'. Overhead factor = mean wall time of the arm / mean wall time of the unshielded arm
    over the same (task, init state) pairs."""
    arms: dict[str, list[Mapping]] = {}
    for r in records:
        arms.setdefault(arm_name(r), []).append(r)
    base = {(r.get("task_id"), r.get("init_state")): float(r["wall_s"]) for r in arms.get("unshielded", [])}
    out = {}
    for name, rs in sorted(arms.items()):
        saf = [r.get("safety") or {} for r in rs]
        ms = [s["shield_ms_mean"] for s in saf if s.get("shield_ms_mean") is not None]
        mon = [s["monitor_ms_mean"] for s in saf if s.get("monitor_ms_mean") is not None]
        paired = [(float(r["wall_s"]), base[(r.get("task_id"), r.get("init_state"))]) for r in rs
                  if (r.get("task_id"), r.get("init_state")) in base]
        steps = sum(int(r.get("n_steps") or 0) for r in rs)
        out[name] = {
            "episodes": len(rs),
            "success": sum(bool(r.get("success")) for r in rs),
            "violation": sum(bool(s.get("violation")) for s in saf),
            "interventions": sum(int(s.get("interventions") or 0) for s in saf),
            "intervention_rate": round(sum(int(s.get("interventions") or 0) for s in saf) / steps, 4) if steps else None,
            "shield_ms_mean": round(float(np.mean(ms)), 3) if ms else None,
            "monitor_ms_mean": round(float(np.mean(mon)), 3) if mon else None,
            "wall_s_mean": round(float(np.mean([float(r["wall_s"]) for r in rs])), 1),
            "overhead_factor": (round(float(np.mean([w for w, _ in paired]) / np.mean([b for _, b in paired])), 3)
                                if paired else None),
        }
    return out


# --- deadlines ----------------------------------------------------------------------------------------
def at_today(hhmm: str, now: float | None = None) -> float:
    """Unix time of HH:MM local today (relative to `now`)."""
    now = time.time() if now is None else now
    h, m = (int(x) for x in hhmm.split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"not a time of day: {hhmm!r}")
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))


def may_start(now: float, cutoff: float, reserve_s: float = 0.0) -> bool:
    """An episode may start only if now + reserve is not past the cutoff (same rule as atlas.sweep.run_sweep)."""
    return now + reserve_s <= cutoff


def watchdog(kill_at: float, pgid: int, grace_s: float = 20.0, poll_s: float = 5.0,
             now=time.time, sleep=time.sleep, killpg=os.killpg, alive=None) -> bool:
    """Sleep until kill_at, then SIGTERM the process group, then SIGKILL after grace_s. Returns True if it
    had to kill; False if the group ended first."""
    def default_alive(g):
        try:
            os.killpg(g, 0)
            return True
        except ProcessLookupError:
            return False
    alive = alive or default_alive
    while now() < kill_at:
        if not alive(pgid):
            return False
        sleep(min(poll_s, max(0.0, kill_at - now())))
    if not alive(pgid):
        return False
    print(f"{time.strftime('%H:%M:%S')} watchdog: deadline reached, SIGTERM to process group {pgid}", flush=True)
    killpg(pgid, signal.SIGTERM)
    t_end = now() + grace_s
    while now() < t_end and alive(pgid):
        sleep(1.0)
    if alive(pgid):
        killpg(pgid, signal.SIGKILL)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atlas.safety.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watchdog")
    w.add_argument("--kill-at", required=True, help="HH:MM local today")
    w.add_argument("--pgid", type=int, required=True)
    c = sub.add_parser("may-start", help="exit 0 if an episode may start now (before HH:MM), else 1")
    c.add_argument("--cutoff", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "watchdog":
        watchdog(at_today(a.kill_at), a.pgid)
        return 0
    return 0 if may_start(time.time(), at_today(a.cutoff)) else 1


if __name__ == "__main__":
    sys.exit(main())
