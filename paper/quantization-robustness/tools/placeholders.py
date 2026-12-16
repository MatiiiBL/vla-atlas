"""Write the paper's placeholder registry (placeholders.tex) and its Markdown index (PLACEHOLDERS.md).

Every result of the blinded draft is a placeholder \\TBD{id}. This file is the single list of them: each id names
the pre-registered analysis it comes from (PREREG.md, PREREG_EXTENSION.md, DEVIATIONS.md) and where its value is
read once the analysis has run (output file and JSON path, in the field names of the frozen scripts at RUNSHA
e43ad45, except E1val.*, which come from scripts/e1_validation_score.py at ec6cbf7). tbd.sty stops the LaTeX build on any \\TBD id that is not registered here.

Text processing only: it reads no data and runs no analysis.

    python3 tools/placeholders.py          # from paper/quantization-robustness/

Formatting of values when they are filled in (results-values.tex, one \\PHval{id}{value} per line):
success-rate points with a sign and one decimal (Delta, drops, differences: JSON value x 100); intervals as
[lo, hi] in points; p-values with two significant digits (three below 0.01); rates as k/n (r%, Wilson lo-hi%).
Some placeholders sit inside math ($\\Dhat=\\TBD{H1a.delta}$), so wrap numbers in \\ensuremath{...} and never in
$...$. Sign convention: Delta < 0 means the compared arm lost more under the shift; an "extra drop of x points"
means Delta = -x.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

P5 = "PREREG \u00a75"          # primary test
P6 = "PREREG \u00a76"          # secondary and descriptive
PX = "EXT"                      # PREREG_EXTENSION

ENTRIES = []  # (id, analysis, source, quantity)


def add(pid, analysis, source, quantity):
    ENTRIES.append((pid, analysis, source, quantity))


# --- Hypothesis tests with the full decision rule (H1a, H1b, H2a, H2b, H2c) -----------------------------
TESTS = [
    ("H1a", f"H1a ({P5}, primary)", "results/quant/primary.json", "camera", "int8", "ref"),
    ("H1b", f"H1b ({P5}, primary)", "results/quant/primary.json", "camera", "int4", "ref"),
    ("H2a", f"H2a ({P6}, secondary)", "results/quant/secondary.json", "lighting", "int8", "ref"),
    ("H2b", f"H2b ({P6}, secondary)", "results/quant/secondary.json", "lighting", "int4", "ref"),
    ("H2c", f"H2c ({P6}, secondary)", "results/quant/secondary.json", "camera", "int4", "int8"),
    # The extension's tests use PREREG section 5's statistic and decision rule, so they get the same entries.
    ("E2a", f"E2a ({PX} E2, family F-E2)", "the E2 analysis output", "camera", "fx8", "ref"),
    ("E2b", f"E2b ({PX} E2, family F-E2)", "the E2 analysis output", "camera", "bfp8", "ref"),
    ("E3a", f"E3a ({PX} E3, family F-E3)", "the E3 analysis output", "lighting", "w8a8s", "int8"),
    ("E3b", f"E3b ({PX} E3, family F-E3)", "the E3 analysis output", "camera", "w8a8s", "int8"),
]
LEVELS = {"camera": [("0", "stock"), ("20", "camera 20"), ("30", "camera 30")],
          "lighting": [("1.0", "stock"), ("0.15", "lighting 0.15"), ("1.6", "lighting 1.6")]}

for t, an, f, factor, cmp_arm, ctl_arm in TESTS:
    j = f"{f} : tests.{t}"
    add(f"{t}.blocks", an, f"{j}.blocks", "complete blocks in the test")
    add(f"{t}.layouts", an, f"{j}.layouts", "layouts with at least one complete block")
    add(f"{t}.drop-ctrl", an, f"{j}.control.drop (\u00d7100)", f"drop of the control arm ({ctl_arm}), points")
    add(f"{t}.drop-cmp", an, f"{j}.quantised.drop (\u00d7100)", f"drop of the compared arm ({cmp_arm}), points")
    add(f"{t}.delta", an, f"{j}.delta (\u00d7100)",
        "\u0394\u0302 = drop(compared) \u2212 drop(control), points (negative: the compared arm lost more)")
    add(f"{t}.ci", an, f"{j}.decision.ci95_pts", "95% percentile cluster-bootstrap interval of \u0394\u0302, points")
    add(f"{t}.p", an, f"{j}.p_signflip_layouts", "exact two-sided sign-flip p over layouts")
    add(f"{t}.p-holm", an, f"{j}.p_holm", "Holm-adjusted p within the family")
    add(f"{t}.layout-split", an, f"{j}.layouts_more_drop / layouts_less_drop / layouts_tied",
        "layouts whose total shows more / less / equal drop for the compared arm")
    add(f"{t}.logit", an, f"{j}.logit_sensitivity.log_ratio_of_odds_ratios, se_cluster[2] "
        "(or estimable=false, reason, interaction_diverges)", "logit-scale interaction (log ratio of odds ratios) and its clustered SE")
    add(f"{t}.logit-p", an, f"{j}.logit_sensitivity.p_wald_cluster", "Wald p of the logit interaction (raw)")
    add(f"{t}.decision", an, f"{j}.decision.verdict", "verdict computed by the decision rule")
    add(f"{t}.flags", an, f"{j}.decision.floor, differs_at_stock, logit_sign_agrees, floor_stop",
        "floor flag, differs at stock (the scale note applies only if significant), logit sign agrees, floor stop")
    add(f"{t}.excluded", f"{an}; PREREG \u00a713", f"\u2212 {j}.decision.extra_drop_excluded_beyond_pts (sign flipped)",
        "largest extra drop not excluded at 95%, as a positive number of points (fills 'an extra drop larger than X "
        "points is excluded'); 0 if the interval's lower end is at or above 0")
    for lab, key in LEVELS[factor]:
        add(f"{t}.{ctl_arm}.{lab}", an, f"{j}.control[\"{key}\"]: successes, n, rate, wilson95",
            f"{ctl_arm} at {factor} {lab} on the test's complete blocks: k/n (rate, Wilson 95%)")
        add(f"{t}.{cmp_arm}.{lab}", an, f"{j}.quantised[\"{key}\"]: successes, n, rate, wilson95",
            f"{cmp_arm} at {factor} {lab} on the test's complete blocks: k/n (rate, Wilson 95%)")

for t, an, f in (("H1", f"H1 family ({P5})", "results/quant/primary.json"),
                 ("H2", f"H2 family ({P6})", "results/quant/secondary.json"),
                 ("E2", f"F-E2 ({PX} E2, after the floor gate)", "the E2 analysis output"),
                 ("E3", f"F-E3 ({PX} E3, after the floor gate)", "the E3 analysis output")):
    add(f"{t}.holm-over", an, f"{f} : holm_over", "tests in the Holm family (a test with no data leaves it)")

# Power at the sample recorded (PREREG section 13)
for t, contrast in (("H1a", "camera +20/+30"), ("H1b", "camera +20/+30"),
                    ("H2a", "lighting 0.15/1.6"), ("H2b", "lighting 0.15/1.6")):
    add(f"power.{t}", f"PREREG \u00a77, \u00a713 (power at the recorded sample)",
        f"power.json row: contrast=\"{contrast}\", layouts=40, blocks_per_layout={t}.blocks/40, rho=cq=gamma=0, "
        f"delta_logit=\u22121.0: power_025 (only if {t}.layouts = 40 and {t}.blocks is a multiple of 40; otherwise in "
        "no frozen output: simulate the recorded design by hand with scripts/power_quant.py's model and say so)",
        "power of the design actually recorded at \u0394\u2248\u221217 points (camera) or \u221217.7 (lighting), \u03b1=0.025 "
        "(for H2a, H2b an upper bound: the secondary family's first Holm threshold is 0.05/3)")
for t in ("E2a", "E2b"):
    add(f"power.{t}", f"PREREG \u00a77, \u00a713; {PX} E2 (power at the recorded sample)",
        f"power.json row: contrast=\"camera +20/+30\", layouts=40, blocks_per_layout={t}.blocks/40, rho=cq=gamma=0, "
        "delta_logit=\u22121.0: power_025 (same conditions as power.H1a)", "power of the recorded design at \u0394\u2248\u221217, \u03b1=0.025")
for t in ("E3a", "E3b"):
    add(f"power.{t}", f"PREREG \u00a77, \u00a713; {PX} E3 (power at the recorded sample)",
        "not in power.json (its control is int8, not the reference): state that it was not simulated, or simulate by hand",
        "power of the recorded design")
add("power.H2c", "PREREG \u00a77, \u00a713 (power at the recorded sample)",
    "not in power.json (its control is int8, not the reference): state that it was not simulated, or simulate by hand",
    "power of H2c at the recorded sample")

# --- Descriptive comparisons (no family; p_holm and decision not read) ----------------------------------
DESC = [
    ("D1", "results/quant/descriptive.json", "render-int8", "render-ref"),
    ("D2", "results/quant/descriptive.json", "render-int4", "render-ref"),
    ("D3", "results/quant/descriptive.json", "fp32lin", "ref"),
]
for t, f, cmp_arm, ctl_arm in DESC:
    an = f"{t} ({P6}, descriptive)"
    j = f"{f} : tests.{t}"
    add(f"{t}.blocks", an, f"{j}.blocks", "complete blocks")
    add(f"{t}.drop-ctrl", an, f"{j}.control.drop (\u00d7100)", f"drop of {ctl_arm}, points")
    add(f"{t}.drop-cmp", an, f"{j}.quantised.drop (\u00d7100)", f"drop of {cmp_arm}, points")
    add(f"{t}.delta-ci", an, f"{j}.delta (\u00d7100), decision.ci95_pts", "\u0394\u0302 [95% interval], points")
    for lab, key in LEVELS["camera"]:
        add(f"{t}.{ctl_arm}.{lab}", an, f"{j}.control[\"{key}\"]", f"{ctl_arm} at camera {lab}: k/n (rate, Wilson 95%)")
        add(f"{t}.{cmp_arm}.{lab}", an, f"{j}.quantised[\"{key}\"]", f"{cmp_arm} at camera {lab}: k/n (rate, Wilson 95%)")

for t, cmp_arm, lev in (("int8-20", "int8", "+20"), ("int8-30", "int8", "+30"),
                        ("int4-20", "int4", "+20"), ("int4-30", "int4", "+30")):
    an = f"{t} ({P6}, descriptive per level)"
    j = f"results/quant/per-level.json : tests.{t}"
    add(f"{t}.blocks", an, f"{j}.blocks", f"blocks complete at 0\u00b0 and {lev}\u00b0")
    add(f"{t}.delta-ci", an, f"{j}.delta (\u00d7100), decision.ci95_pts", f"\u0394\u0302 at {lev}\u00b0 alone [95% interval], points")

# Main effect of quantisation at the stock view (descriptive)
for arm, f, t in (("int8", "primary.json", "H1a"), ("int4", "primary.json", "H1b"),
                  ("render-int8", "descriptive.json", "D1"), ("render-int4", "descriptive.json", "D2"),
                  ("fp32lin", "descriptive.json", "D3")):
    an = f"stock-view difference ({P6}, descriptive)"
    j = f"results/quant/{f} : tests.{t}.stock_difference"
    add(f"stock.{arm}", an, f"{j}.diff (\u00d7100), p_signflip_layouts",
        f"{arm} minus its control at the stock view, points, and its sign-flip p")

# --- Recorded data and integrity checks ------------------------------------------------------------------
DATA = [
    ("data.nights", "PREREG \u00a78, \u00a710; DEVIATIONS D3, D10\u2013D12",
     "qr-chain.log headers (window, commit, macOS) and DEVIATIONS", "windows that recorded study episodes"),
    ("data.reserve", "DEVIATIONS D5, D12 (reserve rule)", "the dated reserve-check entry in DEVIATIONS",
     "whether the reserve night was used, and why"),
    ("data.episodes", "PREREG \u00a78 (budget)", "results/quant/*.json : runs (sessions) and grep -c . per run",
     "episodes recorded per arm"),
    ("data.missing-runs", "PREREG \u00a75, \u00a76 (--allow-missing)", "results/quant/{primary,secondary,descriptive}.json : missing_runs",
     "runs without run.json (missing_runs) beyond block set E and the two flag-only reruns, plus runs with a "
     "run.json but fewer episodes than planned (grep -c . per run)"),
    ("data.incomplete", "PREREG \u00a710, \u00a711 (complete blocks only)", "tests.*.blocks against the 120 / 40 / 20 planned",
     "planned blocks not complete in each comparison, with the reason"),
    ("data.skips", "PREREG \u00a710 (crash-twice rule)", "~/vla-atlas-data/qr-skip.txt and DEVIATIONS",
     "runs skipped after the D9 fix, beyond block set E"),
    ("data.reruns", "PREREG \u00a711 (run.json checks, -r2 reruns)", "~/vla-atlas-data/qr-rerun.txt",
     "runs rerun as RUN_ID-r2"),
    ("data.nonfinite", "PREREG \u00a710 (non-finite actions counted, kept)",
     "meta.json actions of every analysed episode (no frozen script counts them: count separately)",
     "episodes whose stored actions contain NaN or Inf"),
    ("data.macos", "PREREG \u00a711 (macOS version per night)", "qr-chain.log headers; results/quant/*.json : runs.*.os",
     "macOS version on each night; whether --allow-os-change was needed"),
    ("data.runchecks", "PREREG \u00a75, \u00a711 (check_runs)", "analyze_quant.py exit status and runs summary",
     "whether the run.json checks pass for every analysed run (failures listed)"),
    ("data.ref-commits", "PREREG \u00a75, \u00a711 (commits not covered by --commit, checked by hand)",
     "results/quant/{primary,secondary,descriptive}.json : runs.*.commits",
     "ref and render-ref runs at f29cea0 or RUNSHA; render-int8, render-int4 and fp32lin runs at RUNSHA"),
    ("data.duplicates", "PREREG \u00a711 (duplicate cells must agree)",
     "analyze_quant.py cells() (raises ValueError on a cell recorded twice with different outcomes, which stops the "
     "analysis); failure_modes.load_categories for E1",
     "duplicate cells agreed (or the determinism failure, reported first)"),
    ("data.blockA-seen", "PREREG \u00a712 (block set A unseen before the analysis)",
     "the fine-tune study's records and the author's statement",
     "whether and when the fine-tune evaluation's own analysis of camft-stock-a/b and camft-render-a/b was read "
     "before this study's analysis"),
    ("det.int8", "PREREG \u00a79 step 3 (quantised determinism)", "analyze_quant.py --repro qr-camA-w8a8 qr-repro-camA-w8a8 : pass",
     "whether a fresh-process repeat of two int8 cells is identical (pass / fail)"),
    ("det.int4", "PREREG \u00a79 step 3 (quantised determinism)", "analyze_quant.py --repro qr-camA-w4g32a8 qr-repro-camA-w4g32a8 : pass",
     "whether a fresh-process repeat of two int4 cells is identical (pass / fail)"),
    ("floor.int8", "PREREG \u00a710 floor stop; DEVIATIONS D7, D9, D11",
     "by hand: the PREREG \u00a710 count restricted to the first lines in line-counts.txt of Dec 11/12 21:58 "
     "(qr-camA-w8a8 60, qr-camB1-w8a8 15)", "int8 stock successes / episodes counted, and the decision"),
    ("floor.int4", "PREREG \u00a710 floor stop; DEVIATIONS D7, D9, D11",
     "by hand: the PREREG \u00a710 count restricted to the first lines in line-counts.txt of Dec 11/12 21:58 "
     "(qr-camA-w4g32a8 60, qr-camB1-w4g32a8 15, qr-camB2-w4g32a8 3)", "int4 stock successes / episodes counted, and the decision"),
]
for pid, an, src, q in DATA:
    add(pid, an, src, q)

# --- Extension E1 -------------------------------------------------------------------------------------------
E1 = [("E1a", "int8", "lift_no_place"), ("E1b", "int4", "lift_no_place"),
      ("E1c", "int8", "no_lift"), ("E1d", "int4", "no_lift")]
for t, arm, cat in E1:
    an = f"{t} ({PX} E1, family F-E1)"
    j = f"results/quant/extension_e1.json : family.tests[\"{arm}:{cat}\"]"
    add(f"{t}.blocks", an, f"{j}.blocks", "complete blocks")
    add(f"{t}.delta", an, f"{j}.delta (\u00d7100)", f"\u0394 of {cat} for {arm}, points")
    add(f"{t}.ci", an, f"{j}.delta_ci95_cluster_bootstrap (\u00d7100)", "95% cluster-bootstrap interval, points")
    add(f"{t}.p", an, f"{j}.p_signflip_layouts", "exact sign-flip p")
    add(f"{t}.p-holm", an, f"{j}.p_holm", "Holm-adjusted p within F-E1")
    add(f"{t}.decision", an, f"{j}.decision (and floor_stop)", "reading")
for arm in ("int8", "int4"):
    for cat in ("grasp_miss", "wrong_object", "freeze", "drift"):
        add(f"E1-desc.{arm}.{cat.replace('_', '-')}", f"{PX} E1 (descriptive)",
            f"results/quant/extension_e1.json : descriptive[\"{arm}:{cat}\"].delta (\u00d7100), delta_ci95_cluster_bootstrap (\u00d7100)",
            f"\u0394 of {cat} for {arm} [95% interval], points")
for arm in ("ref", "int8", "int4"):
    for lab, key in (("0", "stock"), ("20", "('camera', 20.0)"), ("30", "('camera', 30.0)")):
        add(f"E1-end.{arm}.{lab}", f"{PX} E1 (descriptive end states)",
            f"results/quant/extension_e1.json : lift_no_place_end_states.{arm}[\"{key}\"]",
            f"held / on_plate / elsewhere among {arm}'s lift_no_place episodes at camera {lab}, over all recorded "
            "episodes of the arm's runs (not only complete blocks); an absent key means 0/0/0")
add("E1.stalled", f"{PX} E1 (descriptive: stalled reported for every failure)",
    "not in any frozen output: failure_modes.classify(...)['stalled'] per failed episode, counted separately",
    "failed episodes meeting the freeze condition, per arm and level")
add("E1val.kappa40", f"{PX} E1 validation rule",
    "scripts/e1_validation_score.py at ec6cbf7 (not in RUNSHA; committed as WIP, untested) output : primary_all_clips.kappa",
    "Cohen's \u03ba, rater vs classifier, carried / never carried, 40 clips")
add("E1val.kappa38", "DEVIATIONS D4 (sensitivity)", "scripts/e1_validation_score.py at ec6cbf7 output : secondary_distinct_episodes.kappa",
    "Cohen's \u03ba on the 38 distinct episodes")
add("E1val.rule", f"{PX} E1 validation rule", "scripts/e1_validation_score.py at ec6cbf7 output : primary_all_clips.rule",
    "keep or revise the lift rule (threshold 0.8), and any revision")
add("E1val.gripper", f"{PX} E1 validation (descriptive); DEVIATIONS D4, D5",
    "scripts/e1_validation_score.py at ec6cbf7 output : descriptive_gripper_by_rater_phase",
    "closed-at-bowl / other counts by the rater's phase")
add("E1val.timing", f"{PX} E1 validation deadline; DEVIATIONS D7",
    "the dated DEVIATIONS entries recording the sheet's return, its scoring and the floor-stop count",
    "when the sheet was scored and the floor-stop count run; whether scoring preceded the count; whether D7's "
    "Sat Dec 12 18:00 limit was met; whether scoring preceded the D9 exposure of Dec 13")
add("data.author-seen", "PREREG preamble (anyone who has seen a quantised outcome); \u00a72",
    "the author's statement", "whether the paper's author saw W2's smoke or fidelity outputs (results/quantization/ "
    "at RUNSHA) before the analysis")
add("data.d9-sizes", "DEVIATIONS D9 (crash-audit looks)", "a dated DEVIATIONS entry",
    "whether the D9 audit displayed sizes of episode files (poses.npy, which encode episode length) for the crashed "
    "runs' first cells; if so, a further exposure")

# --- Extensions E2 and E3 (need nights; may not run) -------------------------------------------------------
add("E2.status", f"{PX} E2", "DEVIATIONS (the extension's commit, queue and nights)", "whether E2 ran, its commit and nights")
for fmt in ("fx8", "bfp8"):
    add(f"E2.gate.{fmt}", f"{PX} E2 floor gate", f"the {fmt} gate runs (layouts 40-49 x seed bases 51000, 52000)",
        f"{fmt} stock-scene successes out of 20 (dropped at 6 or fewer)")
for fmt in ("fx8", "bfp8"):
    add(f"E2-desc.{fmt}", f"{PX} E2 (descriptive: format vs w8a8)",
        f"the E2 analysis output, descriptive call ({fmt} vs int8) : tests.<label>.delta (\u00d7100), decision.ci95_pts",
        f"\u0394\u0302 of {fmt} against int8, camera [95% interval], points")
add("E3.status", f"{PX} E3(b)", "DEVIATIONS (the extension's commit, queue and nights)", "whether E3(b) ran, its commit and nights")
add("E2-desc.bfp4", f"{PX} E2 (descriptive, if run)",
    "the E2 analysis output, descriptive call (bfp4 vs ref) : tests.<label>.delta (\u00d7100), decision.ci95_pts",
    "\u0394\u0302 of bfp4 against ref, camera [95% interval], points")
add("E3.gate", f"{PX} E3(b) floor gate", "the w8a8s gate runs", "w8a8s stock-scene successes out of 20")
add("E3-desc.w8a8s", f"{PX} E3 (descriptive: w8a8s vs ref)",
    "the E3 analysis output, descriptive call : tests.<label>.delta (\u00d7100), decision.ci95_pts",
    "\u0394\u0302 of w8a8s against ref, camera [95% interval], points")
add("E3-desc.w8a8s-light", f"{PX} E3 (descriptive: w8a8s vs ref; the extension names no factor)",
    "the E3 analysis output, descriptive call : tests.<label>.delta (\u00d7100), decision.ci95_pts",
    "\u0394\u0302 of w8a8s against ref, lighting [95% interval], points")

# --- Figures ---------------------------------------------------------------------------------------------
FIGS = [
    ("fig.camera-rates", f"H1a, H1b ({P5}); per-arm rates with Wilson intervals", "results/quant/primary.json : tests.H1a/H1b.control, .quantised",
     "success by camera level for ref, int8 and int4 on the complete blocks, with Wilson intervals"),
    ("fig.T-by-layout", f"H1a, H1b ({P5}, \u00a713)", "results/quant/primary.json : tests.H1a/H1b.T_by_layout",
     "per-layout contrast totals T_i, in layout order"),
    ("fig.T-by-layout-H2", f"H2a, H2b, H2c ({P6}, \u00a713)", "results/quant/secondary.json : tests.H2a/H2b/H2c.T_by_layout",
     "per-layout contrast totals T_i, in layout order"),
    ("fig.T-by-layout-ext", f"E2a, E2b, E3a, E3b ({PX}; PREREG \u00a713)",
     "the E2 and E3 analysis outputs : tests.E2a/E2b/E3a/E3b.T_by_layout", "per-layout contrast totals T_i, in layout order"),
    ("fig.lighting-rates", f"H2a, H2b ({P6})", "results/quant/secondary.json : tests.H2a/H2b.control, .quantised",
     "success by lighting level for ref, int8 and int4"),
    ("fig.per-level", f"int8-20 ... int4-30, D1-D3 ({P6}, descriptive)",
     "results/quant/per-level.json, descriptive.json : tests.*.delta (\u00d7100), decision.ci95_pts",
     "\u0394\u0302 with intervals per level and for the descriptive arms"),
    ("fig.e1-composition", f"{PX} E1",
     "results/quant/extension_e1.json : family.tests / descriptive[...].control, .quantised (category rates) and "
     "results/quant/primary.json : tests.H1a/H1b.control, .quantised (success); ref drawn once per test's blocks",
     "failure composition by arm and camera level"),
]
for pid, an, src, q in FIGS:
    add(pid, an, src, q)

add("index.example", "(this index)", "(none)", "an example placeholder, as it is printed until it is filled")


def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("{", r"\{"), ("}", r"\}"), ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
                 ("\u0394\u0302", r"$\hat\Delta$"), ("\u0394", r"$\Delta$"), ("\u03ba", r"$\kappa$"),
                 ("\u03b1", r"$\alpha$"), ("\u00d7", r"$\times$"), ("\u2248", r"$\approx$"), ("\u2212", r"$-$"),
                 ("\u00b0", r"\textdegree{}"), ("\u00a7", r"\S"), ("\u2013", "--")):
        s = s.replace(a, b)
    return s


def main():
    ids = [e[0] for e in ENTRIES]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate placeholder ids: {sorted(dup)}")
    out = ["% Generated by tools/placeholders.py; edit that file, not this one.",
           "% \\PH{id}{pre-registered analysis}{source: output file : JSON path}{quantity}", ""]
    for pid, an, src, q in ENTRIES:
        src_tex = re.sub(r"([./,:\]]|\\_)", r"\1\\allowbreak{}", tex_escape(src))
        out.append(f"\\PH{{{pid}}}{{{tex_escape(an)}}}{{{src_tex}}}{{{tex_escape(q)}}}")
    (HERE / "placeholders.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    md = ["# Result placeholders", "",
          "Generated by `tools/placeholders.py`. Every result in the blinded draft is `\\TBD{id}`; each id maps to "
          "a pre-registered analysis and to the output it is read from once the single analysis has run "
          "(after the last study night). Fill them by writing `results-values.tex` with one "
          "`\\PHval{id}{value}` per line and rebuilding.", "",
          f"{len(ENTRIES)} placeholders. Abbreviations: PREREG = `PREREG.md`, EXT = `PREREG_EXTENSION.md`.", "",
          "| id | pre-registered analysis | quantity | source |", "| --- | --- | --- | --- |"]
    for pid, an, src, q in ENTRIES:
        md.append(f"| `{pid}` | {an} | {q} | {src.replace('|', '/')} |")
    (HERE / "PLACEHOLDERS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(ENTRIES)} placeholders written")


if __name__ == "__main__":
    main()
