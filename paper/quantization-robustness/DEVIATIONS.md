# Deviations from the pre-registration

This file records every departure from the pre-registration, and every amendment to it. The pre-registration is
`PREREG.md` (frozen at `4c839a5`) together with `PREREG_EXTENSION.md` (adopted at `3341f78`), both under the
annotated tag `prereg-v1`.

**Rule (decided by the coordinator on 2026-12-08):**

- `PREREG.md` and `PREREG_EXTENSION.md` stay frozen at `prereg-v1` and are never edited again.
- Every later amendment and every later deviation becomes a new entry appended to this file. That includes what
  `PREREG.md` calls amendments (and says go under its own "Amendments" section):
  - the run commit's SHA (`RUNSHA`);
  - entries in `qr-skip.txt` and `qr-rerun.txt`;
  - flag files;
  - added nights;
  - schedule changes.
- Each entry is dated and numbered (D1, D2, …).
- Each entry is committed before the night it affects.

This rule settles the open question at the end of D1.

Each entry gives:

- its date;
- what changed;
- why it changed;
- what had been run or seen at that point;
- what is unchanged.

`PREREG.md` (header) treats as a reported deviation any change other than three: recording the run commit's SHA,
the written contingencies, and the number of nights. The analysis as written in the pre-registration is still
run and reported first.

## D1 (2026-12-08, Tuesday evening): the five nights move to Dec 10–14; E2 and E3 to Dec 15 onward

**Approval.** Approved by Matías on 2026-12-08, through the coordinator. Recorded by W3 at about 22:45 EST.

**Change.**

| | before | after |
| --- | --- | --- |
| the five planned nights (`PREREG.md` section 8) | Tue Dec 8, Thu Dec 10, Fri Dec 11, Sat Dec 12, Sun Dec 13 | Thu Dec 10, Fri Dec 11, Sat Dec 12, Sun Dec 13, Mon Dec 14 |
| first night of E2 and E3 (`PREREG_EXTENSION.md`) | Mon Dec 14 | Tue Dec 15 |

- Each night is 22:00–07:30, as before.
- Tue Dec 8 is not used. Wed Dec 9 still belongs to motion-diffusion.

**Reason.** Two things that must exist before night 1 (`PREREG.md` sections 2 and 15) were not ready before Tue
Dec 8 22:00:

- the frozen checkout's smoke tests of the quantised arms;
- the run commit (`RUNSHA`).

The reason is software readiness. It is not an outcome.

**What had run or been seen.** No episode of the study's queue (`scripts/qr_chain.sh`) had run, and no quantised
study episode existed. W3 checked this at 22:40 on Dec 8, using only the looks `PREREG.md` section 10 allows,
and opened no run:

- there is no `~/vla-atlas-data/runs/qr-*` directory;
- there is no `qr-chain.log`, `qr-chain.pid`, `qr-skip.txt`, `qr-rerun.txt` or `qr-flags/`;
- there is no `qr-results/` or `qr-viewer/`.

Block set A's reference (`camft-stock-a/b`, `camft-render-a/b`) is a separate matter. It belongs to the fine-tune
evaluation of the night of Dec 7, as `PREREG.md` sections 3 and 4 planned, and the shift does not touch it. The
machine still reports macOS 27.2.1, the version in `PREREG.md`.

**What is unchanged:**

- the design, the arms (`fp32`, `w8a8`, `w4g32a8`, `fp32lin`; E2's `fx8` and `bfp8`; E3's `w8a8s`), the block
  sets, layouts, seed bases, levels and policies;
- the queue and its order. A dry run of `scripts/qr_chain.sh` prints the same 70 lines (68 runs plus the 2 that
  run only if flagged), byte for byte, for the old night-1 window, the new night-1 window and the new night-5
  window.
- the sample sizes (1,816 episodes; camera 40 × 3 planned), and the number of planned nights (five);
- the hypotheses, the Holm families, the tests, the decision rules and the stopping rules;
- the analysis. `scripts/qr_chain.sh`, `scripts/analyze_quant.py` and `scripts/power_quant.py` are identical to
  `4c839a5`.
- E1's classifier and its scripts, unchanged since `prereg-v1`.

**Effect on the analysis: none.** Each episode is a deterministic function of its cell (`PREREG.md` section 12:
84 of 84 shared-cell comparisons were byte-identical). The night a cell is recorded on enters no test.

### What the date shift touches, and how each item is handled

The pre-registration counts nights from night 1 ("after night 1", "before night 1", "night 2"…). Night-relative
rules move with the calendar and keep their meaning. Only the dates written into the text change.

1. **Night windows.**
   - Where: `PREREG.md` section 8 (windows) and section 9 (launch commands), and the example in
     `scripts/qr_chain.sh`'s header comment.
   - Handling: the window is an argument of `qr_chain.sh`, so no file changes. The coordinator launches nights
     1–5 with these arguments, each before its START on the same evening:
     - `"2026-12-10 22:00" "2026-12-11 07:30"`;
     - `"2026-12-11 22:00" "2026-12-12 07:30"`;
     - `"2026-12-12 22:00" "2026-12-13 07:30"`;
     - `"2026-12-13 22:00" "2026-12-14 07:30"`;
     - `"2026-12-14 22:00" "2026-12-15 07:30"`.
   - Why this is safe: the script's window check depends only on its two arguments and the current time (at
     most 9.5 h long, ending more than 30 minutes from launch). The header's Dec 8 example is illustrative and
     stays as frozen.

2. **The budget table** (`PREREG.md` section 8; `power.json`, `"budget"` → `"stage_complete_on"`).
   - Night numbers do not change. `power_quant.py` fills the queue into equal 9.43 h windows by night index.
     Its `NIGHTS` list only labels the indexes, so only the labels shift.
   - The script reads the queue from a dry run of `qr_chain.sh` with the Dec 8 window. A dry run skips the
     window check, so `power.json` still reproduces after that date.
   - `power.json` is frozen and not regenerated. Read its date labels through this mapping:

   | night | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | label in `power.json` / `PREREG.md` | Tue Dec 8 | Thu Dec 10 | Fri Dec 11 | Sat Dec 12 | Sun Dec 13 | Mon Dec 14 | Tue Dec 15 | Wed Dec 16 |
   | date after D1 | Thu Dec 10 | Fri Dec 11 | Sat Dec 12 | Sun Dec 13 | Mon Dec 14 | Tue Dec 15 | Wed Dec 16 | Thu Dec 17 |

   With the mapping applied, the stages complete as follows (night numbers unchanged from `power.json`):

   | stage (cumulative) | 1.0× | 1.15× | 1.5× |
   | --- | --- | --- | --- |
   | camera 40 × 1 (A + B), and the determinism check | 2 (Fri Dec 11) | 2 (Fri Dec 11) | 2 (Fri Dec 11) |
   | camera 40 × 2 (+ C) | 3 (Sat Dec 12) | 3 (Sat Dec 12) | 3 (Sat Dec 12) |
   | camera 40 × 3 (+ D) | 4 (Sun Dec 13) | 4 (Sun Dec 13) | 5 (Mon Dec 14) |
   | lighting | 4 (Sun Dec 13) | 5 (Mon Dec 14) | 6 (Tue Dec 15) |
   | planned queue (+ descriptive arms) | 5 (Mon Dec 14) | 6 (Tue Dec 15) | 7 (Wed Dec 16) |
   | block set E (camera 40 × 4) | 6 (Tue Dec 15) | 7 (Wed Dec 16) | 8 (Thu Dec 17) |

3. **"Minimal version (1 night, Tue Dec 8)"**, and the optional daytime reuse check "in the daytime of Tue Dec 8".
   - Where: `PREREG.md` sections 8 and 15.
   - Handling: night 1 is now Thu Dec 10. The optional reuse check (queue step 0, 12 episodes, not by W3) moves to
     the daytime before it, on a day with no other policy process on the machine. What the text says night 1
     can complete is unchanged.

4. **Items due "before night 1" or "from night 1"** are now due before, or from, Thu Dec 10 22:00:
   - `RUNSHA`, recorded by amendment (`PREREG.md` sections 2, 5 and 11);
   - the frozen checkout's smoke test (section 15);
   - macOS automatic updates off (section 11).

   The block-A reference (recorded Dec 7) and the queue's first runs are now three days apart instead of one.
   The guards for that gap are unchanged:
   - the reuse check, first in night 1's queue;
   - the full `run.json` machine and version checks;
   - if macOS changes anyway, `--allow-os-change`, as section 11 says.

5. **The floor stop** (`PREREG.md` section 10).
   - "After night 1" now means after the night of Thu Dec 10, so the count can be run from Fri Dec 11 07:30.
   - The count's command and run list (`qr-camA-…`, `qr-camB1-…` to `qr-camB4-…`) are unchanged.

6. **The extension's approval deadline** (`PREREG_EXTENSION.md`, header and "Decisions needed").
   - The deadline is defined by an event: "before the floor-stop count is run". "From Wed 2026-12-09 07:30" was
     that event's earliest time under the old calendar.
   - E1, E2 and E3 were adopted on 2026-12-07 (`3341f78`), before any study episode, so the deadline was met. The
     shift changes nothing for the adoption.
   - The same event also bounds two things. Both are now due before the floor-stop count, which can happen from
     Fri Dec 11 07:30:
     - E1's 30-minute blind video validation (`scripts/e1_validation_sample.py`), adopted as "before the
       deadline";
     - any revision of the lift rule, which may be made on the old runs only.
   - No record of the validation is in the repository at the time of this entry.

7. **E2 and E3 nights.**
   - Where: `PREREG_EXTENSION.md` E2 "When", "Decisions needed" and "Approval", all of which say Mon Dec 14
     onward.
   - Handling: they now start on Tue Dec 15 at the earliest, as approved. The rule behind the date is unchanged:
     they run after the last night granted to the frozen queue, and after block set E if that is granted.
   - Dec 15 is therefore only a lower bound. If the quantised arms run about 1.15× slower, the planned queue needs
     a sixth night (Tue Dec 15, item 2), and E2 and E3 start after it.
   - Their calibration and floor gates run at the start of their first night, as written.

8. **Block set E and added nights** (`PREREG.md` section 8; queue step 7).
   - These are the coordinator's call, recorded by amendment before the night they add, as before. Their earliest
     dates are now Tue Dec 15 and after.
   - The shift does not affect them. Note that `qr_chain.sh` has no night counter: on any night on which the
     planned queue completes before the stop time, it continues into block set E. That was already so before D1.

9. **No date or night-order assumption.** These need no handling:
   - `scripts/analyze_quant.py` (the floor stop is a flag, `--floor-stop`);
   - `scripts/failure_modes.py`, `scripts/extension_e1.py`, `scripts/e1_validation_sample.py` and
     `scripts/power_extension.py`;
   - `scripts/qr_chain.sh` outside its argument check and its log timestamps.

   `power_quant.py`'s `--seed 20261207` is a random seed, not a schedule. Dates that record past events stay as
   written:
   - "written 2026-12-07";
   - the commit times;
   - the camft night of Dec 7;
   - amendment A0;
   - the adoption.

**Open, for the coordinator (not decided here).** `PREREG.md` says its own amendments go under "Amendments" at its
end. These include `RUNSHA`, entries in `qr-skip.txt` and `qr-rerun.txt`, and added nights. This entry does not
edit `PREREG.md`. Where those amendments are recorded from now on, given the tag, needs a decision before night 1:

- appended to `PREREG.md` after `prereg-v1`, with the tag keeping the frozen text;
- or in a separate amendments file.

## D2 (2026-12-08, Tuesday night): RUNSHA, the smoke test, the reuse check and the launch of night 1

**Recorded by** W3 at about 23:55 EST on 2026-12-08, from the coordinator's brief. Items marked "(W3)" were
checked by W3 at that time. W3 looked only at directory names, times and file sizes, and opened no run. The rest is
as the coordinator reports it.

**1. `RUNSHA`** (`PREREG.md` sections 2, 5 and 11; the amendment the pre-registration allows):

```sh
RUNSHA=e43ad45d2541fab3162e83e5209b3c6e4e2b28bd
```

- It is the head of branch `MatiiiBL/qr-run`: tag `prereg-v1` merged into `MatiiiBL/qr-quantize` at `ddd3f2c`
  (the quantiser). Its parents are `ddd3f2c` and `3341f78`, and it is dated 2026-12-08 22:35 EST (W3).
- These files are identical at `RUNSHA` and at `prereg-v1` (W3): `PREREG.md`, `PREREG_EXTENSION.md`,
  `power.json`, `power.txt`, `checkpoints.sha256`, `scripts/qr_chain.sh`, `scripts/analyze_quant.py`,
  `scripts/power_quant.py`, `tests/test_analyze_quant.py`, `scripts/failure_modes.py` and
  `scripts/extension_e1.py`.
- What `RUNSHA` adds to `prereg-v1` is the quantiser branch: `atlas/quantize.py`; changes to `atlas/sweep.py`,
  `scripts/run_sweep.py`, `scripts/overnight.sh` and `scripts/summarize.py`; their tests; and W2's fidelity
  results under `results/quantization/`. This file is not in `RUNSHA`, and nothing in the queue reads it.
- 440 tests pass at `RUNSHA`. W3 counted 443 collected there, but only collected them and did not run them.
- The runs use the clean checkout `/Users/matias/orca/workspaces/vla-atlas/qr-run-e43ad45`. It is detached at
  `RUNSHA`, with no tracked or untracked change (W3, 23:47). Only ignored files are present: `__pycache__` and
  `.venv`, which is a symlink to the `scope-and-slice` venv.
- The analysis commands of `PREREG.md` sections 5 and 6, and those of `PREREG_EXTENSION.md`, take this value.

**2. The smoke test of the frozen checkout** (`PREREG.md` section 15) passed.

- It ran one episode per arm, from the checkout. Nobody read the outcomes.
- Its runs are `qr-smoke-fp32`, `qr-smoke-w8a8`, `qr-smoke-w4g32a8`, `qr-smoke-fp32lin` and
  `qr-smoke-render-fp32`. Their directories are dated 22:39–22:51 on Dec 8 (W3).
- It was not run by W3.

Measured cost per policy step, relative to `fp32`:

| arm | `w8a8` | `w4g32a8` | `fp32lin` | `fp32` on the `render` policy |
| --- | --- | --- | --- | --- |
| cost per step | 1.70× | 1.71× | 1.27× | 1.07× |

**3. The reuse check** (queue step 0; `PREREG.md` sections 4 and 9) passed for both policies.

- All 12 shared cells were byte-identical in `poses.npy` and in the actions: 6 from `camft-stock-a`, and 2 each
  from `camft-stock-b`, `camft-render-a` and `camft-render-b`.
- Block set A therefore reuses `camft-stock-a/b` and `camft-render-a/b` as pre-registered. No flag file was
  created, and `qr-flags/` does not exist (W3).
- It ran under the queue's own run IDs: `qr-repro-stockA`, `qr-repro-stockB`, `qr-repro-renderA` and
  `qr-repro-renderB`. Their directories are dated 23:24–23:41 on Dec 8 (W3).
- It ran on the evening of Tue Dec 8, not in the daytime as D1 item 3 put it.
- `qr_chain.sh` skips a run whose `episodes.jsonl` already holds all its episodes. All 12 exist, because the check
  compared all 12 cells. So night 1 does not repeat step 0, has no flagged run, and starts at step 1
  (`qr-camA-w8a8`).

**4. The launch of night 1** (D1 item 1):

- **The job.** The one-shot launchd job `com.matias.qr-night1` (`~/Library/LaunchAgents/com.matias.qr-night1.plist`)
  fires on Thu Dec 10 at 21:58. It runs `~/vla-atlas-data/qr-arm/launch_night.sh`.
- **The launcher's guards (W3).** It acts only on 2026-12-10, and only once (marker `qr-arm/night1.launched`). It
  refuses if a chain is already alive or if the checkout is not at `RUNSHA`, and it logs a process check.
- **What it starts (W3).** From the checkout, under `nice -n 15` and `caffeinate -i`:
  `scripts/qr_chain.sh "2026-12-10 22:00" "2026-12-11 07:30"`. That is D1's night-1 window. Output goes to
  `qr-chain.log`, and the pid to `qr-chain.pid`.
- **It has fired once.** When the job was loaded (23:45:57 on Dec 8), it fired and exited with "not 2026-12-10"
  (`qr-arm/launch.log`, W3).
- **Skip and rerun files.** `~/vla-atlas-data/qr-skip.txt` and `qr-rerun.txt` exist and are empty (0 bytes, W3):
  nothing is skipped and nothing is rerun.
- **Later nights.** Only night 1 is armed. The coordinator launches each later night with D1 item 1's window.

**What had run or been seen.** Besides the runs in items 2 and 3, W3 found, by name and time only:

- `qr-verify2-base`, `qr-verify2-ck` and `qr-verify2-ckfp32` (23:13–23:15 on Dec 8). They are not queue runs: no
  run ID in the queue's dry run matches them. The brief for this entry does not describe them.
- `qr-results/` (23:43 on Dec 8), which is the `RESULTS_DIR` of the reuse check's command in `PREREG.md` section
  15.
- No `qr-chain.log`, `qr-chain.pid`, `qr-flags/` or `qr-viewer/`.

No queue run past step 0 exists. The machine still reports macOS 27.2.1.

**Correction to D1.** W3's check in D1 ("What had run or been seen") ran at 22:35:47 EST, not "22:40". The first
smoke-test directory, `qr-smoke-fp32`, is dated 22:39, after the check.

**What is unchanged:**

- the design, the arms, the queue and its order, the sample sizes, the hypotheses, the tests and the stopping
  rules;
- the analysis;
- D1's five nights (Thu Dec 10 to Mon Dec 14) and their windows.

**Known, pending Matías's decision (to be D3).** The quantised arms run about 1.7× slower than `PREREG.md`
assumed: its budget planned for 1.0×, 1.15× and 1.5×. So the planned queue needs about 7 nights, to Wed Dec 16,
not 5. The queue order and the stopping rules do not change. Two things are pending:

- the number of nights;
- the `fp32lin` arm. On MPS it is bit-identical to `fp32`, so it measures zero by construction.

W3 checked the estimate with `power_quant.py`'s fill rule. The inputs were `power.json`'s seconds per episode,
its per-run overheads and its 9.43 h windows, with the measured costs above (render runs × 1.07) and the four
step-0 runs removed. Each cost comes from a single episode.

| stage (cumulative) | completes after night |
| --- | --- |
| camera 40 × 1 (A + B), and the determinism check | 2 (Fri Dec 11) |
| camera 40 × 2 (+ C) | 4 (Sun Dec 13) |
| camera 40 × 3 (+ D) | 5 (Mon Dec 14) |
| lighting | 6 (Tue Dec 15) |
| planned queue (+ descriptive arms) | 7 (Wed Dec 16), using about 7.8 h of its 9.4 h window |
| block set E (camera 40 × 4), if granted | 9 (Fri Dec 18) |

What this means for D3:

- **Little margin.** If the quantised arms run about 3% or more slower than measured, the planned queue spills
  into night 8 (Thu Dec 17).
- **When the `fp32lin` decision is due.** `qr-camA-fp32lin` is the last run of the planned queue. Dropping it
  does not save a night (the queue still ends in night 7, after about 5.5 h). It is not reached before night 7,
  so the decision is not needed before then.
- **When the nights decision is due.** A sixth night must be recorded before Tue Dec 15 22:00.
- **E2 and E3.** They start after the last night granted to the frozen queue (D1 item 7). With 7 nights granted,
  that is Thu Dec 17 at the earliest.

**Open before night 1 (Thu Dec 10 22:00), for the coordinator:**

- **macOS automatic updates are on.** W3 read `/Library/Preferences/com.apple.SoftwareUpdate` at 23:50 on Dec 8:
  `AutomaticallyInstallMacOSUpdates = 1`, `AutomaticDownload = 1`, and "Automatic checking for updates is turned
  on". `PREREG.md` section 11 needs automatic macOS updates off from night 1 until the analysis. W3 did not change
  anything.
- **E1's blind video validation** still has no record in the repository. It is due before the floor-stop count,
  which can be run from Fri Dec 11 07:30 (D1 item 6).
- **The `qr-verify2-*` runs.** For the record: what they are, which cells they used, and whether anyone read an
  outcome.

## D2a (2026-12-08, Tuesday night): what the `qr-verify2-*` runs were; `fp32lin` is kept

**Recorded by** W3 at about 23:52 EST on 2026-12-08, from the coordinator's explanation. It answers the third open
item of D2.

**The `qr-verify2-*` runs.** `qr-verify2-base`, `qr-verify2-ck` and `qr-verify2-ckfp32` (23:13–23:15 on Dec 8)
were the fp32-path identity check run by W2's adversarial verifier.

- **What they ran.** One `fp32` episode each, in the same cell: lighting ×1.0 (the stock scene), initial state 0,
  seed 1000.
  - `qr-verify2-base` ran at the base commit `220c220`.
  - `qr-verify2-ck` ran at `RUNSHA` with no quantisation flag.
  - `qr-verify2-ckfp32` ran at `RUNSHA` with `--quant fp32`.
- **Not a study cell.** Its seed, 1000, is in no study block. Block set A uses seeds 20020–20039 and block sets B
  to E use 40000–43039 (`PREREG.md` section 3). Initial state 0 is used by block sets B to E, but only with those
  seeds. Seed 1000 is in the base-1000 range of the atlas's earlier `fp32` runs (`PREREG.md` section 3, "Seed
  bases used before").
- **Not in the queue, and in no analysis.** No run ID in `qr_chain.sh` matches them. The analyses read only the
  run lists that `PREREG.md` sections 5 and 6 and `PREREG_EXTENSION.md` name. These runs are excluded from every
  analysis.
- **What was seen.** No quantised arm ran. The verifier saw that one cell's `fp32` outcome, which was identical
  across the three runs. Nobody read the outcome of any study cell.

**`fp32lin` is kept** (from the coordinator's brief). It stays in the queue as pre-registered
(`qr-camA-fp32lin`, the last run of the planned queue), because dropping it saves no night (D2). This settles
one of the two items D2 left for D3. The number of nights is still pending.

**Correction to D2.** D2 was recorded and committed at about 23:50 EST (`a45dea6`, 23:50:18), not "about 23:55".

**What is unchanged:** everything D2 lists, the arms included.

## D3 (2026-12-09, Wednesday morning): the planned queue gets 7 nights, Thu Dec 10 to Wed Dec 16, with Thu Dec 17 in reserve

**Approval.** Confirmed by Matías, through the coordinator. W3 received the brief on 2026-12-09 at about 09:00 EST
and recorded this entry at about 09:10 EST. This is the number-of-nights amendment that `PREREG.md` (header and
section 8) allows: the coordinator sets the number of nights, and each added night is recorded with its reason
before that night. The first added night is Tue Dec 15.

**Change.**

| | before (D1) | after |
| --- | --- | --- |
| nights for the planned queue | 5: Thu Dec 10 to Mon Dec 14 | 7: Thu Dec 10 to Wed Dec 16 |
| reserve night | none | Thu Dec 17 |
| E2 and E3 | from Tue Dec 15 at the earliest | after the planned queue |

Each night is 22:00–07:30, as before. The added windows, as `qr_chain.sh` arguments:

- night 6: `"2026-12-15 22:00" "2026-12-16 07:30"`;
- night 7: `"2026-12-16 22:00" "2026-12-17 07:30"`;
- the reserve night: `"2026-12-17 22:00" "2026-12-18 07:30"`.

**Reason: machine time, not an outcome.** The quantised arms cost 1.70× (`w8a8`) and 1.71× (`w4g32a8`) per
step relative to `fp32` (D2). `PREREG.md` section 8 planned for at most 1.5×. At the measured costs, W3's fill in
D2 has the planned queue ending in night 7 (Wed Dec 16), with about 1.6 h of that window spare. If the quantised
arms run about 3% or more slower than measured, the queue spills into night 8, which is the reserve night
(Thu Dec 17).

**What had run or been seen.** W3 checked this at 09:02 EST on Dec 9, by name and size only. Nothing has changed
since D2 and D2a:

- the `qr-*` run directories are the smoke-test, reuse-check and `qr-verify2-*` runs;
- no queue run exists past step 0;
- there is no `qr-chain.log`, `qr-chain.pid` or `qr-flags/`;
- `qr-skip.txt` and `qr-rerun.txt` are empty.

Nobody has read the outcome of any study cell. The machine still reports macOS 27.2.1.

**What is unchanged:**

- the queue and its order;
- the arms (`fp32lin` included, D2a);
- the sample sizes (1,816 episodes; camera 40 × 3 planned);
- the hypotheses, the tests and the stopping rules. The floor stop still comes after night 1 (from Fri Dec 11
  07:30).
- the analysis. It runs once, after the last night granted to the queue, on the complete blocks that exist then
  (`PREREG.md` section 10).

**What follows from existing rules (no new decision):**

1. Only night 1 is armed (D2). The coordinator launches nights 2–7, and the reserve night if it is used, each
   with its window above.
2. `power.json` labels nights 6, 7 and 8 as Mon Dec 14, Tue Dec 15 and Wed Dec 16. They are Tue Dec 15, Wed Dec
   16 and Thu Dec 17 (D1's mapping).
3. Automatic macOS updates must stay off from night 1 until the analysis (`PREREG.md` section 11), now through
   Dec 17 or 18. W3 read them as still on at 09:02 on Dec 9 (`AutomaticallyInstallMacOSUpdates = 1`).

**Open, for the coordinator (not decided here):**

- **The reserve night.** What triggers it: for example, the planned queue not being complete after night 7.
  Whether a reserve night that is used counts as granted to this queue: if so, the analysis waits for it. What
  Thu Dec 17 is used for if the queue does not need it.
- **Block set E.** `qr_chain.sh` has no night counter. After `qr-camA-fp32lin` it goes straight on into block set
  E on the same night (D1 item 8), unless the chain is stopped or E is granted.
  - At the measured costs, night 7's spare time completes `qr-camE1-ref` and about 13 of `qr-camE1-w8a8`'s 30
    episodes.
  - The primary run lists in `PREREG.md` section 5 include E1–E4, with `--allow-missing`. So every E block that
    is complete before the analysis enters it.
  - Those few blocks would add layouts to the `int8` test only. Whether E is granted, or the chain is stopped
    after `qr-camA-fp32lin`, decides this.
- **When E2 and E3 start.** "After the planned queue" means Thu Dec 17 at the earliest, or Fri Dec 18 if the
  reserve night is used. `PREREG_EXTENSION.md` also puts them after block set E if E is granted.

## D4 (2026-12-09, Wednesday morning): E1's blind video validation packet is ready; Matías is the rater

**Decision (coordinator, 2026-12-09).** Matías rates the clips. He has not seen any per-episode label. This is
E1's "Validation before adoption" (`PREREG_EXTENSION.md`), with the packet built as below. W3 prepared it at
about 09:00–09:40 EST, and is not the rater.

**The sample.** `scripts/e1_validation_sample.py` at `prereg-v1` (unchanged since), with its defaults:

- 20 episodes per phase, seed 0;
- drawn from `camera1-5x20x2`, `camera2-7x20x2-fresh` and `lighting3-3x20x3`, which are seen data and not the
  study.

No study run was opened.

**The packet:** `~/vla-atlas-data/e1-blind-packet/`. It holds 43 files: 40 clips, `clip_01.mp4` to `clip_40.mp4`,
plus `category_definitions.md`, `answer_sheet.csv` and `README.md`.

- **Clip numbers.** A random permutation of the sampler's order. Its seed was drawn at random and is stored only
  in the key.
- **Clips.** Each is the source `agentview.mp4` remuxed with stream copy, so the frames are unchanged and the
  container and stream metadata are stripped. Every clip is 14.05 s long, 360 × 360, 20 fps.
- **File times.** All set to the same time.
- **The answer sheet.** Columns `clip_id`, `category`, `gripper` and `notes`.
  - `category` is the pre-registered split: `carried` / `never_carried`.
  - `gripper` is the pre-registered descriptive label: `closed_at_bowl` / `other`.
- **The definitions.** They use the pre-registered wording: carried means "lifted off the table and held". They
  add two clarifications taken from the classifier's own definition, not from any sampled episode:
  - tipped, pushed or bumped for an instant is not carried;
  - another object lifted is not the target.
- **Due:** before Fri Dec 11 07:30, which is before the floor-stop count (D1 item 6).
- **Where the filled sheet goes:** `~/vla-atlas-data/e1-blind-answers/answer_sheet.csv`, outside the packet.

**The manifest:** `~/vla-atlas-data/e1-blind-packet.sha256`. It lists the SHA-256 of each of the 43 files.

```
sha256(e1-blind-packet.sha256) = 678a11a5e87f7fabe8a68d2a8434c49913fc80e4641786800dc5927f3e5b0eac
```

**The key:** `~/vla-atlas-data/e1-blind-key/key.json`.

- Its directory is mode 700 and its files are mode 600. It is not committed.
- For each clip it holds the source run, the episode, the classifier's labels and the hashes. It also holds the
  sampler's settings and the clip-shuffle seed.
- The sampler's own key and its printed list are in the same directory.

```
sha256(key.json) = 8edd960331a64518197157b2f4a4c54911d94abf57d478404c3d875d9f3679cb
```

**Leak check.** An adversarial subagent, briefed to report aggregates only, checked the packet before release.

- **Passed:**
  - the directory holds only the 43 files;
  - the names are neutral;
  - the container and stream metadata are constant, with no tags, paths or IDs;
  - none of the 120 frames inspected (first, middle and last of every clip) shows text, a caption, a border or
    a watermark;
  - duration and format are identical across clips;
  - clip order is unrelated to phase (AUC 0.55), to source run and to episode;
  - the file times are all one value;
  - the documents give no counts, sources or examples;
  - the key is not reachable from the packet.
- **Low concern:** file size tracks the motion in the clip, so it separates the phases only weakly (AUC 0.65,
  0.63 out of sample). That is not a practical leak for someone watching the clips.
- **Fixed after the check:** the README now says to judge each clip on its own, not to aim for a count, that
  lighting and angle are not hints, and that dark clips may be brightened. The manifest hash above is after
  this fix.

What the check could not rule out, by design:

- **The sample is reproducible.** Anyone who reruns the public sampler (seed 0), or matches clip payloads or sizes
  against the source videos, can rebuild the key. The rater is also the same Unix user as the key's owner. The
  blinding therefore rests on the README's rules, which forbid all of this.
- **The visible condition correlates with phase.** Lighting and camera angle predict phase at 0.69 out of
  sample. This is inherent to the pre-registered sample, which draws from several conditions.

**Two pairs of clips are the same episode.** In each pair the two clips are byte-identical. The cause is in the
pre-registered sampler's pool: `camera1-5x20x2` at 0° and `lighting3-3x20x3` at ×1.0 share 40 cells, and those
episodes are byte-identical (`PREREG.md` section 3). The pool holds each of them twice, and the sample drew two
such pairs. The sample is kept as the frozen script drew it.

- Each pair has the same classifier label, so this leaks nothing.
- It does give two trajectories double weight.
- κ is reported on all 40 clips, as pre-registered, and also on the 38 distinct episodes, as a sensitivity
  check.
- The README tells the rater that a clip may repeat another.

**Scoring.** Scoring happens only after the filled sheet is returned, as `PREREG_EXTENSION.md` (E1, step 3)
specifies.

- The measure is Cohen's κ on carried / never carried, against the classifier's phase: `lift_no_place` /
  `no_lift`.
- If κ is below 0.8, the lift rule is revised on these old runs only, then re-committed and re-validated before
  the deadline.
- The gripper column is descriptive.
- `prereg-v1` has no scoring script: the sampler only draws the sample. Any scoring code is to be committed
  before the sheet is returned.

## D5 (2026-12-09, Wednesday morning): block set E is not granted; the reserve night only if the planned queue is incomplete

**Decision.** The coordinator decided this on 2026-12-09. W3 recorded it at about 09:25 EST, before night 1. It
settles D3's open items.

### 1. Block set E is not granted

The chain must not run any episode of block set E. Block set E was always conditional on being granted
(`PREREG.md` section 8, "Extended version"; queue step 7).

**How.** The frozen queue has no night counter, so set E leaves it through the pre-registered skip file,
`~/vla-atlas-data/qr-skip.txt`. That file is read by `qr_chain.sh`, which is unchanged. On 2026-12-09 at 09:20, W3
wrote it with the 12 run IDs of set E, one per line, taken from the queue's dry run:

```
qr-camE1-ref
qr-camE1-w8a8
qr-camE1-w4g32a8
qr-camE2-ref
qr-camE2-w4g32a8
qr-camE2-w8a8
qr-camE3-ref
qr-camE3-w8a8
qr-camE3-w4g32a8
qr-camE4-ref
qr-camE4-w4g32a8
qr-camE4-w8a8
```

```
sha256(qr-skip.txt) = f522b0f18bec27e2b0cd5bb286576cad2bfda2f8a9949bfb433209429e2d91a8
```

**Checked with `QR_DRY=1`.** The command was `scripts/qr_chain.sh "2026-12-10 22:00" "2026-12-11 07:30"` with the
real data directory. It was run both in this branch and in the frozen checkout `qr-run-e43ad45`, which stayed
clean. Both gave the same result:

- 12 lines `skipped (qr-skip.txt)`, one per run of set E;
- 56 queued runs (68 − 12);
- no run of set E queued;
- the last queued run is `qr-camA-fp32lin`, followed by `queue done for this window`.

**Effects:**

- On the night the planned queue completes, the chain stops after `qr-camA-fp32lin`. On the expected schedule
  (D2, D3), the rest of night 7's window stays unused.
- The primary run lists (`PREREG.md` section 5) still name E1–E4. These runs never start, so `--allow-missing`
  leaves them out and lists them under `missing_runs`. The camera design is 40 × 3, as planned.
- `qr-chain.log` shows the skip file's contents at the start of every night.
- Any later skip, such as a floor stop or a technical stop, is appended to the same file. Each is recorded by its
  own entry.

### 2. The reserve night (Thu Dec 17) is granted on one condition only

**The condition.** The planned queue is incomplete after the night of Wed Dec 16 (night 7, ending Thu Dec 17
07:30). The planned queue means every queue run outside set E. Such a run counts as complete if it meets either
of these:

- its `episodes.jsonl` holds all its episodes, which is the chain's own test;
- it is listed in `qr-skip.txt`.

**The check.** It uses only the looks `PREREG.md` section 10 allows: `qr-chain.log`, and
`grep -c . ~/vla-atlas-data/runs/RUN/episodes.jsonl`. Its result, as run counts only, is recorded as a dated entry
before the reserve night starts.

**If the condition holds,** the coordinator launches the chain with `"2026-12-17 22:00" "2026-12-18 07:30"`. It
resumes the planned queue, and set E stays skipped. The night serves nothing else.

**If the condition does not hold,** Thu Dec 17 is not a night of this queue.

**Consequences:**

- **The analysis** runs once, after the last night granted (`PREREG.md` section 10). That is the night of Wed Dec
  16, or the reserve night if it is used. It runs on the complete blocks that exist then, and any shortfall is
  reported with its reason.
- **E2 and E3** start after the planned queue (D3). Set E is not granted, so that is Thu Dec 17 at the earliest,
  or Fri Dec 18 if the reserve night is used.

### 3. E1's scoring code, committed before the sheet is returned

`scripts/e1_validation_score.py` (`ec6cbf7`) has its tests in `tests/test_e1_validation_score.py` (`7ac1ddd`).
Both were committed before the rater returned the sheet, as D4 required. What the script does:

- It computes the statistic `PREREG_EXTENSION.md` names: Cohen's κ between carried / never carried and the
  classifier's phase over the 40 clips, with the rule that κ below 0.8 means the lift rule is revised.
- As D4's secondary, it computes the same κ over the distinct episodes. A duplicate group counts once, with the
  answer of its lowest-numbered clip.
- The gripper column is descriptive only.
- It checks that the filled sheet is complete before it opens the key, and its errors name no label. On the blank
  template it stops with an error. It has not been run on the key.
- The 9 tests use synthetic sheets and keys only. The full suite passes: 401 passed, 2 skipped, 1 xfailed.

## D6 (2026-12-10, Thursday night) — ADOPTED: night 1 did not start; it is relaunched by hand tonight, and nights 2–7 get a launcher tested end to end

**Status: ADOPTED on 2026-12-10.**

- The coordinator proposed it on 2026-12-10, and it was committed as PROPOSED at `e49378b`.
- Matías confirmed it that evening, through the coordinator.
- W3 recorded the proposal at about 22:41 EST, and the adoption and the relaunch below at about 22:45 EST.

### What happened

W3 read the following at 22:40 EST:

- **The launcher log.** `~/vla-atlas-data/qr-arm/launch.log` shows that the launcher fired at 21:58:02, that its
  process check found nothing, and then "launched chain pid 38496".
- **The chain's log and pid.** `qr-chain.log` was created at 21:58 and is empty (0 bytes): the chain never wrote
  its first line. `qr-chain.pid` holds 38496, and no such process exists. No chain process is alive.
- **No episodes.** No run directory exists beyond those listed in D5, so no episode was recorded.
- **The macOS log for pid 38496:**

  ```
  21:58:02.854 kernel   ERROR: [nohup:38496] EXC_GUARD AST: type=0x1 flavor=0x0 target=0x3c463 code=0x200000000003c463 subcode=0x0
  21:58:02.855 launchd  [user/501:] service inactive: com.apple.xpc.launchd.unmanaged.nohup.38496
  21:58:02.855 launchd  [user/501:] removing inactive unmanaged service: com.apple.xpc.launchd.unmanaged.nohup.38496
  21:58:02.857 kernel   (AppleSystemPolicy) ASP: Unable to apply provenance sandbox: 268451845, 38496, .../bin/python3.12
  ```

  No crash report was written.

**What it means.** The coordinator reads this as launchd reaping the detached process when the launcher script
exited. The log also shows a kernel guard exception (a Mach port guard, type 1) on the process while it was
still `nohup`. Either way, the failure lies in starting the chain through `nohup` inside a launchd job, not in
the chain itself. The coordinator's dry run at 22:39 found the chain fine, as did W3's on Dec 9 (D5).

**The launchd job.** It has rescheduled itself for 2026-12-10 one year on, because a calendar interval has no
year. The launcher's date guard and its `night1.launched` marker keep it from acting again.

### Proposal

1. **Night 1 is relaunched by hand tonight.**
   - It runs from the checkout `qr-run-e43ad45`, detached with `setsid`, under `nice -n 15` and
     `caffeinate -i` as before.
   - It uses the same arguments, `"2026-12-10 22:00" "2026-12-11 07:30"` (stop by 07:30).
   - START has passed, so the chain starts at once. The window check passes while 07:30 is more than 30 minutes
     away.
   - It is confirmed by a first line in `qr-chain.log` and a live pid within a minute or two.
2. **Nights 2–7, and the reserve night if D5's condition holds, use a new launcher.**
   - The launcher execs the chain in the foreground: no `nohup` and no background process.
   - The job has `AbandonProcessGroup=true`.
   - It is tested end to end before it is armed. W3 adds that the test should cover the pid file and the stop
     command (`kill -TERM -- -PGID`), as well as the start.
3. **Night 1 is shorter: the same window, started late.** W3 refilled the queue with D2's method: measured costs,
   set E skipped (D5), and night 1 starting late. The planned queue still ends in night 7 (Wed Dec 16) as long as
   night 1 starts before about 23:35.

   | night 1 starts at | 22:00 (as planned) | 22:45 | 23:00 | 23:15 | 23:30 |
   | --- | --- | --- | --- | --- | --- |
   | time left at the end of night 7 | 1.6 h | 0.75 h | 0.64 h | 0.39 h | 0.14 h |

   If the quantised arms run about 2% slower than measured, the margin is gone at a 23:00 start. The reserve
   night, Thu Dec 17, is therefore more likely to be needed. D5's rule for it is unchanged.

**What is unchanged:**

- the queue and its order;
- the arms;
- the windows of nights 2–7;
- D5's skip file and its rule for the reserve night;
- the analysis.

### The relaunch (2026-12-10, 22:41)

The coordinator relaunched night 1 by hand at 22:41:43, from the checkout `qr-run-e43ad45`. The checkout's SHA
was checked first.

- **Settings.** It runs under `nice -n 15` and `caffeinate -i`, with the window `"2026-12-10 22:00"` and a stop by
  `"2026-12-11 07:30"`.
- **The pid file.** `qr-chain.pid` holds 43386.
- **The first run** is `qr-camA-w8a8`.

**W3's checks at 22:42**, using only the allowed looks (`qr-chain.log` and the process table):

- **The checkout** is at `e43ad45d2541fab3162e83e5209b3c6e4e2b28bd`, with no change.
- **`qr-chain.log`:**
  - its header line names the checkout at `e43ad45`, macOS 27.2.1 and the window;
  - the next line lists the 12 run IDs of set E from `qr-skip.txt`;
  - the next is `qr-camA-w8a8: start` at 22:41:43;
  - there is no start line for step 0, which the chain skipped as complete (D2).
- **The process group** is 43385, led by `bash scripts/qr_chain.sh`. Every process in it runs at nice 15, including
  `overnight.sh` and the policy process.
- **The pid file does not hold the group's ID.** 43386 is the `caffeinate` process inside that group.
  - The stop command in `qr_chain.sh`'s header is `kill -TERM -- -$(cat qr-chain.pid)`. It would signal process
    group 43386, which does not exist.
  - This night's chain is stopped with `kill -TERM -- -43385`.
- **The margin.** Night 1 lost 0.69 h. Refilled as in the proposal above, the planned queue still ends in night 7
  (Wed Dec 16), with about 0.8 h of that window left. If the quantised arms run about 2% slower than measured, the
  queue spills into the reserve night (D5's rule).

**Nights 2–7.** The fixed launcher follows. The coordinator records it as D8 once it has been tested end to end.

## D7 (2026-12-10, Thursday night) — ADOPTED: the floor-stop count waits for E1's validation, Sat Dec 12 18:00 at the latest

**Status: ADOPTED on 2026-12-10.**

- The coordinator proposed it on 2026-12-10, and it was committed as PROPOSED at `e49378b`.
- Matías confirmed it that evening, through the coordinator. The proposal below is adopted as written.
- The three notes at the end of this entry were not decided with it and stay open.
- W3 recorded the proposal at about 22:41 EST and the adoption at about 22:45 EST.

**Why.** Matías cannot do E1's blind validation (D4) by Fri Dec 11 07:30. That deadline exists for one reason:
the validation, and any revision of the lift rule if κ is below 0.8, must come before the first look at study
outcomes. That first look is the floor-stop count (`PREREG.md` section 10; `PREREG_EXTENSION.md`, "before the
floor-stop count"; D1 item 6).

### Proposal

1. **The floor-stop count is deferred.** It is run only after the filled answer sheet has been returned and scored
   (`scripts/e1_validation_score.py`, D5), and no later than Sat Dec 12 18:00, which is before night 3 (Sat Dec
   12 22:00).
2. **E1's validation deadline is therefore Sat Dec 12 18:00.**
3. **Until the count, nobody does any of the following:**
   - runs the floor-stop count, `analyze_quant.py`, `failure_modes.py` or E1's scoring on study runs;
   - opens `qr-results/`, `qr-viewer/` or any `sweep.log`;
   - opens `~/vla-atlas-data/e1-blind-key/`.

   Section 10's allowed looks remain available: `qr-chain.log`, `grep -c .` and `sweep.err`.
4. **The cost.** If an arm sits at the floor, night 2 still runs its episodes, so up to one extra night of it runs
   before the stop takes effect. The floor-stop rule itself is unchanged: the 34% threshold, the runs that leave
   the queue, and `--floor-stop`.

### W3's notes for the confirmation (not decided here)

- **Which episodes the count reads.** The rule counts each quantised arm's "recorded night-1 stock episodes". By
  Sat Dec 12 the same runs will also hold night-2 episodes, and an episode record carries no timestamp.
  - To keep the count to night 1 as written, the line counts of the five listed runs per arm (`grep -c .`, an
    allowed look) would be recorded right after night 1 ends. The count would then read only those first lines.
  - Without that, the count covers more episodes than the rule says.
- **If the sheet is not returned and scored by Sat Dec 12 18:00.** Either the count runs then anyway, and E1's
  validation then comes after the first look; or the count waits, and the floor stop moves past night 3.
- **If κ is below 0.8.** `PREREG_EXTENSION.md` says the lift rule is then revised on the old runs and
  re-validated before the deadline. A second blind rating before Sat Dec 12 18:00 may not be feasible.

## D8 (2026-12-10, Thursday night) — ADOPTED: nights 2–7 start from a launchd job that runs the chain in the foreground

**Status: ADOPTED on 2026-12-10.** Matías instructed that the launcher be fixed and re-armed after an end-to-end
test, and the coordinator relayed that. This entry carries out item 2 of D6's proposal. W3 recorded it at about
22:50 EST.

**The files**, committed with this entry. W3 compared each with its armed copy at 22:45, and they are identical:

- `scripts/night_launch/launch_nights.sh` is armed as `~/vla-atlas-data/qr-arm/launch_nights.sh`;
- `scripts/night_launch/com.matias.qr-nights.plist` is armed as
  `~/Library/LaunchAgents/com.matias.qr-nights.plist`, and is loaded.

**The job** `com.matias.qr-nights`:

- It fires at 21:58 on Dec 11, 12, 13, 14, 15 and 16, which are nights 2–7.
- The reserve night, Thu Dec 17, is not in it. It is launched by hand, and only if D5's condition holds.
- It has `AbandonProcessGroup=true`.
- It uses no `nohup`.

**What the launcher does, in order:**

1. It logs that it fired. It acts only on a planned date (2026-12-11 to 2026-12-16), and only once per date, using
   the marker `qr-arm/night-<date>.launched`.
2. It refuses to start in three cases:
   - the pid in `qr-chain.pid` is alive;
   - the checkout `qr-run-e43ad45` is not at `e43ad45d2541fab3162e83e5209b3c6e4e2b28bd`;
   - the checkout has any change.
3. It appends to `~/vla-atlas-data/qr-arm/line-counts.txt` each `qr-*` run's episode line count (`grep -c .`).
   This records counts only, with no outcome.
4. It logs a check for blocking processes. The check is logged only and stops nothing.
5. It writes its own pid to `qr-chain.pid`. From the checkout it then runs, by exec, in the foreground:
   `nice -n 15 caffeinate -i bash scripts/qr_chain.sh "<today> 22:00" "<tomorrow> 07:30"`. Output is appended to
   `qr-chain.log`.

**How to stop a night.** Because the launcher execs the chain, the pid file holds the chain's process-group
leader. The stop command is `kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)`. The launcher's own header
comment gives `kill -TERM $(cat qr-chain.pid)`, which signals only the leader; the group form above is the one
to use.

**D7's count of night-1 episodes.** The line counts are taken before each night. The entry written on Fri Dec 11
at 21:58 is therefore the end-of-night-1 count that D7's deferred floor-stop count needs, because no chain runs
between 07:30 and 21:58. These counts cover every `qr-*` run, including the smoke, verify and reuse-check runs.

**The tests.** The coordinator ran two end-to-end tests under launchd, at 22:42–22:50 on Dec 10. They used a scratch
data directory and the launcher's test mode.

- **Test 1:** the dry chain ran under launchd, survived 75 s, and exited cleanly.
- **Test 2:** the process group's ID equalled the pid file, and `kill -TERM -- -<pid>` stopped the whole group.
- **Night 1 untouched:** the chain (process group 43385) was not affected. At 22:45 W3 saw all its processes alive
  at nice 15.

**Known risks (W3):**

- **Pid reuse.** The "chain already alive" guard tests the pid in `qr-chain.pid` with `kill -0`.
  - Before night 2, that file still holds 43386, the `caffeinate` process of night 1 (D6).
  - Process IDs wrap on this machine within a day. Tonight about 6,700 new processes started per hour: pid 38496
    at 21:58 and 43385 at 22:41.
  - If any live process holds the old pid at 21:58, the launcher logs "chain already alive" and exits. The
    calendar job does not fire again that night.
  - The chance is under 1% per night, and a few percent over six nights.
- **One attempt per date.** Any refusal skips the night until someone notices.
- **The check for both.** Each evening after 22:00, `qr-chain.log` should show a new header line. If it does not,
  `qr-arm/launch.log` says why, and the night is launched by hand as in D6.
- **The old job.** `com.matias.qr-night1` is no longer loaded, but its plist is still in `~/Library/LaunchAgents`
  and would load at the next login. Its launcher acts only on 2026-12-10 and only once, and its marker exists, so
  it cannot start a chain.

**What is unchanged:** D5, D6 and D7.

### Addendum (2026-12-10, about 22:50 EST): both launcher findings fixed

The coordinator fixed the two findings above in the armed launcher, `~/vla-atlas-data/qr-arm/launch_nights.sh`. It
placed a copy at `scripts/night_launch/launch_nights.sh`, which is committed with this addendum. W3 checked that
the two are identical at 22:46, and that the plist is unchanged and still loaded.

**The pid-reuse finding is fixed.** The "chain already alive" guard now counts the pid in `qr-chain.pid` only if
that process's command line (`ps -o command=`) contains `qr_chain.sh`. A reused pid therefore no longer skips a
night.

- The coordinator checked that the guard ignores an unrelated pid and detects the running night-1 chain (43385).
- W3 ran the guard's line on its own at 22:47:

  | pid tested | result |
  | --- | --- |
  | 43386 and 43385 (night 1's `caffeinate` and its chain) | alive |
  | an unrelated shell | not alive |
  | a pid that does not exist | not alive |
  | an empty pid file | not alive |
  | a missing pid file | not alive |

**The stop-command finding is fixed.** The launcher's header comment now gives the process-group form:
`kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)`.

`bash -n` passes on the launcher. The plist and the guards are otherwise unchanged.

**The evening check stays.** On each night from Dec 11 to Dec 16, after 22:00, someone checks that `qr-chain.log`
has a new header line for that night's window. If it does not, `qr-arm/launch.log` says why, and the night is
launched by hand as in D6. This still covers the one-attempt-per-date risk above.

## D9 (2026-12-13, Sunday morning) — ADOPTED: nights 2 and 3 recorded nothing because launchd's PATH has no `ffmpeg`; the launcher now sets PATH

**Status: ADOPTED on 2026-12-13.** Matías found the cause, fixed the armed launcher and verified the fix. The
coordinator relayed this and asked for the entry. W3 recorded it at about 11:45 EST. The question this raises
about `PREREG.md` section 10's technical-stop rule is not decided here; it is item 1 of D10.

### What happened

- **Both nights started on time** from `com.matias.qr-nights`.
  - `qr-arm/launch.log` shows the launcher firing at 21:58:02 on Fri Dec 11 and 21:58:04 on Sat Dec 12, and
    exec'ing the chain (pids 30531 and 703).
  - `qr-chain.log` has a header line for each window, the set E skip line, and a first start at 22:00:04 and
    22:00:06.
- **Every run crashed.** Each night, all 46 runs not yet complete started in queue order and exited 1 within 1 to
  5 minutes. The queue ran out at 23:34:23 on night 2 and 23:28:03 on night 3; set E was skipped as in D5.
- **The error.** Each of the 46 runs' `sweep.err` holds exactly two tracebacks, one per night, and no other
  exception:

  ```
  atlas/sweep.py, line 241, in run_episode:  write_mp4(frames, ep_dir / "agentview.mp4")
  atlas/sweep.py, line 161, in write_mp4:    proc = subprocess.Popen(
  FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'
  ```

- **The cause.** launchd starts a job with `PATH=/usr/bin:/bin:/usr/sbin:/sbin`. `write_mp4` calls `ffmpeg` by
  name, and `ffmpeg` is installed only in `/opt/homebrew/bin`.
  - Night 1 was launched by hand from a shell whose PATH reached `ffmpeg`, and its runs wrote their videos.
  - D8's end-to-end tests ran the chain dry (`QR_DRY=1`), which never reaches `write_mp4`.
  - The evening check of D8's addendum looks only for the night's header line, and both nights wrote one.
- **No episode was recorded on either night** (the audit below).

### The fix

- **The launcher.** Matías added one line, line 5 of the armed launcher `~/vla-atlas-data/qr-arm/launch_nights.sh`:

  ```
  export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin  # D9: launchd gives a bare PATH; ffmpeg lives in /opt/homebrew/bin
  ```

  The previous version is kept as `launch_nights.sh.bak-d9`.
- **The copy committed with this entry.** W3 copied the armed launcher to `scripts/night_launch/launch_nights.sh`
  at 11:30 and checked three things:
  - the copy is byte-identical to the armed launcher;
  - its diff against the copy committed at `1b891cf` is that one line;
  - the backup is byte-identical to the copy at `1b891cf`.
  `bash -n` passes.
- **The job is unchanged.** The plist is identical to `scripts/night_launch/com.matias.qr-nights.plist`, and
  `com.matias.qr-nights` is loaded. It fires tonight, Sun Dec 13, at 21:58.
- **Matías's verification.** Matías verified `write_mp4` under a one-off launchd job. The coordinator relayed
  this; W3 did not see that job, and no plist of it remains in `~/Library/LaunchAgents`.
- **W3's check, at 11:29, outside launchd.** In the frozen checkout, with `env -i` and only HOME, PATH and
  PYTHONPATH set, W3 called `write_mp4` on 20 blank frames:
  - with launchd's PATH it raises `FileNotFoundError: ... 'ffmpeg'`, the nights' error;
  - with the launcher's new PATH it writes the file (`/opt/homebrew/bin/ffmpeg`, version 8.1.1).
  The checkout is still clean afterwards.
- **What else the new PATH changes.** W3 compared what each name resolves to under the two PATHs.
  - `git` now resolves to `/opt/homebrew/bin/git`, not `/usr/bin/git`. It records the commit and the tree's
    status in `run.json`. The run.json checks below pass across runs that used either.
  - `node` and `npx` become available to `overnight.sh`'s post-processing.
  - `python3` resolves to Homebrew's, but the chain runs the checkout's `.venv/bin/python` only.
  - `sysctl`, `date`, `grep`, `tr`, `sw_vers`, `pgrep`, `caffeinate`, `nice` and `shasum` are unchanged.

### The audit of the crashed runs (no outcome read)

**The looks used:**

- `qr-chain.log`, `qr-arm/launch.log` and `qr-arm/line-counts.txt`;
- `grep -c .` on each `episodes.jsonl`;
- the names, presence and sizes of the files in each run directory;
- the exception lines of `sweep.err`;
- from `sweep.log`, only the wrapper's exit lines (`grep "exited with"`: exit code and episode count). The
  coordinator's brief allowed this; D7 item 3 otherwise keeps `sweep.log` closed;
- the sha256 of each run's `scene/` files;
- `run.json`, through `analyze_quant.check_runs` only, which prints pass or fail and session counts.

No episode record, `meta.json`, `poses.npy`, video, summary, `qr-results/` or `qr-viewer/` was opened.

**One outcome was seen; W3 discloses it here.** To see the traceback's form, W3 printed the last lines of
`qr-camB3-ref`'s `sweep.err`.

- They included the rollout progress bar, which shows a running success rate. W3 therefore saw the outcome of
  that run's crashed, unrecorded first episode on night 3.
- That episode is in the reference arm (fp32), at camera 0° (the stock view), layout 10, seed 40010.
- It is recorded nowhere. The same cell runs again tonight as that run's first episode.
- W3 saw no other outcome and does not report this one.
- **The consequence:** `sweep.err` is not free of outcomes. The look `PREREG.md` section 10 allows there is
  narrowed to exception lines in D10 item 5.

**What the crashes left.** `atlas/sweep.py` writes an episode in this order:

1. `poses.npy`;
2. `agentview.mp4`;
3. `meta.json`;
4. after `run_episode` returns, the episode's line in `episodes.jsonl`.

The crash came at step 2, so neither `meta.json` nor a line was written. The files show exactly that:

- **45 runs:**
  - The runs: `qr-camB2-w8a8`; `qr-camB3-*`; `qr-camB4-*`; `qr-repro-camA-w8a8` and `qr-repro-camA-w4g32a8`;
    `qr-camC1-*` to `qr-camC4-*`; `qr-camD1-*` to `qr-camD4-*`; `qr-lightB1-*`, `qr-lightB2-*` and
    `qr-lightA-*`; `qr-camA-render-w8a8`, `qr-camA-render-w4g32a8` and `qr-camA-fp32lin`.
  - None existed before night 2.
  - Each now holds:
    - a `run.json` with two sessions;
    - a `scene/` export;
    - an empty `episodes.jsonl` (0 lines, 0 bytes);
    - one episode directory, for the run's first cell, holding `poses.npy` only (no `meta.json`, no video);
    - `sweep.log`, and `sweep.err` with the two tracebacks.
- **`qr-camB2-w4g32a8`:**
  - Its `sweep.log` exit lines read 3 (night 1's stop before its deadline, at 07:26:13), then 1 and 1.
  - It has 3 lines in `episodes.jsonl`, 3 complete episode directories (`poses.npy`, video and `meta.json`
    each), and a 4th directory, `camera-0_init06_r0`, with `poses.npy` only.
  - Its `sweep.err` holds the two tracebacks of nights 2 and 3, and none from night 1.
- **In every `qr-*` run** (64 directories), the number of lines equals the number of `meta.json` files and of
  videos. Every other episode directory is one of the 46 above, with no `meta.json`.
  - So no episode record exists without its video and poses.
  - No crash left a partial record.

**What `--resume` does tonight, by the frozen code** (`atlas/sweep.py`, lines 287–360):

- **What counts as done.** An episode is done only if `episodes.jsonl` has a line for it and its `meta.json`
  exists. None of the 46 left-over directories has either, so each cell is run again:
  - `np.save` overwrites the stale `poses.npy`;
  - `ffmpeg -y` writes the video;
  - then `meta.json` and the line are written.
- **The empty `episodes.jsonl`** passes the "keep only done lines" step unchanged.
- **`run.json`.** Its config and arm match the chain's settings; night 3's resume checked them, and the
  mismatch error would have come before the crash. Tonight's session is appended.
- **`scene/`** is not exported again, because `scene.json` exists. Every `qr-*` run's `scene.json` and
  `meshes.bin` have the same sha256 (13 files each), so the crashed sessions' exports equal the clean ones.
- **Tonight, per run:**
  - the 10 complete runs are skipped by the chain's line-count test: `qr-repro-stockA/B` and
    `qr-repro-renderA/B`, `qr-camA-w8a8`, `qr-camA-w4g32a8`, `qr-camB1-ref`, `qr-camB1-w8a8`,
    `qr-camB1-w4g32a8` and `qr-camB2-ref`;
  - `qr-camB2-w4g32a8` resumes at its 4th of 15 episodes (camera 0°, layout 6);
  - each of the 45 runs starts at its first episode.
  This is what `PREREG.md` section 10 says should happen: "Nothing is recorded for the episode, and the next
  night resumes it."
- **Nothing reads the left-over `poses.npy` files.** Every analysis path reaches episodes through
  `episodes.jsonl` records: `analyze_quant.read_episodes`, `repro`, `failure_modes.py` and `summarize.py`. A
  `poses.npy` without a record is never read.

**The `run.json` checks.** W3 ran `analyze_quant.check_runs` on all 52 study runs: block sets A–D, lighting,
`render`, `fp32lin` and the determinism check. It was given the expected arm, the policy for the `render` arms,
and commit `e43ad45`.

- **The result is pass.** Every session is at `e43ad45d25`, none has uncommitted outcome code, and all runs are on
  macOS 27.2.1 with the same machine and versions.
- **Sessions per run:** 45 runs have 2, `qr-camB2-w4g32a8` has 3, and 6 have 1.
- **One record carries over.** `PREREG.md` section 12 notes that "a resumed run keeps its first session's
  record". For the 45 runs, that record is the crashed night-2 session: its `started` reads Dec 11, although
  none of their episodes is recorded before Dec 13. Which night ran what should be taken from `qr-chain.log`,
  not from `started`.

**Cleanup: none needed.** The proposal is to leave everything in place, because resume overwrites each left-over
file before anything could read it. Moving the 46 left-over directories aside before tonight would gain nothing,
since resume would create them again. A run that later leaves the queue (a floor stop, for example) keeps its
left-over directory. That directory is not a record and nothing reads it.

**The chain's own rules did not fire.**

- `qr_chain.sh` has no automatic stop or skip. `qr-skip.txt` is unchanged (sha256 `f522b0f1…`, the 12 set E IDs),
  `qr-rerun.txt` is empty, and there is no `qr-flags/` directory.
- `overnight.sh` wrote only inside the run directories. Its post-processing runs only after a complete run.
- Tonight's queue is therefore unchanged.

**Tonight's dry run.** W3 ran `QR_DRY=1 bash scripts/qr_chain.sh "2026-12-13 22:00" "2026-12-14 07:30"` from
`qr-run-e43ad45` at 11:26. It printed:

- the header line, at `e43ad45` on macOS 27.2.1;
- the set E skip line;
- the 58 queue lines, two of them "only if flagged";
- the 12 set E "skipped" lines and "queue done", with no flag line.

With the line counts above, tonight's chain starts with `qr-camB2-w4g32a8` (resumed), then `qr-camB2-w8a8`,
`qr-camB3-ref`, `qr-camB3-w8a8`, `qr-camB3-w4g32a8`, `qr-camB4-ref`, and so on in queue order.

**But `PREREG.md` section 10's technical-stop rule was triggered as written.** The rule reads: "If the same cell
crashes twice, the run goes into `qr-skip.txt` (amendment)".

- In each of the 45 runs, the first cell crashed on night 2 and again on night 3. So did `qr-camB2-w4g32a8`'s 4th
  cell.
- Read literally, all 46 remaining runs leave the queue.
- The rule acts only through an amendment, and none is made here. D10 item 1 proposes not applying it to these
  crashes.
- That decision is needed before tonight's 22:00, because tonight's chain runs these runs unless `qr-skip.txt`
  changes.

**D7's line counts.**

- **What the counts show.**
  - The `line-counts.txt` entry of Fri Dec 11 21:58 is the count at the end of night 1.
  - The entry of Sat Dec 12 21:58 has the same count for every run that existed on Dec 11, and 0 for each run
    first created on night 2.
  - The counts now, after night 3, are the same again.
  - So nights 2 and 3 added no episode. Both entries are night-1 counts, and so is everything recorded now.
- **The floor-stop runs:**
  - `w8a8`: `qr-camA-w8a8` 60 and `qr-camB1-w8a8` 15; `qr-camB2-w8a8` to `qr-camB4-w8a8` have 0;
  - `w4g32a8`: `qr-camA-w4g32a8` 60, `qr-camB1-w4g32a8` 15 and `qr-camB2-w4g32a8` 3.
- **The timing.** A count run before 22:00 tonight therefore reads exactly night 1's episodes. From tonight these
  runs grow, starting with `qr-camB2-w4g32a8`. A count run later must read only their first lines, in the numbers
  above.

**Unrelated to the crashes, from night 1 and Dec 8.** `overnight.sh`'s post-processing failed after every run
that completed, on night 1 and in the Dec 8 runs:

- `summarize.py`'s pack-scene could not find the node package `meshoptimizer` in the frozen checkout's `viewer/`;
- in some runs `levels_strip.py` then raised an `IndexError`.

It writes only to `qr-results/` and `qr-viewer/`, after the episodes are recorded. It changes no episode and is
not part of the analysis.

## D10 (2026-12-13, Sunday morning) — ADOPTED 2026-12-15: the crashes do not trigger the technical stop; the rest of the planned queue gets six nights, Sun Dec 13 to Fri Dec 18, with Sat Dec 19 in reserve

**Status: ADOPTED by Matías on Tue 2026-12-15 (see D12).** Originally PROPOSED: W3 drafted it at about 11:50 EST, at the coordinator's request. Nothing in it takes effect
until Matías confirms it. Item 1 is needed before tonight's 22:00. Items 2 and 3 are needed before Thu Dec 17
21:58.

**Updated by D11 (Sun Dec 13, 16:45).** An extra window ran by hand on Sun Dec 13 from 16:35 to 21:50. D11 gives
item 2's table again with that window: the nights are the same, Sun Dec 13 to Fri Dec 18, but the margin is
larger. The table in item 2 below is the one without the extra window.

### 1. The technical-stop rule is not applied to the crashes of nights 2 and 3

D9 found that the rule "if the same cell crashes twice, the run goes into `qr-skip.txt`" (`PREREG.md` section 10)
was triggered as written for all 46 runs not yet complete. Applied, it would leave only night 1's runs.

**The proposal.** The rule is not applied to these crashes. Nothing goes into `qr-skip.txt`, and every run
resumes tonight as D9 describes.

**Why:**

- **The crashes are not tied to any cell.** All 46 runs crashed in the same place, the first video write,
  whatever the cell, arm or policy, and after the episode had run. Nothing about the episode itself could
  cause them.
- **The cause is known, fixed and verified (D9).** The fix changes nothing that decides an outcome.
- **The rule's purpose does not fit.** It stops a run from retrying a cell that crashes on its own. Here every
  cell would have crashed.
- **No outcome is involved.** `PREREG.md` section 10 says "nothing is stopped, extended or rerun because of an
  outcome", and this crash happened whatever the outcome was.

**From tonight the rule applies as written,** counting only crashes after the fix. A cell that crashes twice from
Sun Dec 13 on sends its run to `qr-skip.txt` by amendment, and the problem goes to the coordinator.

**If Matías does not decide by 22:00 tonight,** the chain runs these runs, because no amendment changes
`qr-skip.txt`. In effect that would be this proposal, taken without confirmation. To apply the rule instead,
the 46 run IDs go into `qr-skip.txt` by amendment before 21:58.

### 2. The schedule: six more nights, Sun Dec 13 to Fri Dec 18, with Sat Dec 19 in reserve

**The method.** This uses the fill model of D2 and D3:

- the time per episode for each level, from `power.json`, and 9.43 usable hours per 22:00–07:30 window;
- the measured cost per step against fp32: `w8a8` 1.70×, `w4g32a8` 1.71×, `fp32lin` 1.27×, the fine-tuned
  policy 1.07×;
- 15 s to load a run and 30 s to quantise it, paid again when a run is split across nights.

The inputs:

- set E is skipped (D5);
- night 1's work is removed: 10 complete runs and 3 episodes of `qr-camB2-w4g32a8`;
- each night starts at 22:00.

The model is not calibrated on night 1's run times, because those depend on episode outcomes: a failed episode
runs to its step limit.

**What remains:** 46 runs, 1,261 episodes, 55.5 h of modelled work.

| night | how it starts | runs that finish (time into the window) |
| --- | --- | --- |
| Sun Dec 13 | `com.matias.qr-nights`, armed | block sets A and B (5.4 h), the determinism check (5.7 h), then block set C from `qr-camC1-ref` to `qr-camC1-w8a8` (8.1 h) |
| Mon Dec 14 | armed | block set C, through `qr-camC4-ref` (9.2 h) |
| Tue Dec 15 | armed | C complete (`qr-camC4-w8a8`); D through `qr-camD2-w4g32a8` (9.4 h) |
| Wed Dec 16 | armed | D through `qr-camD4-w4g32a8` (8.0 h) |
| Thu Dec 17 | D5's reserve night, now a planned night (item 3) | D complete (`qr-camD4-w8a8`, 0.1 h); lighting complete (9.0 h) |
| Fri Dec 18 | new night (item 3) | the `render` arms (6.2 h) and `fp32lin` (8.5 h): the planned queue is complete at about 06:31 on Sat Dec 19 |
| Sat Dec 19 | reserve, by D5's rule moved on two nights | only if the planned queue is incomplete after the Fri Dec 18 night |

**How much margin there is:**

- **The margin** in the Fri Dec 18 window is 0.91 h.
- **Slower arms.** If the quantised arms run 2.4% slower than measured, the queue spills into the reserve night.
  It still ends in the reserve night up to 23.1% slower.
- **A late start.** If tonight starts 0.5 h late, the margin is 0.54 h; 1 h late leaves 0.01 h.
- **A lost night.** Any further lost night moves everything one night later, into the reserve.
- **The latest finish:** Sat Dec 19 about 06:31 as modelled, and Sun Dec 20 07:30 if the reserve is used.

**The alternative: stop after Thu Dec 17** (D5's reserve, with no new night).

- The primary block sets A–D complete.
- Lighting completes that night only if the arms are no more than 1.2% slower than measured.
- The `render` arms and `fp32lin`, which are descriptive, do not run.

W3 recommends the six-night plan, because it costs one more night and runs the queue as pre-registered.

### 3. The launcher covers Dec 17 and Dec 18; the reserve night is launched by hand

- **What is armed now.** The armed launcher acts only on 2026-12-11 to 2026-12-16, and the plist fires only on those
  dates.
- **The proposal.** Both are extended to Dec 17 and Dec 18.
  - The coordinator makes the change, because W3 schedules nothing.
  - The change is tested with `bash -n`, `plutil -lint` and a reload, and the repo copies are updated.
  - It is recorded as an entry before Thu Dec 17 21:58.
- **The reserve night, Sat Dec 19**, is launched by hand, as D5 had it for Dec 17, and only if the condition holds.
- **D5's check moves with it.** The planned queue (every run outside set E) is incomplete after the Fri Dec 18
  night, by the chain's line-count test or `qr-skip.txt`, and the check is recorded before the reserve night
  starts.

### 4. The evening check also looks at the first run's exit

D8's addendum check, a new header line after 22:00, passed on both failed nights. The proposal adds two checks:

- **By about 22:15:** `qr-chain.log` shows the night's first run started, with no `exit 1` right after it. An
  `exit 1` within minutes of a start means the night stops, and the cause is read from `sweep.err`'s exception
  lines (item 5).
- **Each morning:** `grep -c .` has grown for the runs started that night.

### 5. The look at `sweep.err` is narrowed to exception lines

`sweep.err` holds the rollout progress bar, which prints a running success rate (D9's disclosure). The look
`PREREG.md` section 10 allows there ("a crash shows there as a traceback") is therefore taken only through:

```sh
tr '\r' '\n' < ~/vla-atlas-data/runs/RUN/sweep.err | grep -E '^Traceback|^  File |^[A-Za-z_.]+(Error|Exception)'
```

Nobody prints `sweep.err` with `tail`, `cat`, `less` or an editor.

### What follows from this, and what is unchanged

- **The analysis** runs once, after the last night granted: the Fri Dec 18 night, or Sat Dec 19 if the reserve is
  used.
- **E2 and E3** start after the planned queue: Sat Dec 19 at the earliest, or Sun Dec 20 if the reserve is used.
- **No known bookings collide.** Wed Dec 9 was motion-diffusion's only night. Its launchd job is fixed to that
  date, and no other launchd job or crontab entry is scheduled for Dec 13 to 19.
- **The floor stop (D7).**
  - This plan assumes the full planned queue. If the floor-stop count stops an arm, that arm's runs leave the
    queue, and the plan is redone with fewer nights.
  - On which episodes the count reads, see D9: before 22:00 tonight, all recorded episodes are night 1's; after
    that, only the first lines are.
- **What is unchanged:** the queue and its order, the arms, the 22:00–07:30 windows, set E skipped (D5), the
  frozen checkout and `RUNSHA`, the floor-stop rule, and the technical-stop rule for crashes from tonight on.

## D11 (2026-12-13, Sunday afternoon): an extra window run by hand, Sun Dec 13 16:35 to 21:50, at Matías's request

**Status: done at Matías's request, and recorded after the fact.**

- The window started at 16:35, and W3 recorded this entry at about 16:45 EST. Unlike the rule at the top, the
  entry therefore comes after the run it affects.
- The coordinator relayed the facts. W3 checked them with the allowed looks: `qr-chain.log`, the process table,
  the pid file, `grep -c .`, file presence and the checkout.
- **The label.** JARVIS wrote this window's note into `qr-chain.log` as "D10". D10 in this file is the schedule
  proposal (`f73a6ad`), so this entry is D11. The log line is left as it is.

### What was started

- **The chain.** JARVIS started it by hand at 16:35:02 from the checkout `qr-run-e43ad45`, with
  `bash scripts/qr_chain.sh "2026-12-13 16:35" "2026-12-13 21:50"`.
- **`qr-chain.log`** shows, in order:
  - JARVIS's note at 16:35:02: "D10: early window by Matias's request, 2026-12-13 16:35 -> 2026-12-13 21:50,
    launched by JARVIS by hand with Homebrew PATH";
  - the chain's header at 16:35:03, naming the checkout at `e43ad45`, macOS 27.2.1 and the window;
  - the set E skip line;
  - `qr-camB2-w4g32a8: start` at 16:35:03.
- **The process.** The chain, pid 63926, leads its own process group, and `qr-chain.pid` holds 63926. So the
  stop command `kill -TERM -- -$(cat ~/vla-atlas-data/qr-chain.pid)` works.
  - Every process in the group runs at nice 15: `caffeinate`, `overnight.sh` and the policy process.
  - The policy process's PATH is `/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin`, the same as
    the launcher's since D9.
- **The checkout**, checked at 16:37, is at `e43ad45d2541fab3162e83e5209b3c6e4e2b28bd`, with no change.
- **The first sign that D9's fix works.** By 16:40, `qr-camB2-w4g32a8` had 4 lines in `episodes.jsonl`, up from 3.
  - Its 4 recorded episodes each have `meta.json`, a video and `poses.npy`, and a 5th episode is running.
  - The cell that crashed on nights 2 and 3 is therefore now recorded with its video.
  - Its `sweep.err` still holds only the two tracebacks from those nights.

### The crash-twice rule

This window resumes the 46 runs that crashed on nights 2 and 3. It therefore goes ahead as if the rule "if the
same cell crashes twice, the run goes into `qr-skip.txt`" (`PREREG.md` section 10) were not applied to those
crashes, which is D10 item 1. Matías's explicit decision on that item is still awaited.

### How the window ends, and tonight's launchd night

- **The window's end.** Its stop time is 21:50.
  - The chain starts no run after 21:40.
  - `run_sweep.py` starts no episode after about 21:46, which leaves its 240 s reserve.
  - A quantised episode under a shifted camera can run longer than 240 s, because a failed one takes about 1.7
    times the fp32 run's roughly 170 s. So the last episode may end at about 21:51.
  - The chain then logs the remaining runs as not started and exits. Pid 63926 should be gone by about 21:52.
- **Tonight's night.** The launchd night, 22:00 to 07:30, follows. At 21:58 the launcher checks three things:
  - the date: 2026-12-13 is a planned date;
  - the marker: `qr-arm/night-2026-12-13.launched` does not exist (checked at 16:37);
  - the "chain already alive" guard: it refuses only if the pid in `qr-chain.pid` (63926) is live and its command
    line contains `qr_chain.sh`, so only if this window's chain is still running at 21:58.
- **If the guard refuses.** The launcher logs "chain already alive", touches no marker, and launchd does not try
  again that night. The evening check then applies (D8's addendum, D10 item 4): if `qr-chain.log` has no 21:58
  header for the 22:00 window, the night is launched by hand as in D6.
- **Tonight's line counts.** The counts the launcher writes at 21:58 include the episodes recorded in this
  window.

### D7's night-1 counts: D9's timing note no longer holds

D9 said that a floor-stop count run before 22:00 tonight would read exactly night 1's episodes. From 16:35 today,
the floor-stop runs grow, starting with `qr-camB2-w4g32a8`, which went from 3 lines to 4 by 16:40.

The night-1 counts are therefore only those in `line-counts.txt`, in the entries of Fri Dec 11 21:58 and Sat Dec
12 21:58, which are identical (D9). Any floor-stop count from now on reads only these first lines:

- `w8a8`: `qr-camA-w8a8` 60 and `qr-camB1-w8a8` 15;
- `w4g32a8`: `qr-camA-w4g32a8` 60, `qr-camB1-w4g32a8` 15 and `qr-camB2-w4g32a8` 3.

### D10's schedule with this window

**The method.** This is D10 item 2's fill model, unchanged, with one window added before tonight's:

- the window is 16:35 to 21:50, which is 5.25 h, or 5.18 h usable with the same end-of-window reserve as the
  9.43 h nights;
- every window starts on time;
- the model is not calibrated on run times, for the reason given in D10.

| window | runs that finish (time into the window) |
| --- | --- |
| Sun Dec 13, 16:35–21:50 | `qr-camB2-w4g32a8` to `qr-camB4-w4g32a8`, 7 runs (4.7 h); `qr-camB4-w8a8` starts and runs on into the night |
| Sun Dec 13 night | block sets A and B (0.3 h), the determinism check (0.5 h), then block set C through `qr-camC3-ref` (9.4 h) |
| Mon Dec 14 | C complete (7.1 h); D through `qr-camD1-ref` (8.0 h) |
| Tue Dec 15 | D through `qr-camD3-w8a8` (8.1 h) |
| Wed Dec 16 | D complete (4.3 h); lighting through `qr-lightB2-w8a8` (8.7 h) |
| Thu Dec 17 | lighting complete (3.8 h); `qr-camA-render-w8a8` (7.0 h) |
| Fri Dec 18 | `qr-camA-render-w4g32a8` (1.0 h) and `fp32lin` (3.25 h): the planned queue is complete at about 01:15 on Sat Dec 19 |

**What changes from D10:**

- **The nights are the same**, Sun Dec 13 to Fri Dec 18, with Sat Dec 19 in reserve. D10 item 3, extending the
  launcher to Dec 17 and 18, is still needed.
- **The margin** in the Fri Dec 18 window grows from 0.91 h to 6.18 h.
- **Slower arms.** The queue now spills into the reserve night only if the quantised arms run 13.7% slower than
  measured, up from 2.4%. It still ends in the reserve night up to 34.5% slower.
- **Ending one night earlier**, in the Thu Dec 17 night, would take about 3.2 h more capacity before then.
- **D10's alternative of stopping after Thu Dec 17** now completes block sets A–D, lighting and
  `qr-camA-render-w8a8`. Only `qr-camA-render-w4g32a8` and `fp32lin` would not run.


## D12 (2026-12-15, Tuesday afternoon) — ADOPTED: D10 confirmed; launcher extended to Dec 17–18; code fixes deferred

Matías confirmed on Tue 2026-12-15:

1. **D10 item 1 is adopted.** The PREREG section 10 rule that a cell crashing twice sends its run to `qr-skip.txt`
   does not apply to the night 2–3 crashes. They were environmental (no `ffmpeg` on launchd's PATH, D9), and no
   episode was recorded. The runs resume as the chain has done since D11. `qr-skip.txt` is unchanged.
2. **The D10 schedule is adopted.** Planned nights run through Fri Dec 18 (22:00–07:30). Sat Dec 19 is the reserve
   night, used only under the D5 rule (a planned non-E run still incomplete after the Dec 18 night) and launched
   by hand; E2 and E3 follow after the planned queue.
3. **Launcher extended (12:43–12:50 EST).** In `~/vla-atlas-data/qr-arm/launch_nights.sh` the planned-date guard
   now accepts 2026-12-11 to 2026-12-18 (was 11 to 16); the D9 PATH line is unchanged. The launchd plist
   `com.matias.qr-nights` gains firings at 21:58 on Dec 17 and Dec 18; `AbandonProcessGroup` is kept. The job
   was reloaded during the day with no chain running; `launchctl print` lists Days 11–18 and "abandon process
   group". The date guard accepts Dec 17 and 18 and refuses Dec 19. Backups: `launch_nights.sh.bak-d10`,
   `com.matias.qr-nights.plist.bak-d10` in `~/vla-atlas-data/qr-arm/`. The repo copies in `scripts/night_launch/`
   are identical to the armed files.
4. **Deferred to one small PR after the last night:** `run.json` writing `"shield": null` and `"obstacle": null`
   (so the frozen commit cannot resume runs started by newer code), the stale comment at `atlas/sweep.py:67`, and
   `analyze_quant.py check_runs` not comparing shield, obstacle or factor. None affects the study while every
   study run starts and resumes from `qr-run-e43ad45`.

No outcome was read for this entry. `PREREG.md` and `PREREG_EXTENSION.md` are unchanged from `prereg-v1`.
