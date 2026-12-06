"""Build docs/findings.html, a one-page summary of the atlas, from results/*/analysis.json.

  python scripts/findings_page.py

Static and self-contained (inline SVG, no scripts), so it works on GitHub Pages or as a file.
"""
import html
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"


def load(run):
    return json.loads((R / run / "analysis.json").read_text())


def chart(levels, title, highlight=None, w=640, row=34):
    """Horizontal dot-and-whisker chart: success rate with its 95% Wilson interval, one row per level."""
    left, right, top = 150, 24, 30
    h = top + row * len(levels) + 34
    x = lambda v: left + v * (w - left - right)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    for t in range(0, 101, 25):
        out.append(f'<line class="grid" x1="{x(t/100):.1f}" x2="{x(t/100):.1f}" y1="{top-8}" y2="{h-30}"/>'
                   f'<text class="tick" x="{x(t/100):.1f}" y="{h-12}" text-anchor="middle">{t}%</text>')
    for i, L in enumerate(levels):
        y = top + row * i + row / 2
        cls = "dot hi" if highlight and highlight(L) else "dot"
        lo, hi = L["ci95"]
        out.append(f'<text class="lab" x="{left-12}" y="{y+4:.1f}" text-anchor="end">{html.escape(L["label"])}</text>'
                   f'<line class="ci" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<circle class="{cls}" cx="{x(L["rate"]):.1f}" cy="{y:.1f}" r="6">'
                   f'<title>{html.escape(L["label"])}: {L["successes"]}/{L["n"]} = {100*L["rate"]:.0f}% '
                   f'(95% Wilson {100*lo:.0f}–{100*hi:.0f}%)</title></circle>'
                   f'<text class="val" x="{x(hi)+8:.1f}" y="{y+4:.1f}">{L["successes"]}/{L["n"]}</text>')
    out.append("</svg>")
    return f'<figure><figcaption>{html.escape(title)}</figcaption>{"".join(out)}</figure>'


def p(v):
    return f"{v:.2g}" if v >= 0.01 else f"{v:.3f}"


def main():
    col, green, l4, l20, cam = (load(r) for r in ("colour2-9x20x3", "colour-green-6seeds", "lighting2-5x4x8",
                                                    "lighting3-3x20x3", "camera1-5x20x2"))
    fresh = load("colour3-green-3x20x3")
    g = {r["b"]: r for r in col["vs_stock"]}["green"]
    gf = {r["b"]: r for r in fresh["vs_stock"]}["green"]
    camv = {r["b"]: r for r in cam["vs_stock"]}
    l20v = {r["b"]: r for r in l20["vs_stock"]}
    pooled = col["pooled"]
    unsaid = [L for L in col["levels"] if "said" not in L["label"]]
    said = [col["levels"][0]] + [L for L in col["levels"] if "said" in L["label"]]
    total = sum(load(r)["episodes"] for r in ("colour1-5x4", "colour2-9x20x3", "colour3-green-3x20x3",
                                              "lighting2-5x4x8", "lighting3-3x20x3", "camera1-5x20x2"))
    body = f"""
<header>
  <p class="kicker">vla-atlas · findings, December 2026</p>
  <h1>Where does a robot policy break?</h1>
  <p class="lede">An atlas of one vision-language-action policy under controlled changes to its scene.
  {total} simulated episodes, four factors, one clear effect: <b>move the camera and success falls by half.</b></p>
</header>

<section>
  <h2>What the atlas is</h2>
  <p>A policy that scores well on a benchmark is tested on the scenes the benchmark ships. The atlas asks what
  happens when one thing about the scene changes and nothing else does: the lighting, the colour of the object,
  the words of the instruction, the camera. Each change is a <em>factor</em>; each setting of it a <em>level</em>.
  Every level replays exactly the same starts and random seeds as the stock scene, so any difference is the
  factor's doing, and outcomes can be compared start by start.</p>
  <dl class="setup">
    <dt>Policy</dt><dd>SmolVLA (LIBERO fine-tune) via lerobot 0.7.0, on Apple MPS</dd>
    <dt>Task</dt><dd>LIBERO-Spatial task 0: “pick up the black bowl between the plate and the ramekin and place it on the plate”</dd>
    <dt>Simulator</dt><dd>MuJoCo 3.8.1 / robosuite, 280-step limit</dd>
    <dt>Design</dt><dd>Each level runs the same (layout, seed) pairs: 20 layouts × 2–3 seeds in the main runs</dd>
    <dt>Statistics</dt><dd>Wilson 95% intervals per level; differences tested by sign-flip permutation over layouts
    (layouts, not episodes, are the independent unit), Holm-corrected; trend test over ordered levels</dd>
  </dl>
</section>

<section>
  <h2>1 · Camera pose: the first real effect</h2>
  <p>The policy's camera orbits the table about the point it looks at; nothing in the scene moves. Five degrees is
  harmless. Beyond ten, success falls steadily, from {100*cam['levels'][0]['rate']:.0f}% to
  {100*cam['levels'][-1]['rate']:.0f}% at 30°.</p>
  {chart(cam['levels'], 'Success by camera rotation (40 paired episodes per level)', lambda L: L['label'] != '0°')}
  <p class="stat">Trend over the five angles: {cam['trend']['states_falling']} of 20 layouts fall,
  {cam['trend']['states_rising']} rise, permutation p = {p(cam['trend']['p_perm_states'])}.
  30° against stock: {100*camv['30°']['diff']:+.0f} points, p = {p(camv['30°']['p_perm_states'])}
  (Holm {p(camv['30°']['p_holm'])}).</p>
  <p class="caveat"><b>Pending confirmation.</b> The trend test was chosen after the data were seen, and no single
  angle survives correction on its own. A confirmation run on fresh seeds, rotating both ways, is scheduled.</p>
</section>

<section>
  <h2>2 · Object colour: no effect</h2>
  <p>The target bowl was repainted red, green, blue or yellow. Only green looked worse:
  {100*g['diff']:+.0f} points (p = {p(g['p_perm_states'])}, Holm {p(g['p_holm'])}). On three fresh seeds it was
  {100*gf['diff']:+.0f} points. A drop that all but vanishes on fresh seeds was mostly noise.</p>
  {chart(unsaid, 'Success by bowl colour, instruction unchanged (60 paired episodes per level)')}
</section>

<section>
  <h2>3 · Wording: naming the colour changes nothing</h2>
  <p>Does it help to say “pick up the <em>green</em> bowl” when the bowl is green? Pooled over four colours,
  saying the colour moved success by {100*pooled['unsaid_vs_said']['diff']:+.0f} points
  (p = {p(pooled['unsaid_vs_said']['p_perm_states'])}). The policy is not reading the colour word.</p>
  {chart(said, 'Success with the colour named in the instruction (60 paired episodes per level)')}
</section>

<section>
  <h2>4 · Lighting: an early effect that vanished</h2>
  <div>
    {chart(l4['levels'], 'First run: 4 layouts × 8 seeds')}
    {chart(l20['levels'], 'Replication: 20 layouts × 3 seeds')}
  </div>
  <p>On four layouts, dimmer looked steadily better (72% at 0.15× light against 44% at stock). On twenty layouts dim
  and stock are equal ({100*l20v['0.15x']['diff']:+.0f} points), and bright light costs
  {100*-l20v['1.6x']['diff']:.0f} points (p = {p(l20v['1.6x']['p_perm_states'])}, not significant).</p>
</section>

<section class="lessons">
  <h2>What I learned</h2>
  <ol>
    <li><b>Seeds are not layouts.</b> Eight seeds on four layouts are not 32 independent trials: some layouts
    nearly always succeed and some nearly always fail. Both early effects, dim lighting and green, came from too few
    layouts and disappeared with twenty.</li>
    <li><b>Test at the level of the layout.</b> A test treating every episode as independent called the four-layout
    lighting trend significant (p ≈ 0); the layout-level permutation test gives 0.125, its floor with four layouts.</li>
    <li><b>Replicate before believing.</b> The camera effect is the largest and most consistent seen, and it is
    still waiting for a run on seeds that did not choose the test.</li>
    <li><b>Determinism is a feature.</b> Stock episodes reproduce bit-for-bit across runs, so every run carries
    a free check on the harness.</li>
  </ol>
</section>

<section>
  <h2>Next</h2>
  <ul>
    <li>Confirm the camera effect on fresh seeds, rotating both left and right.</li>
    <li>Camera height and distance; distractor objects; table and floor textures.</li>
    <li>More tasks and a second policy, to see whether the map is the policy's or the task's.</li>
  </ul>
</section>
<footer>Numbers are generated from <code>results/*/analysis.json</code> by <code>scripts/findings_page.py</code>.</footer>
"""
    css = """
:root{--bg:#fbfaf7;--fg:#1d1d1f;--mute:#6b6b70;--line:#e4e2dc;--dot:#5b6b7a;--hi:#c2410c;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececee;--mute:#9a9aa2;--line:#2c2c31;--dot:#9fb0c0;--hi:#fb923c;--card:#1c1c20}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.6 ui-sans-serif,-apple-system,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:56px 24px 80px}
.kicker{color:var(--mute);font-size:13px;letter-spacing:.08em;text-transform:uppercase;margin:0}
h1{font:600 44px/1.1 ui-serif,Georgia,serif;margin:10px 0 16px;letter-spacing:-.01em}
.lede{font-size:20px;color:var(--mute)}.lede b{color:var(--fg)}
h2{font:600 24px/1.25 ui-serif,Georgia,serif;margin:56px 0 12px}
section{border-top:1px solid var(--line);padding-top:4px}
.setup{display:grid;grid-template-columns:110px 1fr;gap:6px 16px;font-size:15px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.setup dt{color:var(--mute)}.setup dd{margin:0}
figure{margin:20px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 10px 4px}
figcaption{font-size:14px;color:var(--mute);padding:0 8px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--line)}.tick,.val{fill:var(--mute);font-size:12px}.lab{fill:var(--fg);font-size:14px}
.ci{stroke:var(--dot);stroke-width:2.5;stroke-linecap:round;opacity:.45}.dot{fill:var(--dot)}.dot.hi{fill:var(--hi)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.two figure{margin:12px 0}
@media (max-width:640px){.two{grid-template-columns:1fr}h1{font-size:34px}}
.stat{font-size:15px;color:var(--mute)}
.caveat{border-left:3px solid var(--hi);padding:4px 0 4px 14px;font-size:15px}
.lessons li{margin-bottom:10px}
footer{margin-top:64px;color:var(--mute);font-size:13px}code{font-size:.9em}
"""
    page = (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>vla-atlas: where does a robot policy break?</title><style>{css}</style></head>'
            f'<body><main>{body}</main></body></html>\n')
    out = REPO / "docs" / "findings.html"
    out.write_text(page)
    print(out, len(page), "bytes")


if __name__ == "__main__":
    main()
