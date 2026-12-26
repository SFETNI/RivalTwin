"""Draw the README figures as animated SVG files, from the programs in this repository.

Usage: python -B -m tools.draw_figures EMPTY_FOLDER

The animations use CSS inside the SVG. Without animation, or if the reader
prefers reduced motion, each figure shows its complete final state.
"""

from html import escape
import json
from pathlib import Path
import sys

from rivaltwin import estimate
from rivaltwin.thermal import Model, synthetic

INK, DIM, PALE, CARD, EDGE = "#162c45", "#4a6175", "#dfe7ee", "#ffffff", "#c3d0dc"
TEAL, ORANGE, BLUE, BACK = "#00796e", "#bc480d", "#21578e", "#f6f9fc"
W = 900
STEPS = 28
CHECKS = (("rival_models", "Several rival twins fit the data"), ("surface_limit", "Surface error is within the limit"),
          ("new_programme", "The test is new, not a repeat"), ("beats_copy", "The twin beats replaying old data"),
          ("cooling_may_change", "Uncertain cooling does not break it"))



def appear(steps=STEPS):
    """Classes p0, p1, ... that appear one after another and vanish together. The loop starts in its finished state."""
    css = [".pop{animation-duration:14s;animation-delay:-8s;animation-iteration-count:infinite}"]
    for k in range(steps):
        a = 2 + 1.5 * k
        css.append(f".p{k}{{animation-name:p{k}}}@keyframes p{k}{{0%,{a:g}%{{opacity:0}}{a + 2:g}%,95%{{opacity:1}}98%,100%{{opacity:0}}}}")
    return "\n".join(css)


class Canvas:
    def __init__(self, height, title, text, css=""):
        self.height, self.css = height, css
        self.out = [f"<title>{escape(title)}</title>", f"<desc>{escape(text)}</desc>",
                    f'<rect x="1" y="1" width="{W - 2}" height="{height - 2}" rx="16" fill="{BACK}" stroke="{EDGE}"/>']

    def add(self, text):
        self.out.append(text)

    def text(self, x, y, value, size=18, color=INK, bold=False, anchor="start", extra=""):
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" {extra}>{escape(value)}</text>')

    def box(self, x, y, w, h, fill=CARD, stroke=EDGE, rx=12, extra="", width=1.5):
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>')

    def line(self, d, color=DIM, width=2.5, extra=""):
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {extra}/>')

    def arrow(self, d, color=DIM):
        self.line(d, color, 3, 'class="flow" marker-end="url(#head)"')

    def tick(self, x, y, good, extra=""):
        self.add(f'<g {extra}><circle cx="{x}" cy="{y}" r="14" fill="{TEAL if good else ORANGE}"/>')
        self.line(f"M{x - 6} {y}l4 5l8 -10" if good else f"M{x - 5} {y - 5}l10 10m0 -10l-10 10", "#ffffff", 3)
        self.add("</g>")

    def save(self, path):
        style = f"""
.flow{{stroke-dasharray:7 7;animation:flow 1s linear infinite}}
@keyframes flow{{from{{stroke-dashoffset:14}}to{{stroke-dashoffset:0}}}}
{self.css}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}"""
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.height}" width="{W}" height="{self.height}" role="img" '
                f'font-family="Segoe UI, Helvetica, Arial, sans-serif">\n<style>{style}\n</style>\n<defs><marker id="head" viewBox="0 0 10 10" refX="7" refY="5" '
                f'markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="{DIM}"/></marker></defs>')
        with Path(path).open("x", encoding="utf-8", newline="\n") as dest:
            dest.write("\n".join([head, *self.out, "</svg>", ""]))


def cell(c, x, y, core, name="", scale=1.0):
    """Cross-section of a battery cell, drawn as rings, with a sensor on its surface."""
    c.add(f'<g transform="translate({x} {y}) scale({scale})"><circle r="62" fill="#8fa3b5"/><circle r="55" fill="#f3d9a4"/>')
    c.add(f'<circle r="40" fill="{core}" {name}/>')
    for r in (15, 27, 40, 48):
        c.add(f'<circle r="{r}" fill="none" stroke="#ffffff" stroke-opacity=".55" stroke-width="1.5"/>')
    c.add(f'<path d="M62 0C84 0 74 -34 96 -34" fill="none" stroke="{BLUE}" stroke-width="4"/><rect x="55" y="-9" width="13" height="18" rx="3" fill="{BLUE}"/></g>')


def ambiguity(path):
    """Two twins with one surface curve and two cores, from the exact solver."""
    case = synthetic()["trials"]["unchanged"]
    twins = [Model(**case[k]["model"]) for k in ("lower_core", "higher_core")]
    curves = [[(25, 25)] + [m.step((25, 25), 3, 25, t) for t in range(5, 601, 5)] for m in twins]
    (core_a, surface), (core_b, _) = (q[-1] for q in curves)
    c = Canvas(560, "Two digital twins agree at the surface and disagree about the core",
               f"Both simulated twins reach {surface:.1f} C at the surface. One predicts a core of {core_a:.1f} C, the other {core_b:.1f} C.", """
.draw{stroke-dasharray:1 2;animation:draw 12s ease-out -7s infinite}
@keyframes draw{0%{stroke-dashoffset:1.02}45%,100%{stroke-dashoffset:0}}
.late{animation:late 12s -7s infinite}
@keyframes late{0%,46%{opacity:0}52%,97%{opacity:1}100%{opacity:0}}
.heat{animation:heat 12s ease-out -7s infinite}
@keyframes heat{0%{fill:#fff0c4}45%,100%{fill:var(--hot)}}""")
    c.text(34, 48, "One sensor. Two twins. Two different answers.", 30, INK, True)
    c.text(34, 80, "Both simulated twins match the surface sensor exactly. Is the core below 45 °C?", 19, DIM)
    left, right, low, high = 82, 505, 470, 130
    x, y = (lambda t: left + (right - left) * t / 600), (lambda v: low - (low - high) * (v - 25) / 25)
    for v in range(25, 51, 5):
        c.line(f"M{left} {y(v):.1f}H{right}", ORANGE if v == 45 else PALE, 2 if v == 45 else 1.2, 'stroke-dasharray="8 6"' if v == 45 else "")
        c.text(left - 12, y(v) + 6, f"{v}", 17, DIM, anchor="end")
    c.text(left, 116, "Temperature (°C)", 17, DIM)
    c.text(left + 8, y(45) - 9, "Example limit, 45 °C", 17, ORANGE)
    for t in range(0, 601, 200):
        c.text(x(t), low + 26, f"{t}", 17, DIM, anchor="middle")
    c.text((left + right) / 2, low + 52, "Time (s)", 17, DIM, anchor="middle")
    for k, color, curve in ((0, ORANGE, curves[1]), (0, TEAL, curves[0]), (1, BLUE, curves[0])):
        c.line("M" + "L".join(f"{x(5 * i):.1f} {y(p[k]):.1f}" for i, p in enumerate(curve)), color, 4, 'pathLength="1" class="draw"')
        c.add(f'<circle cx="{x(600):.1f}" cy="{y(curve[-1][k]):.1f}" r="6" fill="{color}" class="late"/>')
    c.text(right + 14, y(core_b) + 6, "Core B", 18, ORANGE, True, extra='class="late"')
    c.text(right + 14, y(core_a) + 1, "Core A", 18, TEAL, True, extra='class="late"')
    c.text(right + 14, y(surface) + 13, "Surface", 18, BLUE, True, extra='class="late"')
    c.text(right + 14, y(surface) + 34, "A and B", 17, BLUE, extra='class="late"')
    for top, name, core, color, fill, word in ((112, "Twin A", core_a, TEAL, "#f0a24a", "Below the limit"), (322, "Twin B", core_b, ORANGE, "#d9480f", "Above the limit")):
        c.box(612, top, 256, 194)
        cell(c, 664, top + 76, fill, f'class="heat" style="--hot:{fill}"', 0.72)
        c.text(738, top + 40, name, 21, color, True)
        c.text(738, top + 72, f"core {core:.1f} °C", 18)
        c.text(738, top + 98, f"surface {surface:.1f} °C", 18, BLUE)
        c.add('<g class="late">')
        c.box(628, top + 138, 224, 40, color, color, 8)
        c.text(740, top + 165, word, 19, "#ffffff", True, "middle")
        c.add("</g>")
    c.save(path)


def workflow(path):
    c = Canvas(700, "How RivalTwin works, from the test bench to the decision",
               "Measure, fit many twins, estimate the hidden peak and question the claim. If every check passes there is a verdict, otherwise the test is improved.", """
.step{animation:step 10s infinite}
@keyframes step{0%,3%{stroke:#c3d0dc;stroke-width:1.5}6%,20%{stroke:#21578e;stroke-width:4}26%,100%{stroke:#c3d0dc;stroke-width:1.5}}
.spin{animation:spin 2.5s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}""")
    c.text(34, 48, "From the test bench to a claim you can defend", 30, INK, True)
    wide, tall = 400, 180
    for k, (x, y, name, a, b) in enumerate((
            (34, 76, "1  Measure", "Record current and", "surface temperature."), (466, 76, "2  Fit many twins", "Keep every model that", "explains the sensor."),
            (466, 296, "3  Estimate the core", "Give a range for the hidden", "peak, not one number."), (34, 296, "4  Question the claim", "Five checks look for reasons", "not to trust the range."))):
        c.box(x, y, wide, tall, extra=f'class="step" style="animation-delay:{2.2 * k}s"')
        c.text(x + 20, y + 36, name, 23, BLUE, True)
        c.text(x + 20, y + 146, a, 18, DIM)
        c.text(x + 20, y + 168, b, 18, DIM)
    cell(c, 278, 178, "#e8590c", scale=0.68)
    c.add('<g transform="translate(388 178)"><circle r="31" fill="#eef3f7" stroke="#c3d0dc"/><g class="spin">')
    for k in range(3):
        c.add(f'<ellipse cx="0" cy="-15" rx="7" ry="13" fill="{DIM}" transform="rotate({120 * k})"/>')
    c.add("</g></g>")
    for k, color in enumerate((ORANGE, "#d08a3c", TEAL, "#5b9bd5")):
        c.line(f"M680 210C715 {206 - 6 * k} 730 {150 - 13 * k + 26} 838 {190 - 22 * k}", color, 3)
    c.line("M680 210C712 200 745 178 838 168", BLUE, 4, 'stroke-dasharray="2 8"')
    c.line("M560 386H840", PALE, 10)
    c.line("M650 386H760", TEAL, 10)
    c.text(705, 368, "95 % range", 18, TEAL, True, "middle")
    for k in range(5):
        c.tick(228 + 42 * k, 386, k != 3)
    c.arrow("M436 166H460")
    c.arrow("M666 258V290")
    c.arrow("M464 386H440")
    c.arrow("M234 478V520")
    c.box(74, 526, 320, 50, INK, INK, 25)
    c.text(234, 558, "Did every check pass?", 21, "#ffffff", True, "middle")
    c.arrow("M396 551H460")
    c.text(426, 538, "Yes", 18, TEAL, True, "middle")
    c.box(466, 508, 400, 84, "#e3f3f0", TEAL)
    c.text(486, 543, "Verdict for your limit", 21, TEAL, True)
    c.text(486, 572, "Safe, exceeds it, or ambiguous", 18)
    c.arrow("M234 578V608")
    c.text(248, 599, "No", 18, ORANGE, True)
    c.box(74, 614, 792, 62, "#fdeee5", ORANGE)
    c.text(94, 652, "No verdict.", 21, ORANGE, True)
    c.text(212, 652, "The report names the failed check. Improve the test and repeat.", 18)
    c.arrow("M72 645H16V166H30")
    c.save(path)


def checks(path, cases):
    c = Canvas(560, "The same twin gets a verdict on a new test and none on a repeated test", "Result of the built-in demo. All five checks pass for the new test. The repeated test fails the check for novelty.",
               appear())
    c.text(34, 48, "A good fit is not enough for a verdict", 30, INK, True)
    c.text(34, 80, "Built-in demo. Same simulated cell, same twins, two different tests.", 19, DIM)
    columns = [("New test", cases["new programme"], 560), ("Repeated test", cases["repeat of an earlier programme"], 764)]
    c.box(34, 100, 832, 432)
    for name, r, x in columns:
        c.text(x, 136, name, 21, INK, True, "middle")
    for k, (key, text) in enumerate(CHECKS):
        y = 172 + 46 * k
        c.line(f"M54 {y - 24}H846", PALE, 1.2)
        c.text(54, y + 6, text, 19)
        for j, (_, r, x) in enumerate(columns):
            c.tick(x, y, r["checks"][key]["status"] == "pass", f'class="pop p{4 * k + 2 * j}"')
    y = 402
    c.line(f"M54 {y - 24}H846", PALE, 1.2)
    c.text(54, y + 6, "Range for the core peak (°C)", 19)
    for _, r, x in columns:
        a, b = r["estimate"]["peak_range_c"]
        c.text(x, y + 6, f"{a:.1f} to {b:.1f}", 19, INK, True, "middle")
    c.line(f"M54 {y + 24}H846", PALE, 1.2)
    c.text(54, 482, "Is the core below 40 °C?", 21, INK, True)
    for (_, r, x), w in zip(columns, (188, 188)):
        good = r["claim"] == "SUPPORTED"
        c.add('<g class="pop p23">')
        c.box(x - w / 2, 452, w, 48, TEAL if good else ORANGE, "none", 10)
        c.text(x, 483, "Safe" if good else "No verdict", 21, "#ffffff", True, "middle")
        c.add("</g>")
    c.save(path)


def evidence(path, data):
    c = Canvas(640, "Rehearsal on simulated cells, before and after the correction", "Each vertical bar is the 95 percent range for one simulated cell, relative to its true core peak.",
               appear())
    c.text(34, 48, "We tested the tool on itself, and it was too sure", 30, INK, True)
    c.text(34, 80, "Each bar is the predicted range for one simulated cell. The line at 0 is the true core peak.", 19, DIM)
    for n, (key, name, note) in enumerate((("first", "Before the correction", "Narrow ranges, often wrong"), ("corrected", "After the correction", "Honest ranges, but wide"))):
        left, rows = 34 + 422 * n, sorted(([lo - t, hi - t] for t, lo, hi in data[key]), key=sum)
        held, mid = sum(a <= 0 <= b for a, b in rows), sorted(b - a for a, b in rows)[len(rows) // 2 - 1:len(rows) // 2 + 1]
        c.box(left, 100, 410, 512)
        c.text(left + 20, 136, name, 22, INK, True)
        c.text(left + 20, 163, note, 18, DIM)
        y = lambda v: 392 - 14.5 * v
        for v in (-5, 0, 5, 10):
            c.line(f"M{left + 56} {y(v):.1f}H{left + 394}", INK if v == 0 else PALE, 2 if v == 0 else 1.2)
            c.text(left + 47, y(v) + 6, f"{v:+d}" if v else "0", 17, DIM, anchor="end")
        c.text(left + 20, 192, "Error (°C)", 17, DIM)
        for k, (a, b) in enumerate(rows):
            x, ok = left + 64 + 4.55 * k, a <= 0 <= b
            wait = f'class="pop p{k * (STEPS // 2) // len(rows) + n * STEPS // 2}"'
            c.line(f"M{x:.1f} {y(a):.1f}V{y(b):.1f}", TEAL if ok else ORANGE, 3, wait + ("" if ok else ' stroke-dasharray="1 4.2"'))
        c.text(left + 20, 522, f"{held} of {len(rows)}", 34, TEAL if held / len(rows) > 0.85 else ORANGE, True)
        c.text(left + 162, 520, "ranges hold the truth", 19)
        c.text(left + 20, 554, f"Typical width {sum(mid) / 2:.1f} °C", 19)
        c.line(f"M{left + 24} 584H{left + 44}", TEAL, 5)
        c.text(left + 54, 590, "holds the truth", 17, DIM)
        c.line(f"M{left + 200} 584H{left + 222}", ORANGE, 5, 'stroke-dasharray="1 7"')
        c.text(left + 234, 590, "misses it", 17, DIM)
    c.save(path)


def next_step(path):
    rows = (("Too few rivals fit, or the", "search limits set the range", "Search wider. Measure the heat", "or the heat capacity separately."),
            ("Surface error is too large", "", "Check the sensor, or add the", "missing physics to the twin."),
            ("The test repeats old data", "", "Run current steps that the twin", "has never seen."),
            ("Old data predict it as well", "", "Choose a test that behaves", "differently from earlier ones."),
            ("Cooling is too uncertain", "", "Record a longer start phase, or", "measure the cooling directly."),
            ("The range is too wide to use", "", "Put a core sensor in one", "sample cell."))
    c = Canvas(700, "What to do when there is no useful answer", "Six possible outcomes, each with a suggested next step in the lab.")
    c.text(34, 48, "No clear answer? Pick the next test accordingly", 30, INK, True)
    c.text(34, 88, "What the report says", 19, DIM)
    c.text(490, 88, "What you can do in the lab", 19, DIM)
    for k, (a, b, one, two) in enumerate(rows):
        y = 104 + 96 * k
        c.box(34, y, 380, 80, "#fdeee5", ORANGE)
        c.text(54, y + (35 if b else 47), a, 20, INK, True)
        if b:
            c.text(54, y + 60, b, 20, INK, True)
        c.arrow(f"M416 {y + 40}H484")
        c.box(490, y, 376, 80, "#e3f3f0", TEAL)
        c.text(510, y + 35, one, 19)
        c.text(510, y + 60, two, 19)
    c.save(path)


def main(folder):
    folder = Path(folder)
    if any(folder.glob("*.svg")):
        raise SystemExit("The folder already holds SVG files")
    folder.mkdir(parents=True, exist_ok=True)
    data = json.loads((Path(__file__).parent.parent / "examples" / "rehearsal-results.json").read_text(encoding="utf-8"))
    ambiguity(folder / "same-surface.svg")
    workflow(folder / "workflow.svg")
    checks(folder / "checks.svg", estimate.demo()["cases"])
    evidence(folder / "rehearsal.svg", data)
    next_step(folder / "next-step.svg")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B -m tools.draw_figures EMPTY_FOLDER")
    main(sys.argv[1])
