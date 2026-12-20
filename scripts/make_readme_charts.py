"""Draw the README's diagrams (SVG) from results/, and write the numbers they use to results/readme_numbers.json.

  python -I scripts/make_readme_charts.py
"""
import json
import sys
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import print_tables  # noqa: E402

IMG = ROOT / "docs" / "img"
BG, CARD, LINE, INK, DIM, BLUE, GREY = "#0d1117", "#161b22", "#30363d", "#f0f3f6", "#9aa4af", "#3987e5", "#6e7681"
NAME = ["Waiting", "Hooking up", "Lifting", "Positioning", "Hook returning"]
COL = ["#8b949e", "#d28e05", "#338ced", "#e24d8b", "#00a888"]     # the dashboard's step colours


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.o = w, h, [f'<title>{escape(title)}</title>', f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>']

    def box(self, x, y, w, h, fill, rx=10, stroke=None):
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"' + (f' stroke="{stroke}"' if stroke else "") + "/>")

    def text(self, x, y, s, size=18, fill=INK, bold=False, anchor="start"):
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"' + (' font-weight="700"' if bold else "") + f">{escape(s)}</text>")

    def arrow(self, x0, x1, y):
        self.o.append(f'<path d="M{x0} {y}H{x1 - 9}" stroke="{DIM}" stroke-width="2.5"/><path d="M{x1 - 11} {y - 7}L{x1} {y}L{x1 - 11} {y + 7}Z" fill="{DIM}"/>')

    def save(self, name):
        (IMG / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                                'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">' + "\n".join(self.o) + "</svg>\n")


def steps():
    s = Svg(1200, 330, "The five steps of a lift: waiting, hooking up, lifting, positioning, hook returning")
    note = [("The hook hangs empty,", "nobody is attaching"), ("Workers attach the", "module to the hook"), ("The crane carries it", "to its place"),
            ("Workers guide it into", "its exact final place"), ("The empty hook", "comes back")]
    w, g = 216, 15
    for k in range(5):
        x = 30 + k * (w + g)
        s.box(x, 24, w, 282, CARD, 12, LINE)
        s.box(x, 24, w, 40, COL[k], 8)
        s.text(x + 14, 51, f"{k + 1}  {NAME[k]}", 19, "#10151c", True)
        s.box(x + 14, 222, w - 28, 2, GREY, 1)                                  # ground
        s.box(x + 18, 204, 78, 8, GREY, 2), s.box(x + 18, 190, 14, 14, GREY, 2)  # truck
        s.o += [f'<circle cx="{x + c}" cy="216" r="6" fill="{GREY}"/>' for c in (32, 82)]
        s.box(x + 130, 188, 66, 34, GREY, 2)                                     # what is already built
        mx, my = [(36, 170), (36, 170), (80, 120), (132, 152), (132, 154)][k]    # the module
        hx, hy = [(110, 104), (64, 140), (108, 92), (160, 122), (96, 104)][k]    # the hook
        s.o.append(f'<path d="M{x + hx} 64V{hy}" stroke="{INK}" stroke-width="2"/>')
        if k in (1, 2, 3):
            s.o.append(f'<path d="M{x + mx + 3} {my}L{x + hx} {hy}L{x + mx + 53} {my}" fill="none" stroke="{INK}" stroke-width="2"/>')
        s.o.append(f'<circle cx="{x + hx}" cy="{hy}" r="5" fill="{INK}"/>')
        s.box(x + mx, my, 56, 34, COL[2] if k == 2 else "#c9d1d9", 3)
        for px, py in {1: [(42, 170), (86, 170)], 3: [(124, 222), (202, 222)]}.get(k, []):   # workers
            s.o.append(f'<circle cx="{x + px}" cy="{py - 19}" r="4.5" fill="#f2cc60"/><path d="M{x + px} {py - 13}V{py}" stroke="#f2cc60" stroke-width="5"/>')
        if k in (2, 4):
            a, b = (150, 186) if k == 2 else (84, 48)
            t = 9 if k == 2 else -9
            s.o.append(f'<path d="M{x + a} 104H{x + b}M{x + b - t} 97L{x + b} 104L{x + b - t} 111" fill="none" stroke="{COL[k]}" stroke-width="3"/>')
        for i, line in enumerate(note[k]):
            s.text(x + 14, 256 + i * 25, line, 18, DIM)
    s.save("five_steps.svg")


def how():
    s = Svg(1200, 238, "How it works: camera pictures, Claude finds each lift, Claude zooms in, code writes the lift log")
    cards = [("1", "Site camera", ["One fixed camera,", "one picture a second"]),
             ("2", "Find each lift", ["Claude skims the day and", "marks start and end"]),
             ("3", "Zoom in", ["Claude picks where to look", "in full-quality crops"]),
             ("4", "Write the log", ["Code checks for gaps and", "saves one record per lift"])]
    w, g = 252, 44
    for k, (n, head, lines) in enumerate(cards):
        x = 30 + k * (w + g)
        s.box(x, 34, w, 170, CARD, 12, LINE)
        s.box(x + 20, 54, 34, 34, BLUE, 17)
        s.text(x + 37, 78, n, 20, INK, True, "middle")
        s.text(x + 66, 79, head, 22, INK, True)
        for i, t in enumerate(lines):
            s.text(x + 20, 128 + i * 27, t, 18, DIM)
        if k < 3:
            s.arrow(x + w + 6, x + w + g - 6, 119)
    s.save("how_it_works.svg")


def flow(s, y, cards, x0, w, g, h=84):
    for k, (head, line) in enumerate(cards):
        x = x0 + k * (w + g)
        s.box(x, y, w, h, "#1f2630", 9, LINE)
        s.text(x + w / 2, y + 36, head, 17, INK, True, "middle")
        s.text(x + w / 2, y + 60, line, 15, DIM, False, "middle")
        if k < len(cards) - 1:
            s.arrow(x + w + 3, x + w + g - 3, y + h / 2)


def designs():
    s = Svg(1200, 560, "Three designs: a trained pipeline, a sequence model and a Claude reader")
    rows = [("A  Trained pipeline", "Find objects, then reason with rules", COL[1],
             [("RF-DETR Nano", "crane, module boxes"), ("Tracker", "which module moves"), ("Decision tree", "boxes to a step"), ("Viterbi", "steps in legal order"), ("Lift log", "one record per lift")]),
            ("B  Sequence model", "Learn the steps from labelled time", COL[4],
             [("DINOv2 + motion", "features per second"), ("PCA", "fewer numbers"), ("Temporal CNN", "minutes of context"), ("Viterbi", "steps in legal order"), ("Lift log", "one record per lift")]),
            ("C  Claude reader", "Look, decide where to look closer, check", COL[2],
             [("Contact sheets", "skim the recording"), ("Find lifts", "start and end"), ("Sharp crops", "Claude picks the zoom"), ("Code checks", "no gaps or overlaps"), ("Lift log", "one record per lift")])]
    for i, (name, idea, col, cards) in enumerate(rows):
        y = 22 + i * 178
        s.box(22, y, 1156, 160, CARD, 12, LINE), s.box(22, y, 6, 160, col, 3)
        s.text(46, y + 34, name, 20, INK, True), s.text(260, y + 34, idea, 17, DIM)
        flow(s, y + 56, cards, 46, 196, 32)
    s.save("designs.svg")


def target():
    s = Svg(1200, 300, "Proposed design for a live site: a small model on an edge device, Claude for the key moments, a person to check")
    s.text(30, 44, "The design I would build next", 22, INK, True), s.text(350, 44, "Proposed. None of this has run on a site.", 17, "#f2cc60")
    s.box(22, 66, 566, 150, CARD, 12, LINE), s.box(612, 66, 566, 150, CARD, 12, LINE)
    s.text(44, 94, "On the site", 16, DIM, True), s.text(634, 94, "In the cloud", 16, DIM, True)
    flow(s, 110, [("Camera", "1 picture a second"), ("RF-DETR on edge", "is a lift happening?"), ("Local store", "survives lost network")], 44, 152, 33)
    flow(s, 110, [("Claude reader", "key moments only"), ("Checks", "gaps, odd lengths"), ("Dashboard", "lifts and minutes")], 634, 152, 33)
    s.arrow(570, 632, 152)
    s.text(44, 250, "Back to the model:", 17, INK, True), s.text(204, 250, "a person checks one hour a week. Mistakes become new labels for the edge model.", 17, DIM)
    s.text(44, 278, "If the network fails:", 17, INK, True), s.text(212, 278, "pictures wait on the device, and the log catches up later.", 17, DIM)
    s.save("target_design.svg")


def engineering(d):
    """Measured figures used in docs/ENGINEERING.md, each with where it was measured, and the arithmetic on them."""
    hours, b_hours = d["all_eight"]["seconds"] / 3600, (10039 + 8110) / 3600
    readers = {"A1": (235267, 198875), "A2": (316572, 1013015), "B1 B2": (322925, 661006), "C2": (262292, 542066), "C1 D1 E1": (345668, 809018)}
    tok, ms = sum(v[0] for v in readers.values()), [v[1] for v in readers.values()]
    out = {"what": "measured figures for docs/ENGINEERING.md, with their source; made by scripts/make_readme_charts.py",
           "detector_pictures_per_s": {"value": 9, "source": "docs/STATUS.md 00:56, whole detection job on an Apple laptop GPU"},
           "detector_training_min": {"value": 55.3, "source": "docs/STATUS.md 00:56"}, "detector_training_images": 1765, "detector_input_px": 384,
           "live_delay_s": {"value": 30, "source": "docs/WALKTHROUGH.md, offline vs live"},
           "minutes_of_detector_per_camera_hour": 3600 / 9 / 60,
           "site_B_reader": {"minutes": 28, "hours_of_video": b_hours, "minutes_per_camera_hour": 28 / b_hours, "source": "docs/PICTURE_READING.md, final exam: site B: 03:46 to 04:14, one reader at a time"},
           "sharp_reading": {"tokens_and_ms_per_reader": readers, "readers": len(readers), "tokens": tok, "tokens_millions": tok / 1e6, "hours_of_video": hours,
                             "tokens_per_camera_hour": tok / hours, "thousand_tokens_per_camera_hour": tok / hours / 1e3, "slowest_reader_min": max(ms) / 6e4, "all_readers_min": sum(ms) / 6e4,
                             "source": "usage reported for each reader agent, 20 Dec; context size, repeated reads of it not counted"},
           "gpt_C1": {"million_tokens_per_hour": 1.35, "source": "docs/PICTURE_READING.md, round 1 site C"},
           "original_pictures": {"gb": 15, "gb_per_camera_hour": 15 / hours, "source": "scripts/fetch_site_full.sh, all five sites"}}
    (ROOT / "results/engineering.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: v for k, v in out["sharp_reading"].items() if "per" in k or "min" in k or k == "tokens_millions"}, out["site_B_reader"], out["original_pictures"])


def bars(s, x, y, w, rows, label):
    for i, (name, v, main) in enumerate(rows):
        t = y + i * 54
        s.text(x + label - 14, t + 21, name, 18, INK if main else DIM, main, "end")
        s.box(x + label, t, (w - label - 70) * v, 30, BLUE if main else GREY, 4)
        s.text(x + label + (w - label - 70) * v + 10, t + 22, f"{v:.0%}", 20, INK, True)


def results(b, d):
    a = json.loads((ROOT / "results/allowance_scores.json").read_text())
    lt, st = a["lift_times"], {x["allowance_s"]: x for x in a["steps"]}
    s = Svg(1200, 440, "Lift times and steps on all eight videos, and the one real test on a site kept aside")
    s.box(22, 22, 700, 396, CARD, 12, LINE), s.box(742, 22, 436, 396, CARD, 12, LINE)
    s.text(46, 60, "On all eight videos", 20, INK, True), s.text(698, 60, "Not a test: improved on these videos", 16, DIM, False, "end")
    s.text(44, 148, f"{lt['typical_share_right']:.0%}", 84, INK, True)
    s.text(244, 112, "of the lift time right, on a typical lift", 21, INK, True)
    s.text(244, 142, f"{lt['typical_error_s']} s off a person’s timing. {lt['within_60_s']} of {lt['lifts']} within a minute.", 17, DIM)
    s.text(46, 206, "Seconds with the right step", 18, INK, True)
    bars(s, 46, 226, 652, [("1 min allowed, lifting + positioning as one", st[60]["lifting_and_positioning_as_one"], True),
                           ("30 s allowed at each change", st[30]["five_steps"], True), ("Strict: every second counts", st[0]["five_steps"], True)], 370)
    s.text(46, 400, f"Always guessing “positioning” would get {st[60]['lifting_and_positioning_as_one_always_positioning']:.0%}, {st[30]['five_steps_always_positioning']:.0%} and {st[0]['five_steps_always_positioning']:.0%}.", 16, DIM)
    s.text(766, 60, "The real test: one new site", 20, INK, True), s.text(766, 88, "Method frozen first, run once, strict", 16, DIM)
    bars(s, 766, 226, 396, [("Claude", b["reader"], True), ("Trained pipeline", b["pipeline"], False), ("Always “positioning”", b["always"], False)], 180)
    s.text(766, 138, "Before the last improvements.", 16, DIM), s.text(766, 162, "A new test needs new footage.", 16, DIM), s.text(766, 206, "Seconds with the right step", 18, INK, True)
    s.save("results.svg")


def usual(lifts):
    """The front page's numbers (dashboard/overview.js): lifts filmed from start to end, against their own median."""
    s = [x["length"] for x in lifts if x["start_seen"] and x["end_seen"]]
    return {"lifts": len(lifts), "full_lifts": len(s), "typical_min": float(np.median(s)) / 60, "shortest_min": min(s) / 60, "slowest_min": max(s) / 60,
            "slower_than_usual": sum(x > 1.25 * np.median(s) for x in s).item(), "extra_min": sum(max(0, x - np.median(s)) for x in s).item() / 60}


def main():
    t = (ROOT / "dashboard/data/A2.js").read_text()
    v = json.JSONDecoder().raw_decode(t[t.index("{", t.index('["A2"]')):])[0]
    m = v["methods"]["claude_reader_current"]
    d = json.loads((ROOT / "results/step_scores.json").read_text())
    rows = [[c.strip() for c in r.split("|")[1:-1]] for r in print_tables.site_b_table().splitlines() if r.startswith("| ")][1:]
    pct = lambda r: float(r[2].strip("%")) / 100
    b = {"reader": pct(rows[0]), "pipeline": pct(rows[1]), "always": pct(rows[3])}
    per = d["all_eight"]["per_step"]
    n = d["all_eight"]["seconds"]
    true, said = ([x[k] / n for x in per.values()] for k in ("true_seconds", "said_seconds"))
    c = np.array(d["all_eight"]["confusion"])
    wrong = int(c.sum() - np.trace(c[:, :5]))
    out = {"what": "numbers shown in README.md and its pictures; made by scripts/make_readme_charts.py", "site_B_test": b,
           "share_of_time_person": dict(zip(NAME, true)), "share_of_time_lift_log": dict(zip(NAME, said)),
           "wrong_seconds": wrong, "lifting_vs_positioning_share_of_wrong": float((c[2, 3] + c[3, 2]) / wrong),
           "front_page_A2": {"lift_log": usual(m["lifts"]), "person": usual(v["true"]["lifts"])}}
    (ROOT / "results/readme_numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    steps(), how(), designs(), target(), engineering(d), results(b, d)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
