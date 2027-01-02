"""Draw the README figures. Run from the repository root:

    uv run --with fonttools --with uharfbuzz python assets/readme/build.py

Each figure is written twice, for GitHub's light and dark themes. Measured values
are read from results/, and the worked example goes through a port of
merge_dim_censored() in src/dim_study/cloud_eval.rs. Text becomes outlines so it
looks the same everywhere. Motion is CSS only and stops under
prefers-reduced-motion; the still frame is always the complete figure.
"""
import json
import math
import random
import urllib.request
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

OUT = Path(__file__).parent
FONTS = Path(".runtime/fonts")  # ignored by git; Nunito, SIL Open Font License
CDN = "https://fonts.gstatic.com/s/nunito/v32/XRXI3I6Li01BKofiOc5wtlZ2di8HD"
FILES = {400: "LshRTM.ttf", 600: "GUmRTM.ttf", 700: "FwmRTM.ttf"}

THEMES = {
    "light": dict(ink="#1b1f2a", soft="#4d5566", mute="#667085", rule="#d5dae3", dim="#2f5fe0", ivf="#cf5f12",
                  doc="#737b8a", down="#c93545", on="#ffffff", ramp=("#1d43b5", "#8fa9f4"), wash="#eaeffd"),
    "dark": dict(ink="#eceef3", soft="#b3bac7", mute="#929baa", rule="#303743", dim="#6a8dfa", ivf="#e07a3c",
                 doc="#8d95a3", down="#f0707c", on="#0d1117", ramp=("#3f63d4", "#b9c9ff"), wash="#18233f"),
}


def log(path, **want):
    """First row of a JSONL log matching every given field."""
    for line in open(path):
        row = json.loads(line)
        if all(row.get(k) == v for k, v in want.items()):
            return row
    raise LookupError((path, want))


class Font:
    def __init__(self, weight):
        path = FONTS / f"nunito-{weight}.ttf"
        if not path.exists():
            FONTS.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(CDN + FILES[weight], path)
        self.tt = TTFont(path)
        self.glyphs, self.order = self.tt.getGlyphSet(), self.tt.getGlyphOrder()
        self.hb = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
        self.upem = self.tt["head"].unitsPerEm

    def shape(self, text):
        missing = [c for c in text if ord(c) not in self.tt.getBestCmap()]
        assert not missing, (text, missing)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb, buf, {"liga": False})
        x, out = 0, []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            out.append((info.codepoint, x + pos.x_offset))
            x += pos.x_advance
        return out, x


FACES = {}


class Fig:
    def __init__(self, name, w, h, title, desc, theme, loop=10):
        self.name, self.w, self.h, self.title, self.desc, self.loop = name, w, h, title, desc, loop
        self.c, self.theme = THEMES[theme], theme
        self.body, self.defs, self.css, self.n = [], {}, [], 0

    def add(self, s):
        self.body.append(s)

    def text(self, x, y, s, size=15, w=400, fill="ink", anchor="start", extra=""):
        face = FACES.setdefault(w, Font(w))
        glyphs, adv = face.shape(s)
        k = size / face.upem
        x -= {"start": 0, "middle": adv * k / 2, "end": adv * k}[anchor]
        uses = []
        for gid, gx in glyphs:
            key = f"g{w // 100}{gid}"
            if key not in self.defs:
                pen = SVGPathPen(face.glyphs, ntos=lambda v: f"{v:.0f}")
                face.glyphs[face.order[gid]].draw(pen)
                self.defs[key] = pen.getCommands()
            if self.defs[key]:
                uses.append(f'<use href="#{key}" x="{gx:.0f}"/>')
        self.add(f'<g transform="translate({x:.1f} {y:.1f}) scale({k:.5f} {-k:.5f})" fill="{self.c.get(fill, fill)}"{extra}>{"".join(uses)}</g>')
        return x + adv * k

    def rect(self, x, y, w, h, fill, r=2, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{self.c.get(fill, fill)}"{extra}/>')

    def line(self, pts, stroke, width=1.0, dash=None, extra=""):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        dash = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{self.c.get(stroke, stroke)}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash}{extra}/>')

    def dot(self, x, y, r, fill, extra=""):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c.get(fill, fill)}"{extra}/>')

    def anim(self, frames, timing="linear", origin=None):
        """frames: [(percent, css)]. Returns a class attribute for the looped motion."""
        key = (tuple(frames), timing, origin)
        for cls, k in getattr(self, "seen", {}).items():
            if k == key:
                return f' class="{cls}"'
        self.n += 1
        cls = f"a{self.n}"
        self.seen = getattr(self, "seen", {}) | {cls: key}
        steps = "".join(f"{p:g}%{{{s}}}" for p, s in frames)
        org = f"transform-box:fill-box;transform-origin:{origin};" if origin else ""
        self.css.append(f"@keyframes {cls}{{{steps}}}.{cls}{{{org}animation:{cls} {self.loop}s {timing} infinite}}")
        return f' class="{cls}"'

    def save(self):
        glyphs = "".join(f'<path id="{k}" d="{d}"/>' for k, d in self.defs.items() if d)
        style = f'<style>@media (prefers-reduced-motion:no-preference){{{"".join(self.css)}}}</style>' if self.css else ""
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" aria-labelledby="t d">'
               f'<title id="t">{self.title}</title><desc id="d">{self.desc}</desc>{style}<defs>{glyphs}</defs>\n' + "\n".join(self.body) + "\n</svg>\n")
        path = OUT / f"{self.name}-{self.theme}.svg"
        path.write_text(svg)
        print(f"{path}  {len(svg) / 1024:.0f} KB")


def mix(a, b, t):
    pa, pb = (tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def pct(share):
    """A logged share as a percentage, rounding halves up like the rest of the project."""
    return f"{(Decimal(str(round(share, 8))) * 100).quantize(Decimal('0.1'), ROUND_HALF_UP)}%"


def neg(v, digits=3):
    return "−" + f"{abs(v):.{digits}f}".lstrip("0")


# ---------------------------------------------------------------- figures

def hero(t):
    f = Fig("hero", 880, 262, "Dimension Split", "A passage by dimension matrix cut into eight vertical slices, one per worker. A scan moves down all eight slices in step.", t, loop=7)
    f.text(0, 104, "Dimension Split", 57, 700)
    f.text(1, 146, "Distributed vector search where every", 20.5, 400, "soft")
    f.text(1, 173, "worker holds a slice of every passage.", 20.5, 400, "soft")
    f.text(1, 215, "8.8 million passages, 8 workers, no replicas", 16, 600, "dim")
    x0, rows, ry = 470, 13, 16.5
    for b in range(8):
        f.text(x0 + b * 52 + 23, 20, f"W{b + 1}", 14, 600, "mute", "middle")
    for r in range(rows):
        p = 6 + r * 5.6
        cls = f.anim([(0, "opacity:.68"), (max(p - 5, .1), "opacity:.68"), (p, "opacity:1"), (p + 20, "opacity:.68"), (100, "opacity:.68")])
        f.add(f"<g{cls}>")
        for b in range(8):
            d = "".join(f"M{x0 + b * 52 + c * 16} {32 + r * ry:.1f}h14v14h-14z" for c in range(3))
            f.add(f'<path d="{d}" fill="{mix(*f.c["ramp"], b / 7)}"/>')
        f.add("</g>")
    f.save()


def ownership(t):
    docs = [log("results/gcp-round2/doc_batch.jsonl", batch=64), log("results/gcp-round2/doc_fault_full.jsonl", dropped=[0, 1, 2, 3])]
    ivfs = [log("results/gcp-round3/ivf_b1.jsonl"), log("results/gcp-round2/ivf_fault_full.jsonl", dropped=[0, 1, 2, 3])]
    dims = [log("results/gcp-round3/dim_b1.jsonl", limit=1000), log("results/gcp-round2/dim_fault_full.jsonl", limit=1000, dropped=[0, 1, 2, 3])]
    f = Fig("ownership", 880, 392, "What is lost when four of eight workers stop", "Document Split and Distributed IVF lose half of the passages. Dimension Split keeps half of every passage.", t, loop=9)

    def fail(w):  # workers 1 to 4 stop, as in the experiment
        if w > 4:
            return ""
        p = 20 + w * 5
        return f' opacity=".13"' + f.anim([(0, "opacity:1"), (p, "opacity:1"), (p + 2.5, "opacity:.13"), (94, "opacity:.13"), (98, "opacity:1"), (100, "opacity:1")])

    top, H, gut, mw = 82, 222, 36, 228
    panels = [("Document Split", "Each worker owns some passages", docs, "doc"),
              ("Distributed IVF", "Each worker owns some clusters", ivfs, "ivf"),
              ("Dimension Split", "Each worker owns 48 dimensions", dims, "dim")]
    slabs = {"doc": [(2, w) for w in range(1, 9)],
             "ivf": [(3, 5), (1, 2), (2, 7), (1, 4), (2, 1), (1, 8), (2, 3), (1, 6), (2, 2), (1, 5)]}
    for i, (name, sub, rows, key) in enumerate(panels):
        x = i * 308
        f.text(x, 20, name, 20, 700)
        f.text(x, 43, sub, 15, 400, "soft")
        mx = x + gut
        if key == "dim":
            mx, w = x, (mw + gut - 7 * 5) / 8
            h = (H - 15 * 2) / 16
            for b in range(8):
                f.add(f"<g{fail(b + 1)}>")
                bx = mx + b * (w + 5)
                f.text(bx + w / 2, top - 9, f"W{b + 1}", 13.5, 600, "soft", "middle")
                d = "".join(f"M{bx:.1f} {top + r * (h + 2):.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z" for r in range(16))
                f.add(f'<path d="{d}" fill="{f.c[key]}"/></g>')
        else:
            n = len(slabs[key])
            h = (H - (16 - n) * 2 - (n - 1) * 6) / 16
            y = top
            for j, (k, w) in enumerate(slabs[key]):
                sh = k * h + (k - 1) * 2
                f.add(f"<g{fail(w)}>")
                f.text(x + gut - 9, y + sh / 2 + 4.8, f"W{w}", 13.5, 600, "soft", "end")
                d = "".join(f"M{mx} {y + r * (h + 2):.1f}h{mw}v{h:.1f}h-{mw}z" for r in range(k))
                f.add(f'<path d="{d}" fill="{f.c[key]}"/></g>')
                y += sh + 6
        a, b = (pct(r["quality"]["recall"]) for r in rows)
        y = top + H + 42
        e = f.text(x, y, a, 25, 600, "soft")
        f.line([(e + 12, y - 8), (e + 38, y - 8)], "mute", 1.6)
        f.line([(e + 33, y - 13), (e + 38, y - 8), (e + 33, y - 3)], "mute", 1.6)
        f.text(e + 50, y, b, 25, 700, "ink")
        f.text(x, y + 24, "Recall@10", 14.5, 400, "mute")
        f.text(e + 50, y + 24, "four workers down", 14.5, 400, "mute")
    f.save()


def mills(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi) / (0.5 * math.erfc(-x / math.sqrt(2)))


def merge(scores, L, width=48):
    """Port of merge_dim_censored(): returns the replies, cutoffs and per-cell estimates."""
    W = len(scores[0])
    kept = [sorted(range(len(scores)), key=lambda d: -scores[d][w])[:L] for w in range(W)]
    cut = [scores[k[-1]][w] for w, k in enumerate(kept)]
    sig = [max(abs(c), 1e-8) * math.sqrt(2 / width) for c in cut]
    est = {}
    for d, row in enumerate(scores):
        seen = [w for w in range(W) if d in kept[w]]
        if not seen:
            continue
        zs, n, m = sum((row[w] - cut[w]) / sig[w] for w in seen), len(seen), W - len(seen)
        th = zs / n
        for _ in range(6):
            r = mills(-th)
            th += (zs - n * th - m * r) / max(n + m * r * (r - th), n)
        cells = [row[w] if w in seen else min(cut[w] + sig[w] * (th - mills(-th)), cut[w]) for w in range(W)]
        est[d] = (cells, seen, th)
    return kept, cut, sig, est


def example():
    """Six passages, eight workers, three replies each. The seed is chosen so that one passage is never returned."""
    for seed in range(10_000):
        rng = random.Random(seed)
        level = [.034, .039, .043, .048, .053, .064]
        rng.shuffle(level)
        s = [[-round(rng.gauss(m, .0065), 3) for _ in range(8)] for m in level]
        if any(len({r[w] for r in s}) < 6 for w in range(8)):
            continue
        kept, cut, sig, est = merge(s, 3)
        if len(est) != 5:
            continue
        exact = sorted(range(6), key=lambda d: -sum(s[d]))
        ranked = sorted(est, key=lambda d: -sum(est[d][0]))
        if ranked == exact[:5] and len(est[ranked[0]][1]) in (6, 7):
            return s, kept, cut, sig, est, ranked
    raise RuntimeError


def query(t):
    s, kept, cut, sig, est, ranked = example()
    f = Fig("query", 880, 612, "One query through Dimension Split", "Each worker gets one slice of the query, scores the same passages and returns its best three. The coordinator estimates the missing partial scores, sums and ranks.", t, loop=10)
    x0, p, w = 216, 64, 58
    cx = [x0 + i * p + w / 2 for i in range(8)]

    def step(y, n, head, lines):
        f.text(0, y, f"{n}  {head}", 18, 700)
        for i, s_ in enumerate(lines):
            f.text(0, y + 23 + i * 20, s_, 14.5, 400, "soft")

    step(20, 1, "Route", ["Choose 64 lists, then send", "each worker its slice", "of the query."])
    for i in range(8):
        f.rect(x0 + i * p, 4, w, 28, "ink", 3)
        f.text(cx[i], 23, f"q{i + 1}", 14, 700, "on", "middle")
        f.line([(cx[i], 38), (cx[i], 84)], "rule", 1.5)
        f.dot(cx[i], 84, 3.5, "ink", f.anim([(0, "transform:translateY(-46px);opacity:0"), (2, "transform:translateY(-46px);opacity:1"), (12, "transform:none;opacity:1"), (100, "transform:none;opacity:1")], "ease-in-out"))
        f.text(cx[i], 108, f"W{i + 1}", 14.5, 600, "soft", "middle")
    f.text(x0 + 8 * p + 8, 23, "48 floats each", 14.5, 400, "mute")

    step(136, 2, "Scan", ["Every worker scores the", "same passages on its own", "48 dimensions."])
    y1 = 120
    for d in range(6):
        y = y1 + d * 28
        f.text(x0 - 14, y + 17.5, "ABCDEF"[d], 15, 600, "soft", "middle")
        q = 14 + d * 3.4
        glow = f.anim([(0, "opacity:.72"), (q, "opacity:.72"), (q + 2, "opacity:1"), (100, "opacity:1")])
        f.add(f"<g{glow}>")
        for i in range(8):
            top = d in kept[i]
            f.rect(x0 + i * p, y, w, 24, "dim" if top else "wash", 3)
            f.text(cx[i], y + 17, neg(s[d][i]), 13.5, 600 if top else 400, "on" if top else "mute", "middle")
        f.add("</g>")
    for i, l in enumerate(["Equal work on", "every worker,", "for every query"]):
        f.text(x0 + 8 * p + 8, y1 + 70 + i * 20, l, 14.5, 400, "mute")

    y2 = 388
    step(326, 3, "Reply", ["Send only the best L.", "Here L = 3."])
    for i in range(8):
        f.line([(cx[i], y1 + 174), (cx[i], y2 - 12)], "rule", 1.5)
        f.dot(cx[i], y2 - 12, 3.5, "dim", f.anim([(0, "transform:translateY(-82px);opacity:0"), (38, "transform:translateY(-82px);opacity:0"), (40, "transform:translateY(-82px);opacity:1"), (52, "transform:none;opacity:1"), (100, "transform:none;opacity:1")], "ease-in-out"))
    step(422, 4, "Merge", ["Estimate each missing", "score from that worker’s", "cutoff, then sum and rank."])
    sx = x0 + 8 * p + 60
    f.text(sx, y2 - 9, "Sum", 14.5, 600, "soft", "end")
    f.text(sx + 68, y2 - 9, "Exact", 14.5, 600, "soft", "end")
    fade = f.anim([(0, "opacity:.45"), (58, "opacity:.45"), (64, "opacity:1"), (100, "opacity:1")])
    total = f.anim([(0, "opacity:.45"), (68, "opacity:.45"), (74, "opacity:1"), (100, "opacity:1")])
    order = ranked + [d for d in range(6) if d not in est]
    for r, d in enumerate(order):
        y = y2 + r * 28
        f.text(x0 - 14, y + 17.5, "ABCDEF"[d], 15, 600, "soft" if d in est else "mute", "middle")
        for i in range(8):
            if d not in est:
                f.add(f'<rect x="{x0 + i * p + .75}" y="{y + .75:.2f}" width="{w - 1.5}" height="22.5" rx="3" fill="none" stroke="{f.c["rule"]}" stroke-width="1.5"/>')
            elif i in est[d][1]:
                f.rect(x0 + i * p, y, w, 24, "dim", 3)
                f.text(cx[i], y + 17, neg(s[d][i]), 13.5, 600, "on", "middle")
            else:
                f.add(f"<g{fade}>")
                f.add(f'<rect x="{x0 + i * p + .75}" y="{y + .75:.2f}" width="{w - 1.5}" height="22.5" rx="3" fill="none" stroke="{f.c["dim"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
                f.text(cx[i], y + 17, neg(est[d][0][i]), 13.5, 600, "ink", "middle")
                f.add("</g>")
        if d in est:
            f.text(sx, y + 17.5, neg(sum(est[d][0])), 15, 700, "ink", "end", total)
        else:
            f.text(sx, y + 17.5, "lost", 15, 600, "down", "end")
        f.text(sx + 68, y + 17.5, neg(sum(s[d])), 15, 400, "mute", "end")
    y = y2 + 6 * 28 + 22
    f.rect(x0, y, 22, 14, "dim", 3)
    e = f.text(x0 + 30, y + 12, "returned", 14.5, 400, "soft")
    f.add(f'<rect x="{e + 22.75:.1f}" y="{y + .75:.1f}" width="20.5" height="12.5" rx="3" fill="none" stroke="{f.c["dim"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    e = f.text(e + 52, y + 12, "estimated", 14.5, 400, "soft")
    f.text(e + 22, y + 12, f"{'ABCDEF'[order[-1]]} was in no reply, so it cannot be ranked", 14.5, 400, "soft")
    f.save()


def merge_fig(t):
    s, kept, cut, sig, est, ranked = example()
    # The missing cell with the strongest pull below its cutoff reads most clearly.
    d, w = max(((d, w) for d in est for w in range(8) if w not in est[d][1]), key=lambda k: est[k[0]][2] if len(est[k[0]][1]) > 3 else -9)
    c, sg, th = cut[w], sig[w], est[d][2]
    mu, e = c + sg * th, est[d][0][w]
    f = Fig("merge", 880, 262, "Estimating a missing partial score", "Left: a normal curve cut off at the worker's last returned score, with the conditional mean below it. Right: overlap at ten rises from 43.2 to 70.9 percent as each step is added.", t)
    f.text(0, 20, "A missing score lies below the cutoff", 18, 700)
    lo, hi = min(e, mu) - 2.7 * sg, mu + 3 * sg
    X = lambda v: 6 + (v - lo) / (hi - lo) * 388
    base, amp = 212, 128
    Y = lambda v: base - amp * math.exp(-((v - mu) / sg) ** 2 / 2)
    pts = [lo + (hi - lo) * i / 90 for i in range(91)]
    left = [v for v in pts if v < c] + [c]
    f.add('<path d="M' + "L".join(f"{X(v):.1f} {Y(v):.1f}" for v in left) + f'L{X(c):.1f} {base}L{X(lo):.1f} {base}Z" fill="{f.c["dim"]}" fill-opacity=".28"/>')
    f.line([(X(v), Y(v)) for v in pts if v >= c], "mute", 1.6, "2 5")
    f.line([(X(v), Y(v)) for v in left], "dim", 2.4)
    f.line([(0, base), (400, base)], "rule", 1.2)
    f.line([(X(c), base), (X(c), 62)], "ink", 2)
    f.line([(X(e), base), (X(e), 104)], "dim", 2.4)
    right = X(c) < 250
    f.text(X(c) + (9 if right else -9), 72, f"cutoff {neg(c)}", 15, 600, "ink", "start" if right else "end")
    f.text(X(e) - 9, 110, f"estimate {neg(e)}", 15, 600, "ink", "end")
    f.text(0, 238, f"Passage {'ABCDEF'[d]} on W{w + 1} in the example above.", 14.5, 400, "mute")
    f.text(0, 257, f"The true score was {neg(s[d][w])}.", 14.5, 400, "mute")
    x = 480
    f.text(x, 20, "Overlap@10 with only 10 replies per worker", 18, 700)
    rows = [("Local dot product, cutoff as fill-in", 43.2), ("Rank locally by squared distance", 63.9), ("Rotate the vectors first", 65.0), ("Estimate with the conditional mean", 70.9)]
    for i, (l, v) in enumerate(rows):
        y = 50 + i * 53
        f.text(x, y, l, 15, 400, "soft")
        bw = v / 100 * 440
        f.add(f'<path d="M{x} {y + 9}h{bw - 4:.1f}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4h-{bw - 4:.1f}z" fill="{f.c["dim" if i == 3 else "doc"]}"/>')
        f.text(x + bw + 9, y + 23.5, f"{v:.1f}%", 15.5, 700)
    f.save()


def balance(t):
    rho = log("results/gcp-round3/ivf_b1.jsonl")["load"]["rho"]
    dim = log("results/gcp-round3/dim_b1.jsonl", limit=1000)["load"]["rho"]
    assert dim["min"] == dim["max"] == 1
    f = Fig("balance", 880, 196, "Busiest worker relative to the average", "Dimension Split is 1.00 on all 3,490 queries. Distributed IVF averages 1.54 and reaches 2.54.", t)
    x0, x1 = 160, 840
    X = lambda v: x0 + (v - 1) / 1.6 * (x1 - x0)
    for v in (1, 1.5, 2, 2.5):
        f.line([(X(v), 14), (X(v), 142)], "rule", 1)
        f.text(X(v), 163, f"{v:.1f}×", 14.5, 400, "mute", "middle")
    f.text(x0, 187, "Rows scanned by the busiest worker, relative to the average worker", 14.5, 400, "mute")
    f.text(0, 47, "Dimension Split", 16.5, 700)
    f.text(0, 112, "Distributed IVF", 16.5, 700)
    f.dot(X(1), 42, 8, "dim")
    f.text(X(1) + 18, 47.5, "1.00× on all 3,490 queries", 16, 600)
    f.rect(X(rho["min"]), 99, X(rho["max"]) - X(rho["min"]), 16, "ivf", 8, ' fill-opacity=".28"')
    f.rect(X(rho["min"]), 99, X(rho["p95"]) - X(rho["min"]), 16, "ivf", 8, ' fill-opacity=".55"')
    f.dot(X(rho["mean"]), 107, 8, "ivf")
    f.text(X(rho["mean"]), 88, f"mean {rho['mean']:.2f}×", 15, 600, "ink", "middle")
    f.text(X(rho["p95"]), 88, f"p95 {rho['p95']:.2f}×", 15, 400, "soft", "middle")
    f.text(X(rho["max"]), 88, f"max {rho['max']:.2f}×", 15, 400, "soft", "middle")
    f.save()


def fault(t):
    drops = [1, 2, 4, 6, 7]
    R = lambda r: 100 * r["quality"]["recall"]
    path = "results/gcp-round2/{}_fault_full.jsonl"
    data = {
        "doc": [R(log("results/gcp-round2/doc_batch.jsonl", batch=64))] + [R(log(path.format("doc"), dropped=list(range(n)))) for n in drops],
        "ivf": [R(log("results/gcp-round3/ivf_b1.jsonl"))] + [R(log(path.format("ivf"), dropped=list(range(n)))) for n in drops],
        "dim": [R(log("results/gcp-round3/dim_b1.jsonl", limit=1000))] + [R(log(path.format("dim"), limit=1000, dropped=list(range(n)))) for n in drops],
    }
    xs = [0] + drops
    f = Fig("fault", 880, 400, "Recall@10 as workers go down", "Dimension Split falls from 54.0 to 52.4 percent with four workers down and 40.6 with seven. The other layouts fall to about 30 and then below 10.", t, loop=12)
    x0, x1, y0, y1 = 44, 690, 338, 62
    X = lambda v: x0 + v / 7 * (x1 - x0)
    Y = lambda v: y0 - v / 60 * (y0 - y1)
    for v in (0, 20, 40, 60):
        f.line([(x0, Y(v)), (x1, Y(v))], "rule", 1)
        f.text(x0 - 10, Y(v) + 5, f"{v}%" if v else "0", 14.5, 400, "mute", "end")
    for v in range(8):
        f.text(X(v), y0 + 24, str(v), 14.5, 400, "mute", "middle")
    f.text(x0, y0 + 50, "Workers down, out of 8", 14.5, 400, "mute")
    f.text(x0, 24, "Recall@10", 16.5, 700)
    f.text(x1 - 198, 24, "Workers up", 14.5, 400, "mute", "end")
    # Eight worker lamps follow the moving marker through the measured points.
    span = 92 / len(xs)
    start = [4 + i * span for i in range(len(xs))]
    for w in range(8):
        lx = x1 - (7 - w) * 25 - 7
        k = next((i for i, n in enumerate(xs) if n > w), None)
        cls = "" if k is None else f.anim([(0, "opacity:1"), (start[k] - 1, "opacity:1"), (start[k], "opacity:.2"), (98, "opacity:.2"), (100, "opacity:1")])
        f.dot(lx, 19, 7.5, "dim", (' opacity=".2"' if w < 4 else "") + cls)
    frames = [(0, f"transform:translateX({X(0) - X(4):.1f}px)")]
    for i, n in enumerate(xs):
        pos = f"transform:translateX({X(n) - X(4):.1f}px)"
        frames += [(round(start[i], 1), pos), (round(min(start[i] + span - 3, 99), 1), pos)]
    frames.append((100, f"transform:translateX({X(0) - X(4):.1f}px)"))
    f.add(f'<g{f.anim(frames, "ease-in-out")}>')
    f.line([(X(4), 40), (X(4), y0)], "mute", 1.6)
    f.add("</g>")
    for key, dash in (("doc", "2 6"), ("ivf", None), ("dim", None)):
        f.line([(X(a), Y(b)) for a, b in zip(xs, data[key])], key, 3.4 if key == "dim" else 2.4, dash)
        for a, b in zip(xs, data[key]):
            if key == "doc":
                f.rect(X(a) - 4.5, Y(b) - 4.5, 9, 9, key, 1)
            else:
                f.dot(X(a), Y(b), 5.5 if key == "dim" else 4.5, key)
    f.text(X(4) + 10, Y(data["dim"][3]) - 14, f"{data['dim'][3]:.1f}%", 17, 700)
    f.text(X(4) + 12, Y(data["ivf"][3]) - 8, f"{data['ivf'][3]:.1f}%", 15, 600)
    f.text(X(4) - 12, Y(data["doc"][3]) + 20, f"{data['doc'][3]:.1f}%", 15, 600, "ink", "end")
    lx = x1 + 18
    f.text(lx, Y(data["dim"][5]) - 2, f"{data['dim'][5]:.1f}%", 21, 700)
    f.text(lx, Y(data["dim"][5]) + 18, "Dimension Split 100×", 15, 600)
    yy = Y(data["doc"][5])
    f.rect(lx, yy - 25, 9, 9, "doc", 1)
    f.text(lx + 16, yy - 15.5, f"{data['doc'][5]:.1f}%  Document Split", 15, 600)
    f.dot(lx + 4.5, yy + 4, 4.5, "ivf")
    f.text(lx + 16, yy + 9, f"{data['ivf'][5]:.1f}%  Distributed IVF", 15, 600)
    f.save()


def quorum(t):
    r1, r2 = "results/gcp-scaling/", "results/gcp-round2/"
    # Both full-wait rows use the same first 1,000 queries. IVF results do not depend on W.
    dim = [log(r1 + "dim_osweep.jsonl", limit=1000, queries=1000)] + [log(r2 + "dim_quorum.jsonl", limit=1000, quorum=q) for q in (7, 6)]
    ivf = [log(r1 + "ivf.jsonl", queries=1000)] + [log(r2 + "ivf_quorum.jsonl", quorum=q) for q in (7, 6)]
    assert len({round(r["load"]["scanned_mean"]) for r in (dim[0], ivf[0])}) == 1
    f = Fig("quorum", 880, 296, "Answering before the slowest workers reply", "Merging after the first six replies drops IVF recall from 54.7 to 37.6 percent and Dimension Split from 54.4 to 53.4.", t, loop=6)
    f.text(0, 20, "Merge after the first 6 of 8 replies", 18, 700)
    ends = [212, 228, 318, 220, 236, 352, 216, 231]
    stop = 246
    for i, e in enumerate(ends):
        y = 46 + i * 24
        f.text(24, y + 11, f"W{i + 1}", 14, 600, "soft", "end")
        late = e > stop
        k = 70 * e / 352
        grow = f.anim([(0, "transform:scaleX(1)"), (24, "transform:scaleX(1)"), (24.1, "transform:scaleX(0)"), (round(26 + k, 1), "transform:scaleX(1)"), (100, "transform:scaleX(1)")], origin="0 50%")
        f.rect(36, y, e - 36 + 20, 12, "doc" if late else "dim", 4, (' fill-opacity=".45"' if late else "") + grow)
    lx = stop + 22
    f.line([(lx, 36), (lx, 242)], "ink", 2)
    f.text(lx, 264, "merge here", 15, 600, "ink", "middle")
    f.text(36, 264, "query sent", 15, 400, "mute")
    f.text(36, 288, "Timing bars are an illustration.", 14, 400, "mute")
    x0, x1, y0, y1 = 520, 740, 232, 52
    f.text(470, 20, "Recall@10 on the same 1,000 queries", 18, 700)
    Y = lambda v: y0 - (v - 30) / 30 * (y0 - y1)
    X = lambda i: x0 + i * (x1 - x0) / 2
    for v in (30, 40, 50, 60):
        f.line([(x0 - 8, Y(v)), (x1 + 8, Y(v))], "rule", 1)
        f.text(x0 - 18, Y(v) + 5, f"{v}%", 14.5, 400, "mute", "end")
    for i, l in enumerate(("all 8", "first 7", "first 6")):
        f.text(X(i), y0 + 26, l, 14.5, 400, "mute", "middle")
    for key, rows, name in (("ivf", ivf, "Distributed IVF"), ("dim", dim, "Dimension Split 100×")):
        v = [100 * r["quality"]["recall"] for r in rows]
        f.line([(X(i), Y(a)) for i, a in enumerate(v)], key, 3.2 if key == "dim" else 2.6)
        for i, a in enumerate(v):
            f.dot(X(i), Y(a), 5.5, key)
        f.text(x1 + 16, Y(v[2]) + 2, pct(rows[2]["quality"]["recall"]), 20, 700)
        for j, part in enumerate(name.rsplit(" ", 1) if key == "ivf" else ("Dimension", "Split 100×")):
            f.text(x1 + 16, Y(v[2]) + 21 + j * 18, part, 14.5, 600)
    f.text(x0 - 8, 288, "Axis starts at 30%.", 14, 400, "mute")
    f.save()


def scaling(t):
    r = "results/gcp-scaling/"
    lat = {k: [] for k in ("doc", "ivf", "dim")}
    for w in (1, 2, 4, 8):
        for k in lat:
            row = log(r + k + ".jsonl", workers=w, transport="direct" if w == 1 else "tcp")
            lat[k].append(row["total_ms"]["p50"])
    f = Fig("scaling", 880, 356, "How latency and traffic scale", "Left: median latency falls with workers in all three layouts. Right: modeled traffic per query grows slowly with vector width for Dimension Split.", t)
    x0, x1, y0, y1 = 52, 330, 296, 58
    X = lambda w: x0 + math.log2(w) / 3 * (x1 - x0)
    Y = lambda v: y0 - (math.log10(v) - 1) / (math.log10(2000) - 1) * (y0 - y1)
    f.text(0, 20, "Median latency and speedup at 8 workers", 18, 700)
    for v in (10, 100, 1000):
        f.line([(x0, Y(v)), (x1, Y(v))], "rule", 1)
        f.text(x0 - 9, Y(v) + 5, f"{v:,}", 14.5, 400, "mute", "end")
    f.text(x0, 46, "ms, log scale", 14, 400, "mute")
    for w in (1, 2, 4, 8):
        f.text(X(w), y0 + 24, str(w), 14.5, 400, "mute", "middle")
    f.text(x0, y0 + 48, "Workers", 14.5, 400, "mute")
    for k, dash in (("doc", "2 6"), ("ivf", None), ("dim", None)):
        f.line([(X(w), Y(v)) for w, v in zip((1, 2, 4, 8), lat[k])], k, 3.2 if k == "dim" else 2.4, dash)
        for w, v in zip((1, 2, 4, 8), lat[k]):
            f.rect(X(w) - 4.5, Y(v) - 4.5, 9, 9, k, 1) if k == "doc" else f.dot(X(w), Y(v), 5, k)
    for k, dy, n in (("doc", 0, "Document"), ("ivf", -11, "IVF"), ("dim", 13, "Dimension")):
        f.text(x1 + 13, Y(lat[k][3]) + 5 + dy, f"{n} {lat[k][0] / lat[k][3]:.1f}×", 15, 700 if k == "dim" else 600)
    W, p, L, K = 8, 64, 164, 10
    A = W * (1 - (1 - 1 / W) ** p)
    ivf = lambda D: (4 * A * D + 2 * A + 2 * p + 8 * A * K) / 1000
    dim = lambda D: (4 * D + 2 * W * p + 8 * W * L) / 1000
    x0, x1 = 524, 760
    X = lambda d: x0 + d / 3072 * (x1 - x0)
    Y = lambda v: y0 - v / 100 * (y0 - y1)
    f.text(478, 20, "Traffic per query, model", 18, 700)
    f.text(x0, 46, "KB", 14, 400, "mute")
    for v in (0, 25, 50, 75, 100):
        f.line([(x0, Y(v)), (x1, Y(v))], "rule", 1)
        f.text(x0 - 9, Y(v) + 5, str(v), 14.5, 400, "mute", "end")
    for d in (384, 1536, 3072):
        f.text(X(d), y0 + 24, f"{d:,}", 14.5, 400, "mute", "middle")
    f.text(x0, y0 + 48, "Embedding dimensions, L = 164", 14.5, 400, "mute")
    for k, fn in (("ivf", ivf), ("dim", dim)):
        f.line([(X(d), Y(fn(d))) for d in (384, 3072)], k, 3.2 if k == "dim" else 2.4)
        for d in (384, 1536, 3072):
            f.dot(X(d), Y(fn(d)), 5, k)
    f.text(X(1536) - 10, Y(ivf(1536)) - 9, f"{ivf(1536):.1f}", 15, 600, "ink", "end")
    f.text(X(1536), Y(dim(1536)) - 13, f"{dim(1536):.1f}", 15, 700, "ink", "middle")
    f.text(x1 + 13, Y(ivf(3072)) + 2, f"{ivf(3072):.1f}", 18, 600)
    f.text(x1 + 13, Y(ivf(3072)) + 21, "Distributed IVF", 14.5, 600)
    f.text(x1 + 13, Y(ivf(3072)) + 39, "Document: 98.9", 14.5, 400, "soft")
    f.text(x1 + 13, Y(dim(3072)) + 2, f"{dim(3072):.1f}", 18, 700)
    f.text(x1 + 13, Y(dim(3072)) + 21, "Dimension Split", 14.5, 600)
    f.save()


if __name__ == "__main__":
    for theme in THEMES:
        for figure in (hero, ownership, query, merge_fig, balance, fault, quorum, scaling):
            figure(theme)
