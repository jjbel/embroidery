"""A stitch sampler, drawn by rule rather than traced: sixteen stitches worked large, each name sewn beneath it in back stitch.
    python tools/sampler.py        (needs data/*.json, so run tools/build.py first)"""
import sys, os, json, math, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from skimage.morphology import skeletonize
from trace_page import ROOT, TYPES, skeleton_paths, merge_paths, smooth_path, resample

W, H, G = 2720, 1960, 6.4                       # G: thread thickness
TYPES = dict(TYPES, running=12, seed=13, blanket=14, herringbone=15, feather=16, couching=17)
rng = np.random.default_rng(7)
floss = [c for f in sorted(glob.glob(ROOT + "/data/[0-9]*.json")) for c in json.load(open(f))["threads"]]
fl_rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in floss], np.float32)
to_lab = lambda a: cv2.cvtColor((np.asarray(a, np.float32) / 255).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]
fl_lab = to_lab(fl_rgb); pal = []


def thread(hexa):
    """the nearest colour Mom actually used"""
    t = to_lab([int(hexa[i:i + 2], 16) for i in (1, 3, 5)]); c = floss[int(np.linalg.norm(fl_lab - t, axis=1).argmin())]
    if c not in pal: pal.append(c)
    return pal.index(c)


RED, PINK, ROSE, PLUM, NAVY, BLUE, SKY, TEAL, LEAF, OLIVE, LIME, GOLD, AMBER, RUST, CREAM, INK = map(thread, (
    "#b3202c", "#e58fa0", "#cf4f6b", "#6d2f73", "#27397f", "#3f63b8", "#86b8dc", "#2f7f79", "#3f7a3a", "#74803a", "#b2bd58", "#f0c23f", "#e08a2c", "#a9471f", "#f3e8d0", "#3a2f45"))
R, cells = [], {}
cell = 0


def st(a, b, col, kind, w=1.0, order=0.0): R.append((a[0], a[1], b[0], b[1], col, TYPES[kind], w, cell, order))
def rows(p, step, col, kind, w=1.0, over=1, off=0.0, layer=1.0):
    """stitches one after the other along a path; over=2 starts each halfway back"""
    f, L = resample(np.asarray(p, float), 1.0); N = len(f) - 1; m = max(1, round(L / step)); t = np.gradient(f, axis=0); t /= np.hypot(*t.T)[:, None] + 1e-6; n = np.stack([-t[:, 1], t[:, 0]], 1)
    for i in range(m):
        a, b = round(i * N / m), round(min((i + over) * N / m, N))
        if b - a > 1: st(f[a] + n[a] * off, f[b] - n[b] * off, col[i % len(col)] if isinstance(col, (list, tuple)) else col, kind, w, layer + i / m)
def gauss(sig=1.0): return float(rng.normal(0, sig))
def shade(cols, t): return cols[int(np.clip(t * len(cols) + rng.normal(0, .28), 0, len(cols) - 1))]


def satin(x, y):                                # a heart, every stitch from edge to edge
    for u in np.arange(-145, 146, G * .96):
        q = abs(u) / 150; top = -92 * math.sqrt(max(0, 1 - (2 * q - 1) ** 2)) - 6; bot = 150 * (1 - q ** 1.35) + 6 * q
        st((x + u + gauss(.25), y + top - 14), (x + u + 16 + gauss(.25), y + bot - 14), shade([RED, RED, ROSE], q), "satin", 1.04, u)
def longshort(x, y):                            # three petals, dark at the heart, pale at the rim
    for k, a0 in enumerate((-1.0, 1.0, 0.0)):
        n = 40
        for layer in range(4, -1, -1):
            for i in range(n):
                s = (i + .5) / n * 2 - 1; a = a0 - math.pi / 2 + s * .50; Lm = 236 * (1 - .10 * abs(s) ** 2 - .5 * max(0, abs(s) - .8)) * (1 if k == 2 else .94)
                r0 = 26 + layer * 44 + (i % 2) * 22 + gauss(3); r1 = min(r0 + 62 + gauss(5), Lm + gauss(1.5))
                if layer == 0: r0 = 22
                if r1 - r0 < 14 or (n > 12 and i % max(1, int(3 - layer)) and layer < 2): continue
                p = lambda r: (x + math.cos(a) * r, y + 108 + math.sin(a) * r); c = [PLUM, ROSE, ROSE, PINK, CREAM]
                st(p(r0), p(r1), c[min(4, max(0, layer + (rng.random() < .25) - (rng.random() < .2)))], "longshort", 1.0, k * 100 + (4 - layer) * 10 + i / n)
def fishbone(x, y):
    L = 330; w = lambda t: 88 * math.sin(math.pi * min(1, t) ** .8) ** .85
    n = int(L / (G * 1.02)); ax = lambda t, s: (x - L / 2 + t * L, y + s * w(t))
    for i in range(n):
        t = 1 - i / n
        for s in (-1, 1): e = ax(t, s); m = max(t - .17, 0); st(e, (x - L / 2 + m * L, y - s * 4), shade([LEAF, OLIVE, LIME] if s < 0 else [LEAF, LEAF, OLIVE], t), "fishbone", 1.02, i * 2 + (s > 0))
def stem(x, y):
    for j in range(3): a = np.linspace(0, 5.2 * math.pi, 400); r = 8 + a * 7.2 + 0; q = np.stack([x + np.cos(a + j * 2.094) * r, y + np.sin(a + j * 2.094) * r * .98], 1); rows(q, 15, [TEAL, AMBER, PLUM][j], "stem", 1.05, 2, 2.6, j) if j == 0 else None
    a = np.linspace(0, 1, 90); rows(np.stack([x - 250 + a * 125, y + 60 - np.sin(a * 2.4) * 100], 1), 15, AMBER, "stem", 1.05, 2, 2.6, 2); rows(np.stack([x + 250 - a * 125, y - 60 + np.sin(a * 2.4) * 100], 1), 15, AMBER, "stem", 1.05, 2, 2.6, 3)
def back(x, y):                                 # eight-point star, two rounds
    for j, (r1, r2, c) in enumerate(((132, 58, NAVY), (100, 42, BLUE), (66, 26, SKY))):
        a = np.arange(17) * math.pi / 8 - math.pi / 2; r = np.where(np.arange(17) % 2, r2, r1); q = np.stack([x + np.cos(a) * r * 1.12, y + np.sin(a) * r], 1); rows(q, 19, c, "back", .95, 1, 0, j)
def running(x, y):
    for j in range(7): u = np.linspace(-240, 240, 200); q = np.stack([x + u, y - 96 + j * 32 + 15 * np.sin(u / 42)], 1); f, L = resample(q, 1.0); [st(f[i], f[min(i + 15, len(f) - 1)], [BLUE, TEAL, SKY][j % 3], "running", .95, j + i / 600) for i in range((j % 2) * 12, len(f) - 14, 25)]
def chain(x, y):
    for j, k in enumerate((1.0, .74, .48, .22)): a = np.linspace(0, 2 * math.pi, 300); q = np.stack([x + 9.6 * k * 16 * np.sin(a) ** 3 * 1.0, y - 10 - 9.0 * k * (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) * 1.0], 1); rows(q, 18, [RUST, AMBER, GOLD, CREAM][j], "chain", 1.0, 1, 0, j)
def daisy(x, y):
    for (dx, dy, s, c) in ((-120, 22, .82, SKY), (8, -24, 1.18, CREAM), (138, 26, .82, PINK)):
        for i in range(9): a = i * 2 * math.pi / 9 + .3 * dx; p = lambda r: (x + dx + math.cos(a) * r * s, y + dy + math.sin(a) * r * s); st(p(20), p(74), c, "daisy", 2.9 * s, dx + i); st(p(74), p(88), c, "straight", .8, dx + i + .5)
        for i in range(5): a = i * 2.4; r = 8.5 * math.sqrt(i) * s; st((x + dx + math.cos(a) * r, y + dy + math.sin(a) * r), (x + dx + math.cos(a) * r + 7.5 * s, y + dy + math.sin(a) * r), GOLD, "knot", 1, dx + 20 + i)
def knot(x, y):                                 # a bunch of grapes
    for r in range(8):
        n = [8, 9, 8, 7, 5, 4, 2, 1][r]
        for i in range(n): px, py = x + (i - (n - 1) / 2) * 25 + gauss(1.6), y - 72 + r * 22 + gauss(1.6); st((px, py), (px + 13 + gauss(.5), py), shade([PLUM, PLUM, ROSE, NAVY], rng.random()), "knot", 1, r * 10 + i)
    a = np.linspace(0, 1, 60); rows(np.stack([x + a * 46, y - 90 - 34 * np.sqrt(a)], 1), 14, RUST, "stem", 1.1, 2, 2.6, 0)
def cross(x, y):
    art = ["..rr...rr..", ".rrrr.rrrr.", "rrrrrrrrrrr", "rrrrgrgrrrr", "rrrgggggrrr", ".rrrgggrrr.", "..rrrgrrr..", "...rrrrr...", "....rrr....", ".....r....."]; g = 25
    for order, sl in ((0, 0), (1, 1)):
        for j, l in enumerate(art):
            for i, ch in enumerate(l):
                if ch == ".": continue
                a, b = x + (i - 5.5) * g + 1.5, y + (j - 5) * g + 1.5; s = g - 3; st((a, b + s) if not sl else (a, b), (a + s, b) if not sl else (a + s, b + s), {"r": RED, "g": GOLD}[ch], "cross", 1.0, j * 100 + (i if not sl else 50 + i))
def weave(x, y):
    r = 128; n = int(2 * r / (G * 1.7)); g = 2 * r / n
    for j in range(n): v = -r + (j + .5) * g; u = r * math.sqrt(1 - (v / r) ** 2); st((x - u * 1.25, y + v), (x + u * 1.25, y + v), AMBER, "weave", 1.25, j)
    for i in range(int(2 * r * 1.25 / g)):
        u = -r * 1.25 + (i + .5) * g; v = r * math.sqrt(max(0, 1 - (u / r / 1.25) ** 2)); j0 = 2 * (i % 2)
        for k in range(-1, n, 4): a, b = max(-v, -r + (k + j0) * g - .5), min(v, -r + (k + j0 + 2) * g + .5); st((x + u, y + a), (x + u, y + b), RUST if (i // 2) % 2 else GOLD, "weave", 1.25, 100 + i + k / 100) if b - a > 6 else None
def seed(x, y):
    P = []
    for _ in range(6000):
        a, r = rng.random() * 6.283, math.sqrt(rng.random()); p = (math.cos(a) * r * 190, math.sin(a) * r * 104)
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 24 for q in P): P.append(p)
    for i, p in enumerate(P):
        a = rng.random() * math.pi; c, s = math.cos(a) * 7.5, math.sin(a) * 7.5; col = [LEAF, LIME, OLIVE, GOLD][int(rng.integers(4))]
        for o in (-3.6, 3.6): st((x + p[0] - c - s / 7.5 * o, y + p[1] - s + c / 7.5 * o), (x + p[0] + c - s / 7.5 * o, y + p[1] + s + c / 7.5 * o), col, "seed", .95, i)
    a = np.linspace(0, 2 * math.pi, 300); rows(np.stack([x + np.cos(a) * 214, y + np.sin(a) * 126], 1), 15, LEAF, "stem", 1.0, 2, 2.6, 900)
def blanket(x, y):                              # a scalloped edge
    for j in range(3):
        cx = x + (j - 1) * 160
        A = np.linspace(math.pi, 0, 27); e = [(cx + math.cos(a) * 78, y - 50 + math.sin(a) * 118) for a in A]; i_ = [(cx + math.cos(a) * 44, y - 50 + math.sin(a) * (74 - 30 * (k % 2))) for k, a in enumerate(A)]
        for k in range(27): st(i_[k], e[k], [ROSE, PLUM, BLUE][j], "blanket", 1, j * 100 + k); st(e[k], e[k + 1], [ROSE, PLUM, BLUE][j], "blanket", 1.05, j * 100 + k + .5) if k < 26 else None
def herringbone(x, y):
    for r, (c, dy, h) in enumerate(((TEAL, -62, 78), (AMBER, 48, 78))):
        g = 34
        for i in range(14):
            a = x - 246 + i * g; up = i % 2; y0, y1 = y + dy - h / 2, y + dy + h / 2; st((a, y1 if not up else y0), (a + g * 1.45, y0 if not up else y1), c, "herringbone", 1.1, r * 100 + i)
def feather(x, y):
    for r, (c, dy) in enumerate(((LEAF, -58), (OLIVE, 58))):
        px, py = x - 240, y + dy
        for i in range(13): s = 1 if i % 2 else -1; nx, ny = x - 240 + (i + 1) * 36, y + dy + s * 13; st((px, py + s * 40), (nx, ny), c, "feather", 1.05, r * 100 + i); st((px, py), (nx, ny), c, "feather", 1.05, r * 100 + i + .5); px, py = nx, ny
def couching(x, y):                             # a thick thread laid down, tied with a thin one
    a = np.linspace(0, 1, 400); q = np.stack([x - 236 + a * 472, y + 100 * np.sin(a * 4 * math.pi) * (1 - .15 * a)], 1); f, L = resample(q, 1.0); t = np.gradient(f, axis=0); t /= np.hypot(*t.T)[:, None]
    for o in (-1, 0, 1):
        g = f + np.stack([-t[:, 1], t[:, 0]], 1) * o * 7.4; [st(g[i], g[min(i + 34, len(g) - 1)], [GOLD, CREAM, GOLD][o + 1], "couching", 1.22, i / 1000) for i in range(0, len(g) - 2, 30)]
    for i in range(14, len(f) - 5, 26): n = np.array([-t[i, 1], t[i, 0]]) * 15.5; st(f[i] - n, f[i] + n, RED, "couching", .8, 10 + i / 1000)


GRID = [("satin", satin), ("longshort", longshort), ("fishbone", fishbone), ("stem", stem), ("back", back), ("running", running), ("chain", chain), ("daisy", daisy),
        ("knot", knot), ("cross", cross), ("weave", weave), ("seed", seed), ("blanket", blanket), ("herringbone", herringbone), ("feather", feather), ("couching", couching)]
NAMES = dict(satin="Satin", longshort="Long & short", fishbone="Fishbone", stem="Stem", back="Back", running="Running", chain="Chain", daisy="Lazy daisy", knot="French knots", cross="Cross", weave="Weave", seed="Seed", blanket="Blanket", herringbone="Herringbone", feather="Feather", couching="Couching")


def label(text, x, y, col, h=2.0):
    f = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX; (tw, th), _ = cv2.getTextSize(text, f, h * 2, 3); im = np.zeros((th * 3, tw + 80), np.uint8); cv2.putText(im, text, (40, th * 2), f, h * 2, 255, 3)
    for p, c in merge_paths(skeleton_paths(skeletonize(im > 100))[0]):
        if len(p) < 6 and not c: continue
        q = smooth_path(p.astype(float), c, 2.0) / 2 + [x - tw / 4 - 20, y - th]; q = np.concatenate([q, q[:1]]) if c else q; rows(q, 11, col, "back", .62, 1, 0, 2000 + q[0, 0] / 10)


def main():
    global cell
    mx, my = 60, 50; cw, ch = (W - 2 * mx) / 4, (H - 2 * my) / 4
    for i, (k, fn) in enumerate(GRID):
        cell = i; x, y = mx + (i % 4 + .5) * cw, my + (i // 4 + .5) * ch; fn(x, y - 34); label(NAMES[k], x, y + 176, INK); cells[TYPES[k]] = [round(x), round(y)]
    A = np.array(R, float); t = np.zeros(len(A))
    for i in range(len(GRID)): m = np.flatnonzero(A[:, 7] == i); m = m[np.argsort(A[m, 8], kind="stable")]; t[m] = i / 16 * .42 + .56 * np.linspace(0.02, 1, len(m))
    d = np.lexsort((A[:, 8], A[:, 7])); A, t = A[d], t[d]; q16 = lambda v: np.clip(np.round(v / max(W, H) * 65535), 0, 65535).astype("<u2")
    rec = np.zeros(len(A), np.dtype([("a", "<u2", 4), ("t", "<u2"), ("c", "u1"), ("k", "u1"), ("w", "u1"), ("s", "u1"), ("r", "<u2")]))
    rec["a"] = q16(A[:, :4]); rec["t"] = np.round(t * 65535); rec["c"] = A[:, 4]; rec["k"] = A[:, 5]; rec["w"] = np.clip(np.round(A[:, 6] * 16), 1, 255); rec["s"] = rng.integers(0, 256, len(A)); rec["r"] = A[:, 7]
    rec.tofile(ROOT + "/data/sampler.bin")
    cov = np.zeros((H, W), np.uint8); im = np.full((H, W, 3), (196, 214, 224), np.uint8)
    for a in A:
        p, q, c = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), tuple(int(pal[int(a[4])][i:i + 2], 16) for i in (5, 3, 1))
        if a[5] == 8: cv2.circle(cov, p, int(a[2] - a[0]), 255, -1); cv2.circle(im, p, int(a[2] - a[0]), c, -1, cv2.LINE_AA)
        else: cv2.line(cov, p, q, 255, 8); cv2.line(im, p, q, tuple(int(v * .6) for v in c), max(2, int(8 * a[6])), cv2.LINE_AA); cv2.line(im, p, q, c, max(1, int(5 * a[6])), cv2.LINE_AA)
    cv2.imwrite(ROOT + "/data/sampler.cov.png", cv2.resize(cov, (W // 4, H // 4), interpolation=cv2.INTER_AREA)); cv2.imwrite(ROOT + "/img/sampler_thumb.webp", cv2.resize(im, (360, int(360 * H / W)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 82])
    if len(sys.argv) > 1: cv2.imwrite(sys.argv[1], im)
    n = np.bincount(A[:, 5].astype(int), minlength=20); json.dump(dict(page="sampler", w=W, h=H, ink=0, stitches=len(rec), sp=G, cloth="#e0d6c4", threads=pal, use=np.bincount(A[:, 4].astype(int), minlength=len(pal)).tolist(), kinds={k: int(n[v]) for k, v in TYPES.items() if n[v]}, cells=cells), open(ROOT + "/data/sampler.json", "w"))
    print("sampler", len(rec), "stitches", len(pal), "threads")


if __name__ == "__main__":
    main(); from build import merge; merge()
