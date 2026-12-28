"""Letters and wreaths for the monogram page.   python tools/alphabet.py [--debug=DIR]     (after tools/build.py)
Page 3's flowered letters are sewn again at three times the size, one motif each; the wreaths are lifted, stitch for stitch, from four other pages."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from trace_page import ROOT, BOOK, S, scan_page, align, trace
from arrange import SPEC, load
K, CELL, COLS = 2.6, 660, 7                      # enlargement of the page, size of one letter's square in working pixels, letters in a row


def letters(debug=None):
    col = cv2.imread(BOOK + "Colour Version/03.png"); h, w = col.shape[:2]; scan = cv2.resize(scan_page(3), (w * 3, h * 3), interpolation=cv2.INTER_AREA)
    g = cv2.resize(scan, (w * S, h * S), interpolation=cv2.INTER_AREA).min(2).astype(np.float32); bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((25, 25))), (0, 0), 20); col = align(col, 1 - g / np.maximum(bg, 60) > .3)[0]
    m, r = load("03"); a = r["a"] * (max(m["w"], m["h"]) / 65535); mid = (a[:, :2] + a[:, 2:]) / 2; rows = -(-26 // COLS); c = CELL // S
    cloth = np.array([int(m["cloth"][i:i + 2], 16) for i in (5, 3, 1)], np.uint8); C = np.tile(cloth, (rows * c, COLS * c, 1)); N = np.full((rows * CELL, COLS * CELL, 3), 255, np.uint8); size = []
    for i in range(26):
        x, y, ww, hh = m["groups"][i]; oy, ox = i // COLS, i % COLS; own = np.zeros((h * S, w * S), np.uint8); q = r["r"] == i
        for v in a[q].astype(int): cv2.line(own, (v[0], v[1]), (v[2], v[3]), 255, 9)
        own = cv2.dilate(own, np.ones((13, 13))); k = min(K, (CELL - 44) / max(ww, hh))
        def cut(im, s, n):                       # the letter's own square, enlarged; s: this picture's pixels per working pixel
            A = np.float32([[k * n / s, 0, n * (CELL / 2 - x * k)], [0, k * n / s, n * (CELL / 2 - y * k)]]); return cv2.warpAffine(im, A, (round(CELL * n),) * 2, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        o = cut(own, 1, .5) > 100; b = cut(cv2.bilateralFilter(col, 5, 18, 2), .5, .5); z = cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); o &= ~((z[..., 0] > 60) & (np.hypot(z[..., 1], z[..., 2]) < 27));  # the pale shadow round each letter is cloth
        C[oy * c:oy * c + c, ox * c:ox * c + c][o] = b[o]
        o = cut(own, 1, 1) > 100; b = cut(scan, 1.5, 1); N[oy * CELL:(oy + 1) * CELL, ox * CELL:(ox + 1) * CELL][o] = b[o]
    print(trace("alphabet", debug, art=(C, N)))
    for e in ("ink", "col", "thumb"): os.remove(f"{ROOT}/img/alphabet_{e}.webp")
    os.remove(f"{ROOT}/vectors/alphabet.svg")
    m, r = load("alphabet"); a = r["a"] * (max(m["w"], m["h"]) / 65535); r["r"] = np.clip((a[:, 1] + a[:, 3]) / 2 // CELL, 0, rows - 1) * COLS + (a[:, 0] + a[:, 2]) / 2 // CELL; r = r[r["r"] < 26]
    r = r[r["k"] != 9]; a = r["a"] * (max(m["w"], m["h"]) / 65535); z = cv2.cvtColor(np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in m["threads"]], np.float32)[None], cv2.COLOR_RGB2LAB)[0]; pale = (z[:, 0] > 58) & (np.hypot(z[:, 1], z[:, 2]) < 25); r = r[~pale[r["c"]]]; a = r["a"] * (max(m["w"], m["h"]) / 65535); ok = np.ones(len(r), bool)
    for i in range(26):                          # crumbs of the neighbouring letters
        q = np.flatnonzero(r["r"] == i); M = np.zeros((CELL, CELL), np.uint8); o = np.array([i % COLS, i // COLS] * 2) * CELL; v = (a[q] - o).astype(int)
        for z in v: cv2.line(M, (z[0], z[1]), (z[2], z[3]), 255, 5)
        n, L = cv2.connectedComponents(cv2.dilate(M, np.ones((23, 23)))); at = np.clip((v[:, :2] + v[:, 2:]) // 2, 0, CELL - 1); c = L[at[:, 1], at[:, 0]]; cnt = np.bincount(c, minlength=n); ok[q] = cnt[c] > .10 * len(q)
    r = r[ok]; a = r["a"] * (max(m["w"], m["h"]) / 65535); G = []
    for i in range(26): b = a[r["r"] == i].reshape(-1, 2); lo, hi = b.min(0), b.max(0); G.append([round(float(v), 1) for v in (*(lo + hi) / 2, *(hi - lo))]); t = r["t"][r["r"] == i].astype(float); r["t"][r["r"] == i] = (t - t.min()) / max(np.ptp(t), 1) * 65535
    m.update(ink=0, stitches=len(r), groups=G); r.tofile(f"{ROOT}/data/alphabet.bin"); json.dump(m, open(f"{ROOT}/data/alphabet.json", "w"))


# id: page, motif, degrees clockwise to stand it up, keep only stitches outside this fraction of its radius
WREATHS = dict(blossom=("22", 0, 90, 0), berries=("22", 1, 90, 0), daisies=("57", 0, 0, .66), scallops=("38", 0, 0, .80))
def wreaths(debug=None):
    out, G, fr, th = [], [], {}, []; ox = 0; top = 0
    for j, (name, (page, g, deg, keep)) in enumerate(WREATHS.items()):
        m, r = load(page); s = max(m["w"], m["h"]) / 65535; r = r[m["ink"]:]; r = r[r["r"] == g]; a = r["a"] * s; cx, cy, w, h = m["groups"][g]; p = a.reshape(-1, 2) - [cx, cy]
        if deg == 90: p = np.stack([-p[:, 1], p[:, 0]], 1)
        lo = p.min(0) - 20; M = np.zeros(np.ptp(p, axis=0).astype(int)[::-1] + 40, np.uint8); v = (p.reshape(-1, 4) - [*lo, *lo]).astype(int)            # the wreath itself, without loose sprigs and crumbs
        for z in v: cv2.line(M, (z[0], z[1]), (z[2], z[3]), 255, 5)
        n, L = cv2.connectedComponents(cv2.dilate(M, np.ones((75, 75) if name == "daisies" else (15, 15)))); c = L[(v[:, 1] + v[:, 3]) // 2, (v[:, 0] + v[:, 2]) // 2]; cnt = np.bincount(c); ok = cnt[c] > (.04 if name == "blossom" else .1) * len(c); p = p.reshape(-1, 4)[ok].reshape(-1, 2); r = r[ok]
        lo, hi = np.percentile(p, .2, 0), np.percentile(p, 99.8, 0); c = (lo + hi) / 2; R = (hi - lo) / 2; q = ((p.reshape(-1, 2, 2).mean(1) - c) / R); d = np.hypot(*q.T); ok = d > keep; p, r = (p - c).reshape(-1, 4)[ok], r[ok].copy()
        n = int(R.max() * 2 + 40); M = np.zeros((n, n), np.uint8)                     # the largest empty circle near the middle
        for v in p: cv2.line(M, tuple(int(z + n / 2) for z in v[:2]), tuple(int(z + n / 2) for z in v[2:]), 255, 3)
        I = cv2.integral((M > 0).astype(np.uint8)).astype(float); box = []                # room for one, two or three letters: the widest box near the middle with hardly a stitch in it
        for asp in (.80, 1.62, 2.45):
            for bw in range(int(R.min() * 1.9), 80, -8):
                bh = bw / asp; q = [(I[int(y + bh / 2), int(x + bw / 2)] - I[int(y - bh / 2), int(x + bw / 2)] - I[int(y + bh / 2), int(x - bw / 2)] + I[int(y - bh / 2), int(x - bw / 2)], math.hypot(x - n / 2, y - n / 2), x, y) for x in np.arange(n / 2 - R[0] * .22, n / 2 + R[0] * .23, 14) for y in np.arange(n / 2 - R[1] * .22, n / 2 + R[1] * .23, 14) if y + bh / 2 < n and y > bh / 2 and x + bw / 2 < n and x > bw / 2]
                q = [z for z in q if z[0] < .012 * bw * bh]
                if q: _, _, x, y = min(q, key=lambda z: z[1]); box.append([float(x), float(y), bw, round(bh)]); break
        lo = p.reshape(-1, 2).min(0); w, h = np.ptp(p.reshape(-1, 2), axis=0); off = np.array([ox, 0]) - lo; rec = r.copy(); fr[name] = dict(group=j, box=[[round(x - n / 2 + float(off[0]), 1), round(y - n / 2 + float(off[1]), 1), bw, bh] for x, y, bw, bh in box])
        G.append([round(float(v), 1) for v in (ox + w / 2, h / 2, w, h)]); rec["c"] = r["c"] + len(th); rec["r"] = j; t = r["t"].astype(float); rec["t"] = (t - t.min()) / max(np.ptp(t), 1) * 65535; out.append((rec, (p.reshape(-1, 2) + off).reshape(-1, 4))); th += m["threads"]; ox += w + 40; top = max(top, h)
    M = max(ox, top); r = np.concatenate([o[0] for o in out]); r["a"] = np.round(np.concatenate([o[1] for o in out]) / M * 65535); r.tofile(ROOT + "/data/wreaths.bin")
    json.dump(dict(page="wreaths", w=round(float(ox)), h=round(float(top)), ink=0, stitches=len(r), sp=3.9, cloth="#ffffff", threads=th, kinds={}, groups=G, frames=fr), open(ROOT + "/data/wreaths.json", "w")); print(fr, len(r), len(th))


if __name__ == "__main__":
    a = sys.argv[1:]; d = a[0][8:] if a and a[0].startswith("--debug=") else None; letters(d); wreaths(d)
    from build import merge; merge()
