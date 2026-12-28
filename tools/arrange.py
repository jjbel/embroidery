"""Move Ajji's motifs about so a page fits a screen, instead of the shape of her notebook.

Each motif keeps its size and stays upright; only its place changes. Four arrangements are made per page
(two for desktops, one for tablets, one for phones) and the web page takes whichever fits the window best.
    python tools/arrange.py [--debug=DIR] [page ...]
Writes the motif number of every stitch into data/NN.bin, and `groups` + `layouts` into data/NN.json"""
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from numba import njit
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = np.dtype([("a", "<u2", 4), ("t", "<u2"), ("c", "u1"), ("k", "u1"), ("w", "u1"), ("s", "u1"), ("r", "<u2")])
ASPECTS = [2.0, 1.55, .80, .55]
CELL = 16                   # packing grid, px
SIDEWAYS = {f"{p:02d}" for p in list(range(9, 15)) + list(range(16, 36)) + [38]}         # drawn with the book turned

# What the grouping can't see for itself. All positions are fractions of the page as you read it (x right, y down).
#   gap    motifs closer than this many px count as one          bands   rows of borders, parted at these heights
#   poly   everything inside this outline is one motif           drop    boxes to leave out (edges of the scan)
#   join   points whose motifs belong together                   turn    {motif at point: degrees anticlockwise}
#   one    the whole page is a single picture                    keep    stay near where Ajji put them
SPEC = {
    "cover": dict(gap=16, keep=1, poly=[[(.0, .0), (.5, .0), (.5, .12), (.2, .38), (.0, .42)], [(.5, .0), (1, .0), (1, .46), (.73, .46), (.73, .2), (.5, .12)],
                                        [(.0, .56), (.26, .56), (.26, .78), (.5, .85), (.5, 1), (.0, 1)], [(.72, .56), (1, .56), (1, 1), (.5, 1), (.5, .85), (.72, .78)], [(.0, .12), (1, .12), (1, .85), (.0, .85)]]),
    "03": dict(gap=16, block=26, poly=[[(.0, .0), (.17, .0), (.17, .1), (.0, .1)], [(.19, .0), (.33, .0), (.33, .105), (.19, .105)], [(.345, .0), (.495, .0), (.495, .107), (.345, .107)], [(.505, .0), (.64, .0), (.64, .110), (.505, .110)], [(.645, .0), (.785, .0), (.785, .115), (.645, .115)], [(.795, .0), (.93, .0), (.93, .108), (.795, .108)],
                                     [(.02, .105), (.16, .105), (.16, .204), (.02, .204)], [(.163, .13), (.29, .13), (.29, .213), (.163, .213)], [(.305, .125), (.41, .125), (.41, .213), (.305, .213)], [(.42, .113), (.55, .113), (.55, .2), (.42, .2)], [(.553, .11), (.692, .11), (.684, .15), (.68, .203), (.553, .203)], [(.692, .11), (.80, .11), (.822, .165), (.826, .205), (.68, .205), (.684, .15)], [(.80, .095), (1, .095), (1, .2), (.828, .2), (.822, .165)],
                                     [(.0, .205), (.12, .205), (.12, .31), (.0, .31)], [(.127, .205), (.266, .205), (.266, .313), (.127, .313)], [(.27, .205), (.406, .205), (.406, .305), (.27, .305)], [(.408, .205), (.545, .205), (.545, .3035), (.408, .3035)], [(.547, .2), (.68, .2), (.68, .295), (.547, .295)], [(.68, .205), (.80, .205), (.80, .289), (.775, .299), (.68, .299)], [(.81, .205), (.98, .205), (.98, .296), (.885, .296), (.81, .28)],
                                     [(.0, .311), (.148, .311), (.148, .41), (.0, .41)], [(.148, .308), (.285, .308), (.285, .395), (.148, .395)], [(.29, .30), (.445, .30), (.445, .335), (.425, .35), (.42, .386), (.29, .386)], [(.452, .3035), (.58, .3035), (.58, .375), (.555, .3815), (.52, .383), (.50, .3865), (.468, .3805), (.468, .345), (.452, .345)], [(.61, .30), (.74, .30), (.74, .37), (.685, .379), (.65, .379), (.65, .345), (.61, .345)], [(.77, .29), (.89, .29), (.89, .3835), (.77, .3835)],
                                     [(.385, .335), (.655, .335), (.655, .44), (.385, .44)], [(.0, .395), (.36, .395), (.47, .44), (.545, .48), (.545, .53), (.46, .575), (.40, .64), (.0, .64)], [(.655, .37), (.9, .37), (1, .5), (1, .565), (.87, .60), (.86, .637), (.68, .637), (.655, .56), (.545, .56), (.545, .505), (.6, .48)],
                                     [(.34, .63), (.42, .58), (.50, .545), (.655, .565), (.675, .635), (.735, .625), (.755, .715), (.71, .738), (.60, .728), (.50, .738), (.39, .762), (.34, .765)], [(.73, .63), (1, .63), (1, .73), (.765, .73)], [(.41, .745), (.56, .725), (.72, .738), (.765, .73), (.775, .90), (.735, .98), (.70, 1), (.425, 1), (.425, .90), (.40, .80)],
                                     [(.0, .645), (.34, .645), (.34, .768), (.385, .768), (.385, .85), (.28, .89), (.25, 1), (.0, 1)], [(.285, .89), (.424, .89), (.424, 1), (.285, 1)], [(.775, .80), (1, .80), (1, 1), (.735, 1), (.745, .89)]]),
    "04": dict(gap=20, poly=[[(.0, .0), (.385, .0), (.385, .165), (.0, .165)], [(.385, .0), (.655, .0), (.655, .165), (.385, .165)], [(.655, .0), (1, .0), (1, .165), (.655, .165)]]),
    "05": dict(gap=12, poly=[[(.0, .0), (.58, .0), (.58, .16), (.70, .24), (.70, .30), (.5, .375), (.25, .30), (.0, .24)], [(.27, .555), (.70, .555), (.72, .74), (.66, .765), (.56, .80), (.47, .835), (.40, .80), (.30, .76)]]), "06": dict(gap=20),
    "07": dict(gap=20, poly=[[(.0, .0), (.51, .0), (.51, .318), (.17, .33), (.0, .325)], [(.0, .325), (.17, .33), (.51, .318), (.51, .57), (.0, .57)], [(.0, .74), (.345, .74), (.345, .98), (.0, .98)], [(.53, .53), (1, .53), (1, .68), (.86, .70), (.72, .73), (.64, .72), (.60, .68), (.53, .66)], [(.60, 1), (.60, .73), (.72, .73), (.86, .70), (1, .68), (1, 1)]]),
    "08": dict(gap=26, poly=[[(.12, .0), (.95, .0), (.95, .33), (.76, .455), (.70, .44), (.30, .44), (.12, .3)]]),
    "09": dict(bands=[.345, .668]), "10": dict(bands=[.263, .53, .765]), "11": dict(bands=[.28, .50, .74]), "12": dict(bands=[.253, .467, .679]),
    "13": dict(one=1), "14": dict(one=1), "15": dict(gap=26), "16": dict(gap=12), "17": dict(gap=20, spin=2.4, poly=[[(.30, .64), (.52, .60), (.70, .645), (.775, .655), (.98, .74), (.98, 1), (.30, 1)]]),
    "18": dict(bands=[.143], spin=99), "19": dict(gap=20, poly=[[(.335, .0), (.72, .0), (.72, 1), (.235, 1), (.235, .33), (.325, .17)]]), "20": dict(gap=20, drop=[(0, .965, 1, 1)]), "21": dict(gap=20, drop=[(0, .97, 1, 1)]),
    "22": dict(gap=20, poly=[[(.0, .665), (.38, .69), (.60, .665), (1, .665), (1, 1), (.0, 1)]]), "23": dict(bands=[.326, .705]),
    "24": dict(bands=[.327, .575, .82], poly=[[(.815, .57), (.905, .60), (.905, .64), (.965, .60), (.965, .78), (.815, .78)]], into={0: 2}), "25": dict(bands=[.2385, .479, .738], drop=[(0, 0, .013, 1)]),
    "26": dict(bands=[.298, .467, .722], drop=[(0, .975, 1, 1)]), "27": dict(bands=[.275, .60]), "28": dict(bands=[.407, .66], drop=[(0, 0, .013, 1)]), "29": dict(bands=[.268, .585]),
    "30": dict(gap=20, poly=[[(.0, .55), (.262, .55), (.262, .98), (.0, .98)]], drop=[(0, .965, 1, 1), (0, 0, .012, .2)], turn=[(.80, .73, 90)]), "31": dict(bands=[.258, .53, .79]),
    "32": dict(gap=20, poly=[[(.0, .60), (.43, .60), (.43, .96), (.0, .96)]]), "33": dict(gap=20), "34": dict(gap=26),
    "35": dict(gap=20, drop=[(0, .965, 1, 1)], poly=[[(.455, .0), (1, .0), (1, .52), (.86, .59), (.64, .59), (.645, .485), (.455, .505)]]), "36": dict(gap=26), "37": dict(gap=26), "38": dict(gap=20, poly=[[(.52, .0), (1, .0), (1, 1), (.52, 1)]]),
    "39": dict(bands=[.265, .455, .60, .80]), "40": dict(gap=20), "41": dict(gap=26), "42": dict(gap=20, poly=[[(.0, .0), (.40, .0), (.40, 1), (.0, 1)], [(.72, .58), (1, .58), (1, 1), (.72, 1)], [(.72, .0), (1, .0), (1, .52), (.79, .52), (.72, .42)], [(.40, .2), (.72, .2), (.79, .53), (.79, 1), (.40, 1)]]),
    "43": dict(gap=20, poly=[[(0.0, .0), (0.585, .0), (0.585, 1), (0.0, 1)], [(0.585, .0), (1, .0), (1, 1), (0.585, 1)]]), "44": dict(bands=[.265, .565, .725]), "45": dict(bands=[.325, .585, .845]), "46": dict(bands=[.225, .465, .63]), "47": dict(gap=12, poly=[[(0.0, .0), (0.205, .0), (0.205, 1), (0.0, 1)], [(0.205, .0), (0.42, .0), (0.42, 1), (0.205, 1)], [(0.42, .0), (1, .0), (1, 1), (0.42, 1)]]),
    "48": dict(gap=20, poly=[[(.6, .0), (1, .0), (1, .28), (.6, .28)], [(.0, .19), (.6, .19), (.6, .3), (1, .3), (1, 1), (.0, 1)]]), "49": dict(gap=8, poly=[[(.425, .17), (.95, .17), (.95, .37), (.425, .37)], [(.0, .0), (.425, .0), (.425, .37), (.6, .37), (.6, .495), (.0, .495)], [(.0, .495), (1, .495), (1, 1), (.0, 1)]]),
    "50": dict(gap=20), "51": dict(one=1), "52": dict(one=1), "53": dict(one=1), "54": dict(gap=20, poly=[[(0.0, .0), (0.468, .0), (0.468, 1), (0.0, 1)], [(0.468, .0), (1, .0), (1, 1), (0.468, 1)]]), "55": dict(one=1), "56": dict(gap=20, poly=[[(0.0, .0), (0.617, .0), (0.617, 1), (0.0, 1)], [(0.617, .0), (1, .0), (1, 1), (0.617, 1)]]), "57": dict(one=1),
    "sampler": dict(one=1), "title": dict(one=1), "title-chain": dict(one=1), "title-cross": dict(one=1), "title-knot": dict(one=1),
}


def load(name):
    m = json.load(open(f"{ROOT}/data/{name}.json")); r = np.fromfile(f"{ROOT}/data/{name}.bin", REC); return m, r


def groups(name, m, r, sp):
    """-> motif number per record (-1: leave out)"""
    W, H = m["w"], m["h"]; k = max(W, H) / 65535; A = r["a"] * k; rot = name in SIDEWAYS
    mx, my = (A[:, 0] + A[:, 2]) / 2, (A[:, 1] + A[:, 3]) / 2; knot = r["k"] == 8; mx[knot], my[knot] = A[knot, 0], A[knot, 1]
    ux, uy = (1 - my / H, mx / W) if rot else (mx / W, my / H)                      # as you read it
    out = np.zeros(len(r), int); f = 4
    if not sp.get("one"):
        M = np.zeros((H // f + 2, W // f + 2), np.uint8)
        for a, kn in zip(A / f, knot): cv2.circle(M, (int(a[0]), int(a[1])), 2, 255, -1) if kn else cv2.line(M, (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), 255, 1)
        D = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(sp.get("gap", 20) / 2 / f) + 1,) * 2))
        n, l = cv2.connectedComponents(D, connectivity=4); g = l[(my / f).astype(int), (mx / f).astype(int)]
        own = np.full(len(r), -1); base = 1000
        for i, p in enumerate(sp.get("poly", [])):
            q = np.array(p, np.float32); inside = np.array([cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0 for x, y in zip(ux, uy)]); own[inside & (own < 0)] = base + i
        if "bands" in sp:
            b = np.digitize(uy, sp["bands"]); cnt = np.zeros((n, len(sp["bands"]) + 1)); np.add.at(cnt, (g, b), 1)
            whole = cnt.max(1) > .9 * cnt.sum(1); g = np.where(whole[g], cnt.argmax(1)[g], b)
            for i, to in sp.get("into", {}).items(): own[own == base + i] = to
            g = np.where(own >= 0, own, g)
        else:
            tot = np.bincount(g, minlength=n); cnt = np.zeros((n, len(sp.get("poly", [])) + 1)); np.add.at(cnt, (g, np.where(own >= 0, own - base + 1, 0)), 1)
            whole = cnt.max(1) > .85 * tot; pick = cnt.argmax(1)                     # a motif mostly inside an outline goes with it whole
            g = np.where(whole[g], np.where(pick[g] > 0, base + pick[g] - 1, g), np.where(own >= 0, own, g))
        for pts in sp.get("join", []):
            ids = [g[np.argmin((ux - x) ** 2 + (uy - y) ** 2)] for x, y in pts]; g = np.where(np.isin(g, ids), ids[0], g)
        # crumbs go with the nearest motif
        ids, inv, c = np.unique(g, return_inverse=True, return_counts=True); small = sp.get("small", .012) * len(r); big = (c >= min(small, c.max())) | (ids >= base) & (c > 30)
        if not big.all():
            P = np.stack([mx, my], 1); B = np.flatnonzero(big[inv]); B = B[::max(1, len(B) // 6000)]
            for i in np.flatnonzero(~big):
                w = np.flatnonzero(inv == i); d = ((P[w[::max(1, len(w) // 40)]][:, None] - P[B][None]) ** 2).sum(2); g[w] = g[B[d.min(0).argmin()]]
        ids, out = np.unique(g, return_inverse=True)
        cy = [ids[i] - 5000 if sp.get("block") and ids[i] >= 1000 else np.median(uy[out == i]) * 8 // 1 + np.median(ux[out == i]) for i in range(len(ids))]; out = np.argsort(np.argsort(cy))[out]      # number them in reading order
    for x0, y0, x1, y1 in sp.get("drop", []): out = np.where((ux > x0) & (ux < x1) & (uy > y0) & (uy < y1), -1, out)
    return out, A, ux, uy


@njit(cache=True)
def fits(occ, ys, xs, h, w, H, W, ok):
    for y in range(H - h + 1):
        for x in range(W - w + 1):
            good = True
            for k in range(len(ys)):
                if occ[y + ys[k], x + xs[k]]: good = False; break
            ok[y, x] = good


@njit(cache=True)
def clearance(D, ys, xs, y0, x0, h, w, H, W, R):
    """of the places within R of here, the one with most room round it"""
    best = -1.0; by = y0; bx = x0
    for y in range(max(0, y0 - R), min(H - h, y0 + R) + 1):
        for x in range(max(0, x0 - R), min(W - w, x0 + R) + 1):
            m = 1e9
            for k in range(len(ys)):
                v = D[y + ys[k], x + xs[k]]
                if v < m:
                    m = v
                    if m <= best: break
            m -= .02 * (abs(y - y0) + abs(x - x0))
            if m > best: best = m; by = y; bx = x
    return by, bx, best


def cells(m):
    e = m & ~(cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((3, 3)))[1:-1, 1:-1] > 0); rng = np.random.default_rng(0)
    ey, ex = np.nonzero(e); iy, ix = np.nonzero(m[::3, ::3]); ys, xs = np.r_[ey, iy * 3], np.r_[ex, ix * 3]; o = rng.permutation(len(ys)); return ys[o].astype(np.int32), xs[o].astype(np.int32)


def room(H, W, pane):
    occ = np.zeros((H, W), bool)
    if pane and W > H: occ[int(H * .80):, :int(W * .215)] = 1; occ[:int(H * .06), :int(W * .12)] = 1
    return occ


def pack(masks, asp, pane, tries=60, keep=None, seed=0, at_h=None, secs=5, first=None):
    """smallest canvas of this shape that holds every motif. masks: list of bool arrays, already grown by half the gap"""
    rng = np.random.default_rng(seed); C = [cells(m) for m in masks]; ar = np.array([m.sum() for m in masks], float); n = len(masks)
    fit = max(max(m.shape[0], m.shape[1] / asp) for m in masks); h = max(fit * 1.0, math.sqrt(ar.sum() / asp / .98)); best = None; hi = h * 2.6; t0 = time.time(); cur = at_h or h * 1.25; miss = 0
    for t in range(tries * 6):
        if miss > tries or time.time() - t0 > secs: break
        H, W = int(math.ceil(cur)), int(math.ceil(cur * asp)); occ = room(H, W, pane); pos = [None] * n; good = True
        order = np.argsort(-ar * np.exp(rng.normal(0, .35 if t % 4 else .02, n))); mode = t % 5
        if first is not None: order = np.r_[first, order[order != first]]
        for i in order:
            m = masks[i]; a, b = m.shape
            if a > H or b > W: good = False; break
            ok = np.zeros((H, W), bool); fits(occ, *C[i], a, b, H, W, ok); y, x = np.nonzero(ok)
            if not len(y): good = False; break
            cy, cx = y + a / 2, x + b / 2; left = np.minimum(cx, W - cx) / W; top = np.minimum(cy, H - cy) / H
            if keep is not None: c = np.hypot(cx - keep[i][0] * W, cy - keep[i][1] * H)
            elif mode == 0: c = cx + cy * .01
            elif mode == 1: c = cy + cx * .01
            elif mode == 2: c = left + top
            elif mode == 3: c = np.minimum(left, top) + .15 * left
            else: c = np.hypot((cx - rng.random() * W) / W, (cy - rng.random() * H) / H)
            j = int(np.argmin(c + rng.random(len(c)) * 1e-3)); pos[i] = (int(y[j]), int(x[j])); occ[y[j]:y[j] + a, x[j]:x[j] + b] |= m
        if good and at_h: return cur, H, W, pos
        if good: best = (cur, H, W, pos); cur = max(h, cur * .965); miss = 0
        else:
            miss += 1
            if not best and not at_h and miss % 8 == 0: cur *= 1.13                   # too tight to start with
        if best and best[0] <= h * 1.001: break
    return best


def stack(size, asp, gap):
    """rows of borders: straight columns, evenly spaced. -> canvas, centre and scale of each"""
    n = len(size); best = None; L = np.median([s[0] for s in size])
    for c in (1, 2, 3):
        if c > n: break
        f = [float(np.clip(L / s[0], .8, 1.3)) for s in size]; hs = [s[1] * k for s, k in zip(size, f)]; per = sum(hs) / c + gap * n / c
        cols = [[]]; y = 0
        for i in range(n):
            if y + hs[i] / 2 > per and len(cols) < c: cols.append([]); y = 0
            cols[-1].append(i); y += hs[i] + gap
        wd = [max(size[i][0] * f[i] for i in q) for q in cols]; W = sum(wd) + gap * 1.6 * (len(cols) - 1) + gap; H = max(sum(hs[i] for i in q) + gap * len(q) for q in cols); h = max(H, W / asp)
        if best is None or h < best[0]: best = (h, cols, wd, f, hs)
    h, cols, wd, f, hs = best; W = h * asp; spare = (W - sum(wd)) / (len(cols) + 1); at = [None] * n; x = spare
    for q, w in zip(cols, wd):
        g = (h - sum(hs[i] for i in q)) / (len(q) + .4); y = g * .7
        for i in q: at[i] = (x + w / 2, y + hs[i] / 2, f[i]); y += hs[i] + g
        x += w + spare
    return h, W, at


def blocked(nb, cols, G, mask, gap, asp, n):
    """the first nb motifs are letters: they stay in order, in rows, and the rest is packed round them"""
    cw, ch = 214, 262; rows = -(-nb // cols); bw, bh = cols * cw, rows * ch; L = np.ones((int(bh / CELL) + 1, int(bw / CELL) + 1), bool); ms = [mask(i, 0, gap) for i in range(nb, n)]
    b = pack([L] + [q[0] for q in ms], asp, asp > 1, secs=9, first=0); K = [1.0] * (n - nb); ar = [G[i][1][0] * G[i][1][1] for i in range(nb, n)]
    for f in (1.8, 1.6, 1.45, 1.3, 1.15):
        K2 = [float(np.clip((max(ar) / a) ** .5, 1, f)) for a in ar]; m2 = [mask(i, 0, gap, k) for i, k in zip(range(nb, n), K2)]; b2 = pack([L] + [q[0] for q in m2], asp, asp > 1, at_h=b[0] * 1.03, tries=40, secs=3, first=0)
        if b2: K, ms, b = K2, m2, b2; break
    H, W, pos = spread([L] + [q[0] for q in ms], b, asp > 1); y0, x0 = pos[0][0] * CELL, pos[0][1] * CELL; at = []
    for i in range(nb):
        r, c = divmod(i, cols); k = min(cols, nb - r * cols); at.append([round(x0 + (c + .5) * bw / k if k < cols and k > cols * .6 else x0 + bw / 2 + (c - (k - 1) / 2) * cw, 1), round(y0 + (r + .5) * ch, 1), 0, 1.0])
    for i in range(nb, n): j = i - nb; at.append([round(pos[j + 1][1] * CELL - ms[j][1][0], 1), round(pos[j + 1][0] * CELL - ms[j][1][1], 1), 0, round(K[j], 3)])
    return dict(w=W * CELL, h=H * CELL, at=at)


def spread(masks, best, pane, rounds=14):
    """share out the spare room evenly"""
    _, H, W, pos = best; C = [cells(m) for m in masks]; pos = list(pos); H2, W2 = H, W
    for r in range(rounds):
        for i in np.random.default_rng(r).permutation(len(masks)):
            occ = room(H2, W2, pane)
            for j, m in enumerate(masks):
                if j != i: y, x = pos[j]; occ[y:y + m.shape[0], x:x + m.shape[1]] |= m
            D = ndi.distance_transform_edt(np.pad(~occ, 1)).astype(np.float32)[1:-1, 1:-1]; a, b = masks[i].shape
            y, x, _ = clearance(D, *C[i], *pos[i], a, b, H2, W2, 9 if r < 10 else 4); pos[i] = (y, x)
    return H2, W2, stretch(masks, pos, H2, W2, pane)


def stretch(masks, pos, H, W, pane):
    """centre the arrangement and draw it out to the edges, as far as nothing touches"""
    def free(q):
        occ = room(H, W, pane)
        for (y, x), m in zip(q, masks):
            if y < 0 or x < 0 or y + m.shape[0] > H or x + m.shape[1] > W: return False
            o = occ[y:y + m.shape[0], x:x + m.shape[1]]
            if (o & m).any(): return False
            o |= m
        return True
    if not free(pos): return pos
    for ax, L in ((1, W), (0, H)):
        s = np.array([m.shape[ax] for m in masks]); p = np.array([q[ax] for q in pos]); c = p + s / 2; lo, hi = p.min(), (p + s).max(); edge = 2 if hi - lo < L - 4 else 0
        for f in np.arange(1.7, .99, -.05):
            c2 = (c - (lo + hi) / 2) * f; a, b = (c2 - s / 2).min(), (c2 + s / 2).max()
            if b - a > L - 2 * edge: continue
            done = False
            for sh in (0, 2, 4, 7, 10, 14, 18):                             # middle, or a little to the right to clear the label
                v = np.round(c2 - s / 2 + (L - a - b) / 2 + (sh if ax else -sh)).astype(int); q = [(y, int(w)) if ax else (int(w), x) for (y, x), w in zip(pos, v)]
                if free(q): pos = q; done = True; break
            if done: break
    return pos


def arrange(name, debug=None):
    m, r = load(name); sp = dict(SPEC.get(name, {}), **m.get("spec", {})); g, A, ux, uy = groups(name, m, r, sp)
    if (g < 0).any(): r, A, ux, uy, ink = r[g >= 0], A[g >= 0], ux[g >= 0], uy[g >= 0], int((g[:m["ink"]] >= 0).sum()); g = g[g >= 0]; m["ink"] = ink; m["stitches"] = len(r) - ink; m["kinds"] = {k: v for k, v in m["kinds"].items()}
    n = int(g.max()) + 1; r["r"] = g; rot0 = 90 if name in SIDEWAYS else 0; knot = r["k"] == 8; turn = np.full(n, float(rot0))
    for x, y, d in sp.get("turn", []): turn[g[np.argmin((ux - x) ** 2 + (uy - y) ** 2)]] -= d              # degrees clockwise on the screen
    B, G = [], []
    for i in range(n):
        a = A[g == i]; kn = knot[g == i]; p = np.r_[a[:, :2], a[~kn, 2:]]; lo, hi = p.min(0) - 6, p.max(0) + 6; B.append((a, kn)); G.append([(lo + hi) / 2, hi - lo])
    def mask(i, deg, gap, k=1.0):
        a, kn = B[i]; c, s = G[i]; s = s * k; t = math.radians(deg); R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])         # y is down, so this turns clockwise
        p = (a.reshape(-1, 2) - c) * k @ R.T; w, h = (s if abs(math.cos(t)) > .7 else s[::-1]) if abs(abs(math.cos(t)) - .5) > .3 else np.abs(p).max(0) * 2; pad = gap / 2 + CELL
        M = np.zeros((int((h + 2 * pad) / CELL) + 1, int((w + 2 * pad) / CELL) + 1), np.uint8); q = ((p + [w / 2 + pad, h / 2 + pad]) / CELL).reshape(-1, 4)
        for v, k_ in zip(q, kn): cv2.line(M, (int(v[0]), int(v[1])), (int(v[0]), int(v[1])) if k_ else (int(v[2]), int(v[3])), 1, 1)
        M = cv2.morphologyEx(np.pad(M, 6), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))[6:-6, 6:-6]          # don't thread one motif through another
        e = max(1, int(round(gap / 2 / CELL))); M = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2)) > 0
        ys, xs = np.nonzero(M); y0, x0 = ys.min(), xs.min(); return M[y0:ys.max() + 1, x0:xs.max() + 1], ((x0 * CELL) - (w / 2 + pad), (y0 * CELL) - (h / 2 + pad))
    base = [1.0] * n
    for x, y, f in sp.get("size", []): base[g[np.argmin((ux - x) ** 2 + (uy - y) ** 2)]] = f
    lay = []; ux_, uy_ = [np.median(ux[g == i]) for i in range(n)], [np.median(uy[g == i]) for i in range(n)]
    for asp in ASPECTS:
        opts = []; upright = [G[i][1] if turn[i] % 180 == 0 else G[i][1][::-1] for i in range(n)]; strip = [s[0] / s[1] > sp.get('spin', 3.2) for s in upright]; gap = 44
        if n > 1 and all(s[0] / s[1] > 2.4 for s in upright):                                                                         # a page of borders. On a phone they may run downwards; letters never turn
            best = min(((*stack(upright if not v else [q for q in upright], asp if not v else 1 / asp, 42), v) for v in ((0, 1) if asp < 1 else (0,))), key=lambda o: min(o[0], o[1]) if asp < 1 else o[0])
            h, w, at, v = best
            if v: h, w, at = w, h, [(h - y, x, k) for x, y, k in at]
            lay.append(dict(w=round(w), h=round(h), at=[[round(x, 1), round(y, 1), int(turn[i] + 90 * v) % 360, round(k, 3)] for i, (x, y, k) in enumerate(at)])); continue
        nb = sp.get("block", 0); cols = {2.0: 13, 1.55: 9, .80: 7, .55: 6}[asp]
        if nb: lay.append(blocked(nb, cols, G, mask, gap, asp, n)); continue
        keep = [(ux_[i], uy_[i]) for i in range(n)] if sp.get("keep") else None; area = [s[0] * s[1] for s in upright]; top = max(area)
        for spin in ((0, 1) if asp < 1 and any(strip) and name != "03" else (0,)):
            deg = [turn[i] + (90 if spin and strip[i] else 0) for i in range(n)]; ms = [mask(i, deg[i], gap, base[i]) for i in range(n)]
            for pane in ((1, 0) if asp > 1 and n > 1 else (0,)):
                b = pack([q[0] for q in ms], asp, pane, keep=keep)
                if b: opts.append((b[0] * (1 if pane or asp < 1 or n == 1 else 1.09), spin, pane, deg, ms, b))
        _, spin, pane, deg, ms, b = min(opts, key=lambda o: o[0]); K = base
        if n > 1 and not sp.get("keep"):                                                                 # let the small ones grow into the room that's left
            for f in (2.1, 1.9, 1.7, 1.5, 1.35, 1.2, 1.1):
                K2 = [float(np.clip(min((top * (.8 if asp > 1 else 1.4) / max(area[i], 1)) ** .5, b[2] * CELL * .9 / max(upright[i][0], 1)), 1, f)) for i in range(n)]; m2 = [mask(i, deg[i], gap, K2[i]) for i in range(n)]; b2 = pack([q[0] for q in m2], asp, pane, at_h=b[0] * 1.02, tries=26, secs=1.5)
                if b2: K, ms, b = K2, m2, b2; break
        H, W, pos = spread([q[0] for q in ms], b, pane) if n > 1 else b[1:]
        if n == 1: a_, b_ = ms[0][0].shape; pos = [((H - a_) // 2, (W - b_) // 2)]
        at = [[round(pos[i][1] * CELL - ms[i][1][0], 1), round(pos[i][0] * CELL - ms[i][1][1], 1), int(deg[i]) % 360, round(K[i], 3)] for i in range(n)]
        lay.append(dict(w=W * CELL, h=H * CELL, at=at))
    m["groups"] = [[round(float(v), 1) for v in (*c, *s)] for c, s in G]; m["layouts"] = lay; m["turn"] = rot0
    r.tofile(f"{ROOT}/data/{name}.bin"); json.dump(m, open(f"{ROOT}/data/{name}.json", "w"))
    A2 = r["a"] * (max(m["w"], m["h"]) / 65535); th = picture(m, r, A2, g, 230, only=0); cv2.imwrite(f"{ROOT}/img/{name}_thumb.webp", th, [cv2.IMWRITE_WEBP_QUALITY, 80])
    if debug: os.makedirs(debug, exist_ok=True); cv2.imwrite(f"{debug}/lay_{name}.jpg", picture(m, r, A, g))
    return f"{name}: {n} motifs, " + "  ".join(f"{l['w']}x{l['h']}" for l in lay)


def picture(m, r, A, g, hh=460, only=None):
    col = [tuple(int(c[i:i + 2], 16) for i in (5, 3, 1)) for c in m["threads"]]; bg = tuple(int(m["cloth"][i:i + 2], 16) for i in (5, 3, 1)); T = []
    for l in m["layouts"][only:None if only is None else only + 1]:
        s = hh / l["h"] * 2; im = np.full((hh * 2, int(l["w"] * s), 3), bg, np.uint8); P = np.array(l["at"], float)
        c = np.array([q[:2] for q in m["groups"]]); t = np.radians(P[g, 2]); co, si = np.cos(t), np.sin(t)
        def tr(p): d = (p - c[g]) * P[g, 3:4]; return np.stack([d[:, 0] * co - d[:, 1] * si + P[g, 0], d[:, 0] * si + d[:, 1] * co + P[g, 1]], 1) * s
        a, b = tr(A[:, :2]), tr(A[:, 2:])
        for i in range(m["ink"], len(r)):
            p, q = (int(a[i, 0]), int(a[i, 1])), (int(b[i, 0]), int(b[i, 1]))
            if r["k"][i] == 8: cv2.circle(im, p, max(1, int(6 * s)), col[r["c"][i]], -1)
            else: cv2.line(im, p, q, col[r["c"][i]], max(1, int(round(3.6 * s))))
        im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); T += [im, np.full((hh, 8, 3), 255, np.uint8)]
        if only is not None: return im
    o = np.hstack(T); cv2.putText(o, m["page"], (8, 30), 0, 1, (255, 255, 255), 5); cv2.putText(o, m["page"], (8, 30), 0, 1, (0, 0, 0), 2); return o


if __name__ == "__main__":
    a = sys.argv[1:]; dbg = a.pop(0)[8:] if a and a[0].startswith("--debug=") else None
    from concurrent.futures import ProcessPoolExecutor
    names = a or sorted(k for k in json.load(open(ROOT + "/data/index.json")) if os.path.exists(f"{ROOT}/data/{k}.bin") and k not in ("alphabet", "wreaths", "kasuti", "ilkal", "night"))      # those bring their own layouts
    arrange(names[0], dbg)                                                          # compiles once, before the others start
    with ProcessPoolExecutor(8) as ex:
        for s in ex.map(arrange, names, [dbg] * len(names)): print(s, flush=True)
    from build import merge; merge()
