"""Trace one page: Ajji's ink (geometry) + Mom's colour version (colour, thread direction) -> real stitches.

    run it through tools/build.py
Outputs  data/NN.bin  (stitches), data/NN.json (cloth, thread palette, counts), vectors/NN.svg (traced line art)
"""
import sys, os, json, math
import numpy as np, cv2
from numba import njit
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK = ROOT + "/source/Ajjis Embroidery Book/"
S = 2                      # working pixels per pixel of the colour version
SP = 3.9                   # thread spacing, working px
TYPES = dict(satin=0, longshort=1, fishbone=2, stem=3, back=4, straight=5, chain=6, daisy=7, knot=8, ink=9, weave=10, cross=11)
WEAVE_PAGES = {4, 15, 19, 28, 38}      # baskets, patchwork, the hen
EDGE = {20: 70}            # pages where the rim of the photo shows: drop anything that lives only in this strip, px
CHAIN_PAGES = {9, 12}      # Mom's versions of these are worked in chain stitch


def scan_page(p):
    cache = ROOT + f"/source/_cache/scan{p:02d}.png"
    if not os.path.exists(cache):
        import pymupdf
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pg = pymupdf.open(BOOK + "Adobe Scan 28 Dec 2026 (1) (1).pdf")[p - 1]
        pm = pg.get_pixmap(dpi=int(3000 / max(pg.rect.width, pg.rect.height) * 72))
        a = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3]
        cv2.imwrite(cache, a[:, :, ::-1])
    return cv2.imread(cache)


def lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def mblur(x, m, s):
    """gaussian blur of x using only pixels where m"""
    m = m.astype(np.float32)
    if s > 12:                                                              # wide blurs at quarter size
        q = lambda v: cv2.resize(v, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        d = cv2.GaussianBlur(q(m), (0, 0), s / 4) + 1e-6; y = cv2.GaussianBlur(q(x * (m[..., None] if x.ndim == 3 else m)), (0, 0), s / 4)
        return cv2.resize(y / (d[..., None] if x.ndim == 3 else d), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
    d = cv2.GaussianBlur(m, (0, 0), s) + 1e-6
    if x.ndim == 3:
        return cv2.GaussianBlur(x * m[..., None], (0, 0), s) / d[..., None]
    return cv2.GaussianBlur(x * m, (0, 0), s) / d


def cloth_and_thread(bgr, L, far):
    """cloth colour field and distance-from-cloth at native resolution; folds and shadows only change brightness"""
    far = far if far.sum() > 500 else np.ones_like(far); known = far.copy()
    for _ in range(3):
        c = mblur(L, known, 28)
        c0 = np.median(L[known], 0)
        w = np.clip(cv2.GaussianBlur(known.astype(np.float32), (0, 0), 28) * 8, 0, 1)[..., None]
        c = c * w + c0 * (1 - w)
        k = np.clip(L[..., 0] / np.maximum(c[..., 0], 1), 0.5, 1.4)[..., None]
        ab = np.linalg.norm(L[..., 1:] - c[..., 1:] * np.minimum(k, 1.05), axis=2)
        dl = L[..., 0] - c[..., 0]
        dE = np.sqrt(ab ** 2 + (0.8 * np.maximum(0, np.where(dl < 0, -dl - 14, dl - 7))) ** 2)
        T = float(np.clip(np.percentile(dE[known], 97) * 1.3, 6.0, 11))
        known = far & (dE < T)
    return c, dE, T


@njit(cache=True)
def sample_dir(cx, sx, x, y):
    h, w = cx.shape
    xi = min(max(int(x), 0), w - 1); yi = min(max(int(y), 0), h - 1)
    a = 0.5 * math.atan2(sx[yi, xi], cx[yi, xi])
    return math.cos(a), math.sin(a)


@njit(cache=True)
def lay_stitches(lbl, cx, sx, seeds, spr, lmax, turn, seed0, out):
    """Evenly spaced straight stitches along a direction field, one neighbour after the other."""
    np.random.seed(seed0)
    h, w = lbl.shape
    occ = np.zeros((h, w), np.int32)      # stitch id covering this pixel
    n = 0
    stack = np.empty((400000, 2), np.float32)
    ct = math.cos(turn)
    for si in range(seeds.shape[0]):
        sy0, sx0 = seeds[si]
        if occ[sy0, sx0]: continue
        R = lbl[sy0, sx0]
        L = lmax[R]; sp = spr[R]
        top = 0
        stack[top] = (sx0, sy0); top += 1
        while top > 0:
            top -= 1
            px, py = stack[top]
            ix, iy = int(px), int(py)
            if ix < 0 or iy < 0 or ix >= w or iy >= h or lbl[iy, ix] != R or occ[iy, ix]: continue
            dx0, dy0 = sample_dir(cx, sx, px, py)
            ends = np.zeros((2, 2), np.float32)
            full = L * (0.55 + 0.45 * np.random.random())
            f1 = full * (0.3 + 0.4 * np.random.random())
            for s in range(2):
                sg = 1.0 if s == 0 else -1.0
                lim = f1 if s == 0 else full - f1
                x, y = px, py
                dx, dy = dx0 * sg, dy0 * sg
                run = 0.0; lx, ly = x, y
                while run < lim:
                    x += dx * 0.8; y += dy * 0.8; run += 0.8
                    jx, jy = int(x), int(y)
                    if jx < 0 or jy < 0 or jx >= w or jy >= h or lbl[jy, jx] != R: break
                    if occ[jy, jx]: 
                        if run > 3: break
                    nx, ny = sample_dir(cx, sx, x, y)
                    if nx * dx + ny * dy < 0: nx, ny = -nx, -ny
                    if abs(nx * dx0 + ny * dy0) < ct: break
                    dx = dx * 0.6 + nx * 0.4; dy = dy * 0.6 + ny * 0.4
                    q = math.sqrt(dx * dx + dy * dy); dx /= q; dy /= q
                    lx, ly = x, y
                ends[s, 0] = lx; ends[s, 1] = ly
            ax, ay = ends[1]; bx, by = ends[0]
            ln = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
            under = 0.0; want = 3.4 * sp
            if ln < want:                      # a leftover gap: make it a proper stitch, tucked under its neighbours
                if ln > 0.9: ux, uy = (bx - ax) / ln, (by - ay) / ln
                else: ux, uy = dx0, dy0; ax = bx = px; ay = by = py; ln = 0.0
                ga = gb = True
                while ln < want and (ga or gb):
                    if ga:
                        jx, jy = int(ax - ux * 0.7), int(ay - uy * 0.7)
                        ga = 0 <= jx < w and 0 <= jy < h and lbl[jy, jx] == R
                        if ga: ax -= ux * 0.7; ay -= uy * 0.7; ln += 0.7
                    if gb:
                        jx, jy = int(bx + ux * 0.7), int(by + uy * 0.7)
                        gb = 0 <= jx < w and 0 <= jy < h and lbl[jy, jx] == R
                        if gb: bx += ux * 0.7; by += uy * 0.7; ln += 0.7
                under = 1.0
                if ln < 1.25 * sp:
                    occ[iy, ix] = -1
                    continue
            n += 1
            if n >= out.shape[0]: return n - 1
            out[n - 1, 0] = ax; out[n - 1, 1] = ay; out[n - 1, 2] = bx; out[n - 1, 3] = by; out[n - 1, 4] = R; out[n - 1, 5] = under
            ux, uy = (bx - ax) / ln, (by - ay) / ln
            r = sp * 0.5
            k = int(ln / 0.7) + 1
            for i in range(k + 1):
                t = ln * i / k
                for v in range(-3, 4):
                    o = v / 3.0 * r
                    qx = int(ax + ux * t - uy * o); qy = int(ay + uy * t + ux * o)
                    if 0 <= qx < w and 0 <= qy < h and occ[qy, qx] == 0: occ[qy, qx] = n
            # neighbours: LIFO, so the work walks across the shape like a needle does
            for sd in (1, -1):
                for t in (0.15, 0.85, 0.5):
                    qx = ax + ux * ln * t - uy * sp * sd; qy = ay + uy * ln * t + ux * sp * sd
                    if top < stack.shape[0] - 1:
                        stack[top] = (qx, qy); top += 1
            for sd in (1, -1):
                qx = (bx if sd > 0 else ax) + ux * sd * sp; qy = (by if sd > 0 else ay) + uy * sd * sp
                if top < stack.shape[0] - 1:
                    stack[top] = (qx, qy); top += 1
    return n


@njit(cache=True)
def lay_rows(lbl, use, cx, sx, seeds, gap, out, start):
    """Long rows that follow the field, one beside the other (chain and stem-stitch filling)."""
    h, w = lbl.shape
    occ = np.zeros((h, w), np.int32)
    stack = np.empty((200000, 2), np.float32)
    buf = np.empty((2, 6000, 2), np.float32)
    n = 0; nr = 0
    for si in range(seeds.shape[0]):
        sy0, sx0 = seeds[si]
        if occ[sy0, sx0] or not use[lbl[sy0, sx0]]: continue
        R = lbl[sy0, sx0]; top = 0
        stack[top] = (sx0, sy0); top += 1
        while top > 0:
            top -= 1
            px, py = stack[top]; ix, iy = int(px), int(py)
            if ix < 0 or iy < 0 or ix >= w or iy >= h or lbl[iy, ix] != R or occ[iy, ix]: continue
            nr += 1; cnt = [0, 0]
            for s in range(2):
                x, y = px, py
                dx, dy = sample_dir(cx, sx, x, y)
                if s: dx, dy = -dx, -dy
                for k in range(5990):
                    x += dx; y += dy
                    jx, jy = int(x), int(y)
                    if jx < 0 or jy < 0 or jx >= w or jy >= h or lbl[jy, jx] != R: break
                    if occ[jy, jx] and occ[jy, jx] != nr: break
                    if occ[jy, jx] == nr and k > 12: break
                    nx, ny = sample_dir(cx, sx, x, y)
                    if nx * dx + ny * dy < 0: nx, ny = -nx, -ny
                    dx = dx * 0.7 + nx * 0.3; dy = dy * 0.7 + ny * 0.3
                    q = math.sqrt(dx * dx + dy * dy); dx /= q; dy /= q
                    buf[s, k, 0] = x; buf[s, k, 1] = y; cnt[s] = k + 1
            m = cnt[0] + cnt[1] + 1
            if n + m >= out.shape[0]: return n, nr
            start[nr - 1] = n
            for k in range(cnt[1]): out[n + k] = buf[1, cnt[1] - 1 - k]
            out[n + cnt[1]] = (px, py)
            for k in range(cnt[0]): out[n + cnt[1] + 1 + k] = buf[0, k]
            r = int(gap * 0.5 + 0.5)
            for k in range(m):
                qx, qy = int(out[n + k, 0]), int(out[n + k, 1])
                for v in range(-r, r + 1):
                    for u in range(-r, r + 1):
                        if u * u + v * v <= gap * gap * 0.25 and 0 <= qx + u < w and 0 <= qy + v < h and occ[qy + v, qx + u] == 0: occ[qy + v, qx + u] = nr
            for k in range(0, m, 5):
                k2 = min(k + 1, m - 1); k1 = max(k2 - 1, 0)
                tx = out[n + k2, 0] - out[n + k1, 0]; ty = out[n + k2, 1] - out[n + k1, 1]
                for sd in (1.0, -1.0):
                    if top < stack.shape[0]: stack[top] = (out[n + k, 0] - ty * gap * sd, out[n + k, 1] + tx * gap * sd); top += 1
            n += m
    start[nr] = n
    return n, nr


def skeleton_paths(sk):
    """1px skeleton -> list of (polyline xy, closed)"""
    ys, xs = np.nonzero(sk)
    P = set(zip(xs.tolist(), ys.tolist()))
    N8 = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    def nb(q):
        r = [(q[0] + a, q[1] + b) for a, b in N8 if (q[0] + a, q[1] + b) in P]
        o = [s for s in r if abs(s[0] - q[0]) + abs(s[1] - q[1]) == 1]
        return o + [s for s in r if abs(s[0] - q[0]) + abs(s[1] - q[1]) == 2 and not any(abs(s[0] - t[0]) + abs(s[1] - t[1]) == 1 for t in o)]
    A = {q: nb(q) for q in P}
    nodes = {q for q in P if len(A[q]) != 2}
    used, out = set(), []
    def walk(a, b):
        path = [a, b]; used.add((a, b)); used.add((b, a))
        while path[-1] not in nodes:
            c = [t for t in A[path[-1]] if t != path[-2]]
            if not c or (path[-1], c[0]) in used: break
            used.add((path[-1], c[0])); used.add((c[0], path[-1])); path.append(c[0])
        return path
    for a in nodes:
        for b in A[a]:
            if (a, b) not in used: out.append((walk(a, b), False))
    seen = set(t for path, _ in out for t in path)
    for q in P:
        if q not in seen and q not in nodes and len(A[q]) == 2:
            path = walk(q, A[q][0]); seen.update(path); out.append((path, True))
    return [(np.array(p, np.float32), c) for p, c in out if len(p) > 1], A


def smooth_path(p, closed, s=2.2):
    if len(p) < 5: return p
    m = "wrap" if closed else "nearest"
    q = np.stack([ndi.gaussian_filter1d(p[:, i], min(s, len(p) / 6), mode=m) for i in (0, 1)], 1)
    if not closed: q[0], q[-1] = p[0], p[-1]
    return q


def resample(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < 1e-3: return p[:1], 0
    n = max(1, int(round(d[-1] / step)))
    t = np.linspace(0, d[-1], n + 1)
    return np.stack([np.interp(t, d, p[:, i]) for i in (0, 1)], 1), d[-1]


def merge_paths(paths):
    """join strokes through junctions where they continue straight on"""
    paths = [dict(p=p, c=c) for p, c in paths]
    ends = {}
    for i, q in enumerate(paths):
        if q["c"]: continue
        for e in (0, -1): ends.setdefault(tuple(q["p"][e].astype(int)), []).append((i, e))
    link = {}
    for k, es in ends.items():
        if len(es) < 2: continue
        def tan(i, e):
            p = paths[i]["p"]; m = min(len(p) - 1, 9)
            v = p[e] - (p[m] if e == 0 else p[-1 - m]); return v / (np.hypot(*v) + 1e-6)
        c = sorted((float(tan(*a) @ tan(*b)), a, b) for x, a in enumerate(es) for b in es[x + 1:] if a[0] != b[0])
        for s, a, b in c:
            if s < -0.75 and a not in link and b not in link: link[a] = b; link[b] = a
    done, out = set(), []
    for i, q in enumerate(paths):
        if q["c"]: out.append((q["p"], True)); continue
        if i in done: continue
        def follow(i, e):
            seq = []
            while (i, e) in link:
                j, f = link[(i, e)]
                if j in done: break
                done.add(j); seq.append(paths[j]["p"] if f == 0 else paths[j]["p"][::-1]); i, e = j, (-1 if f == 0 else 0)
            return seq
        done.add(i)
        fw = follow(i, -1); bw = follow(i, 0)
        parts = [b[::-1] for b in bw[::-1]] + [q["p"]] + fw
        out.append((np.concatenate([parts[0]] + [x[1:] for x in parts[1:]]), False))
    return out


def satin_column(m, sp, lean=0.16):
    """satin along a stroke: walk its middle line and stitch from edge to edge, spaced by the outer edge"""
    m = np.pad(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))), 4); dt = cv2.distanceTransform(m, cv2.DIST_L2, 5); H, W = m.shape
    sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.5, dt.max() * .25)) > .5
    paths = []
    for p, c in merge_paths(skeleton_paths(skeletonize(sm & (m > 0)))[0]):
        r = float(np.median(dt[p[:, 1].astype(int), p[:, 0].astype(int)])) if len(p) else 0
        if c or len(p) > 1.5 * r + 3: paths.append((len(p), p.astype(float), c, r))
    out = []
    for _, p, c, r in sorted(paths, key=lambda v: v[0]):
        q = smooth_path(p, c, max(3, r * .6))
        if c: q = np.concatenate([q, q[:1]])
        q, L = resample(q, 1.0)
        if len(q) < 4: continue
        if not c:                                                           # the middle line stops short of the ends: carry it on
            k = min(len(q) - 1, 6); a, b = q[0] - q[k], q[-1] - q[-1 - k]; a /= np.hypot(*a) + 1e-6; b /= np.hypot(*b) + 1e-6; n = np.arange(1, int(r) + 1)[:, None]; q = np.concatenate([(q[0] + a * n)[::-1], q, q[-1] + b * n])
        t = np.gradient(q, axis=0); t = np.stack([ndi.gaussian_filter1d(t[:, i], max(2, r * .5), mode="wrap" if c else "nearest") for i in (0, 1)], 1); t /= np.hypot(*t.T)[:, None] + 1e-6
        nn = np.stack([-t[:, 1], t[:, 0]], 1) + t * lean; nn /= np.hypot(*nn.T)[:, None]; bend = np.abs(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0]))))
        at = 0.0
        for i in range(len(q)):
            at -= 1 + bend[i] * r * .8
            if at > 0: continue
            x, y = q[i]
            if not (0 <= int(x) < W and 0 <= int(y) < H) or not m[int(y), int(x)]: continue
            at += sp * .94; lim = dt[int(y), int(x)] * 1.55 + 3; e = []
            for s in (-1, 1):
                d = 0.0
                while d < lim:
                    X, Y = int(x + nn[i, 0] * s * (d + .7)), int(y + nn[i, 1] * s * (d + .7))
                    if not (0 <= X < W and 0 <= Y < H) or not m[Y, X]: break
                    d += .7
                e.append((x + nn[i, 0] * s * d - 4, y + nn[i, 1] * s * d - 4))
            if math.hypot(e[0][0] - e[1][0], e[0][1] - e[1][1]) > 1.6 * sp: out.append((*e[0], *e[1]))
    return np.array(out, np.float32).reshape(-1, 4)


def svg_path(p, closed, k=1.0):
    p = cv2.approxPolyDP(p.reshape(-1, 1, 2).astype(np.float32), 0.9, closed).reshape(-1, 2) * k
    if len(p) < 3: return "M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in p)
    n = len(p); g = (lambda i: p[i % n]) if closed else (lambda i: p[min(max(i, 0), n - 1)])
    s = f"M{p[0][0]:.1f} {p[0][1]:.1f}"
    for i in range(n if closed else n - 1):
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        u, v = b + (c - a) / 6, c - (d - b) / 6
        s += f"C{u[0]:.0f} {u[1]:.0f} {v[0]:.0f} {v[1]:.0f} {c[0]:.0f} {c[1]:.0f}"
    return s + ("Z" if closed else "")


def align(col, ink):
    """Warp Mom's version onto Ajji's lines: match local patches, then fit a smooth displacement."""
    h, w = col.shape[:2]
    g = cv2.GaussianBlur(lab(col), (0, 0), 1.2); e = np.zeros((h, w), np.float32)
    for c in range(3): e += np.hypot(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1))
    e = np.sqrt(e); e -= cv2.GaussianBlur(e, (0, 0), 14)
    k = cv2.GaussianBlur(cv2.resize(ink.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), (0, 0), 1.3)
    R, win, pts = 26, 64, []
    for y in range(win, h - win + 1, 48):
        for x in range(win, w - win + 1, 48):
            t = k[y - win:y + win, x - win:x + win]
            if t.mean() < 0.02: continue
            y0, x0 = max(y - win - R, 0), max(x - win - R, 0)
            r = cv2.matchTemplate(e[y0:y + win + R, x0:x + win + R], t, cv2.TM_CCOEFF_NORMED)
            _, v, _, (mx, my) = cv2.minMaxLoc(r)
            if v > 0.22: pts.append((x, y, x0 + mx - (x - win), y0 + my - (y - win), v))
    if len(pts) < 8: return col, 0.0, np.ones((h, w), bool)
    P = np.array(pts); xy, d = P[:, :2], P[:, 2:4]
    ok = np.ones(len(P), bool)
    B = np.c_[np.ones(len(P)), xy / 1000, xy[:, :1] * xy[:, 1:] / 1e6]
    for _ in range(4):
        cf = np.linalg.lstsq(B[ok] * P[ok, 4:], d[ok] * P[ok, 4:], rcond=None)[0]
        res = np.hypot(*(d - B @ cf).T); ok = res < max(2.5, 2.5 * np.median(res[ok]))
        if ok.sum() < 8: ok[:] = True; break
    yy, xx = np.mgrid[0:h:16, 0:w:16].astype(np.float32); G = np.stack([xx.ravel(), yy.ravel()], 1)
    base = np.c_[np.ones(len(G)), G / 1000, G[:, :1] * G[:, 1:] / 1e6] @ cf
    ww = np.exp(-((G[:, None] - xy[ok][None]) ** 2).sum(2) / (2 * 60 ** 2)) * P[ok, 4]
    rr = (ww[..., None] * (d - B @ cf)[ok][None]).sum(1) / (ww.sum(1)[:, None] + 0.25)
    D = cv2.resize((base + rr).reshape(*xx.shape, 2).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = X + D[..., 0], Y + D[..., 1]
    inside = (X > -2) & (Y > -2) & (X < w + 1) & (Y < h + 1)                    # parts of Ajji's page that Mom's version cropped away
    return cv2.remap(col, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), float(np.hypot(*d[ok].T).mean()), inside


def segment(col, name=''):
    """For the title pictures there is no ink: cut the thread into shapes by colour instead."""
    h, w = col.shape[:2]
    sm = col.copy()
    for _ in range(3): sm = cv2.bilateralFilter(sm, 7, 26, 4)
    L = lab(sm); c0 = np.median(L.reshape(-1, 3), 0)
    far = np.linalg.norm((L - c0) * [.5, 1, 1], axis=2) < 8
    cloth, dE, T = cloth_and_thread(sm, L, far)
    thr = ndi.binary_opening(dE > max(T, 9.5), iterations=1)
    if name == "cover": thr |= ndi.binary_opening(cv2.GaussianBlur(L[..., 0] - cloth[..., 0], (0, 0), 1.0) > 6.5, iterations=2)     # white daisies on pale linen
    Z = (L[thr] * [.75, 1, 1]).astype(np.float32); cv2.setRNGSeed(1)
    sub = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 30000), replace=False)]
    _, _, C = cv2.kmeans(sub, 13, None, (3, 40, .2), 3, cv2.KMEANS_PP_CENTERS)
    k = np.zeros((h, w), np.uint8); k[thr] = 1 + np.argmin(((Z[:, None] - C[None]) ** 2).sum(2), 1)
    k = cv2.resize(k, (w * S, h * S), interpolation=cv2.INTER_NEAREST); k = cv2.medianBlur(cv2.medianBlur(k, 7), 7)
    out = np.zeros(k.shape, np.int32); n = 0
    for c in range(1, 14):
        m, l, st, _ = cv2.connectedComponentsWithStats((k == c).astype(np.uint8), connectivity=4)
        ok = np.array([i > 0 and st[i, 4] > 90 for i in range(m)]); out = np.where(ok[l], (np.cumsum(ok) + n)[l], out); n += int(ok.sum())
    if name == "cover":
        y0, y1, x0, x1 = 258, 500, 212, 616; d = L[y0:y1, x0:x1] - cloth[y0:y1, x0:x1]
        a = cv2.GaussianBlur(((d[..., 0] > 3.0) | (dE[y0:y1, x0:x1] > 5.5) | (np.abs(d[..., 1:]).max(2) > 5)).astype(np.float32), (0, 0), 1.3) > .5
        a = cv2.morphologyEx(cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((4, 4))), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        a = cv2.resize(a.astype(np.float32), None, fx=S, fy=S) > .5
        m, l, st, ce = cv2.connectedComponentsWithStats(a.astype(np.uint8)); ok = np.array([i > 0 and st[i, 4] > 1100 for i in range(m)]); sub = out[y0 * S:y1 * S, x0 * S:x1 * S]
        big_ = ok[l]; sub[big_] = (np.cumsum(ok) + n)[l][big_]; n += int(ok.sum())
    j = ndi.distance_transform_edt(out == 0, return_indices=True)
    return np.where((out == 0) & (k > 0) & (j[0] < 9), out[j[1][0], j[1][1]], out).astype(np.int32), cloth, dE, T, far


def trace(p, debug=False, photo=None, force=None):
    name = p if photo is not None else f"{p:02d}"
    if photo is not None:
        col = photo; scan = np.full_like(col, 255); p = sum(map(ord, name))
        h, w = col.shape[:2]; W, H = w * S, h * S
    else:
        col = cv2.imread(BOOK + f"Colour Version/{p:02d}.png")
        h, w = col.shape[:2]; W, H = w * S, h * S
        scan = scan_page(p)
    scan = cv2.resize(scan, (W, H), interpolation=cv2.INTER_AREA)
    g = scan.min(2).astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((25, 25))), (0, 0), 20)
    dark = np.clip(1 - g / np.maximum(bg, 60), 0, 1)
    ink = dark > 0.30
    ink = ndi.binary_opening(ink, iterations=1) | (dark > 0.55)
    ink[:6], ink[-6:], ink[:, :6], ink[:, -6:] = 0, 0, 0, 0

    col, shift, inside = align(col, ink) if photo is None else (col, 0.0, np.ones((h, w), bool))
    if not inside.all():                                                    # trim to what both versions show
        r, c = np.flatnonzero(inside.mean(1) > .85), np.flatnonzero(inside.mean(0) > .85)
        y0, y1, x0, x1 = r[0], r[-1] + 1, c[0], c[-1] + 1
        col, inside = col[y0:y1, x0:x1].copy(), inside[y0:y1, x0:x1]; ink = ink[y0 * S:y1 * S, x0 * S:x1 * S].copy(); scan = scan[y0 * S:y1 * S, x0 * S:x1 * S]
        h, w = col.shape[:2]; W, H = w * S, h * S
    ink &= cv2.resize(inside.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    # --- cloth vs thread ------------------------------------------------------------------------------------
    L1 = lab(cv2.bilateralFilter(col, 5, 18, 2))
    ink1 = cv2.resize(ink.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    cc, st = cv2.connectedComponentsWithStats((~ink1).astype(np.uint8), connectivity=4)[1:3]
    rimmed = np.unique(np.r_[cc[:9].ravel(), cc[-9:].ravel(), cc[:, :9].ravel(), cc[:, -9:].ravel()])   # cloth reaches the edge of the page
    bigbg = np.isin(cc, [i for i in rimmed if i > 0 and st[i, 4] > 0.01 * h * w])
    cm = np.median(L1[bigbg], 0); bigbg &= np.linalg.norm((L1 - cm) * [.45, 1, 1], axis=2) < 16
    far = bigbg & (cv2.distanceTransform((~ink1).astype(np.uint8), cv2.DIST_L2, 5) > 9)
    cloth, dE, T = cloth_and_thread(col, L1, far)
    Lf = lab(col)[..., 0]
    tex = np.sqrt(cv2.GaussianBlur((Lf - cv2.GaussianBlur(Lf, (0, 0), 2)) ** 2, (0, 0), 2.2))
    tx0 = float(np.percentile(tex[far], 90)) if far.any() else 2
    rough = cv2.resize(((tex > tx0 * 2.6) & (dE > T * 0.4)).astype(np.float32), (W, H)) > 0.5      # white on white: only texture tells
    if p in CHAIN_PAGES: T *= 1.6
    thr1 = dE > T
    thr1 = ndi.binary_closing(thr1, iterations=1) | thr1
    thr1 = np.isin(*(lambda l, s: (l, [i for i in range(1, len(s)) if s[i, 4] >= 10]))(*cv2.connectedComponentsWithStats(thr1.astype(np.uint8))[1:3]))
    thread = cv2.resize(thr1.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5

    # drop ink that Mom's version doesn't stitch: scan edges, specks, ink offsets
    near = cv2.dilate((thread | rough).astype(np.uint8), np.ones((33, 33))) > 0
    l, s = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[1:3]
    hit = ndi.mean(near, l, range(len(s)))
    ink = np.isin(l, [i for i in range(1, len(s)) if s[i, 4] > 14 and hit[i] > 0.4])

    # --- closed shapes: a "trapped ball" closes the small gaps a pen leaves, so petals don't leak ------------
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ink8 = ink.astype(np.uint8)
    free = (ink8 == 0)
    lab_ = np.zeros((H, W), np.int32); nl = 0
    thr_core = cv2.morphologyEx(thread.astype(np.uint8), cv2.MORPH_OPEN, ell(3))
    todo = free.copy()
    for r in (1, 3, 5, 8, 11):
        ball = cv2.dilate(ink8 | (lab_ > 0).astype(np.uint8), ell(r)) == 0 if r > 1 else cv2.dilate(ink8, np.ones((2, 2), np.uint8)) == 0
        m, l, st, _ = cv2.connectedComponentsWithStats((ball & todo).astype(np.uint8), connectivity=4)
        lc_ = np.where(cv2.erode((l > 0).astype(np.uint8), np.ones((5, 5))) > 0, l, 0)      # judge a shape by its middle, not its rim
        f = np.nan_to_num(ndi.mean(thread, l, range(m))); fc_ = ndi.mean(thread, lc_, range(m)); fr_ = np.nan_to_num(ndi.mean(rough, lc_, range(m)))
        f = np.maximum(np.where(np.isnan(fc_), f, np.nan_to_num(fc_)), np.where(fr_ > 0.8, 0.76, 0))
        ok = np.array([i > 0 and st[i, 4] >= (8 if r < 3 else 30) and st[i, 4] < 0.2 * W * H and f[i] > (0.6 if r < 3 else 0.75) for i in range(m)])
        edge = (st[:, 0] < 10) | (st[:, 1] < 10) | (st[:, 0] + st[:, 2] > W - 10) | (st[:, 1] + st[:, 3] > H - 10)
        for i in np.flatnonzero(ok & edge):                                # lighter cloth at the rim of the photo is still cloth
            z = l[::2, ::2][:h, :w] == i
            if z.sum() > 3 and np.linalg.norm(np.median(L1[z][:, 1:] - cloth[z][:, 1:], 0)) < 9: ok[i] = False
        new = np.where(ok, np.cumsum(ok) + nl, 0)[l]
        if r > 1:                                                          # give the ball's margin back
            j = ndi.distance_transform_edt(new == 0, return_indices=True)
            new = np.where((j[0] <= r + 1.5) & todo & (lab_ == 0) & (new == 0), new[j[1][0], j[1][1]], new)
        lab_ = np.where(new > 0, new, lab_); nl += int(ok.sum()); todo &= lab_ == 0
    # whatever Mom filled that no ink encloses: take the solid part of her colour
    todo &= cv2.resize(inside.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    rest = cv2.morphologyEx((todo & thread).astype(np.uint8), cv2.MORPH_OPEN, ell(9))
    m, l, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
    byink = cv2.dilate(ink8, np.ones((7, 7))); rim = (l > 0) & (cv2.erode(rest, np.ones((3, 3))) == 0)
    onink = np.nan_to_num(ndi.mean(byink, np.where(rim, l, 0), range(m))); de_ = np.nan_to_num(ndi.mean(cv2.resize(dE, (W, H)), l, range(m)))
    ok = np.array([i > 0 and st[i, 4] > 260 and onink[i] > 0.22 and de_[i] > 1.35 * T and min(st[i, 0], st[i, 1], W - st[i, 0] - st[i, 2], H - st[i, 1] - st[i, 3]) > 8 for i in range(m)])
    lab_ = np.where(lab_ > 0, lab_, np.where(ok, np.cumsum(ok) + nl, 0)[l]); nl += int(ok.sum())
    if photo is not None: lab_, cloth, dE, T, far = segment(col, name); nl = int(lab_.max())
    n = nl + 1
    # shapes grow over the ink that bounds them (half way when there is a shape on both sides)
    j = ndi.distance_transform_edt(lab_ == 0, return_indices=True)
    openbg = free & (lab_ == 0)
    d2 = cv2.distanceTransform((~openbg).astype(np.uint8), cv2.DIST_L2, 5)
    lbl = np.where((lab_ == 0) & ink & (j[0] < 7) & (j[0] <= d2 + 3), lab_[j[1][0], j[1][1]], lab_).astype(np.int32)

    if force:                                                               # each letter is one shape, whatever its shading
        sz = np.bincount(lbl.ravel(), minlength=n); mg = np.array([np.median(cv2.resize(L1[..., 1], (W, H))[::3, ::3][lbl[::3, ::3] == i]) if sz[i] > 700 else -99 for i in range(n)])
        let = (sz > 700) & (np.arange(n) > 0)
        yy_, xx_ = np.mgrid[0:H, 0:W]; cy_ = ndi.mean(yy_, lbl, range(n)); cx_ = ndi.mean(xx_, lbl, range(n))
        inword = lambda x, y: (560 < x < 1420 and 60 < y < 560) or (60 < x < 2060 and 330 < y < 920) or (680 < x < 1620 and 820 < y < 1230)
        let &= np.array([bool(np.isfinite(cx_[i]) and inword(cx_[i], cy_[i])) for i in range(n)]) & ~((mg < -4) & (cy_ < 800))
        U = cv2.morphologyEx(let[lbl].astype(np.uint8), cv2.MORPH_CLOSE, ell(6))       # mend the letters where shading cut them up
        inn = np.nan_to_num(ndi.mean(U, lbl, range(n))); let |= (inn > .5) & (np.arange(n) > 0)
        U = cv2.morphologyEx(let[lbl].astype(np.uint8), cv2.MORPH_CLOSE, ell(6)); hl, hs = cv2.connectedComponentsWithStats(1 - U, connectivity=4)[1:3]
        U = (U > 0) | (hs[:, 4] < 420)[hl]; U &= (lbl == 0) | let[lbl]; U = cv2.GaussianBlur(U.astype(np.float32), (0, 0), 3.6) > .5
        ring = cv2.dilate(U.astype(np.uint8), np.ones((9, 9))); th_ = np.nan_to_num(ndi.maximum(cv2.distanceTransform((lbl > 0).astype(np.uint8), cv2.DIST_L2, 5), lbl, range(n)))
        crumbs = (np.nan_to_num(ndi.mean(ring, lbl, range(n))) > .3) & (th_ < 7) & ~let; lbl[crumbs[lbl]] = 0   # slivers of lit cloth along a letter
        cc_, cs_ = cv2.connectedComponentsWithStats(U.astype(np.uint8), connectivity=4)[1:3]; cc_ = np.where((cs_[:, 4] < 300)[cc_], 0, cc_)
        lbl = np.where(cc_ > 0, cc_ + n, np.where(let[lbl], 0, lbl)).astype(np.int32); LET = set(range(n + 1, n + int(cc_.max()) + 1)); n += int(cc_.max()) + 1
    # --- thread direction from Mom's version -----------------------------------------------------------------
    gx = cv2.Scharr(Lf, cv2.CV_32F, 1, 0) ; gy = cv2.Scharr(Lf, cv2.CV_32F, 0, 1)
    lb1 = lbl[::S, ::S][:h, :w]
    e = np.zeros((h, w), bool)
    e[1:-1, 1:-1] = (lb1[1:-1, 1:-1] > 0) & (lb1[1:-1, 1:-1] == lb1[2:, 1:-1]) & (lb1[1:-1, 1:-1] == lb1[:-2, 1:-1]) & (lb1[1:-1, 1:-1] == lb1[1:-1, 2:]) & (lb1[1:-1, 1:-1] == lb1[1:-1, :-2])
    wgt = np.where(e, 1.0, 0.04).astype(np.float32) * (lb1 > 0)
    m2 = gx * gx + gy * gy
    q = wgt / np.sqrt(m2 + 60)
    c2, s2 = -(gx * gx - gy * gy) * q, -(2 * gx * gy) * q         # doubled angle of the thread
    a = [cv2.GaussianBlur(v, (0, 0), 2.6) for v in (c2, s2)]
    b = [cv2.GaussianBlur(v, (0, 0), 7) for v in (c2, s2)]
    hx = cv2.resize(a[0] + 0.5 * b[0], (W, H), interpolation=cv2.INTER_LINEAR)
    hy = cv2.resize(a[1] + 0.5 * b[1], (W, H), interpolation=cv2.INTER_LINEAR)
    cx, sx = hx.copy(), hy.copy()
    ids = np.unique(lbl); ids = ids[ids > 0]
    lmax = np.full(n, 46.0, np.float32); objs = ndi.find_objects(lbl, n)
    STY = ["satin", "longshort", "fishbone", "stem", "chain", "weave", "knot", "cross"]
    rtype = np.zeros(n, np.uint8); column = []; knots = []; spr = np.full(n, SP, np.float32)          # small shapes are worked with fewer strands
    Lw = lab(cv2.resize(col, (W, H), interpolation=cv2.INTER_CUBIC))
    Lp = cv2.resize(cv2.dilate(lab(col), np.ones((2, 2))), (W, H), interpolation=cv2.INTER_LINEAR)
    Lc = Lw.copy(); Lc[..., 0] = 0.4 * Lw[..., 0] + 0.6 * Lp[..., 0]        # the lit side of the thread: we light it again
    chain = p in CHAIN_PAGES
    for i in ids:
        sl = objs[i - 1]; m0 = lbl[sl] == i; A = int(m0.sum())
        if A < 6: lbl[sl][m0] = 0; continue
        ys, xs = np.nonzero(m0)
        ev, evec = np.linalg.eigh(np.cov(np.stack([xs, ys])) + np.eye(2) * .1); asp = math.sqrt(ev[1] / ev[0]); ax = evec[:, 1]
        eq = math.sqrt(4 * A / math.pi)
        pad = 14; y0, x0 = max(sl[0].start - pad, 0), max(sl[1].start - pad, 0)
        big = (slice(y0, min(sl[0].stop + pad, H)), slice(x0, min(sl[1].stop + pad, W)))
        m = lbl[big] == i
        core = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
        if core.sum() < 6: core = m
        # clean floss colour: smooth inside the shape only, so neither ink, cloth nor shadow bleeds in
        if A < 800:                                                         # one small petal, one thread: keep the colour it mostly is
            z = Lc[big][core].astype(np.float32); _, wh, ce = cv2.kmeans(z, 2, None, (3, 12, .5), 1, cv2.KMEANS_PP_CENTERS) if len(z) > 8 else (0, np.zeros((len(z), 1)), np.array([z.mean(0)] * 2))
            if np.linalg.norm(ce[0] - ce[1]) > 22: kp = np.zeros(core.shape, bool); kp[core] = wh.ravel() == (np.mean(wh) > .5); core = kp
        Lc[big] = np.where(m[..., None], mblur(Lc[big], core, 5.0 if A < 3000 else 4.8), Lc[big])
        if eq < 17 and asp < 1.5 and not (force and i in LET):                                         # dots -> French knots
            knots.append((xs.mean() + sl[1].start, ys.mean() + sl[0].start, float(np.clip(eq * 0.5, 4.2, 7)), i)); lbl[big][m] = 0; continue
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); rad = float(dt.max()); spr[i] = 2.5 if rad < 8 else 2.9 if rad < 13 else 3.4 if rad < 20 else SP
        gx_ = cv2.Sobel(cv2.GaussianBlur(dt, (0, 0), 1.2), cv2.CV_32F, 1, 0); gy_ = cv2.Sobel(cv2.GaussianBlur(dt, (0, 0), 1.2), cv2.CV_32F, 0, 1)
        g2 = np.sqrt(gx_ ** 2 + gy_ ** 2) + 1e-3
        ac, as_ = mblur((gx_ ** 2 - gy_ ** 2) / g2, m, max(2.5, rad * 0.8)), mblur(2 * gx_ * gy_ / g2, m, max(2.5, rad * 0.8))   # across the shape
        nn = np.hypot(ac, as_) + 1e-4; ac, as_ = ac / nn, as_ / nn
        hc, hs = mblur(hx[big], m, max(3, rad * 0.35)), mblur(hy[big], m, max(3, rad * 0.35))
        hn = np.hypot(hc, hs) + 1e-4; coh = float(np.hypot(hx[big][m].mean(), hy[big][m].mean()) / (np.hypot(hx[big], hy[big])[m].mean() + 1e-4))
        hc, hs = hc / hn, hs / hn
        along = -float((ac * hc + as_ * hs)[m].mean())                      # does Mom's thread run along (+) or across (-)?
        elong = A / (4 * rad * rad)
        mc = np.median(Lc[big][m], 0); green = mc[1] < 1 and mc[2] > -4
        a2 = 2 * math.atan2(ax[1], ax[0]); axc, axs = math.cos(a2), math.sin(a2)
        if force and i in LET:
            rtype[i] = {"chain": 4, "knot": 6, "cross": 7}.get(force, 0); c_, s_ = -ac, -as_
            if force == "satin": lmax[i] = 200; c_, s_ = ac + .3 * hc, as_ + .3 * hs; column.append(i)
        elif chain and rad < 5: lbl[big][m] = 0; continue
        elif chain and rad > 7:
            rtype[i] = 4; sg_ = max(2.0, rad * 0.22)                         # chain rows echo the outline
            c_, s_ = -mblur((gx_ ** 2 - gy_ ** 2) / g2, m, sg_), -mblur(2 * gx_ * gy_ / g2, m, sg_)
        elif elong > 3.2 and rad < 13 and along > 0.12 and A > 500:         # stalks and branches: rows of stem stitch
            rtype[i] = 3; c_, s_ = -ac, -as_
        elif green and A > 600 and asp > 1.3 and rad > 6.5 and elong < 5:              # leaves: fishbone, both halves leaning on the midrib
            rtype[i] = 2; lmax[i] = 80
            yy, xx = np.mgrid[big]; side = np.sign((xx - xs.mean() - sl[1].start) * -ax[1] + (yy - ys.mean() - sl[0].start) * ax[0])
            th = math.atan2(ax[1], ax[0]); best = None
            for sg in (1, -1):
                cc_, ss_ = np.cos(2 * (th + sg * side * 0.62)), np.sin(2 * (th + sg * side * 0.62)); sc = float((cc_ * hc + ss_ * hs)[m].mean())
                if best is None or sc > best[0]: best = (sc, cc_, ss_)
            k = 0.0 if A > 3600 and coh < 0.93 else 0.5 if A > 3600 else 1.6; c_, s_ = best[1] * k + hc, best[2] * k + hs
        elif elong > 2.6 and rad < 30 and (along < 0.1 or elong > 5):       # ribbons, letters, bands: satin straight across
            lmax[i] = 200; c_, s_ = ac + 0.25 * hc, as_ + 0.25 * hs
            if elong > 4 and rad > 4.5: column.append(i)
        elif A < 1700:                                                      # small petals: a few satin stitches along the petal
            lmax[i] = 120; sg = -1 if along < -0.45 and asp < 1.6 else 1
            c_, s_ = sg * axc + 0.4 * hc, sg * axs + 0.4 * hs
        elif p in WEAVE_PAGES and coh < 0.3 and A > 3000 and rad > 14 and not green: rtype[i] = 5; c_, s_ = hc, hs
        elif rad < 24: lmax[i] = 130; c_, s_ = hc, hs
        else: rtype[i] = 1; lmax[i] = 52; c_, s_ = hc, hs
        cx[big] = np.where(m, c_, cx[big]); sx[big] = np.where(m, s_, sx[big])
    # --- fill stitches ---------------------------------------------------------------------------------------
    rng = np.random.default_rng(p)
    def seeds_for(kinds, first="edge"):
        use = np.isin(rtype, kinds); use[0] = False
        ys, xs = np.nonzero(use[lbl]); r = lbl[ys, xs]
        o = np.lexsort((rng.random(len(r)), r)); return use, np.stack([ys, xs], 1)[o].astype(np.int32)
    use, sd = seeds_for([0, 1, 2])
    out = np.zeros((90000, 6), np.float32)
    nst = lay_stitches(np.where(use[lbl], lbl, 0).astype(np.int32), cx, sx, sd, spr, lmax, math.radians(19), p, out)
    fs = out[:nst].copy(); fk = rtype[fs[:, 4].astype(int)].astype(float)
    F = [np.c_[fs[:, :5], fk, np.where(fs[:, 5] > 0, -1, 1) * spr[fs[:, 4].astype(int)] / SP]]     # minus: goes underneath
    done = np.zeros((H, W), np.uint8); cols = []
    for i in column:
        z = satin_column(lbl[objs[i - 1]] == i, spr[i]); oy, ox = objs[i - 1][0].start, objs[i - 1][1].start
        if len(z) < 4: continue
        z += [ox, oy, ox, oy]; cols.append(np.c_[z, np.full(len(z), i), np.zeros(len(z)), np.full(len(z), spr[i] / SP)])
        for a_ in z: cv2.line(done, (int(a_[0]), int(a_[1])), (int(a_[2]), int(a_[3])), 1, int(math.ceil(spr[i])))
    if cols:                                                                # keep the first pass only where the columns leave a gap
        u_ = np.linspace(.1, .9, 7); X, Y = F[0][:, 0:1] * (1 - u_) + F[0][:, 2:3] * u_, F[0][:, 1:2] * (1 - u_) + F[0][:, 3:4] * u_
        hid = done[np.clip(Y.astype(int), 0, H - 1), np.clip(X.astype(int), 0, W - 1)].mean(1); own = np.isin(F[0][:, 4].astype(int), [int(z[0, 4]) for z in cols])
        F[0] = F[0][~(own & (hid > .7))]; w_ = np.isin(F[0][:, 4].astype(int), [int(z[0, 4]) for z in cols]); F[0][w_, 6] = -np.abs(F[0][w_, 6]); F += cols
    for kind, gap in ((3, 5.2), (4, 8.2)):
        use, sd = seeds_for([kind])
        if not len(sd): continue
        pts = np.zeros((400000, 2), np.float32); st_ = np.zeros(60000, np.int64)
        _, nr = lay_rows(lbl, use, cx, sx, sd, gap, pts, st_)
        for j_ in range(nr):
            q = pts[st_[j_]:st_[j_ + 1]]
            if len(q) < 5: continue
            i = lbl[int(q[len(q) // 2][1]), int(q[len(q) // 2][0])]
            z, ln = resample(q, 11 if kind == 4 else 8.5)
            if kind == 4: F += [np.array([[*z[k], *z[k + 1], i, 4, 1]]) for k in range(len(z) - 1)]
            else: F += [np.array([[*z[k], *z[min(k + 2, len(z) - 1)], i, 3, 1.1]]) for k in range(max(1, len(z) - 1))]
    for i in np.flatnonzero(rtype == 5):                                   # woven filling: over two, under two
        if objs[i - 1] is None: continue
        ys, xs = np.nonzero(lbl[objs[i - 1]] == i)
        if not len(ys): continue
        xs = xs + objs[i - 1][1].start; ys = ys + objs[i - 1][0].start
        g_ = SP * 1.15; k = 2.0
        for vert in (0, 1):
            u, v = (xs, ys) if vert == 0 else (ys, xs)
            for row in range(int(v.min() / g_), int(v.max() / g_) + 1):
                pos = (row + 0.5) * g_; sel = u[np.abs(v - pos) <= 0.5]
                if len(sel) < 4: continue
                sel = np.unique(sel); cut = np.flatnonzero(np.diff(sel) > 1.5)
                for a_, b_ in zip(np.r_[0, cut + 1], np.r_[cut, len(sel) - 1]):
                    lo, hi = float(sel[a_]), float(sel[b_])
                    if vert == 0:
                        if hi - lo > 3: F.append(np.array([[lo, pos, hi, pos, i, 5, 1.1]]))
                    else:
                        c0_ = int(lo / g_) - 1
                        for c_ in range(c0_, int(hi / g_) + 2):
                            if (c_ + 2 * (row // 2)) % 4: continue
                            a2_, b2_ = max(lo, (c_ - .1) * g_), min(hi, (c_ + 2.1) * g_)
                            if b2_ - a2_ > 2.5: F.append(np.array([[pos, a2_, pos, b2_, i, 5, 1.1]]))
    for i in np.flatnonzero((rtype == 6) | (rtype == 7)):                  # packed French knots; counted cross stitch
        if objs[i - 1] is None: continue
        sl = objs[i - 1]; m = lbl[sl] == i; oy, ox = sl[0].start, sl[1].start; d = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if rtype[i] == 6:
            r_ = 5.0
            for a_, y_ in enumerate(np.arange(3, m.shape[0], r_ * 1.62)):
                for x_ in np.arange(3 + (a_ % 2) * r_ * .93, m.shape[1], r_ * 1.86):
                    if d[int(y_), int(x_)] > 2.4: F.append(np.array([[x_ + ox, y_ + oy, x_ + ox + r_, y_ + oy, i, 6, r_]]))
        else:
            g_ = 9.0
            for y_ in range(int(oy / g_), int(sl[0].stop / g_) + 1):
                for x_ in range(int(ox / g_), int(sl[1].stop / g_) + 1):
                    cy, cx_ = int((y_ + .5) * g_) - oy, int((x_ + .5) * g_) - ox
                    if 0 <= cy < m.shape[0] and 0 <= cx_ < m.shape[1] and d[cy, cx_] > 1.5:
                        q_ = [x_ * g_ + .8, y_ * g_ + .8, (x_ + 1) * g_ - .8, (y_ + 1) * g_ - .8]
                        F += [np.array([[q_[0], q_[3], q_[2], q_[1], i, 7, 1.15]]), np.array([[*q_, i, 7, 1.15]])]
    fs = np.concatenate(F); nst = len(fs)

    # --- lines -----------------------------------------------------------------------------------------------
    knotmask = np.zeros((H, W), np.uint8)
    for x, y, rr, _ in knots: cv2.circle(knotmask, (int(x), int(y)), int(rr + 5), 1, -1)
    width = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(ink)
    raw, _ = skeleton_paths(sk)
    raw = [(q, c) for q, c in raw if c or len(q) > 6 or True]
    paths = merge_paths(raw)
    inkpaths = [(smooth_path(q, c), c, float(np.median(width[q[:, 1].astype(int), q[:, 0].astype(int)]))) for q, c in paths if len(q) > 4 or c]
    fillm = lbl > 0
    # thread evidence with a tolerance for small registration errors
    dE2 = cv2.dilate(cv2.resize(dE, (W, H)), np.ones((7, 7)))
    Ls = cv2.GaussianBlur(Lw, (0, 0), 1.6)
    Cs = cv2.resize(cloth, (W, H))
    def at(img, q): return img[np.clip(q[:, 1].astype(int), 0, H - 1), np.clip(q[:, 0].astype(int), 0, W - 1)]
    lines = []
    for q, c, wd in inkpaths:
        if len(q) < 5: continue
        t = np.gradient(q, axis=0); t /= np.hypot(*t.T)[:, None] + 1e-6; nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        o1, o2 = q + nrm * 6.5, q - nrm * 6.5
        f1, f2 = at(fillm, o1), at(fillm, o2)
        lq = at(Ls, q); c1, c2 = at(Ls, o1), at(Ls, o2)
        ct1 = np.linalg.norm((lq - c1) * [.8, 1, 1], axis=1); ct2 = np.linalg.norm((lq - c2) * [.8, 1, 1], axis=1)
        contrast = np.minimum(ct1, ct2)
        open_ = ~f1 & ~f2
        vein = f1 & f2 & (contrast > 14)
        inner = np.where(f1, ct1, ct2)
        edge = (f1 ^ f2) & (inner > 20)
        on = (open_ | vein | edge) & (at(knotmask, q) == 0)
        on = ndi.median_filter(on.astype(np.uint8), 9, mode="nearest") > 0
        kind = np.where(open_, 0, np.where(vein, 1, 2))
        b = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for i0, i1 in zip(b[::2], b[1::2]):
            if i1 - i0 < 6: continue
            lines.append((q[i0:i1], c and i1 - i0 == len(q), int(np.bincount(kind[i0:i1]).argmax())))
    # colour for line stitches: the most thread-like colour close to the ink
    bare = ~(cv2.morphologyEx(thread.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0)
    nb_ = ndi.distance_transform_edt(bare, return_distances=False, return_indices=True) if not bare.all() else None
    offs = [(0, 0)] + [(rr * math.cos(a), rr * math.sin(a)) for rr in (2, 4) for a in np.arange(8) * math.pi / 4]
    def linecol(pt, kind=0):
        if kind: return Ls[min(max(int(pt[1]), 0), H - 1), min(max(int(pt[0]), 0), W - 1)]
        c = np.array([Ls[min(max(int(pt[1] + b), 0), H - 1), min(max(int(pt[0] + a), 0), W - 1)] for a, b in offs])
        k = Cs[min(max(int(pt[1]), 0), H - 1), min(max(int(pt[0]), 0), W - 1)]
        d = np.linalg.norm((c - k) * [.35, 1, 1], axis=1) - np.array([0] + [1.5] * 8 + [4] * 8)
        if d.max() < T * .8 and nb_ is not None:                            # Mom's version misses this line: borrow the nearest thread
            y_, x_ = min(max(int(pt[1]), 0), H - 1), min(max(int(pt[0]), 0), W - 1); return Ls[nb_[0][y_, x_], nb_[1][y_, x_]]
        return c[d.argmax()]

    R = []   # x0 y0 x1 y1 Lab type width motifpos layer
    def add(a, b, colr, ty, wd, layer): R.append((a[0], a[1], b[0], b[1], *colr, TYPES[ty], wd, layer))
    # colours for the fills: brighter side of what the thread shows, since we light it again ourselves
    ts = np.linspace(0.12, 0.88, 9)
    X = fs[:, 0:1] * (1 - ts) + fs[:, 2:3] * ts; Y = fs[:, 1:2] * (1 - ts) + fs[:, 3:4] * ts
    fc = Lc[np.clip(Y.astype(int), 0, H - 1), np.clip(X.astype(int), 0, W - 1)].mean(1)
    for k in range(nst): add(fs[k, :2], fs[k, 2:4], fc[k], STY[int(fs[k, 5])], abs(fs[k, 6]), -1 if fs[k, 6] < 0 else 0)
    for q, c, kind in lines:
        ln = np.hypot(*np.diff(q, axis=0).T).sum()
        if ln < 16 and not c:
            add(q[0], q[-1], linecol(q[len(q) // 2], kind), "straight", 1.25, 1); continue
        ty = "chain" if chain and kind != 1 else "stem"
        step = 11.0 if ty == "chain" else 8.0
        pts, _ = resample(q, step); m = len(pts) - 1
        cl = np.array([linecol(x, kind) for x in pts])
        cl = np.stack([ndi.gaussian_filter1d(cl[:, i], 1.5, mode="nearest") for i in range(3)], 1)
        if ty == "chain":
            for i in range(m): add(pts[i], pts[i + 1], (cl[i] + cl[i + 1]) / 2, "chain", 1.0, 1)
        else:                                                               # each stitch starts halfway back along the last
            fine, _ = resample(q, 1.0)
            tan = np.gradient(fine, axis=0) if len(fine) > 2 else np.zeros_like(fine); tan /= np.hypot(*tan.T)[:, None] + 1e-6
            nr = np.stack([-tan[:, 1], tan[:, 0]], 1); N = len(fine) - 1; u = N / m
            for i in range(m):
                a = int(round(i * u)); b = int(round(min((i + 2.0) * u, N)))
                if b - a < 3: continue
                add(fine[a] + nr[a] * 1.1, fine[b] - nr[b] * 1.1, cl[min(i + 1, m)], "stem", 0.92, 1)
    for x, y, rr, i in knots:
        c = Lc[max(int(y) - 2, 0):int(y) + 3, max(int(x) - 2, 0):int(x) + 3].reshape(-1, 3)
        k = Cs[min(int(y), H - 1), min(int(x), W - 1)]
        add((x, y), (x + rr, y), c[np.argsort(np.linalg.norm(c - k, axis=1))[len(c) // 2:]].mean(0), "knot", rr, 2)
    R = np.array(R, np.float64)

    # --- thread palette (floss skeins) -----------------------------------------------------------------------
    Z = R[:, 4:7].astype(np.float32); K = min(28, max(6, len(Z) // 60))
    cv2.setRNGSeed(p)
    samp = Z if len(Z) < 6000 else Z[rng.choice(len(Z), 6000, replace=False)]
    _, _, cent = cv2.kmeans(samp, K, None, (3, 30, 0.3), 2, cv2.KMEANS_PP_CENTERS)
    d2_ = np.sqrt(((Z[:, None] - cent[None]) ** 2).sum(2)); o2 = np.argsort(d2_, 1)[:, :2]; dn = np.take_along_axis(d2_, o2, 1)
    swap = rng.random(len(Z)) < 0.5 * (dn[:, 0] / np.maximum(dn[:, 1], 1e-3)) ** 2.2 * (dn[:, 1] < 15)    # needle-blend neighbouring flosses
    ci = np.where(swap, o2[:, 1], o2[:, 0])
    cnt = np.bincount(ci, minlength=K); od = np.argsort(-cnt); inv = np.empty(K, int); inv[od] = np.arange(K); ci = inv[ci]; cent = cent[od]
    rgb = (np.clip(cv2.cvtColor(cent[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0], 0, 1) * 255).round().astype(int)

    # --- when each stitch is sewn: motif by motif, fills then lines then knots ------------------------------
    emb = cv2.dilate((fillm | ink).astype(np.uint8), np.ones((9, 9)))
    mot = cv2.connectedComponents(emb)[1]
    mi = mot[np.clip(((R[:, 1] + R[:, 3]) / 2).astype(int), 0, H - 1), np.clip(((R[:, 0] + R[:, 2]) / 2).astype(int), 0, W - 1)]
    if p in EDGE:
        w_ = EDGE[p]; bad = {i for i, s_ in enumerate(ndi.find_objects(mot), 1) if s_ and (s_[0].stop < w_ or s_[1].stop < w_ or s_[0].start > H - w_ or s_[1].start > W - w_)}
        keep = ~np.isin(mi, list(bad))
        far_ = np.minimum.reduce([np.minimum(R[:, 0], R[:, 2]), np.minimum(R[:, 1], R[:, 3]), W - np.maximum(R[:, 0], R[:, 2]), H - np.maximum(R[:, 1], R[:, 3])])
        keep &= ~((far_ < w_) & (R[:, 4] > Cs[..., 0].mean() + 6) & (R[:, 6] < 3))                          # the photo's pale, bluish rim
        R, ci, mi = R[keep], ci[keep], mi[keep]
        inkpaths = [v_ for v_ in inkpaths if mot[min(max(int(v_[0][len(v_[0]) // 2][1]), 0), H - 1), min(max(int(v_[0][len(v_[0]) // 2][0]), 0), W - 1)] not in bad]
    tm = np.zeros(len(R))
    for i in np.unique(mi):
        m = np.flatnonzero(mi == i); m = m[np.argsort(np.maximum(R[m, 9], 0), kind="stable")]     # one petal after another
        start = 0.30 * (R[m, 1].min() / H); tm[m] = start + (1 - start) * np.linspace(0.02, 1, len(m)) if len(m) > 40 else start + 0.7 * rng.random() * 0.8 + np.linspace(0, .1, len(m))
    tm = np.clip(tm, 0, 1)
    draw = np.argsort(R[:, 9], kind="stable"); R, ci, tm = R[draw], ci[draw], tm[draw]
    M = max(W, H); q16 = lambda v: np.clip(np.round(v / M * 65535), 0, 65535).astype("<u2")
    rec = np.zeros(len(R), np.dtype([("a", "<u2", 4), ("t", "<u2"), ("c", "u1"), ("k", "u1"), ("w", "u1"), ("s", "u1"), ("r", "<u2")]))
    rec["a"] = q16(R[:, :4]); rec["t"] = np.round(tm * 65535); rec["c"] = ci; rec["k"] = R[:, 7]
    rec["w"] = np.clip(np.round(R[:, 8] * 16), 1, 255); rec["s"] = rng.integers(0, 256, len(R))
    # ink as vector segments, same record
    seg = []
    for q, c, wd in ([] if photo is not None else inkpaths):
        z = cv2.approxPolyDP(q.reshape(-1, 1, 2), 0.7, c).reshape(-1, 2)
        if c: z = np.concatenate([z, z[:1]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(z, axis=0).T))]; d /= max(d[-1], 1)
        t0 = 0.45 * q[0, 1] / H + 0.2 * rng.random()
        for i in range(len(z) - 1): seg.append((*z[i], *z[i + 1], t0 + 0.35 * d[i], wd))
    seg = np.array(seg).reshape(-1, 6); ir = np.zeros(len(seg), rec.dtype); ir["a"] = q16(seg[:, :4]); ir["t"] = np.round(np.clip(seg[:, 4], 0, 1) * 65535); ir["k"] = 9; ir["w"] = np.clip(seg[:, 5] * 16, 6, 60)
    os.makedirs(ROOT + "/data", exist_ok=True); os.makedirs(ROOT + "/vectors", exist_ok=True)
    (np.concatenate([ir, rec])).tofile(ROOT + f"/data/{name}.bin")
    c0 = cv2.cvtColor(np.median(L1[far], 0)[None, None].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    kinds = np.bincount(R[:, 7].astype(int), minlength=12)
    meta = dict(page=name, w=W, h=H, ink=len(ir), stitches=len(rec), sp=SP, cloth="#%02x%02x%02x" % tuple(int(round(min(max(v, 0), 1) * 255)) for v in c0),
                threads=["#%02x%02x%02x" % tuple(v) for v in rgb], use=cnt[od].tolist(), kinds={k: int(kinds[v]) for k, v in TYPES.items() if kinds[v]})
    json.dump(meta, open(ROOT + f"/data/{name}.json", "w"))
    # coverage map for shadows / puckers in the cloth
    cov = np.zeros((H, W), np.uint8)
    for r_ in R: cv2.line(cov, (int(r_[0]), int(r_[1])), (int(r_[2]), int(r_[3])), 255, 5) if r_[7] != 8 else cv2.circle(cov, (int(r_[0]), int(r_[1])), int(r_[8]), 255, -1)
    cv2.imwrite(ROOT + f"/data/{name}.cov.png", cv2.resize(cov, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
    # vector file: coloured shapes under Ajji's line
    v = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><title>Ajji\'s embroidery book, page {name}</title><rect width="{W}" height="{H}" fill="{meta["cloth"]}"/><g stroke="none">']
    fcol = {}
    for i in np.unique(fs[:, 4]).astype(int): fcol[i] = "#%02x%02x%02x" % tuple((np.clip(cv2.cvtColor(np.median(fc[fs[:, 4] == i], 0)[None, None].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0], 0, 1) * 255).astype(int))
    for i in ids:
        if i not in fcol: continue
        sl = objs[i - 1]; m = np.pad((lbl[sl] == i).astype(np.uint8), 1)
        cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        ds = "".join(svg_path(smooth_path(c.reshape(-1, 2).astype(np.float32), True, 1.5) + [sl[1].start - 1, sl[0].start - 1], True) for c in cs if len(c) > 8)
        if ds: v.append(f'<path fill="{fcol[i]}" fill-rule="evenodd" d="{ds}"/>')
    for x, y, rr, i in knots: v.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rr:.1f}" fill="#%02x%02x%02x"/>' % tuple((np.clip(cv2.cvtColor(Lw[int(y), int(x)][None, None].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0], 0, 1) * 255).astype(int)))
    v.append('</g><g fill="none" stroke="#1c1a2e" stroke-linecap="round" stroke-linejoin="round">')
    for q, c, wd in inkpaths: v.append(f'<path stroke-width="{max(1.5, wd * 1.8):.1f}" d="{svg_path(q, c)}"/>')
    open(ROOT + f"/vectors/{name}.svg", "w").write("\n".join(v) + "\n</g></svg>\n")
    os.makedirs(ROOT + "/img", exist_ok=True); q80 = [cv2.IMWRITE_WEBP_QUALITY, 80]
    if photo is None: cv2.imwrite(ROOT + f"/img/{name}_ink.webp", cv2.resize(scan, (W // 2, H // 2), interpolation=cv2.INTER_AREA), q80)
    cv2.imwrite(ROOT + f"/img/{name}_col.webp", col, q80)
    if True:
        im = np.full((H * 2, W * 2, 3), (c0[::-1] * 255), np.uint8)
        for r_, k in zip(R, ci):
            c = tuple(int(x) for x in rgb[k][::-1]); a_, b_ = (int(r_[0] * 2), int(r_[1] * 2)), (int(r_[2] * 2), int(r_[3] * 2))
            if r_[7] == 8: cv2.circle(im, a_, int(r_[8] * 2), c, -1, cv2.LINE_AA); continue
            cv2.line(im, a_, b_, tuple(int(x * .55) for x in c), 8, cv2.LINE_AA); cv2.line(im, a_, b_, c, 5, cv2.LINE_AA)
        cv2.imwrite(ROOT + f"/img/{name}_thumb.webp", cv2.resize(im, (260, int(260 * H / W)), interpolation=cv2.INTER_AREA), q80)
        if debug: os.makedirs(debug, exist_ok=True); cv2.imwrite(f"{debug}/{name}.jpg", im)
    return f"{name} stitches {len(rec):6d}  ink {len(ir):5d}  T {T:.1f} shift {shift:.1f}  {meta['kinds']}"
