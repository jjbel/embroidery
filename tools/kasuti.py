"""Two pages in Kasuti, the counted-thread embroidery of Karnataka.   python tools/kasuti.py     (after tools/build.py)
Everything is charted on a square grid: a stitch only ever runs along, up, or corner to corner across one square.
  gavanti  double running line      murgi  the same, climbing in steps      neyge  darned rows, like weaving      menthe  cross stitch"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from trace_page import ROOT
from arrange import load, picture
U, GAVANTI, MURGI, NEYGE, MENTHE = 15.0, 18, 19, 20, 21
NAMES = {0: "satin", 1: "longshort", 2: "fishbone", 3: "stem", 5: "straight", 8: "knot", 18: "gavanti", 19: "murgi", 20: "neyge", 21: "menthe"}
REC = np.dtype([("a", "<u2", 4), ("t", "<u2"), ("c", "u1"), ("k", "u1"), ("w", "u1"), ("s", "u1"), ("r", "<u2")])


class Chart:
    def __init__(s): s.S, s.seen = [], set()
    def seg(s, a, b, c, k=GAVANTI):
        q = (min(a, b), max(a, b))
        if a != b and q not in s.seen: s.seen.add(q); s.S.append((*a, *b, c, k))
    def line(s, p, c, k=GAVANTI, close=False, mirror=False):
        p = list(p) + ([p[0]] if close else [])
        for (x0, y0), (x1, y1) in zip(p, p[1:]):
            n = max(abs(x1 - x0), abs(y1 - y0)); assert n and {abs(x1 - x0), abs(y1 - y0)} <= {0, n}, f"not on the grid: {(x0, y0)} {(x1, y1)}"
            dx, dy = (x1 - x0) // n, (y1 - y0) // n
            for i in range(n):
                s.seg((x0 + i * dx, y0 + i * dy), (x0 + i * dx + dx, y0 + i * dy + dy), c, k)
                if mirror: s.seg((-x0 - i * dx, y0 + i * dy), (-x0 - i * dx - dx, y0 + i * dy + dy), c, k)
    def dia(s, x, y, r, c, k=GAVANTI): s.line([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], c, k, True)
    def box(s, x0, y0, x1, y1, c, k=GAVANTI): s.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], c, k, True)
    def x(s, x, y, c): s.seg((x, y), (x + 1, y + 1), c, MENTHE); s.seg((x + 1, y), (x, y + 1), c, MENTHE)
    def star(s, x, y, r, c):
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)): s.line([(x - dx * r, y - dy * r), (x + dx * r, y + dy * r)], c)
    def fill(s, poly, how, c, inset=1, holes=(), size=4, at=(0, 0)):
        """a counted filling, kept `inset` squares inside a shape"""
        P = np.array(poly, np.float32); ins = lambda x, y: cv2.pointPolygonTest(P, (float(x), float(y)), True) >= inset - .01 and all(cv2.pointPolygonTest(np.array(h, np.float32), (float(x), float(y)), True) < -inset + .01 for h in holes)
        x0, y0 = P.min(0).astype(int); x1, y1 = P.max(0).astype(int); c = c if isinstance(c, (list, tuple)) else [c]
        ok = lambda a, b: ins(*a) and ins(*b)
        def put(a, b, c, k): ok(a, b) and s.seg(a, b, c, k)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u, v = x - at[0], y - at[1]
                if how == "rows" and (u + 2 * (v % 2)) % 4 < 3: put((x, y), (x + 1, y), c[v // 2 % len(c)], NEYGE)
                if how == "crosses" and u % size == 0 and v % size == 0 and (u // size + v // size) % 2 == 0 and ok((x, y), (x + 1, y + 1)) and ok((x + 1, y), (x, y + 1)): s.x(x, y, c[(v // size) % len(c)])
                if how == "steps":                                         # murgi: a staircase
                    if (u + v) % size == 0: put((x, y), (x + 1, y), c[((u + v) // size) % len(c)], MURGI); put((x + 1, y), (x + 1, y - 1), c[((u + v) // size) % len(c)], MURGI)
                if how == "net":                                           # diamonds with a cross in each
                    if (u + v) % size == 0: put((x, y), (x + 1, y - 1), c[0], GAVANTI)
                    if (u - v) % size == 0: put((x, y), (x + 1, y + 1), c[0], GAVANTI)
        if how == "net" and len(c) > 1:
            h = size // 2
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    u, v = x - at[0], y - at[1]
                    if (u + v) % size == 0 and (u - v) % size == 0 and ((u % size == h and v % size == 0) or (u % size == 0 and v % size == h)) and ok((x - 1, y - 1), (x + 1, y + 1)): s.line([(x - 1, y), (x + 1, y)], c[1]); s.line([(x, y - 1), (x, y + 1)], c[1])
    def rec(s, pal):
        a = np.array([q[:4] for q in s.S], float) * U; d = a[:, 2:] - a[:, :2]; n = np.hypot(*d.T)[:, None]; e = d / n * U * .055
        return np.c_[a[:, :2] + e, a[:, 2:] - e], np.array([pal.index(q[4]) for q in s.S]), np.array([q[5] for q in s.S])


W, RED, ORANGE, GOLD, GREEN, PURPLE, PINK, BLUE, TEAL = "#f6ecd8", "#e2382f", "#f5862a", "#f6c445", "#5cb352", "#a878dc", "#f27aa0", "#5b8fe6", "#3cb8b0"
m2 = lambda p: list(p) + [(-x, y) for x, y in reversed(p) if x != 0]                      # half an outline, and its reflection


def butterfly():
    c = Chart(); up = [(1, -3), (5, -7), (5, -9), (14, -18), (19, -18), (21, -16), (21, -8), (18, -5), (18, -2), (15, 1), (5, 1)]; lo = [(1, -1), (4, 2), (14, 2), (16, 4), (16, 9), (13, 12), (13, 16), (10, 19), (7, 16), (7, 12), (1, 6)]
    iu = [(7, -8), (15, -16), (18, -16), (19, -15), (19, -9), (16, -6), (16, -3), (14, -1), (7, -1), (4, -4), (7, -7)]; il = [(5, 4), (13, 4), (14, 5), (14, 8), (11, 11), (11, 15), (10, 16), (9, 15), (9, 11), (3, 5), (3, 4)]
    for sx in (1, -1):
        f = lambda p: [(x * sx, y) for x, y in p]
        c.line(f(up), PURPLE, close=True); c.line(f(iu), BLUE, close=True); c.fill(f(iu), "net", [TEAL, W], 1, at=(12 * sx, -8)); c.line(f(lo), TEAL, close=True); c.line(f(il), ORANGE, MURGI, close=True); c.fill(f(il), "steps" if sx > 0 else "net", ORANGE, 9)
        for x, y, q in ((8, 7, RED), (11, 7, GOLD), (10, 13, RED)): c.dia(x * sx, y, 2 if y == 7 and x == 8 else 1, q)
        for x, y in ((20, -13), (20, -10), (17, -17), (15, 6), (12, 14)): c.x(x * sx - (sx < 0), y, GOLD)
        c.line(f([(0, -5), (0, -8), (3, -11), (3, -14)]), W); c.dia(3 * sx, -15, 1, GOLD)
    for y, q in ((-4, W), (-2, RED), (0, W), (2, RED), (4, W), (6, RED), (8, W)): c.dia(0, y, 1, q)
    return c


def lotus():
    c = Chart(); bud = m2([(0, -25), (4, -21), (4, -18), (6, -16), (6, -13), (2, -13), (2, -10), (0, -8)]); c.line(bud, BLUE, close=True); c.fill(bud, "net", [BLUE, W], 1, at=(0, -17)); c.dia(0, -17, 2, GOLD); c.dia(0, -17, 1, RED)
    c.dia(0, -6, 2, RED); c.x(-1, -7, GOLD) or c.x(0, -6, GOLD); mid = m2([(0, -3), (5, 2), (5, 7), (0, 12)]); c.line(mid, GOLD, close=True); c.fill(mid, "net", [GOLD, RED], 1, at=(0, 4))
    for sx in (1, -1):
        f = lambda p: [(x * sx, y) for x, y in p]
        fl = f([(8, -9), (8, -14), (11, -11), (14, -14), (14, -10), (18, -10), (13, -5), (11, -5), (8, -8)]); c.line(fl, RED); c.line(f([(11, -11), (11, -7)]), PINK); c.fill(fl, "rows", PINK, 1); c.line(f([(12, -5), (12, -3)]), GREEN)
        pais = f([(9, 0), (12, -3), (20, -3), (23, 0), (23, 7), (20, 10), (13, 10), (11, 8), (11, 5), (9, 3)]); inn = f([(11, 1), (13, -1), (19, -1), (21, 1), (21, 6), (19, 8), (14, 8), (13, 7), (13, 4), (11, 2)]); c.line(pais, BLUE, close=True); c.line(inn, GOLD, close=True); c.dia(17 * sx, 3, 3, RED); c.dia(17 * sx, 3, 1, GOLD); c.line(f([(13, 2), (15, 0), (18, 0)]), GREEN); c.line(f([(15, 7), (18, 7), (20, 5)]), GREEN)
        for x, y in ((21, -3), (24, 2), (24, 5), (21, 10), (16, 11), (17, -4), (13, -4)): c.x((x if sx > 0 else -x - 1), y, W)
        c.line(f([(5, 4), (9, 4), (9, 8), (5, 12), (2, 12), (0, 14)]), GOLD); c.line(f([(7, 5), (7, 8), (4, 11)]), ORANGE, MURGI); leaf = f([(6, 12), (11, 12), (16, 17), (11, 17)]); c.line(leaf, GREEN, close=True); c.line(f([(8, 13), (11, 16)]), GREEN); c.line(f([(9, 13), (12, 16)]), GREEN); l2 = f([(1, 14), (4, 14), (8, 18), (5, 18)]); c.line(l2, GREEN, close=True)
    c.dia(0, 16, 2, RED); c.line([(0, 18), (0, 21)], GREEN); return c


def elephant():
    c = Chart(); out = [(4, 8), (7, 5), (26, 5), (28, 3), (33, 3), (36, 6), (36, 8), (38, 10), (40, 10), (41, 9), (41, 3), (43, 1), (45, 3), (45, 10), (41, 14), (35, 14), (33, 16), (33, 29), (28, 29), (28, 21), (26, 19), (15, 19), (13, 21), (13, 29), (8, 29), (8, 22), (4, 18)]
    c.line(out, W, close=True); rug = [(10, 5), (22, 5), (22, 17), (10, 17)]; ear = [(25, 6), (30, 6), (30, 11), (27, 14), (25, 12)]; c.line(rug, ORANGE, close=True); c.box(12, 7, 20, 15, TEAL); c.fill([(12, 7), (20, 7), (20, 15), (12, 15)], "net", [RED, GOLD], 0, at=(16, 11)); c.line(ear, PINK, close=True); c.fill(ear, "rows", PINK, 1)
    for x in range(10, 22): c.x(x, 5, GOLD if x % 2 else RED); c.x(x, 16, GOLD if x % 2 else RED)
    for y in range(7, 15): c.x(10, y, TEAL if y % 2 else ORANGE); c.x(21, y, TEAL if y % 2 else ORANGE)
    for x in range(10, 22, 2): c.line([(x, 17), (x + 1, 18), (x + 2, 17)], RED, MURGI)
    c.fill([p for p in out], "crosses", W, 1, [rug, ear], 2, (1, 0)) if False else None
    c.fill([(4, 8), (7, 5), (10, 5), (10, 17), (15, 19), (13, 21), (13, 26), (8, 26), (8, 22), (4, 18)], "steps", GREEN, 1); c.fill([(22, 5), (25, 5), (25, 12), (27, 14), (33, 14), (33, 26), (28, 26), (28, 21), (26, 19), (22, 19)], "steps", GREEN, 1)
    for x0 in (8, 28): c.line([(x0, 26), (x0 + 5, 26)], GOLD); [c.x(x0 + i, 26, RED) for i in range(5)]; c.line([(x0, 27), (x0 + 5, 27)], GOLD)
    c.dia(33, 7, 1, GOLD); c.line([(31, 3), (33, 5), (35, 5)], RED); c.line([(35, 14), (38, 17), (41, 17)], GOLD); c.line([(35, 15), (37, 17)], GOLD); [c.x(41 + (i % 2), 4 + i, TEAL) or 0 for i in range(0, 6, 2)] if False else None
    for y in range(4, 10, 2): c.line([(41, y), (43, y + 1), (45, y)][:1] + [(42, y + 1)], TEAL); c.line([(42, y + 1), (44, y + 1), (45, y)], TEAL)
    c.line([(4, 9), (2, 11), (2, 20)], W); c.dia(2, 22, 2, RED); return c


def peacock():
    c = Chart(); body = [(3, 9), (5, 7), (7, 7), (9, 9), (9, 16), (12, 19), (20, 19), (20, 25), (17, 28), (9, 28), (5, 24), (5, 12), (3, 10)]; tail = [(20, 19), (26, 13), (26, 8), (31, 3), (38, 3), (43, 8), (43, 15), (38, 20), (33, 20), (28, 25), (20, 25)]
    c.line(tail, GREEN, close=True); c.line([(24, 19), (28, 15), (28, 9), (32, 5), (37, 5), (41, 9), (41, 14), (37, 18), (32, 18), (27, 23), (22, 23), (22, 21)], GOLD, MURGI, close=True)
    for x, y in ((32, 9), (37, 9), (32, 14), (37, 14), (27, 19)): c.dia(x, y, 2, TEAL); c.dia(x, y, 1, RED)
    c.star(34, 12, 0, W) if False else None
    for x, y in ((25, 11), (28, 5), (33, 1), (36, 1), (41, 5), (44, 9), (44, 12), (41, 17), (36, 21), (31, 23)): c.x(x, y, GOLD)
    c.line(body, BLUE, close=True); c.fill([(5, 9), (9, 9), (9, 17), (5, 17)], "rows", [TEAL, BLUE], 1); wing = [(9, 20), (17, 20), (18, 21), (18, 23), (15, 26), (10, 26), (8, 24), (8, 21)]; c.line(wing, ORANGE, close=True); c.fill(wing, "net", [RED, GOLD], 1, at=(13, 23)); c.dia(6, 10, 1, W)
    for a, b in (((6, 7), (6, 4)), ((5, 7), (2, 4)), ((7, 7), (10, 4))): c.line([a, b], PURPLE); c.dia(b[0], b[1] - 1, 1, GOLD)
    c.line([(3, 9), (1, 11), (3, 11)], ORANGE) if False else c.line([(3, 9), (1, 9), (3, 11)], ORANGE) if False else c.line([(3, 9), (0, 9)], ORANGE); c.line([(0, 9), (1, 10), (3, 10)], ORANGE)
    for x in (11, 15): c.line([(x, 28), (x, 33)], ORANGE); c.line([(x - 2, 34), (x, 32), (x + 2, 34)], ORANGE); c.line([(x, 33), (x, 34)], ORANGE)
    return c


def border(flip):
    """one repeat of a sari border, 24 squares long"""
    c = Chart(); f = lambda p: [(x, -y if flip else y) for x, y in p]
    for y, q in ((0, W), (2, W), (11, W)): c.line(f([(0, y), (24, y)]), q)
    for x in range(0, 24): y = 0 if not flip else -1; c.x(x, y, RED if x % 4 < 2 else GOLD) if x % 2 == 0 else c.x(x, y + (1 if not flip else -1), RED if x % 4 < 2 else GOLD)
    for x0 in (0, 12):
        for q, d in ((ORANGE, 0), (GREEN, 2)): c.line(f([(x0, 4 + d - 1), (x0 + 6, 9 + d - 0)] if False else [(x0, 3 + d), (x0 + 1, 3 + d), (x0 + 1, 4 + d), (x0 + 2, 4 + d), (x0 + 2, 5 + d), (x0 + 3, 5 + d), (x0 + 3, 6 + d), (x0 + 4, 6 + d), (x0 + 4, 7 + d), (x0 + 5, 7 + d), (x0 + 5, 8 + d), (x0 + 7, 8 + d), (x0 + 7, 7 + d), (x0 + 8, 7 + d), (x0 + 8, 6 + d), (x0 + 9, 6 + d), (x0 + 9, 5 + d), (x0 + 10, 5 + d), (x0 + 10, 4 + d), (x0 + 11, 4 + d), (x0 + 11, 3 + d), (x0 + 12, 3 + d)]), q, MURGI)
        c.dia(x0 + 6, -5 if flip else 5, 2, PURPLE); c.dia(x0 + 6, -5 if flip else 5, 1, GOLD); c.line(f([(x0 + 6, 11), (x0 + 6, 13)]), W); c.dia(x0 + 6, -14 if flip else 14, 1, RED); c.line(f([(x0 + 3, 11), (x0 + 3, 12)]), W); c.line(f([(x0 + 9, 11), (x0 + 9, 12)]), W); c.line(f([(x0, 11), (x0, 12)]), W)
    return c


def gopura():
    c = Chart(); y = 20; tiers = [(15, 8), (12, 6), (10, 5), (8, 5), (6, 4), (4, 3)]; q = [ORANGE, RED, ORANGE, RED, ORANGE, RED]
    c.box(-17, 20, 17, 22, W); [c.x(x, 20, GOLD if x % 2 else RED) for x in range(-17, 17)]
    for i, (w, h) in enumerate(tiers):
        c.box(-w, y - h, w, y, q[i]); c.line([(-w - 1, y - h), (w + 1, y - h)], W)
        if i == 0:
            c.line([(-4, y), (-4, y - 4), (-2, y - 6), (2, y - 6), (4, y - 4), (4, y)], GOLD); c.dia(0, y - 3, 2, GREEN); c.line([(0, y - 1), (0, y)], GREEN)
            for sx in (1, -1): c.dia(sx * 9, y - 4, 3, PURPLE); c.dia(sx * 9, y - 4, 1, GOLD); c.line([(sx * 6, y - 7), (sx * 6, y - 1)], W); c.line([(sx * 12, y - 7), (sx * 12, y - 1)], W)
        elif h >= 5:
            for x in range(-(w - 2) // 4 * 4 + 0, w - 1, 4):
                if abs(x) <= w - 3: c.dia(x, y - h // 2 - (h % 2), 2, [GREEN, PURPLE, TEAL][i % 3]); c.seg((x, y - h // 2 - (h % 2)), (x, y - h // 2 - (h % 2) + 1), GOLD)
        else:
            for x in range(-w + 1, w - 1, 2): c.x(x, y - h // 2 - 1, GOLD)
        for x in range(-w, w, 2):
            if i in (1, 3): c.line([(x, y - h), (x + 1, y - h + 1), (x + 2, y - h)], GOLD, MURGI)
        y -= h
    c.line([(-2, y), (-2, y - 2), (0, y - 4), (2, y - 2), (2, y)], GOLD); c.dia(0, y - 6, 2, RED); c.line([(0, y - 8), (0, y - 11)], GOLD)
    return c


def star():
    c = Chart()
    def sym(p, q, k=GAVANTI, close=False):
        for f in (lambda x, y: (x, y), lambda x, y: (-y, x), lambda x, y: (-x, -y), lambda x, y: (y, -x), lambda x, y: (-x, y), lambda x, y: (y, x), lambda x, y: (x, -y), lambda x, y: (-y, -x)): c.line([f(x, y) for x, y in p], q, k, close)
    sym([(0, 0), (4, -4), (4, -11), (0, -7)], RED, close=True); sym([(1, -3), (3, -5), (3, -9), (1, -7)], GOLD, close=True); sym([(2, -5), (2, -7)], W)
    sym([(0, -9), (0, -12)], W); sym([(0, -12), (2, -14), (0, -16)], GREEN); sym([(0, -13), (1, -14), (0, -15)], GOLD); sym([(0, -16), (0, -18)], W); sym([(0, -17), (2, -19)], ORANGE)
    sym([(5, -5), (8, -8)], W); sym([(8, -8), (8, -11), (11, -11)], PURPLE); sym([(9, -9), (11, -9)], GOLD); sym([(11, -11), (12, -12), (13, -11)], TEAL); sym([(4, -13), (6, -13), (6, -15), (8, -15), (8, -13), (10, -13)], TEAL, MURGI)
    return c


def tulsi():
    c = Chart(); c.box(-13, 18, 13, 22, W); [c.x(x, y, RED if (x + y) % 4 < 2 else GOLD) for x in range(-12, 12, 2) for y in (19, 20)]; c.box(-10, 15, 10, 18, ORANGE); c.fill([(-10, 15), (10, 15), (10, 18), (-10, 18)], "rows", GOLD, 1); pot = [(-7, 15), (-7, 5), (-9, 3), (9, 3), (7, 5), (7, 15)]; c.line(pot, RED); c.line([(-7, 5), (7, 5)], RED); c.dia(0, 10, 4, GREEN); c.dia(0, 10, 2, GOLD); c.dia(0, 10, 1, W)
    for sx in (1, -1): c.line([(sx * 7, 7), (sx * 5, 5)], PURPLE); c.line([(sx * 7, 13), (sx * 5, 15)], PURPLE); c.line([(sx * 7, 10), (sx * 4, 10)], PURPLE)
    c.line([(0, 3), (0, -19)], GREEN)
    for i, y in enumerate((1, -3, -7, -11, -15)):
        n = 8 - i
        for sx in (1, -1):
            c.line([(0, y), (sx * n, y - n)] if False else [(0, y), (sx * n, y - n)], GREEN)
            for j in range(2, n + 1, 2): c.line([(sx * j, y - j), (sx * j + sx * 2, y - j)], TEAL); c.seg((sx * j, y - j), (sx * j, y - j - 1), GREEN)
            c.dia(sx * n, y - n - 1, 1, PINK)
    c.dia(0, -20, 1, PINK); return c


def chariot():
    c = Chart()
    for sx in (1, -1):
        x = sx * 9; c.line([(x - 2, 11), (x + 2, 11), (x + 5, 14), (x + 5, 18), (x + 2, 21), (x - 2, 21), (x - 5, 18), (x - 5, 14)], ORANGE, close=True); c.star(x, 16, 3, GOLD); c.dia(x, 16, 1, RED)
        c.line([(sx * 9, -2), (sx * 9, 5)], RED); c.line([(sx * 11, -2), (sx * 11, 5)], RED); [c.line([(sx * 9, y), (sx * 10, y + 1), (sx * 11, y)], GOLD) for y in range(-2, 5, 2)]
    c.box(-16, 5, 16, 9, W); c.fill([(-16, 5), (16, 5), (16, 9), (-16, 9)], "net", [PURPLE, GOLD], 0, at=(0, 7)); c.line([(-14, 9), (-12, 11), (12, 11), (14, 9)], W)
    w, y = 14, -2
    for i, h in enumerate((3, 3, 3, 3)): c.box(-w, y - h, w, y, [RED, GREEN, RED, GREEN][i]); [c.x(x, y - 2, GOLD) for x in range(-w + 1, w - 1, 2)]; w -= 3; y -= h
    c.line([(-3, y), (0, y - 3), (3, y)], GOLD); c.line([(0, y - 3), (0, y - 9)], W); c.line([(0, y - 9), (5, y - 9), (3, y - 7), (5, y - 5), (0, y - 5)], RED); c.fill([(0, y - 9), (5, y - 9), (3, y - 7), (5, y - 5), (0, y - 5)], "rows", ORANGE, 1)
    c.dia(0, 1, 3, PINK); c.dia(0, 1, 1, GOLD); c.line([(0, 4), (0, 5)], PINK); return c


def save(name, parts, lay, pal, cloth, sp=3.9, title=""):
    """parts: (segments n x 4, colours, kinds, widths, seconds 0..1) one per motif, each centred on 0,0"""
    G, A, ox = [], [], 0
    for p in parts: q = p[0].reshape(-1, 2); lo, hi = q.min(0), q.max(0); off = np.array([ox, 0]) - lo; A.append((q + off).reshape(-1, 4)); w, h = hi - lo; G.append([round(float(v), 1) for v in (ox + w / 2, h / 2, w, h)]); ox += w + 30
    M = max(ox, max(g[3] for g in G)); r = np.zeros(sum(len(a) for a in A), REC); r["a"] = np.round(np.concatenate(A) / M * 65535); r["r"] = np.repeat(np.arange(len(A)), [len(a) for a in A]); rng = np.random.default_rng(3)
    for k, j in (("c", 1), ("k", 2), ("w", 3), ("t", 4)): r[k] = np.concatenate([np.broadcast_to(p[j], len(p[0])) for p in parts])
    r["s"] = rng.integers(0, 256, len(r)); n = np.bincount(r["k"], minlength=22); use = np.bincount(r["c"], minlength=len(pal))
    m = dict(page=name, w=round(float(ox)), h=round(max(g[3] for g in G)), ink=0, stitches=len(r), sp=sp, cloth=cloth, threads=pal, use=use.tolist(), kinds={NAMES[i]: int(v) for i, v in enumerate(n) if v and i in NAMES}, groups=G, layouts=lay(G), turn=0)
    r.tofile(f"{ROOT}/data/{name}.bin"); json.dump(m, open(f"{ROOT}/data/{name}.json", "w")); a = r["a"] * (max(m["w"], m["h"]) / 65535); m["page"] = title
    cv2.imwrite(f"{ROOT}/img/{name}_thumb.webp", picture(m, r, a, r["r"], 230, only=0), [cv2.IMWRITE_WEBP_QUALITY, 80]); print(name, len(r), "stitches", len(G), "motifs"); return m, r, a


def lift(page, g, pal, tint=None):
    """one of Ajji's motifs, stitch for stitch"""
    m, r = load(page); a = r["a"] * (max(m["w"], m["h"]) / 65535); q = (r["r"] == g) & (r["k"] != 9); th = [tint(c) if tint else c for c in m["threads"]]; pal += [c for c in dict.fromkeys(th) if c not in pal]; t = r["t"][q].astype(float)
    v = a[q]; lo = v.reshape(-1, 2).min(0) - 20; v = (v - [*lo, *lo]).astype(int); M = np.zeros(v.reshape(-1, 2).max(0)[::-1] + 40, np.uint8)      # leave crumbs behind
    for z in v: cv2.line(M, (z[0], z[1]), (z[2], z[3]), 255, 5)
    L = cv2.connectedComponents(cv2.dilate(M, np.ones((31, 31))))[1]; c = L[(v[:, 1] + v[:, 3]) // 2, (v[:, 0] + v[:, 2]) // 2]; i = np.flatnonzero(q); q[i[np.bincount(c)[c] < .01 * len(v)]] = False; t = r["t"][q].astype(float)
    a = a[q]; kn = r["k"][q] == 8; return [a, np.array([pal.index(c) for c in th])[r["c"][q]], r["k"][q], r["w"][q], (t - t.min()) / max(np.ptp(t), 1) * 65535]


def cells(rows, cw, ch, W_=None, H_=None):
    """place motifs in boxes: rows of (y, [(motif, x, share of the box)])"""
    def f(G): at = [None] * len(G); [at.__setitem__(i, [round(x, 1), round(y, 1), 0, round(min(cw * z / G[i][2], ch * z / G[i][3]), 3)]) for y, row in rows for i, x, z in row]; return at
    return f


def pair():
    pal = [W, RED, ORANGE, GOLD, GREEN, PURPLE, PINK, BLUE, TEAL]; P = [lift("08", 0, pal), lift("36", 1, pal), lift("07", 6, pal), lift("48", 1, pal)]
    for f in (butterfly, elephant, peacock, lotus): c = f(); a, col, k = c.rec(pal); P.append([a, col, k, round(1.28 * 16), np.linspace(0, 1, len(a)) * 65535])
    def lay(G):
        L = []; cw, ch = 700, 740
        for w, h, rows in ((3860, 1700, [(430, [(0, 420, 1), (4, 1210, 1.06), (1, 2300, 1.05), (5, 3260, 1.08)]), (1270, [(2, 1330, .95), (6, 2080, .95), (3, 2790, .95), (7, 3475, .95)])]), (3500, 2060, [(520, [(0, 400, 1.05), (4, 1230, 1.05), (1, 2180, 1.05), (5, 3040, 1.05)]), (1540, [(2, 1180, .92), (6, 1850, .92), (3, 2470, 1), (7, 3110, .96)])]),
                           (1620, 2900, [(400, [(0, 420, 1), (4, 1200, 1)]), (1060, [(1, 420, 1), (5, 1200, 1)]), (1660, [(2, 420, .95), (6, 1200, .95)]), (2430, [(3, 420, 1.1), (7, 1200, 1.1)])])): L.append(dict(w=w, h=h, at=cells(rows, cw, ch)(G)))
        return L + [L[-1]]
    return save("kasuti", P, lay, pal, "#1a1c31")


def sari():
    pal = [W, RED, ORANGE, GOLD, GREEN, PURPLE, PINK, BLUE, TEAL]; P = []
    for f in [lambda: border(False)] * 6 + [lambda: border(True)] * 6 + [gopura, star, tulsi, chariot, star]: c = f(); a, col, k = c.rec(pal); P.append([a, col, k, round(1.28 * 16), np.linspace(0, 1, len(a)) * 65535])
    B = 24 * U
    def lay(G):
        L = []; bh = G[0][3]
        for w, h in ((B * 6, 1110), (B * 6, 1330)):
            at = [[B * (i + .5), bh / 2 + 18, 0, 1] for i in range(6)] + [[B * (i + .5), h - bh / 2 - 18, 0, 1] for i in range(6)]; z = min(1, (h - bh * 2 - 60) / G[0 + 12][3]) * (.83 if h < 1200 else .9); at += [[B * 6 * x, h / 2, 0, round(z * f, 3)] for x, f in (((.375, 1), (.585, .95), (.755, 1), (.905, .92)) if h < 1200 else ((.355, .92), (.578, .88), (.755, .95), (.905, .86)))] + [[B * 6 * .125, bh + (150 if h < 1200 else 200), 0, .52]]; L.append(dict(w=w, h=h, at=at))
        g = 34; mh = max(G[i][3] for i in range(12, 16)); h = bh * 4 + mh * 2 + g * 6; w = B * 3; y = [bh / 2 + g / 2, bh * 1.5 + mh + g * 2.5, bh * 2.5 + mh + g * 3.5, h - bh / 2 - g / 2]; my = [bh + mh / 2 + g * 1.5, h - bh - mh / 2 - g * 1.5]
        row = lambda r: [[B * (i + .5), y[r], 0, 1] for i in range(3)]; at = row(0) + row(2) + row(1) + row(3) + [[w * .26, my[0], 0, 1], [w * .76, my[0], 0, 1], [w * .24, my[1], 0, 1], [w * .74, my[1], 0, 1], [w * .5, h / 2, 0, .001]]
        return L + [dict(w=w, h=h, at=at)] * 2
    return save("ilkal", P, lay, pal, "#7c1420")


if __name__ == "__main__":
    dbg = sys.argv[1][8:] if len(sys.argv) > 1 else None
    for f in (pair, sari):
        m, r, a = f(); dbg and cv2.imwrite(f"{dbg}/{f.__name__}.jpg", picture(m, r, a, r["r"], 620))
    from build import merge; merge()
