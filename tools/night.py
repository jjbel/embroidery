"""The last page: Ajji's paisley and lotus once more, all in gold thread, to be looked at by lamplight.   python tools/night.py     (after tools/build.py)"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from kasuti import lift, save, picture
GOLDS = ["#5a3410", "#8a5518", "#b9791f", "#d99a2c", "#efb944", "#f8d674", "#fdeeb4"]; RUBY, EMERALD = "#b3203a", "#1f7f63"


def zari(jewels=True):
    def f(c):                                   # every thread becomes gold of the same lightness; a few reds and greens stay, as jewels
        L, a, b = cv2.cvtColor(np.float32([[[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]]]), cv2.COLOR_RGB2LAB)[0, 0]; h = math.degrees(math.atan2(b, a)) % 360; C = math.hypot(a, b)
        if jewels and C > 38 and (h < 34 or h > 335) and L < 62: return RUBY
        if jewels and C > 22 and 135 < h < 200 and L < 50: return EMERALD
        return GOLDS[int(np.clip((L - 18) / 11, 1, 6))]
    return f


def lamp():
    """a small clay lamp, in satin"""
    R = []; pal = {"clay": ["#7c3216", "#a4481f", "#c9652c"], "flame": ["#f5862a", "#f8d674", "#fff6d8"]}; sp = 3.9
    for x in np.arange(-88, 89, sp): u = x / 90; top = 10 * (1 - u * u) - 14; bot = 52 * math.sqrt(max(0, 1 - u * u)) - 6; R.append((x, top, x + 3, bot, pal["clay"][int(np.clip(1.5 + 1.4 * math.sin(u * 3 + 1), 0, 2))]))
    for x in np.arange(-92, 93, 11): R.append((x - 4, -14 + 8 * (1 - (x / 92) ** 2), x + 7, -14 + 8 * (1 - (x / 92) ** 2), GOLDS[5]))
    for k, (w, h) in enumerate(((24, 88), (15, 62), (7, 36))):
        for x in np.arange(-w, w + 1, sp * .9): u = min(1, abs(x) / w); R.append((x, -18 - (8 - k * 3), x * (.62 - .4 * (1 - u)), -18 - (8 - k * 3) - h * (1 - u ** 2.3) ** .9 - 5, pal["flame"][k]))
    return R


def page():
    pal = list(GOLDS) + [RUBY, EMERALD]; pais = lift("56", 0, pal, zari()); flip = [pais[0] * [-1, 1, -1, 1], *pais[1:]]; lotus = lift("48", 1, pal, zari()); P = [pais, flip, lotus]; L = lamp()
    pal += [c for c in dict.fromkeys(q[4] for q in L) if c not in pal]; l = [np.array([q[:4] for q in L], float), np.array([pal.index(q[4]) for q in L]), 0, 17, np.linspace(0, 1, len(L)) * 65535]; P += [l] * 7
    def lay(G):
        A = []; s = lambda i, w: round(w / G[i][2], 3)
        for w, h in ((3700, 1820), (3100, 1960)):
            wide = w > 3400; c = w / 2; pw = 1230 if wide else 1010; at = [[w - pw / 2 - 50, 640 if wide else 700, 0, s(0, pw)], [pw / 2 + 50, 640 if wide else 700, 0, s(1, pw)], [c, 700 if wide else 720, 0, s(2, 960 if wide else 860)]]
            at += [[c + (i - 3) * (w * .092) + w * .07, h - 210 + 18 * (i - 3) ** 2 * -.6, 0, 1.25] for i in range(7)]; A.append(dict(w=w, h=h, at=[[round(v, 3) for v in q] for q in at]))
        w, h = 1500, 2750; at = [[w - 370, 1700, 0, s(0, 690)], [370, 1700, 0, s(1, 690)], [w / 2, 660, 0, s(2, 940)]] + [[w / 2 + (i - 3) * 205, 2560 - 11 * (i - 3) ** 2, 0, .95] for i in range(7)]
        return A + [dict(w=w, h=h, at=[[round(v, 3) for v in q] for q in at])] * 2
    return save("night", P, lay, pal, "#1b2048")


if __name__ == "__main__":
    m, r, a = page()
    if len(sys.argv) > 1: cv2.imwrite(sys.argv[1][8:] + "/night.jpg", picture(m, r, a, r["r"], 620))
    from build import merge; merge()
