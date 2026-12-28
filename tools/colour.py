"""Colour the pages Mom hasn't got to (39-57), so the tracer can sew them like the others.

The closed shapes come from Ajji's ink. Below, for each page: where the flowers are and what threads to use.
Everything else that is closed becomes a leaf, every open line a stem.
    python tools/colour.py [--look=DIR] [page ...]      (--look only paints, and writes a picture to check)"""
import sys, os, math, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from scipy import ndimage as ndi
from trace_page import ROOT, BOOK, scan_page, trace, lab

PDF = BOOK + "Adobe Scan 28 Dec 2026 (1) (1).pdf"
# petal tip, petal heart, middle of the flower
FL = dict(rose=("#d8456a", "#8f1f45", "#f0b83a"), pink=("#f2a3b8", "#d4557f", "#f3c64a"), blush=("#fbdcdc", "#ee93a6", "#e9b13a"), coral=("#f58a5e", "#c93a35", "#f6cf5c"), red=("#d8303a", "#8b1322", "#f3c247"),
          gold=("#f7c544", "#e2801f", "#8a3a1c"), lemon=("#fbe68a", "#f2b92e", "#c8641e"), white=("#fbf5e6", "#e6d3a8", "#eda928"), violet=("#a583cf", "#5b3590", "#f5c94c"), plum=("#b14a8f", "#651d5c", "#f0c04a"),
          blue=("#6fa8dc", "#25569f", "#f7d25a"), sky=("#bfe0ee", "#5fa3cc", "#f4c64e"), teal=("#45b3a8", "#0f6a72", "#f6c54a"), ivory=("#fdf8ec", "#efe2c6", "#e8c987"), wine=("#a02a3e", "#5a0f22", "#e7b04a"))
GREEN = ["#3f7d3c", "#5b9a45", "#2f6a4a", "#7fae4e"]
#  F flowers (x, y, reach, threads)   B boxes (x0, y0, x1, y1, colour | [colours by turns] | None)   P single shapes (x, y, colour)
#  L colours of open lines in a box    drop boxes to rub out    shut strokes that close a gap    all fractions of the page as scanned; reach of its width
def fl(names, r, pts): n = names.split(); return [(x, y, r, n[i % len(n)]) for i, (x, y) in enumerate(pts)]
RIB = ["#e0566f", "#fbeedd"]
def p47():
    R = [(93, 792, 27), (146, 812, 31), (211, 790, 34), (268, 818, 32), (323, 768, 28), (371, 812, 31), (447, 776, 38), (527, 832, 41), (52, 806, 15), (28, 803, 8), (10, 802, 7), (200, 658, 7), (222, 655, 10), (248, 656, 10), (288, 658, 15), (334, 668, 23), (380, 654, 26), (431, 680, 31), (480, 650, 29), (550, 692, 34), (616, 662, 46),
         (273, 205, 7), (293, 206, 9), (318, 205, 11), (347, 202, 14), (381, 188, 20), (417, 214, 20), (449, 180, 22), (496, 166, 24), (551, 168, 29)]; D = []; P = []; col = ["#a02a3e", "#e8892c", "#1f6f7a", "#c9477a"]
    at = lambda x, y: (x / 772, .28 + y / 1000 * .72)
    for i, (x, y, r) in enumerate(R):
        D.append(("o", x, y, r)); P.append((*at(x + r * .72, y), col[i % 4]))
        if r > 12: D.append(("o", x, y, r * .45)); P.append((*at(x, y), "#fbeecb"))
        else: P[-1] = (*at(x, y), col[i % 4])
    for x, y, a in [(118, 838, 120), (150, 750, 250), (232, 842, 125), (270, 760, 230), (330, 836, 110), (300, 742, 240), (386, 736, 255), (410, 838, 60), (470, 850, 140), (470, 726, 265), (345, 632, 255), (358, 700, 115), (450, 625, 255), (470, 696, 80), (355, 166, 250), (388, 220, 70), (455, 144, 235), (536, 124, 260), (522, 200, 100), (432, 150, 240)]:      # pairs of short spikes
        for q in (-1, 1): t = math.radians(a); x1, y1 = x - q * 5 * math.sin(t), y + q * 5 * math.cos(t); D.append(("l", [(x1, y1), (x1 + 24 * math.cos(t), y1 + 24 * math.sin(t))]))
    def sprig(x0, y0, x1, y1, n=6):
        D.append(("l", [(x0, y0), (x1, y1)])); a = math.degrees(math.atan2(y1 - y0, x1 - x0))
        for i in range(n):
            for q in (-1, 1): t = (i + .6) / n; D.append(("leaf", x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, a + 180 + q * 38, 24, 4.2))
    sprig(700, 186, 548, 226); sprig(676, 164, 606, 92, 5); sprig(700, 200, 640, 236, 4); sprig(490, 772, 596, 770, 5); sprig(585, 820, 660, 850, 4); sprig(575, 565, 660, 596, 4); sprig(660, 922, 560, 916, 5)
    for x, y, r in [(601, 251, 11), (624, 770, 15), (662, 922, 15)]:
        D.append(("o", x, y, r)); P.append((*at(x, y), "#e8892c")); D += [("leaf", x + r * 1.25 * math.cos(t), y + r * 1.25 * math.sin(t), math.degrees(t), r * 1.5, 3.6) for t in np.arange(8) * math.pi / 4 + .3]
    D += [("o", x, y, 6.5) for x, y in [(543, 38), (565, 44), (585, 56), (553, 62), (574, 72), (606, 74), (562, 88), (580, 104), (596, 90), (650, 100), (672, 92), (690, 112), (655, 126), (512, 254), (486, 250), (470, 262), (495, 270), (520, 280), (455, 280), (478, 288), (450, 300), (660, 256), (676, 270), (690, 290), (654, 282), (430, 900), (448, 896), (440, 914), (464, 908), (470, 926), (450, 934), (420, 920), (405, 940), (520, 540), (540, 552), (512, 556), (532, 570), (636, 818), (506, 738), (640, 740), (690, 800)]]
    return ((0, -1000 * .28 / .72, 2650 * .72 / 1000), D), P


def p53():
    L = lambda *p: ("l", list(p)); D = [
        L((612, 18), (622, 70), (628, 104), (622, 130), (640, 121), (662, 118), (657, 145), (674, 172), (702, 190), (735, 197), (743, 170), (757, 150), (782, 140), (812, 147), (786, 126), (766, 105), (760, 74), (735, 50), (690, 42), (650, 44), (618, 30)), ("o", 716, 98, 11), ("o", 672, 92, 9), L((676, 128), (690, 138), (706, 134)),
        L((735, 197), (741, 245), (747, 292), (764, 340), (762, 384), (748, 420), (733, 460), (716, 500), (698, 532), (672, 566), (636, 602), (600, 618), (550, 632), (500, 655), (465, 686), (430, 742), (400, 795), (366, 846), (336, 890), (312, 920), (290, 914), (272, 894), (256, 906), (246, 878), (226, 892), (240, 852), (290, 790), (330, 710), (360, 636)),
        L((608, 288), (616, 316), (630, 320), (640, 338), (654, 330), (667, 334), (662, 388), (632, 430), (590, 468), (530, 497), (460, 530), (402, 563), (376, 600), (330, 636), (280, 655), (302, 628), (350, 570)), L((606, 290), (560, 335), (482, 394), (412, 440), (356, 482), (330, 530), (286, 575), (250, 618), (292, 612), (322, 590)), L((700, 532), (724, 620), (706, 680), (686, 728)),
        L((1213, 160), (1196, 222), (1160, 262), (1076, 320), (1000, 368), (960, 402), (900, 418), (840, 450), (790, 490), (762, 528), (746, 578)), L((1086, 188), (1070, 285), (1010, 335), (960, 384), (922, 396)), L((820, 505), (786, 540), (770, 590), (750, 650), (742, 700), (727, 760), (704, 790), (680, 782), (664, 752), (650, 780), (648, 824)), L((690, 742), (712, 770)), L((676, 748), (696, 780)),
        L((626, 872), (560, 936), (500, 1000), (430, 1080), (340, 1165), (296, 1204), (250, 1302)), L((606, 975), (550, 1012), (490, 1075), (430, 1140), (350, 1232), (296, 1300)), L((500, 1000), (497, 940), (494, 870), (474, 806)), L((502, 990), (510, 900), (552, 816)), L((494, 958), (470, 935), (448, 922)), L((290, 1200), (290, 1140), (322, 1108), (352, 1090)), L((330, 1110), (318, 1050)),
        L((922, 396), (946, 440), (936, 510), (914, 570), (870, 610), (846, 660), (826, 730), (808, 800), (812, 860), (836, 920), (850, 1000), (856, 1064)), L((922, 396), (950, 404), (1020, 400), (1070, 412), (1096, 452), (1090, 500), (1074, 560), (1080, 602), (1104, 650), (1118, 740), (1130, 860), (1140, 980), (1142, 1090), (1134, 1150), (1100, 1214), (1040, 1250), (1000, 1258)), ("o", 985, 446, 10), L((1000, 1258), (1012, 1240), (1060, 1226)), L((1000, 1016), (980, 1050), (940, 1072)),
        L((505, 295), (474, 250), (440, 215), (392, 178)), L((500, 288), (540, 245), (590, 192)), L((594, 1190), (612, 1230), (648, 1258), (720, 1252), (770, 1262)), L((580, 1168), (594, 1190))]
    def fan(x, y, a0, a1, n, r=46, w=7): return [("leaf", x + 5 * math.cos(math.radians(a)), y + 5 * math.sin(math.radians(a)), a, r * (.86 + .14 * math.sin(i * 2.3)), w) for i, a in enumerate(np.linspace(a0, a1, n))]
    D += fan(474, 804, 140, 400, 8) + fan(554, 814, 170, 370, 5, 40) + fan(446, 922, 130, 300, 6, 42) + fan(672, 884, -160, 160, 11, 60, 8) + fan(828, 905, 40, 200, 6, 60) + fan(770, 830, 200, 330, 4, 44) + fan(300, 1060, 215, 290, 3, 58) + fan(352, 1088, 230, 380, 4, 40) + fan(290, 1138, 180, 300, 4, 42) + fan(578, 1166, 150, 320, 5, 44) + fan(648, 1258, 230, 420, 6, 44) + fan(770, 1262, 190, 420, 7, 46) + fan(476, 250, 120, 300, 5, 44) + fan(392, 178, 120, 330, 6, 42) + fan(590, 192, 200, 300, 3, 40) + fan(1002, 1014, 100, 380, 7, 44) + fan(864, 430, 10, 330, 7, 40)
    return (180, 0, 2850 / 1500 * .72), D


L_ = lambda *p: ("l", list(p))
PAGE = {
 39: dict(cloth="#f3dfc0", drop=[(0, .96, 1, 1), (0, .925, .02, 1)], F=[(.25, .10, .10, "coral"), (.5, .05, .06, "gold"), (.79, .08, .09, "coral"), (.345, .19, .042, "rose"), (.665, .185, .042, "rose"), (.50, .35, .07, "gold"), (.54, .695, .105, "rose"), (.505, .89, .085, "gold")] + fl("violet pink", .05, [(.43, .475), (.58, .475), (.235, .54), (.445, .565), (.605, .56), (.82, .555)]),
          B=[(.27, .145, .48, .25, "#5b93c7"), (.55, .145, .78, .25, "#5b93c7"), (.0, .27, .45, .385, RIB), (.56, .265, 1, .385, RIB), (.0, .84, .44, .93, RIB), (.57, .84, 1, .945, RIB)]),
 40: dict(speck=26, shut=[(.279, .770, .262, .838), (.135, .815, .185, .855)], cloth="#c9d7e6", drop=[(0, .96, 1, 1), (.10, .09, .20, .14), (.73, .33, .8, .36)], F=[(.24, .17, .09, "rose"), (.67, .19, .13, "lemon"), (.69, .225, .05, "gold"), (.48, .53, .14, "coral"), (.52, .69, .15, "rose"), (.80, .625, .10, "violet"), (.20, .80, .10, "violet"), (.36, .835, .07, "violet"), (.57, .83, .06, "rose"), (.86, .42, .06, "rose"), (.87, .89, .06, "rose")]),
 41: dict(speck=26, cloth="#1d5f6b", turn=1, drop=[(0, .955, 1, 1), (.12, .08, .19, .13), (.0, .19, .03, .24)], F=[(.295, .215, .26, "white"), (.20, .665, .13, "red"), (.62, .585, .17, "gold"), (.53, .88, .17, "pink")], greens=["#7fb65a", "#a3c86a", "#4f9c5c", "#8cc27a"], P=[(.486, .235, "#7fb65a")]),
 42: dict(cloth="#7f9fc4", turn=1, k=1.2, gap=3, maxleaf=9000, drop=[(0, .975, 1, 1), (0, 0, .02, 1)], leaf=["#fdf8ec"], stem="#fdf8ec", F=[(.38, .135, .09, "blush"), (.67, .145, .10, "lemon"), (.14, .215, .05, "blush"), (.47, .325, .05, "blush"), (.45, .42, .05, "lemon"), (.485, .495, .05, "blush"), (.31, .805, .08, "lemon"), (.54, .725, .06, "blush"), (.54, .87, .06, "blush"), (.41, .765, .05, "lemon"), (.41, .86, .05, "lemon"), (.80, .70, .05, "blush"), (.79, .895, .05, "blush")], dot="#fdf8ec"),
 43: dict(speck=26, cloth="#fbe3d2", drop=[(0, .978, 1, 1), (.13, .09, .18, .13), (.05, .18, .09, .21)], F=fl("violet blue", .045, [(.305, .315), (.20, .645), (.15, .665), (.275, .675), (.32, .83), (.285, .875)]) + [(.375, .485, .055, "coral"), (.435, .54, .06, "gold"), (.755, .745, .105, "rose")], B=[(.24, .51, .555, .685, ["#e8788f"])], dot="#d8303a", P=[(.863, .68, None), (.314, .264, None), (.392, .62, None), (.314, .557, None)]),
 44: dict(speck=26, maxpetal=1e9, cloth="#5a1740", turn=1, drop=[(0, .985, 1, 1)], greens=["#86b25a", "#5f9f5e", "#a9c56b", "#4d8f63"], F=fl("pink", .115, [(.115, .135), (.135, .395), (.14, .66), (.14, .905)]) + fl("lemon coral white", .075, [(.41, .085), (.365, .165), (.475, .155), (.39, .205), (.41, .32), (.37, .405), (.49, .395), (.385, .445), (.425, .585), (.375, .655), (.5, .65), (.39, .70), (.42, .815), (.375, .89), (.495, .885), (.39, .935)])
          + fl("sky", .05, [(.62, .03), (.64, .225), (.655, .395), (.665, .578), (.66, .765), (.655, .96)]) + fl("gold", .032, [(.825, .083), (.83, .24), (.83, .385), (.81, .533), (.80, .68), (.79, .82), (.785, .968)]), dot="#f7c544", P=[(.107, .226, None)]),
 45: dict(cloth="#f1e7d2", turn=1, k=1.6, speck=26, drop=[(.86, 0, 1, .36), (0, .985, 1, 1), (0, 0, 1, .012), (.62, 0, .80, .028), (.0, .85, .08, .88), (.85, .09, .92, .13)], F=fl("coral", .095, [(.21, .178), (.215, .362), (.215, .556), (.20, .745), (.20, .94)]) + fl("violet", .095, [(.475, .253), (.49, .51), (.488, .78)]) + fl("rose", .062, [(.70, .07), (.74, .26), (.72, .46), (.755, .658), (.735, .848)]) + fl("blue", .055, [(.94, .43), (.945, .60), (.945, .765), (.95, .925)])),
 46: dict(cloth="#23344f", turn=1, k=1.3, speck=26, drop=[(0, .985, 1, 1), (.915, .28, 1, 1), (.84, .13, .90, .17), (.0, .60, .045, .80), (.0, .0, .035, 1), (.89, .66, 1, 1), (.84, .30, 1, .505), (.76, .22, .88, .30)], greens=["#79ad5c", "#9cc26c", "#4d9161", "#b4cd83"],
          F=fl("pink white", .036, [(.148, .06), (.14, .135), (.08, .16), (.155, .26), (.09, .225), (.14, .32), (.09, .355), (.08, .425), (.155, .452), (.145, .52), (.09, .55), (.155, .655), (.105, .625), (.15, .72), (.09, .75), (.10, .81), (.175, .83), (.165, .90), (.10, .935)]) + fl("red", .10, [(.345, .165), (.345, .378), (.35, .577), (.33, .766), (.35, .935)]), B=[(.545, .0, .60, 1, "#f7c544"), (.655, .50, .895, .61, ["#f3c247", "#d8303a", "#f7dc8a"])], shut=[(.885, .508, .885, .602)], dot="#f7c544", maxleaf=9000, P=[(.357, .817, None), (.371, .638, None), (.34, .43, None), (.33, .245, None), (.768, .665, None)]),
 47: dict(cloth="#efd9e2", turn=1, draw=p47()[0], P=p47()[1], F=[], dot="#d8456a", dotmax=700, maxleaf=900, stem="#3f7d3c"),
 48: dict(cloth="#e9e4d6", drop=[(0, .74, 1, 1), (.10, .08, .24, .17), (.975, 0, 1, 1)], leaf=["#1f5fa8", "#c5303c", "#e9a92f", "#2e7d5b"], stem="#1f5fa8", F=[], L=[(.62, 0, .96, .275, "#b3262b")], B=[(.60, 0, 1, .28, None)],
          P=[(.51, .25, "#2a6db8"), (.515, .30, "#e9a92f"), (.51, .42, "#c5303c"), (.12, .56, "#2a6db8"), (.25, .495, "#e9a92f"), (.25, .545, "#c5303c"), (.30, .57, "#2e7d5b"), (.17, .555, "#e9a92f"), (.90, .55, "#2a6db8"), (.73, .495, "#e9a92f"), (.72, .535, "#c5303c"), (.66, .575, "#2e7d5b"), (.79, .565, "#e9a92f"), (.82, .49, "#2a6db8"), (.70, .625, "#2a6db8"),
             (.30, .38, "#c5303c"), (.67, .38, "#c5303c"), (.48, .625, "#c5303c"), (.48, .665, "#c5303c"), (.44, .72, "#c5303c"), (.53, .72, "#c5303c"), (.50, .51, "#e9a92f"), (.50, .58, "#2e7d5b"), (.38, .66, "#2e7d5b"), (.60, .66, "#2e7d5b"), (.45, .67, "#e9a92f"), (.585, .57, None), (.845, .60, "#2a6db8"), (.87, .56, "#2a6db8")], gap=22),
 49: dict(cloth="#cfe0d6", k=1.5, big=.13, add=((-969, -748, .636), [L_((360, 318), (375, 285), (366, 255), (364, 225), (385, 198), (425, 184), (480, 184), (515, 157), (560, 143), (620, 135), (680, 148), (740, 180), (790, 215), (822, 240), (880, 258), (950, 262), (1030, 247), (1100, 232), (1112, 300), (1095, 372), (1040, 366), (960, 346), (880, 330), (820, 318), (745, 332), (680, 352), (620, 358), (560, 340), (520, 312), (480, 284), (420, 284), (395, 300), (360, 318)), L_((620, 137), (572, 160), (565, 190), (640, 222), (720, 240), (822, 240)), L_((580, 297), (660, 284), (740, 278), (815, 284)), ("o", 412, 240, 7), L_((375, 285), (400, 282), (418, 284)),
                    L_((40, 505), (62, 470), (68, 425), (85, 398), (108, 386), (122, 345), (134, 390), (180, 388), (240, 378), (300, 374), (360, 372), (430, 385), (480, 415), (520, 480), (545, 560), (640, 604), (665, 690), (530, 662), (482, 720), (455, 690), (420, 640), (340, 597), (260, 557), (180, 525), (118, 492), (90, 507), (40, 505)), L_((340, 384), (330, 430), (370, 490), (440, 540), (545, 560)), L_((380, 420), (450, 480)), L_((400, 400), (490, 460)), L_((455, 612), (560, 622), (645, 630)), L_((455, 618), (550, 640), (655, 662)), ("o", 152, 440, 7), L_((62, 470), (92, 480), (118, 492))]),
          drop=[(.45, .185, 1, .385), (0, .78, 1, 1), (.76, .08, .92, .17), (.56, .385, 1, .42), (0, 0, .02, 1), (.95, 0, 1, 1), (.62, 0, 1, .185), (.16, .10, .20, .15), (.07, .2, .1, .22), (.62, .33, 1, .39)], F=[], stem="#4a3428", dot="#2d2320", dotmax=300, B=[(0, .50, .65, .80, "#a86f3e")],
          P=[(.182, .123, "#d8303a"), (.367, .164, "#f3c247"), (.24, .2, None), (.35, .35, "#5b8cc6"), (.128, .683, "#e8788f"), (.174, .633, "#f5b8c4"), (.135, .62, "#d8303a"), (.344, .674, "#3f78b8"), (.344, .62, "#3f78b8"), (.285, .633, "#f3c247"), (.406, .628, "#f3c247"), (.53, .647, "#f3c247"), (.579, .674, "#e2a72e"), (.517, .729, "#2f8a7a"), (.56, .729, "#277567"), (.313, .592, None), (.70, .235, "#2f7fa8"), (.66, .222, "#1f5f86"), (.56, .285, "#e58a3a"), (.60, .30, "#e58a3a"), (.62, .272, "#b9562a")]),
 50: dict(cloth="#4b1626", drop=[(0, .975, 1, 1), (.0, 0, .075, 1), (.96, 0, 1, 1), (.33, .012, .375, .032), (.34, .32, .38, .34), (.85, .30, .90, .32), (.62, .322, 1, .335), (.30, .64, .345, .66), (.84, .37, .88, .39), (.735, .637, .77, .655), (.92, .93, 1, 1), (.1, .34, .6, .36), (.6, .68, .95, .70)], turnby=["#f3c04a", "#e8586a", "#3fa7a0"], F=[], stem="#f6e6c8", dot="#f3c04a"),
 51: dict(blank=[(.63, .05, .82, .33)], cloth="#f6e6df", turn=1, k=4.2, s=2.2, speck=70, drop=[(.95, .10, 1, .125), (.985, 0, 1, 1), (.03, .18, .345, .37), (0, 0, 1, .10), (.975, .5, 1, 1), (.0, .0, .33, 1), (.46, .19, .56, .25), (.83, .32, .95, .39)], F=fl("rose coral rose", .145, [(.755, .245), (.50, .53), (.73, .835)])),
 52: dict(cloth="#8fb4c9", drop=[(0, .985, 1, 1), (0, 0, .5, .035), (.66, 0, 1, .012)], F=fl("blush", .14, [(.365, .32), (.335, .575), (.68, .59)]) + [(.583, .165, .19, "blush"), (.72, .33, .10, "blush"), (.40, .86, .11, "pink"), (.50, .77, .07, "pink")], P=[(.12, .41, "#6b4228"), (.22, .42, "#6b4228"), (.54, .27, "#6b4228"), (.50, .50, "#6b4228"), (.39, .73, "#6b4228"), (.365, .85, "#f2a3b8")], stem="#6b4228"),
 53: dict(cloth="#31473a", src=[("53b", 1, (.2, 0, 1, 1), 1.0)], draw=p53(), crop=(180, 0, 1240, 1330), F=[], stem="#efe6d2", greens=["#86b25a", "#a9c56b", "#6aa06a", "#c3d58a"], dotmax=0, maxleaf=3000),
 54: dict(cloth="#e4c9a2", src=[("54a", 1, (.12, .01, .94, .97), 1.0), ("54b", 1, (0, 0, 1, 1), .98)], maxleaf=16000, drop=[(0, 0, .25, .03), (0, .05, .025, .13), (.36, 0, .42, .03), (.665, 0, .69, .02), (.45, .90, .47, 1)],
          F=[(.170, .257, .075, "rose"), (.247, .393, .052, "violet"), (.302, .471, .052, "coral"), (.367, .343, .07, "white"), (.114, .357, .046, "gold"), (.375, .457, .04, "pink"), (.392, .54, .045, "blue"), (.148, .507, .036, "red"), (.2, .55, .036, "pink"), (.174, .464, .026, "lemon"), (.341, .15, .023, "sky"), (.30, .2, .026, "sky"), (.38, .164, .021, "sky"), (.2425, .164, .031, "coral"), (.2125, .129, .021, "coral"), (.148, .114, .031, "plum"), (.088, .071, .031, "plum"), (.234, .579, .021, "lemon"), (.097, .49, .04, "violet")]
            + fl("white pink white lemon", .042, [(.675, .086), (.812, .157), (.568, .264), (.881, .286), (.924, .264), (.7095, .307), (.714, .429), (.778, .493), (.842, .543), (.667, .629), (.757, .629)]),
          P=[(.3925, .829, "#e8788f"), (.41, .95, "#e8788f")], B=[(.555, .545, .99, .97, ["#d79a45", "#c07f35"])], L=[(.21, .70, .45, 1, "#c9506c"), (.475, .57, .99, 1, "#7a4a22"), (.80, .21, .99, .48, "#7a4a22")]),
 55: dict(cloth="#2f5d7a", src=[("55a", 0, (.10, .02, .85, .985), 1.0)], maxleaf=2500, gap=5, drop=[(0, 0, .2, .04)], stem="#e9bd4a", greens=["#8fc06a", "#b7d27c", "#6aa86f"],
          F=fl("white pink lemon", .037, [(.0714, .15), (.148, .097), (.264, .064), (.357, .14), (.28, .214), (.381, .257), (.099, .25), (.4615, .314), (.423, .407), (.681, .664), (.7505, .589), (.844, .561), (.8955, .619), (.782, .674), (.854, .686), (.925, .726), (.813, .783), (.8735, .836), (.766, .86), (.6835, .871), (.282, .874), (.357, .793), (.3625, .893)])),
 56: dict(big=.16, cloth="#1e2f5c", src=[("56a", 0, (.08, .21, .84, .86), 1.0), ("56b", 1, (.01, .29, .68, .90), 1.0)], k=2.4, s=1.6, boost=[(0, 0, .615, 1, 3.2, 2.0)], shut=[(.725, .755, .745, .775), (.858, .820, .888, .831)], maxleaf=7000, F=[(.06, .44, .035, "rose"), (.12, .785, .022, "rose"), (.175, .76, .025, "coral"), (.21, .87, .02, "gold"), (.262, .86, .025, "rose"), (.385, .56, .03, "gold")], B=[(.255, .17, .50, .39, "#f7c544"), (.29, .82, .51, .92, "#f7c544")], drop=[(.615, .60, .64, .67), (.38, .0, .44, .07)], stem="#e9bd4a",
          P=[(.85, .65, "#d8456a"), (.80, .40, "#d8456a"), (.82, .32, "#fbf5e6"), (.90, .33, "#e8627f"), (.92, .42, "#e8b48c"), (.80, .28, "#e8b48c"), (.845, .20, "#6b3a20"), (.84, .45, "#f7c544"), (.82, .92, "#3b2a55"), (.835, .85, "#fbf5e6"), (.74, .40, "#e2a72e"), (.71, .22, "#f2a3b8"), (.735, .22, "#f2a3b8"), (.75, .25, "#f2a3b8"), (.665, .34, "#f2a3b8"), (.675, .43, "#f2a3b8"), (.70, .06, "#e2a72e"), (.85, .78, "#fbf5e6"), (.76, .745, "#a02a3e")]),
 57: dict(cloth="#dfe8d2", src=[("57a", 0, (.05, .03, .88, .94), 1.0)], k=2.2, s=1.8, loops=1, maxpetal=1800, maxleaf=600, drop=[(.64, .37, .67, .41), (.92, .94, .95, .97)], stem="#4d8a48",
          F=fl("violet white rose", .049, [(.305, .062), (.216, .126), (.397, .115), (.318, .170), (.438, .203), (.277, .249), (.370, .257), (.845, .153), (.672, .278), (.914, .277), (.697, .358), (.811, .369), (.120, .718), (.246, .737), (.337, .809), (.090, .861), (.182, .936), (.570, .752), (.650, .733), (.641, .808), (.727, .819), (.583, .883), (.683, .893), (.769, .899)])),
}


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
def tolab(h): return cv2.cvtColor((rgb(h)[None, None] / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]


def picture(p):
    """the page as it was scanned; the last few are photographs on a bigger sheet"""
    o = PAGE[p]
    if "src" not in o: a = scan_page(p); return cv2.resize(a, None, fx=2650 / max(a.shape), fy=2650 / max(a.shape), interpolation=cv2.INTER_AREA)
    import pymupdf
    d = pymupdf.open(PDF); im = d[p - 1].get_images(); out = []
    for name, turn, (x0, y0, x1, y1), k in o["src"]:
        px = pymupdf.Pixmap(d, im["ab".index(name[-1])][0]); a = np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width, px.n)[:, :, 2::-1].copy(); h, w = a.shape[:2]; a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        if turn: a = cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE)
        out.append(cv2.resize(a, None, fx=1900 * k / a.shape[0], fy=1900 * k / a.shape[0], interpolation=cv2.INTER_AREA))
    H = max(a.shape[0] for a in out); return np.hstack([cv2.copyMakeBorder(a, 0, H - a.shape[0], 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for a in out])


def loops(m, F):
    """daisies drawn as bare strokes: make each stroke a petal that can be filled"""
    K = m.astype(np.uint8); M = m
    for x, y, r in F:                                                       # one flower's window at a time
        w = (slice(max(0, int(y - r * 1.2)), int(y + r * 1.2)), slice(max(0, int(x - r * 1.2)), int(x + r * 1.2))); m = M[w]; k = K[w].copy(); x, y = x - w[1].start, y - w[0].start; yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        d = np.hypot(xx - x, yy - y); a = np.arctan2(yy - y, xx - x); z = m & (d > .42 * r) & (d < r); h = np.bincount(((a[z] + math.pi) / (2 * math.pi) * 72).astype(int) % 72, minlength=72).astype(float); h = ndi.gaussian_filter1d(h, 1.6, mode="wrap")
        pk = [i for i in range(72) if h[i] > .28 * h.max() and h[i] >= max(h[i - 1], h[(i + 1) % 72]) and h[i] > h[i - 1]]; k[d < r * 1.04] = 0
        for i in pk:
            t = (i + .5) / 72 * 2 * math.pi - math.pi; near = z & (np.abs((a - t + math.pi) % (2 * math.pi) - math.pi) < .16); R1 = float(np.percentile(d[near], 96)) if near.sum() > 8 else r * .9; R0 = r * .27; c = (R0 + R1) / 2
            cv2.ellipse(k, (int(x + c * math.cos(t)), int(y + c * math.sin(t))), (int((R1 - R0) / 2), max(5, int(min(r * .155, 2.6 * r / max(6, len(pk)) * .42)))), math.degrees(t), 0, 360, 1, 2)
        cv2.circle(k, (int(x), int(y)), int(r * .2), 1, 2); K[w] = k
    return K > 0


def redraw(D, H, W):
    """pencil too faint to trace: drawn over by hand, in the pixels of a picture `frame` = (left, top, scale) of the page"""
    m = np.zeros((H, W), np.uint8); (fx, fy, k), items = D; T = lambda x, y: (int((x - fx) * k), int((y - fy) * k))
    for it in items:
        if it[0] == "o": cv2.circle(m, T(it[1], it[2]), max(3, int(it[3] * k)), 1, 3)
        elif it[0] == "leaf":                                               # x, y, angle, length, half width
            _, x, y, a, n, w = it; c = T(x + n / 2 * math.cos(math.radians(a)), y + n / 2 * math.sin(math.radians(a))); cv2.ellipse(m, c, (int(n / 2 * k), max(4, int(w * k))), a, 0, 360, 1, 3)
        else:
            p = np.array(it[1], float); t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            if len(p) > 2: from scipy.interpolate import PchipInterpolator as I; u = np.linspace(0, t[-1], int(t[-1] / 4) + 2); p = np.stack([I(t, p[:, 0])(u), I(t, p[:, 1])(u)], 1)
            cv2.polylines(m, [np.array([T(*q) for q in p], np.int32)], False, 1, 4)
    return m > 0


def pen(im, o):
    """the lines, whatever they were drawn with"""
    H, W = im.shape[:2]; g = im.min(2).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), o.get("s", 1.0)); bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((41, 41))), (0, 0), 30)
    d = (1 - g / np.maximum(bg, 60)) * o.get("k", 1.0); m = d > .30
    for x0, y0, x1, y1, k, s_ in o.get("boost", []):                          # a fainter corner of the page
        q = (slice(int(y0 * H), int(y1 * H)), slice(int(x0 * W), int(x1 * W))); g_ = cv2.GaussianBlur(im.min(2).astype(np.float32)[q], (0, 0), s_); m[q] = (1 - g_ / np.maximum(bg[q], 60)) * k > .30
    if o.get("draw"): m = redraw(o["draw"], H, W)
    for x0, y0, x1, y1 in o.get("drop", []): m[int(y0 * H):int(math.ceil(y1 * H)), int(x0 * W):int(math.ceil(x1 * W))] = 0
    if o.get("add"): m |= redraw(o["add"], H, W)
    for x0, y0, x1, y1 in o.get("shut", []): cv2.line(z := m.astype(np.uint8), (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H)), 1, 4); m = z > 0
    m[:8], m[-8:], m[:, :8], m[:, -8:] = 0, 0, 0, 0
    if o.get("loops"): m = loops(m, [(x * W, y * H, r * W) for x, y, r, _ in o["F"]])
    l, s = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[1:3]; ok = (np.maximum(s[:, 2], s[:, 3]) >= o.get("speck", 11)); ok[0] = 0; return ok[l]


def shapes(ink, gap=11, big=.06):
    """closed shapes, small gaps in the pen line forgiven"""
    H, W = ink.shape; ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); k = ink.astype(np.uint8); L = np.zeros((H, W), np.int32); n = 0; todo = ~ink
    for r in [q for q in (1, 3, 5, 8, 11, 16, 22) if q <= gap]:
        ball = cv2.dilate(k | (L > 0).astype(np.uint8), ell(r) if r > 1 else np.ones((2, 2), np.uint8)) == 0
        m, l, st, _ = cv2.connectedComponentsWithStats((ball & todo).astype(np.uint8), connectivity=4)
        ok = (st[:, 4] >= (10 if r < 3 else 60)) & (st[:, 4] < big * H * W) & (st[:, 0] > 10) & (st[:, 1] > 10) & (st[:, 0] + st[:, 2] < W - 10) & (st[:, 1] + st[:, 3] < H - 10); ok[0] = 0
        new = np.where(ok, np.cumsum(ok) + n, 0)[l]
        if r > 1: j = ndi.distance_transform_edt(new == 0, return_indices=True); new = np.where((j[0] <= r + 1.5) & todo & (L == 0) & (new == 0), new[j[1][0], j[1][1]], new)
        L = np.where(new > 0, new, L); n += int(ok.sum()); todo &= L == 0
    return L, n


def paint(p, look=None):
    o = PAGE[p]; im = picture(p); ink = pen(im, o); H, W = ink.shape; L, n = shapes(ink, o.get("gap", 11), o.get("big", .06)); rng = np.random.default_rng(p); cl = tolab(o["cloth"])
    out = np.tile(cl, (H, W, 1)).astype(np.float32); yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); ob = ndi.find_objects(L, n); info = {}
    F = [(x * W, y * H, r * W, FL[c], i) for i, (x, y, r, c) in enumerate(o.get("F", []))]; greens = o.get("leaf") or o.get("greens") or GREEN; streak = lambda t, s: np.sin(t * 1.9 + s) * .6 + np.sin(t * 3.1 + s * 2) * .4
    for i in range(1, n + 1):
        ys, xs = np.nonzero(L[ob[i - 1]] == i)
        if not len(ys): continue
        ys = ys + ob[i - 1][0].start; xs = xs + ob[i - 1][1].start; ev, evec = np.linalg.eigh(np.cov(np.stack([xs, ys])) + np.eye(2) * .1); info[i] = (xs.mean(), ys.mean(), len(ys), math.sqrt(ev[1] / ev[0]), evec[:, 1], len(ys) / max(1, (np.ptp(xs) + 1) * (np.ptp(ys) + 1)))
    mid = {}                                                                # the round shape nearest each flower's centre is its middle
    for fx, fy, r, c, j in F:
        q = [(math.hypot(v[0] - fx, v[1] - fy), i) for i, v in info.items() if v[2] < .12 * math.pi * r * r and v[3] < 1.7 and math.hypot(v[0] - fx, v[1] - fy) < .33 * r]
        if q: mid[j] = min(q)[1]
    owner = {}; col = {}
    for i, (x, y, A, asp, ax, sol) in info.items():
        c = greens[int(rng.integers(len(greens)))]; f = None; kind = "leaf"
        if asp < 1.45 and A < o.get("dotmax", 420) and "dot" in o: c = o["dot"]; kind = "dot"
        best = min((((x - fx) ** 2 + (y - fy) ** 2) ** .5 / r, j) for fx, fy, r, _, j in F) if F else (9, 0)
        if best[0] < 1 and A < o.get("maxpetal", .5 * math.pi * F[best[1]][2] ** 2): f = F[best[1]]; kind = "petal"
        elif best[0] < 1 and not o.get("rings"): c = None
        for x0, y0, x1, y1, v in o.get("B", []):
            if x0 * W < x < x1 * W and y0 * H < y < y1 * H and not (f and best[0] < .9): c = v if v is None or isinstance(v, str) else v[int(np.sum([x0 * W < q[0] < x and y0 * H < q[1] < y1 * H for q in info.values()])) % len(v)]; kind = "plain"; f = None
        if "rings" in o: c = o["rings"][int(np.clip(math.log2(max(A, 120) / 120), 0, 9)) % len(o["rings"])] if asp < 1.6 else c; kind = "plain" if asp < 1.6 else kind
        if "turnby" in o and kind != "dot": c = o["turnby"][int(round(math.degrees(math.atan2(ax[1], ax[0])) / 60)) % 3] if asp > 1.2 else o["turnby"][0]; kind = "plain"
        if "sym" in o: c = greens[zlib.crc32(b"%d %d" % (round(abs(x / W - o["sym"]) * 18), round(y / H * 30))) % len(greens)]; kind = "plain"
        if kind == "leaf" and A > o.get("maxleaf", 1e9): c = None
        for px, py, v in o.get("P", []):
            if L[int(py * H), int(px * W)] == i: c = v; kind = "plain"; f = None
        for j, k in mid.items():
            if k == i: f = F[j]; kind = "mid"
        if c is None and not f: owner[i] = None; continue
        owner[i] = f; col[i] = (c, kind)
    L = np.where(np.isin(np.arange(n + 1), list(col)), np.arange(n + 1), 0)[L]                    # gaps are cloth
    j = ndi.distance_transform_edt(L == 0, return_indices=True); G = np.where((j[0] < 5) & ink, L[j[1][0], j[1][1]], L)             # shapes reach to the middle of their outline
    for i, (c, kind) in col.items():
        sl = ob[i - 1]; pad = (slice(max(0, sl[0].start - 7), sl[0].stop + 7), slice(max(0, sl[1].start - 7), sl[1].stop + 7)); m = G[pad] == i; X, Y = xx[pad][m], yy[pad][m]; x, y, A, asp, ax, _ = info[i]; f = owner[i]; jit = rng.normal(0, 2.2); s = rng.random() * 9
        if kind == "petal":
            d = np.hypot(X - f[0], Y - f[1]) / f[2]; t = np.clip((d - .12) / .62, 0, 1)[:, None]; v = tolab(f[3][1]) * (1 - t) + tolab(f[3][0]) * t; a = np.arctan2(Y - f[1], X - f[0]); v = v + np.stack([jit + 4.5 * streak(a * f[2] * .32, s), 0 * a, 0 * a], 1)
        elif kind == "mid": v = np.tile(tolab(f[3][2]), (len(X), 1)) + np.stack([3 * streak((X + Y) * .5, s), 0 * X, 0 * X], 1)
        else:
            u = (X - x) * ax[0] + (Y - y) * ax[1]; w = -(X - x) * ax[1] + (Y - y) * ax[0]; v = np.tile(tolab(c), (len(X), 1)); half = np.sign(w) * 4.5 if kind == "leaf" and A > 500 and asp > 1.3 else 0
            v = v + np.stack([jit + half + 4 * streak((u * .8 + np.abs(w)) * .55 if kind == "leaf" else w * .55 if asp < 2.6 else u * .55, s), 0 * u, 0 * u], 1)
        q = out[pad]; q[m] = v; out[pad] = q
    # lines: veins and outlines a little darker than what they lie on, stems in the open
    stem = tolab(o.get("stem", "#4f7a3a" if cl[0] > 55 else "#a9c56b")); side = lambda dx, dy: np.roll(G * 0 + L, (dy, dx), (0, 1)); near = cv2.dilate((L > 0).astype(np.uint8), np.ones((13, 13))) > 0
    base = np.tile(stem, (H, W, 1)).astype(np.float32)
    for x0, y0, x1, y1, v in o.get("L", []): base[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = tolab(v)
    for fx, fy, r, c, _ in F:
        z = (xx - fx) ** 2 + (yy - fy) ** 2 < r * r; base[z & ~near] = tolab(c[0]); base[z & near] = tolab(c[1])
    dk = out.copy(); dk[..., 0] = np.where(dk[..., 0] > 45, dk[..., 0] - 21, dk[..., 0] + 24); on = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3))) > 0; shaped = cv2.erode((G > 0).astype(np.uint8), np.ones((3, 3))) > 0
    edge = cv2.dilate((G == 0).astype(np.uint8), np.ones((9, 9))) > 0                                # the outer rim of a shape needs no line of its own
    out = np.where((on & shaped & ~edge)[..., None], dk, np.where((on & (G == 0))[..., None], base, out))
    bgr = (np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8); clean = np.repeat((255 - 255 * ink.astype(np.uint8))[..., None], 3, 2)
    if "crop" in o:
        (fx, fy, k_), _ = o["draw"]; x0, y0, x1, y1 = [int(v) for v in ((o["crop"][0] - fx) * k_, (o["crop"][1] - fy) * k_, (o["crop"][2] - fx) * k_, (o["crop"][3] - fy) * k_)]; bgr, clean, im = [a[y0:y1 // 2 * 2, x0:x1 // 2 * 2] for a in (bgr, clean, im)]
    if o.get("turn"): bgr, clean, im = [cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE) for a in (bgr, clean, im)]
    if look:
        a = bgr.copy(); a[clean[..., 0] < 128] = (a[clean[..., 0] < 128] * .55).astype(np.uint8); s = 1250 / max(a.shape); os.makedirs(look, exist_ok=True); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); cv2.putText(a, str(p), (8, 34), 0, 1.1, (0, 0, 0), 3)
        if o.get("grid"): [(cv2.line(a, (int(a.shape[1] * t / 20), 0), (int(a.shape[1] * t / 20), a.shape[0]), (255, 255, 255), 1), cv2.line(a, (0, int(a.shape[0] * t / 20)), (a.shape[1], int(a.shape[0] * t / 20)), (255, 255, 255), 1), cv2.putText(a, str(t * 5), (int(a.shape[1] * t / 20) + 2, 12), 0, .4, (0, 0, 255), 1), cv2.putText(a, str(t * 5), (2, int(a.shape[0] * t / 20) - 2), 0, .4, (0, 0, 255), 1)) for t in range(1, 20)]
        cv2.imwrite(f"{look}/p{p}.jpg", a, [1, 88])
    return cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA), clean, im


def page(p, look=None, debug=None):
    import warnings; warnings.filterwarnings("ignore"); cv2.setNumThreads(1)
    t0 = time.time(); col, clean, im = paint(p, look)
    if look: return f"{p} {time.time() - t0:.1f}s"
    s = trace(p, debug, art=(col, clean)) + f"  {time.time() - t0:.0f}s"; h, w = col.shape[:2]
    for x0, y0, x1, y1 in PAGE[p].get("blank", []):                         # someone's name, which stays off the public page (fractions of the upright picture)
        H, W = im.shape[:2]; q = im[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]; q[:] = np.clip(np.percentile(q.reshape(-1, 3), 60, 0) + np.random.default_rng(1).normal(0, 1.2, q.shape), 0, 255)
    cv2.imwrite(ROOT + f"/img/{p}_ink.webp", cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 80]); os.remove(ROOT + f"/img/{p}_col.webp"); return s


if __name__ == "__main__":
    a = sys.argv[1:]; look = a.pop(0)[7:] if a and a[0].startswith("--look=") else None; dbg = a.pop(0)[8:] if a and a[0].startswith("--debug=") else None
    from concurrent.futures import ProcessPoolExecutor
    P = [int(x) for x in a] or list(PAGE)
    with ProcessPoolExecutor(8) as ex:
        for s in ex.map(page, P, [look] * len(P), [dbg] * len(P)): print(s, flush=True)
