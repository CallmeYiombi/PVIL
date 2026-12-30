"""Figure 1 of the paper, as an SVG: (a) the encoder, (b) the three loss terms with the views each
term and inference use, and (c) the intervention-effect term.

The cell images in <views>/{C,N,S,CD,SD}.png and the outlines in <views>/outlines.json are written by
scripts/make_fig1_views.py from one JUMP-CP training-batch crop (cpg0016, CC0 1.0; source_6,
110000295622_K04_s6, crop 600051, 233 cells in the field, density 0.3294). The views are built with
the code training uses; the cell drawings in panel c are that crop's segmentation outlines.
Convert the result to a vector PDF with scripts/svg2pdf.py.

Run: python scripts/make_fig_arch.py <out.svg>
"""
import base64
import json
import math
import re
import sys
from pathlib import Path

DST = sys.argv[1]
VIEWS = Path(__file__).resolve().parents[1] / "docs/figures/fig1_views"
W, H = 1800, 1112
INK, GREY = "#192934", "#5B6C78"
FRO, FROE, FROB = "#DDE8F7", "#5379AA", "#F4F8FD"
TRA, TRAE = "#FFF0D9", "#BD752C"
ZC, ZN = "#256D79", "#92BFC3"
TEAL, HI, PANEL = "#08776D", "#DDF1EC", "#F1F8F6"
POS, NEG = "#2257A7", "#BE502F"
BACK, GONE = "#8D99A3", "#101820"
AR, TM = "Arial, Liberation Sans, sans-serif", "Times New Roman, Liberation Serif, serif"
ADV = {"z": .389, "e": .444, "L": .556, "C": .667, "N": .667, "S": .5, "c": .444, "n": .5, "i": .278, "j": .278, "k": .444, "p": .5,
       "q": .5, "t": .278, "a": .5, "s": .389, "m": .722, "x": .444, "r": .389}
o = []


def text(x, y, s, size=27, fam=AR, anchor="middle", w=400, it=False, fill=INK):
    st = ' font-style="italic"' if it else ""
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-family="{fam}" font-weight="{w}"{st} text-anchor="{anchor}" fill="{fill}">{s}</text>')


def sym(xc, y, base, sup="", sub="", size=36, fill=INK, subit=True, tilde=False):
    """A symbol with sub- and superscripts; xc is the centre of the whole group."""
    ss = round(size * .66, 1); adv = lambda s, z: sum(ADV[c] for c in s) * z
    x = xc - (adv(base, size) + max(adv(sup, ss), adv(sub, ss))) / 2
    text(x, y, base, size, TM, "start", it=True, fill=fill)
    bx = x + adv(base, size) + size * .03
    if sup:
        text(bx + size * .04, y - size * .36, sup, ss, TM, "start", it=len(sup) < 3, fill=fill)
    if sub:
        text(bx, y + size * .2, sub, ss, TM, "start", it=subit, fill=fill)
    if tilde:
        a, b, u = x + size * .03, y - size * .56, size * .1
        o.append(f'<path d="M{a:.1f},{b:.1f} C{a+u:.1f},{b-u*1.5:.1f} {a+2*u:.1f},{b-u:.1f} {a+2.4*u:.1f},{b-u*.3:.1f} C{a+3*u:.1f},{b+u*.3:.1f} {a+3.7*u:.1f},{b+u*.2:.1f} {a+4.4*u:.1f},{b-u*.9:.1f}" '
                 f'fill="none" stroke="{fill}" stroke-width="{size*.05:.2f}" stroke-linecap="round"/>')


def path(pts, r):
    """A polyline with corners rounded to radius r."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, v = math.dist(a, b), math.dist(b, c); k = min(r, u / 2, v / 2)
        d += (f" L{b[0]+(a[0]-b[0])*k/u:.1f},{b[1]+(a[1]-b[1])*k/u:.1f} Q{b[0]:.1f},{b[1]:.1f} "
              f"{b[0]+(c[0]-b[0])*k/v:.1f},{b[1]+(c[1]-b[1])*k/v:.1f}")
    return d + f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"


def line(pts, col=INK, w=2.6, dash=None, r=0):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    o.append(f'<path d="{path(pts, r)}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="butt"{da}/>')


def arrow(pts, col=INK, w=2.6, L=14, hw=6.5, r=0):
    (x0, y0), (x1, y1) = pts[-2:]
    n = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / n, (y1 - y0) / n
    bx, by = x1 - ux * L, y1 - uy * L
    line(pts[:-1] + [(bx + ux, by + uy)], col, w, r=r)
    o.append(f'<path d="M{x1:.1f},{y1:.1f} L{bx-uy*hw:.1f},{by+ux*hw:.1f} L{bx+uy*hw:.1f},{by-ux*hw:.1f} Z" fill="{col}"/>')


def box(x0, y0, x1, y1, fill="#FFFFFF", ec=INK, lw=2.2, r=8):
    st = f'stroke="{ec}" stroke-width="{lw}"' if ec else 'stroke="none"'
    o.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1-x0:.1f}" height="{y1-y0:.1f}" rx="{r}" fill="{fill}" {st}/>')


def half(x0, y0, x1, y1, fill, left, r=8):
    """A bar rounded on one side; two of them joined make z_c|z_n and trunk|LoRA."""
    d = (f"M{x1},{y0} L{x0+r},{y0} Q{x0},{y0} {x0},{y0+r} L{x0},{y1-r} Q{x0},{y1} {x0+r},{y1} L{x1},{y1} Z" if left else
         f"M{x0},{y0} L{x1-r},{y0} Q{x1},{y0} {x1},{y0+r} L{x1},{y1-r} Q{x1},{y1} {x1-r},{y1} L{x0},{y1} Z")
    return d, fill


def shape(df, ec, lw=2.2):
    o.append(f'<path d="{df[0]}" fill="{df[1]}" stroke="{ec}" stroke-width="{lw}" stroke-linejoin="round"/>')


def module(xc, y, w, h, lab, kind="fro", size=27):
    f, e = (FRO, FROE) if kind == "fro" else (TRA, TRAE)
    box(xc - w / 2, y, xc + w / 2, y + h, f, e); text(xc, y + h / 2 + size * .35, lab, size)


def plus(x, y, r=14):
    o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFFFFF" stroke="{INK}" stroke-width="2.2"/>')
    line([(x - 7.5, y), (x + 7.5, y)], w=2.2); line([(x, y - 7.5), (x, y + 7.5)], w=2.2)


def head(x, a, s):
    text(x, 46, a, 40, w=700, anchor="start"); text(x + 42, 45, s, 30, w=700, anchor="start")


def layer(name):
    o.append(f'<g inkscape:label="{name}" inkscape:groupmode="layer">')


MASK = json.loads((VIEWS / "outlines.json").read_text(encoding="utf-8")); CEN = MASK["centre"]
IMG = {v: "data:image/png;base64," + base64.b64encode((VIEWS / f"{v}.png").read_bytes()).decode() for v in ("C", "N", "S", "CD", "SD")}


def image(v, x, y, s):
    o.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{s:.1f}" height="{s:.1f}" preserveAspectRatio="xMidYMid meet" xlink:href="{IMG[v]}"/>')


layer("a encoder")
head(18, "a", "Shared encoder")
T, G, X0, TY = 124, 14, 20, 104
TX = [X0 + k * (T + G) for k in range(4)]; AX = X0 + 2 * T + 1.5 * G; XR = TX[3] + T
text((TX[0] + TX[2] + T) / 2, 93, "Paired views"); text(TX[3] + T / 2, 93, "Mixed view")
for v, x in zip("CNS", TX):
    image(v, x, TY, T)
    if v == "N":
        k = T / MASK["size"]; c = next(q["d"] for q in MASK["cells"] if q["label"] == CEN)
        o.append(f'<g transform="translate({x} {TY}) scale({k:.4f})"><path d="{c}" fill="none" stroke="#FFFFFF" stroke-width="{2/k:.2f}" stroke-linejoin="round"/></g>')
    box(x + 5, TY + 5, x + 33, TY + 32, "#FFFFFF", None, r=4); text(x + 19, TY + 26, v, 24, TM, it=True)
m = (T - 12) / 2
for k, v in enumerate(("C", "S", "CD", "SD")):
    x, y = TX[3] + (k % 2) * (m + 12), TY + (k // 2) * (m + 12)
    image(v, x, y, m)
    if v == "CD":
        box(x - 2, y - 2, x + m + 2, y + m + 2, "none", INK, 3.4, 3)
    else:
        o.append(f'<rect x="{x-.5:.1f}" y="{y-.5:.1f}" width="{m+1:.1f}" height="{m+1:.1f}" fill="#FFFFFF" fill-opacity="0.55"/>')
for x in [t + T / 2 for t in TX[:3]] + [TX[3] + m / 2]:
    arrow([(x, TY + T + 6), (x, 262)])
module(AX, 263, 2 * (AX - X0), 46, "1 × 1 channel adapter", "tra")
box(X0, 342, XR, 926, FROB, FROE, 2.2, 14)
text(X0 + 20, 376, "DINOv3 ViT-B/16", 27, anchor="start", w=700)
arrow([(AX, 310), (AX, 393)])
module(AX, 394, 290, 42, "Patch embedding")
box(X0 + 22, 464, XR - 22, 846, "#FFFFFF", FROE, 1.8, 10)
text(XR - 40, 500, "× 12", 27, anchor="end")
arrow([(AX, 437), (AX, 503)])
for y, lab in ((504, "Self-attention"), (686, "MLP")):
    arrow([(AX, y - 25), (AX - 192, y - 25), (AX - 192, y + 134), (AX - 15, y + 134)], r=12)
    module(AX, y, 290, 42, "Layer norm")
    arrow([(AX, y + 43), (AX, y + 61)], L=12)
    shape(half(AX - 145, y + 62, AX + 55, y + 104, FRO, True), FROE); shape(half(AX + 55, y + 62, AX + 145, y + 104, TRA, False), TRAE)
    text(AX - 45, y + 92, lab); text(AX + 100, y + 92, "LoRA")
    line([(AX, y + 105), (AX, y + 120)]); plus(AX, y + 134)
arrow([(AX, 653), (AX, 685)], L=12)
arrow([(AX, 835), (AX, 867)])
module(AX, 868, 290, 42, "Layer norm")
line([(AX, 911), (AX, 959)]); text(AX + 14, 951, "CLS token", 26, anchor="start")
XC, XN = AX - 115, AX + 115
for x in (XC, XN):
    arrow([(AX, 959), (x, 959), (x, 982)], r=10, L=12)
    module(x, 983, 206, 42, "GeGLU head", "tra")
    arrow([(x, 1026), (x, 1048)], L=12)
shape(half(AX - 230, 1049, AX, 1095, ZC, True), ZC); shape(half(AX, 1049, AX + 230, 1095, ZN, False), ZN)
sym(XC, 1080, "z", sub="c", size=36, fill="#FFFFFF"); sym(XN, 1080, "z", sub="n", size=36)
YB = 1072
o.append("</g>")

layer("b training and inference")
head(608, "b", "Training and inference")
for y, f, e, s in ((104, FRO, FROE, "Frozen"), (142, TRA, TRAE, "Trainable")):
    box(618, y, 644, y + 23, f, e, 1.8, 4); text(653, y + 20, s, 25, anchor="start")
BUS, PX, BX0, BX1 = 628, 698, 780, 1052; BX = (BX0 + BX1) / 2
text(BX, 93, "Perturbation")
module(BX, 104, 206, 42, "ECFP4 / ESM2"); arrow([(BX, 147), (BX, 175)])
module(BX, 176, 206, 42, "SiLU head", "tra"); arrow([(BX, 219), (BX, 247)])
box(BX - 58, 248, BX + 58, 300, "#E9EDF1", GREY); sym(BX, 280, "z", sub="pert", size=36, subit=False)
YS, BH = (340, 560, 780), 92
arrow([(BX, 301), (BX, YS[0] - 1)])
line([(BUS, YB), (BUS, YS[0] + BH / 2), (PX, YS[0] + BH / 2)], r=14)
line([(AX + 230, YB), (PX, YB)])
for y in YS[1:]:
    line([(BUS, y + BH / 2), (PX, y + BH / 2)])


def pill(yc, s, w):
    arrow([(PX, yc), (BX0 - 1, yc)])
    box(PX - w / 2, yc - 18, PX + w / 2, yc + 18, "#FFFFFF", INK, 1.8, 18); text(PX, yc + 8, s, 25, TM, it=s != "mix")


for y, lab, vs, pw in zip(YS, ("Perturbation alignment", "Effect invariance", "Batch alignment"), ("mix", "C, N, S", "C"), (64, 100, 44)):
    hi = y == YS[1]
    pill(y + BH / 2, vs, pw)
    box(BX0, y, BX1, y + BH, HI if hi else "#FFFFFF", TEAL if hi else INK, 2.8 if hi else 2.2)
    text(BX, y + 36, lab, 24.5, w=700 if hi else 400)
sym(BX, YS[0] + 74, "L", "mix", "task", 35, subit=False)
sym(BX, YS[1] + 74, "L", sub="ccie", size=35, subit=False)
text(BX, YS[2] + 71, "CORAL", 27, TM)
text(BX, YB - 36, "Inference"); pill(YB, "C", 44)
box(BX0, YB - 25, BX1, YB + 25, "#E9EDF1", GREY); text(BX, YB + 9, "Cross-batch retrieval", 24.5)
o.append("</g>")

layer("c effect invariance")
head(1112, "c", "Effect invariance")
P0, P1, Q0, Q1, r, yt = 1114, 1782, 68, 1096, 14, YS[1] + BH / 2
o.append(f'<path d="M{P0+r},{Q0} L{P1-r},{Q0} Q{P1},{Q0} {P1},{Q0+r} L{P1},{Q1-r} Q{P1},{Q1} {P1-r},{Q1} L{P0+r},{Q1} Q{P0},{Q1} {P0},{Q1-r} '
         f'L{P0},{yt+30} L{BX1+5},{yt} L{P0},{yt-30} L{P0},{Q0+r} Q{P0},{Q0} {P0+r},{Q0} Z" fill="{PANEL}" stroke="{TEAL}" stroke-width="2" stroke-linejoin="round"/>')
K0, K1 = P0 + 18, P1 - 18
box(K0, Q0 + 18, K1, 668, "#FFFFFF", "#B9D3CE", 1.6, 10)
D = 138; UX = K0 + 18; VX = UX + D + 62; EX = VX + D + 62; EW = 94


def cell(v, x, y):
    """Draw the crop of panel a from its segmentation masks. C keeps the background, N zeroes it, S keeps the centre cell."""
    k = D / MASK["size"]; w = lambda u: f"{u/k:.2f}"
    box(x, y, x + D, y + D, BACK if v == "C" else GONE, None, r=0)
    g = [f'<g transform="translate({x} {y}) scale({k:.4f})">']
    if v != "S":
        g += [f'<path d="{c["d"]}" fill="#E1EAF6" stroke="#849DBC" stroke-width="{w(1.3)}" stroke-linejoin="round"/>' for c in MASK["cells"] if c["label"] != CEN]
        g += [f'<path d="{c["d"]}" fill="#849FC9"/>' for c in MASK["nuclei"] if c["label"] != CEN]
    c, n = (next(q["d"] for q in MASK[f] if q["label"] == CEN) for f in ("cells", "nuclei"))
    g.append(f'<path d="{c}" fill="#AAE1D5" stroke="{TEAL}" stroke-width="{w(2)}" stroke-linejoin="round"/><path d="{n}" fill="{TEAL}"/></g>')
    o.append("".join(g))
    box(x, y, x + D, y + D, "none", GREY, 1.8, 0)
    sym(x + D / 2, y + D + 33, "z", v, size=34, tilde=True)


sym(EX + EW / 2, 128, "z", sub="c", size=34); sym(EX + EW * 1.5 + 12, 128, "z", sub="n", size=34)
for k, (u, v) in enumerate((("C", "N"), ("C", "S"), ("N", "S"))):
    y = 102 + k * 187; ym = y + D / 2
    cell(u, UX, y); cell(v, VX, y)
    line([(UX + D + 20, ym), (VX - 20, ym)], w=3)
    arrow([(VX + D + 12, ym), (EX - 8, ym)])
    for j, (f, col) in enumerate(((ZC, "#FFFFFF"), (ZN, INK)) if k == 0 else ((ZC, "#FFFFFF"),)):
        x = EX + j * (EW + 12)
        box(x, ym - 27, x + EW, ym + 27, f, None); sym(x + EW / 2, ym + 13, "e", u + v, size=36, fill=col)
KX = (K0 + K1) / 2; C0, C1 = 706, Q1 - 18
arrow([(KX, 669), (KX, C0 - 1)])
box(K0, C0, K1, C1, "#FFFFFF", "#B9D3CE", 1.6, 10)
PW, PY = 276, 908
PLATES = (K0 + 26, K1 - 26 - PW)
WX = lambda p, c: p + 23 + (PW - 46) / 9 * c
WY = lambda q: PY + 15 + 24 * q
for p, fill, ec, wc, lab in zip(PLATES, ("#F7F9FB", "#FBF7F1"), ("#94A6B4", "#B5A892"), ("#C6D2DB", "#DCD2C2"), ("Batch 1", "Batch 2")):
    box(p, PY, p + PW, WY(3) + 15, fill, ec, 2, 8)
    for q in range(4):
        for c in range(10):
            o.append(f'<circle cx="{WX(p, c):.1f}" cy="{WY(q)}" r="7.4" fill="#FFFFFF" stroke="{wc}" stroke-width="1.5"/>')
    text(p + PW / 2, 1049, lab, 26)
PTS = (("q", "k", WX(PLATES[0], 2), 2, NEG, (-54, -50)), ("p", "i", WX(PLATES[0], 7), 1, POS, (48, -56)), ("p", "j", WX(PLATES[1], 4), 2, POS, (54, -50)))
VY = 874
for lab, idx, x, q, col, (vx, vy) in PTS:
    line([(x, VY), (x, WY(q) - 11)], col, 2.2, "5 5")
    o.append(f'<circle cx="{x:.1f}" cy="{WY(q)}" r="10" fill="#FFFFFF" stroke="{col}" stroke-width="2.6"/><circle cx="{x:.1f}" cy="{WY(q)}" r="4.4" fill="{col}"/>')
    arrow([(x, VY), (x + vx, VY + vy)], col, 5, 19, 9.5)
    o.append(f'<circle cx="{x:.1f}" cy="{VY}" r="6.5" fill="{col}"/>')
    sym(x + (22 if vx < 0 else -20), VY - 28, "e", sub=idx, size=34, fill=col)
    text(x + 17, VY + 17, lab, 29, TM, it=True, fill=col)
xq, xp, xj = (p[2] for p in PTS); BY = 766
line([(xq - 13, BY), (xp - 8, BY)], NEG, 2.4, "7 5")
for x in (xq - 14, xp - 7):
    line([(x, BY - 1.2), (x, BY + 11)], NEG, 2.4)
line([(xp + 7, BY + 11), (xp + 7, BY), (xj + 14, BY), (xj + 14, BY + 11)], POS, 2.4)
text((xq + xp) / 2 - 10, BY - 14, "Negative pair", 26, fill=NEG); text((xp + xj) / 2 + 10, BY - 14, "Positive pair", 26, fill=POS)
o.append("</g>")

svg = (f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
       f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="178mm" height="{178*H/W:.2f}mm" viewBox="0 0 {W} {H}">\n'
       f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>\n' + "\n".join(o) + "\n</svg>\n")
open(DST, "w", encoding="utf-8").write(svg)
print("wrote", DST.rsplit("/", 1)[-1], f"{len(svg)/1e3:.0f} KB, {len(o)} elements")
