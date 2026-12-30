"""Convert a figure SVG into the vector PDF the manuscript includes (TikZ + pdflatex).

Text is set in Nimbus Sans and Nimbus Roman, the texlive fonts metrically matching Helvetica/Arial
and Times, and the fonts are embedded in the PDF.

Run: python scripts/svg2pdf.py <figure.svg> <figure.pdf>
"""
import base64
import math
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
tmp = tempfile.TemporaryDirectory(); outdir, name = Path(tmp.name), "fig"
NS = "{http://www.w3.org/2000/svg}"; XL = "{http://www.w3.org/1999/xlink}href"
root = ET.parse(src).getroot()
vb = [float(v) for v in root.get("viewBox").split()]
mm = lambda v: float(v.replace("mm", "")) * 72.27 / 25.4
PW, PH = mm(root.get("width")), mm(root.get("height")); S = PW / vb[2]
INH = ("fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-dasharray", "fill-opacity", "stroke-opacity", "opacity",
       "font-size", "font-family", "font-weight", "font-style", "text-anchor")
colors, out, nimg = {}, [], 0
def mul(a, b):
    return (a[0]*b[0]+a[2]*b[1], a[1]*b[0]+a[3]*b[1], a[0]*b[2]+a[2]*b[3], a[1]*b[2]+a[3]*b[3], a[0]*b[4]+a[2]*b[5]+a[4], a[1]*b[4]+a[3]*b[5]+a[5])
def tf(t):
    m = (1, 0, 0, 1, 0, 0)
    for f, v in re.findall(r"(\w+)\(([^)]*)\)", t or ""):
        v = [float(x) for x in re.split(r"[ ,]+", v.strip())]
        if f == "translate": n = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif f == "scale": n = (v[0], 0, 0, v[-1], 0, 0)
        elif f == "matrix": n = tuple(v)
        elif f == "rotate":
            c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0])); n = (c, s, -s, c, 0, 0)
            if len(v) == 3: n = mul(mul((1, 0, 0, 1, v[1], v[2]), n), (1, 0, 0, 1, -v[1], -v[2]))
        else: raise SystemExit("unsupported transform: " + f)
        m = mul(m, n)
    return m
def col(c):
    c = {"white": "#FFFFFF", "black": "#000000"}.get(c, c)
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", c): raise SystemExit("unsupported colour: " + c)
    return colors.setdefault(c.upper()[1:], "c" + c.upper()[1:])
def pt(m, x, y):
    return f"({(m[0]*x+m[2]*y+m[4]-vb[0])*S:.4f}pt,{-(m[1]*x+m[3]*y+m[5]-vb[1])*S:.4f}pt)"
def shape(e, tag):
    g = lambda k, d=0.0: float(e.get(k, d))
    if tag == "path": return e.get("d")
    if tag == "line": return f'M{g("x1")},{g("y1")} L{g("x2")},{g("y2")}'
    if tag in ("circle", "ellipse"):
        cx, cy = g("cx"), g("cy"); rx, ry = (g("r"), g("r")) if tag == "circle" else (g("rx"), g("ry")); k = .5522847
        return (f"M{cx+rx},{cy} C{cx+rx},{cy+k*ry} {cx+k*rx},{cy+ry} {cx},{cy+ry} C{cx-k*rx},{cy+ry} {cx-rx},{cy+k*ry} {cx-rx},{cy} "
                f"C{cx-rx},{cy-k*ry} {cx-k*rx},{cy-ry} {cx},{cy-ry} C{cx+k*rx},{cy-ry} {cx+rx},{cy-k*ry} {cx+rx},{cy} Z")
    x, y, w, h = g("x"), g("y"), g("width"), g("height"); r = min(g("rx", e.get("ry", 0)), w / 2, h / 2)
    if not r: return f"M{x},{y} L{x+w},{y} L{x+w},{y+h} L{x},{y+h} Z"
    k = r * (1 - .5522847)
    return (f"M{x+r},{y} L{x+w-r},{y} C{x+w-k},{y} {x+w},{y+k} {x+w},{y+r} L{x+w},{y+h-r} C{x+w},{y+h-k} {x+w-k},{y+h} {x+w-r},{y+h} "
            f"L{x+r},{y+h} C{x+k},{y+h} {x},{y+h-k} {x},{y+h-r} L{x},{y+r} C{x},{y+k} {x+k},{y} {x+r},{y} Z")
def tikz(d, m):
    pen = RecordingPen(); parse_path(d, pen); s, cur = [], None
    for op, a in pen.value:
        if op == "moveTo": s.append(pt(m, *a[0])); cur = a[0]
        elif op == "lineTo": s.append("-- " + pt(m, *a[0])); cur = a[0]
        elif op == "curveTo": s.append(f".. controls {pt(m,*a[0])} and {pt(m,*a[1])} .. {pt(m,*a[2])}"); cur = a[2]
        elif op == "qCurveTo":
            assert len(a) == 2; q, e = a
            c1 = [cur[i] + 2/3*(q[i]-cur[i]) for i in (0, 1)]; c2 = [e[i] + 2/3*(q[i]-e[i]) for i in (0, 1)]
            s.append(f".. controls {pt(m,*c1)} and {pt(m,*c2)} .. {pt(m,*e)}"); cur = e
        elif op == "closePath": s.append("-- cycle")
    return " ".join(s)
esc = lambda t: re.sub(r"\s+", " ", t).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_").replace("−", r"\textminus{}").replace("×", r"\texttimes{}")
def run(t, st, dy):
    if not t or not t.strip("\n"): return ""
    fam = "phv" if "Arial" in st["font-family"] else "ptm"; fs = float(st["font-size"]) * S
    body = (rf"\fontfamily{{{fam}}}\fontseries{{{'b' if st.get('font-weight')=='700' else 'm'}}}\fontshape{{{'it' if st.get('font-style')=='italic' else 'n'}}}"
            rf"\fontsize{{{fs:.3f}pt}}{{{fs:.3f}pt}}\selectfont\color{{{col(st.get('fill', '#000000'))}}}{{}}{esc(t)}")
    return rf"\raisebox{{{-dy*S:.3f}pt}}[0pt][0pt]{{{body}}}" if dy else "{" + body + "}"
def walk(e, st, m):
    global nimg
    tag = e.tag.replace(NS, ""); st = {**st, **{k: e.get(k) for k in INH if e.get(k) is not None}}; m = mul(m, tf(e.get("transform")))
    if tag in ("svg", "g"):
        for c in e: walk(c, st, m)
    elif tag in ("title", "desc", "metadata"): pass
    elif tag == "image":
        head, data = e.get(XL).split(",", 1); ext = "png" if "png" in head else "jpg"; nimg += 1
        f = outdir / f"{name}_img{nimg}.{ext}"; f.write_bytes(base64.b64decode(data))
        x, y, w, h = (float(e.get(k)) for k in ("x", "y", "width", "height"))
        iw, ih = Image.open(f).size; k = min(w / iw, h / ih); x, y, w, h = x + (w - iw * k) / 2, y + (h - ih * k) / 2, iw * k, ih * k
        out.append(rf"\node[anchor=north west,inner sep=0pt,outer sep=0pt] at {pt(m,x,y)} {{\includegraphics[width={w*S:.4f}pt,height={h*S:.4f}pt]{{{f.name}}}}};")
    elif tag == "text":
        dy, parts = 0.0, [run(e.text, st, 0.0)]
        for c in e:
            dy += float(c.get("dy", 0)); parts.append(run(c.text, {**st, **{k: c.get(k) for k in INH if c.get(k) is not None}}, dy)); parts.append(run(c.tail, st, dy))
        an = {"start": "base west", "middle": "base", "end": "base east"}[st.get("text-anchor", "start")]
        rot = -math.degrees(math.atan2(m[1], m[0]))
        out.append(rf"\node[anchor={an},inner sep=0pt,outer sep=0pt{f',rotate={rot:.2f}' if abs(rot) > .01 else ''}] at {pt(m,float(e.get('x',0)),float(e.get('y',0)))} {{{''.join(parts)}}};")
    elif tag in ("path", "line", "rect", "circle", "ellipse"):
        o = []; op = float(st.get("opacity", 1)); k = math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) * S
        if st.get("fill", "#000000") != "none" and tag != "line":
            o.append(f"fill={col(st.get('fill', '#000000'))}"); a = float(st.get("fill-opacity", 1)) * op
            if a < 1: o.append(f"fill opacity={a}")
        if st.get("stroke", "none") != "none":
            o += [f"draw={col(st['stroke'])}", f"line width={float(st.get('stroke-width', 1))*k:.4f}pt", "line cap=" + {"butt": "butt", "round": "round", "square": "rect"}[st.get("stroke-linecap", "butt")],
                  "line join=" + st.get("stroke-linejoin", "miter")]
            a = float(st.get("stroke-opacity", 1)) * op
            if a < 1: o.append(f"draw opacity={a}")
            if st.get("stroke-dasharray", "none") != "none":
                v = [float(x) * k for x in re.split(r"[ ,]+", st["stroke-dasharray"].strip())]; v = v * (2 if len(v) % 2 else 1)
                o.append("dash pattern=" + " ".join(f"{'off' if i % 2 else 'on'} {x:.4f}pt" for i, x in enumerate(v)))
        if o: out.append(rf"\path[{','.join(o)}] {tikz(shape(e, tag), m)};")
    else: raise SystemExit("unsupported element: " + tag)
walk(root, {}, (1, 0, 0, 1, 0, 0))
tex = "\n".join([r"\documentclass{article}", r"\usepackage[T1]{fontenc}\usepackage{textcomp,graphicx,tikz}", 
    r"\hoffset=0pt \voffset=0pt \topskip=0pt \pagestyle{empty}", *(rf"\definecolor{{{n}}}{{HTML}}{{{h}}}" for h, n in colors.items()), r"\begin{document}",
    r"\setbox0=\hbox{\begin{tikzpicture}[baseline=(current bounding box.north)]", rf"\useasboundingbox (0pt,0pt) rectangle ({PW:.4f}pt,{-PH:.4f}pt);", *out, r"\end{tikzpicture}}", rf"\pdfpagewidth={PW:.4f}pt \pdfpageheight={PH:.4f}pt \pdfhorigin=0pt \pdfvorigin=0pt \hoffset=0pt \voffset=0pt", r"\shipout\box0", r"\end{document}"])
(outdir / f"{name}.tex").write_text(tex, encoding="utf-8")
r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=outdir, capture_output=True, text=True, errors="replace")
log = (outdir / f"{name}.log").read_text(errors="replace")
print("exit", r.returncode, "| errors", len(re.findall(r"^!", log, re.M)),
      "| missing characters", log.count("Missing character"), "| pages", re.findall(r"\((\d+) page", log)); print("\n".join(re.findall(r"^!.*\n.*\n.*", log, re.M)[:3]))
if r.returncode or re.search(r"^!|Missing character", log, re.M): sys.exit("conversion failed")
shutil.copyfile(outdir / f"{name}.pdf", dst)
print("fonts:", sorted(set(re.findall(r"/([\w-]+)\.pfb", log))))
