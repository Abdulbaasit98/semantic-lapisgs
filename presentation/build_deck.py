import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from PIL import Image

import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "assets", "template_SMNLab_v16.pptx")
OUT = os.path.join(HERE, "Defense_SALS_Abduganiev_v4.pptx")
EQ = os.path.join(HERE, "eq") + "/"
prs = Presentation(SRC)
layout = prs.slides[1].slide_layout          # Title and Content, SMN Lab master
NAVY = RGBColor(0x2E, 0x2A, 0x5C); GRAY = RGBColor(0x55, 0x55, 0x55); GREEN = RGBColor(0x1E, 0x7B, 0x45)
RED = RGBColor(0xC0, 0x39, 0x2B); HEAD = RGBColor(0x3E, 0x3A, 0x7A); LT = RGBColor(0xEE, 0xEC, 0xF6)
WHITE = RGBColor(255, 255, 255); BLK = RGBColor(0x19, 0x19, 0x19); BOXL = RGBColor(0xB4, 0xAE, 0xD6)
ORANGE = RGBColor(0xD9, 0x66, 0x1F); LGRAY = RGBColor(0xBF, 0xBF, 0xBF); MGRAY = RGBColor(0x8C, 0x8C, 0x8C)
LAV = RGBColor(0x9C, 0x95, 0xCF)

def runs_into(p, runs, size):
    for txt, o in runs:
        r = p.add_run(); r.text = txt; r.font.size = Pt(o.get("s", size)); r.font.bold = o.get("b", False)
        r.font.color.rgb = o.get("c", BLK)
        if o.get("i"): r.font.italic = True
        if o.get("mono"): r.font.name = "Courier New"

def norm(line):
    if isinstance(line, str): return [(line, {})]
    return line

def tb(s, x, y, w, h, paras, size=14, after=6, align=PP_ALIGN.LEFT):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; t.word_wrap = True
    for i, line in enumerate(paras):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.space_after = Pt(after); p.alignment = align
        runs_into(p, norm(line), size)
    return t

def box(s, x, y, w, h, paras, size=14, fill=LT, line=BOXL, after=4, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.color.rgb = line; sh.adjustments[0] = 0.06
    sh.shadow.inherit = False
    t = sh.text_frame; t.word_wrap = True; t.vertical_anchor = anchor
    t.margin_left = t.margin_right = Inches(0.15); t.margin_top = Inches(0.08); t.margin_bottom = Inches(0.06)
    for i, line_ in enumerate(paras):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.alignment = align; p.space_after = Pt(after)
        runs_into(p, norm(line_), size)
    return sh

def rect(s, x, y, w, h, fill, text="", size=12, color=WHITE, bold=True, shape=MSO_SHAPE.RECTANGLE, line=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.shadow.inherit = False
    if line is None: sh.line.fill.background()
    else: sh.line.color.rgb = line
    t = sh.text_frame; t.word_wrap = True; t.vertical_anchor = MSO_ANCHOR.MIDDLE
    t.margin_left = t.margin_right = Inches(0.03); t.margin_top = t.margin_bottom = Inches(0.01)
    if text:
        lines = text.split("\n")
        for i, l in enumerate(lines):
            p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = l; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return sh

def arrow(s, x, y, w, h, fill=MGRAY):
    sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background(); sh.shadow.inherit = False

def table(s, x, y, widths, rows, rh=0.42, size=13, color_fn=None, first_left=True, all_left=False):
    tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)), Inches(rh * len(rows))).table
    for j, wd in enumerate(widths): tbl.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        tbl.rows[i].height = Inches(rh)
        for j, val in enumerate(r):
            c = tbl.cell(i, j); c.text = ""; tf = c.text_frame; tf.word_wrap = True
            lines = val if isinstance(val, list) else [val]
            for k, line in enumerate(lines):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT if all_left or (j == 0 and first_left) or len(lines) > 1 else PP_ALIGN.CENTER
                for txt, o in norm(line):
                    run = p.add_run(); run.text = txt; run.font.size = Pt(o.get("s", size)); run.font.bold = o.get("b", False)
                    run.font.color.rgb = o.get("c", BLK)
                    if i == 0: run.font.color.rgb = WHITE; run.font.bold = True
                    elif color_fn: color_fn(i, j, txt, run)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.fill.solid(); c.fill.fore_color.rgb = HEAD if i == 0 else (LT if i % 2 else WHITE)
    return tbl

def pic(s, path, x, y, w=None, h=None):
    iw, ih = Image.open(path).size
    if w is None: w = h * iw / ih
    if h is None: h = w * ih / iw
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)); return w, h

NEW = []
def new(title, notes):
    s = prs.slides.add_slide(layout); s.shapes.title.text = title
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0: ph._element.getparent().remove(ph._element)
    s.notes_slide.notes_text_frame.text = notes; NEW.append(s); return s

def fslide(title, eq, words, symbols, example, code, notes, eqh=None, sym_size=12.5, ex_size=13, fig=None, fig_w=5.65):
    s = new(title, notes)
    iw, ih = Image.open(EQ + eq).size
    h = eqh or (0.62 if ih / iw < 0.08 else (0.9 if ih / iw < 0.13 else 1.25)); w = iw / ih * h
    if w > 12.3: w = 12.3; h = ih / iw * w
    s.shapes.add_picture(EQ + eq, Inches(0.55), Inches(1.32), Inches(w), Inches(h))
    top = 1.32 + h + 0.15
    t = s.shapes.add_textbox(Inches(0.5), Inches(top), Inches(6.5), Inches(6.8 - top)).text_frame; t.word_wrap = True
    p = t.paragraphs[0]; p.space_after = Pt(6); runs_into(p, [("In words: ", {"b": True, "c": NAVY}), (words, {})], 13.5)
    p = t.add_paragraph(); p.space_after = Pt(2); runs_into(p, [("Symbols", {"b": True, "c": NAVY})], 13.5)
    for a, b in symbols:
        p = t.add_paragraph(); p.space_after = Pt(1); runs_into(p, [("• " + a, {"b": True}), (" — " + b, {})], sym_size)
    lines = [[("Example", {"b": True, "c": NAVY, "s": 14})]] + [norm(l) for l in example]
    if code: lines.append([("Code: ", {"b": True, "c": NAVY, "s": 11}), (code, {"mono": True, "s": 10, "c": GRAY})])
    if fig:
        iw2, ih2 = Image.open(fig).size; fh = fig_w * ih2 / iw2
        box(s, 7.2, top, 5.65, 6.5 - top - fh - 0.08, lines, size=ex_size, after=2)
        s.shapes.add_picture(fig, Inches(7.2 + (5.65 - fig_w) / 2), Inches(6.5 - fh), Inches(fig_w), Inches(fh))
    else:
        box(s, 7.2, top, 5.65, min(6.5 - top, max(3.2, 0.55 + 0.29 * len(lines))), lines, size=ex_size, after=3)
    return s

def page_numbers():
    for n, sl in enumerate(prs.slides, 1):
        if n == 1: continue
        t = sl.shapes.add_textbox(Emu(9144000), Emu(6355080), Emu(548640), Emu(320040)); p = t.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT; r = p.add_run(); r.text = str(n); r.font.size = Pt(11); r.font.color.rgb = GRAY

def bar_chart(s, x, y, w, h, cats, series, colors, title=None, numfmt='0.00', maxv=None, minv=None, horiz=False, legend=True, lsize=12):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series: cd.add_series(name, vals)
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horiz else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        f = ch.chart_title.text_frame.paragraphs[0].runs[0].font; f.size = Pt(13); f.bold = True; f.color.rgb = NAVY
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(12)
    va = ch.value_axis; va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = GRAY; va.format.line.fill.background()
    if maxv is not None: va.maximum_scale = maxv
    if minv is not None: va.minimum_scale = minv
    ca = ch.category_axis; ca.tick_labels.font.size = Pt(12); ca.tick_labels.font.color.rgb = BLK
    from pptx.enum.chart import XL_TICK_LABEL_POSITION; ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ca.format.line.color.rgb = LGRAY
    plot = ch.plots[0]; plot.gap_width = 60; plot.overlap = -10
    plot.has_data_labels = True; dl = plot.data_labels; dl.number_format = numfmt; dl.number_format_is_linked = False
    dl.font.size = Pt(lsize); dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for ser, col in zip(plot.series, colors):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
    return ch

# =========================================================== 1 title (reuse original slide 1)
t1 = prs.slides[0]
for sh in t1.shapes:
    if sh.has_text_frame and "Revised defense" in sh.text_frame.text:
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if "Revised defense" in r.text: r.text = "Re-presentation: the SALS method (semantic layers + transmission)"
t1.notes_slide.notes_text_frame.text = ("Good afternoon. My name is Abduganiev Abdulvosit. Today I present the improved version of my thesis, Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming. "
 "Following Professor Kim's feedback, semantics is now used in two places: when the layers are built and when the data is sent, with a weight w that is chosen automatically. I call the framework SALS, semantic-aware layered streaming.")

# =========================================================== 2 feedback 1/2
s = new("Professor's feedback and what I changed (1/2): after the defense",
 "These are the requests from the defense and from the email of 8 December. Under each answer I wrote the slides where you can check it. "
 "First, the formulas: all seven formulas now have every symbol explained and a worked example, and in transmission w is no longer a fixed number but is chosen automatically. "
 "Second, three seeds: every result is over twelve runs. Third, the other methods: layer methods A to E and all transmission orders, with absolute values. "
 "Fourth, focus: the main part is SALS. Fifth, absolute values and honest losses: the result tables are absolute, and the background loss has its own slide.")
G = lambda txt: [(txt, {"b": True, "c": ORANGE, "s": 12.5})]
rows = [["Request", "What I did"],
 [["1. Explain the formulas, especially w: why 0.5 / 1, is it optimal, other values?"],
  ["All 7 formulas: every symbol + a worked example. ω = 0.5 in layer construction explained. In transmission, w is no longer fixed: 5 values tested, one chosen automatically per scene.", G("→ Slides 7–17")]],
 [["2. Too few seeds: at least 3"], ["4 scenes × 3 seeds = 12 runs, for the layer models and for every transmission order.", G("→ Slides 18–23")]],
 [["3. Show B, C, D and the other methods"], ["Layer construction A, B, C, D, E and transmission seq, imp, sem, w2, w4, w8, w(t), with absolute values.", G("→ Slides 10, 23")]],
 [["4. Shorter talk, focus on what changed"], ["Main part = SALS (new). The old layer study is one slide; 25 slides in total.", G("→ Slides 6, 10")]],
 [["5. (8 Dec email) Absolute values, objective reporting of losses"], ["Result tables give absolute PSNR / LPIPS, layer by layer. The background loss has its own slide.", G("→ Slides 19, 20, 25")]]]
table(s, 0.45, 1.35, [4.3, 8.0], rows, rh=0.86, size=13.5)

# =========================================================== 3 feedback 2/2
s = new("Professor's feedback and what I changed (2/2): 19 December",
 "These are the requests from 19 December. The novelty: semantics now in layer construction and in transmission, plus an automatic w. "
 "The new order: exactly as the professor described, a little from all layers first, then important objects, then the rest. "
 "The weight is now used for something else: it decides when an object is sent, and it is chosen for each scene. The vote explanation is rewritten with an example.")
rows = [["Request", "What I did"],
 [["6. Novelty is shallow: \"only w was added\""], ["SALS: semantics in layer construction AND in transmission, plus a rule that selects w automatically.", G("→ Slides 6, 24")]],
 [["7. New order: first a little from all layers L0–L3, then important objects, then the rest; a new way, not the LapisGS method"],
  ["Base (top 10% of every layer) → objects by priority → the rest. LapisGS sends whole layers one after another.", G("→ Slides 11–14")]],
 [["8. Use the weight for something else and choose it for each situation"],
  ["w now sets WHEN an object is sent (priority), chosen for each scene with a rule that limits the whole-image loss.", G("→ Slides 13–15")]],
 [["9. The vote explanation was confusing"], ["Rewritten as \"each photo votes\", with a 5-photo example and two truck Gaussians followed through the formulas.", G("→ Slides 8, 16")]]]
table(s, 0.45, 1.35, [4.8, 7.5], rows, rh=1.0, size=13.5)

# =========================================================== 4 problem
s = new("The problem: important objects are blurry in the first layers",
 "On a slow network the viewer looks at the first layers for a long time. LapisGS sends the layers one after another, ordered only by visual importance; it does not know what is in the scene. "
 "With a quarter of the data, which is layer L0, objects reach only 17.36 dB PSNR and LPIPS 0.573 on average. Here you see the truck sent layer by layer: at 10 and 25 percent the truck is a blur. These pictures show the final model with the unsent layers hidden; the real L0 model of LapisGS is about 0.8 dB better on truck, but still blurry. "
 "My goal is that important objects arrive earlier, sharper and faster, especially in L0 and L1, while watching what happens to the whole image.")
w, h = pic(s, os.path.join(HERE, "assets", "prob_truck_seq.png"), 0.45, 1.35, w=12.4)
tb(s, 0.5, 1.35 + h + 0.05, 12.3, 0.3, [[("Truck, model A sent layer by layer, one test view (final model, unsent Gaussians hidden; the real L0 model is on average 0.8 dB better on truck). Red box = part of the object.", {"c": GRAY, "s": 11.5})]])
box(s, 0.5, 3.75, 6.0, 2.1, [
 [("Why it matters", {"b": True, "c": NAVY, "s": 15})],
 "• On a slow network the viewer looks at the first layers for a long time",
 "• LapisGS orders Gaussians only by visual importance; it does not know WHAT is in the scene",
 [("• With 25% of the data (L0): object ", {}), ("17.36 dB, LPIPS 0.573", {"b": True}), (" (mean of 12 runs)", {"c": GRAY})]], size=14)
box(s, 6.75, 3.75, 6.1, 2.1, [
 [("Goal", {"b": True, "c": ORANGE, "s": 15})],
 [("Important objects ", {}), ("earlier, sharper and faster", {"b": True})],
 "• especially in L0 and L1 (first 50% of the data)",
 [("• while limiting the loss in the ", {}), ("whole image", {"b": True})]], size=14, fill=RGBColor(0xFB, 0xEE, 0xE6), line=RGBColor(0xF0, 0xC0, 0xA0))

# =========================================================== 5 LapisGS background
s = new("Background: how LapisGS builds and sends layers",
 "This is the reference method, LapisGS. All Gaussians are sorted by importance and cut into four equal parts. "
 "L0 holds the most important Gaussians and is trained on images one eighth of the size; L1 on a quarter; L2 on half; L3 on full-size images. When a new layer is trained, the earlier layers are frozen except their opacity. "
 "Every layer has the same number of Gaussians, so each layer is 25 percent of the data. The layers are sent one after another, so the viewer has the L0 model at 25 percent, the L0 plus L1 model at 50 percent, and so on.")
cols = [HEAD, RGBColor(0x5E, 0x58, 0xA0), RGBColor(0x86, 0x80, 0xC0), RGBColor(0xB4, 0xAE, 0xD6)]
labels = [("L0", "most important", "1/8 size"), ("L1", "", "1/4 size"), ("L2", "", "1/2 size"), ("L3", "least important", "full size")]
for k in range(4):
    x = 0.8 + k * 2.15; hh = 0.95 + k * 0.45; yb = 4.2
    rect(s, x, yb - hh, 1.9, hh, cols[k], f"{labels[k][0]}\ntrained on\n{labels[k][2]} images", size=13, color=WHITE if k < 3 else NAVY)
    tb(s, x, yb + 0.05, 1.9, 0.35, [[(labels[k][1], {"c": GRAY, "s": 11.5})]], align=PP_ALIGN.CENTER)
tb(s, 0.8, 1.35, 8.5, 0.4, [[("1. Sort all Gaussians by importance I → cut into 4 equal parts → train layer by layer", {"b": True, "s": 14})]])
tb(s, 0.8, 4.65, 8.6, 0.4, [[("2. Send the layers one after another:", {"b": True, "s": 14})]])
for k in range(4):
    rect(s, 0.8 + k * 2.15, 5.1, 2.1, 0.55, cols[k], f"L{k}", size=14, color=WHITE if k < 3 else NAVY)
    tb(s, 0.8 + k * 2.15, 5.7, 2.1, 0.35, [[(f"{25*(k+1)}% of the data", {"s": 12, "c": GRAY})]], align=PP_ALIGN.RIGHT)
box(s, 9.65, 1.35, 3.2, 4.7, [
 [("Key facts", {"b": True, "c": NAVY, "s": 15})],
 "• Same number of Gaussians in every layer → each layer = 25% of the data",
 "• Earlier layers are frozen (only opacity updated)",
 "• Viewer at 25% = L0 model; at 50% = L0+L1 model …",
 [("• Order uses only importance, not meaning", {"b": True})]], size=13.5)

# =========================================================== 6 SALS overview
s = new("SALS in one picture: semantics in two places",
 "This is my framework, SALS, in one picture. Stage one gives every Gaussian a meaning: object or background, and a confidence. Stage two uses it when the layers are built: this is model E. "
 "Stage three is new: it uses the meaning when the data is sent. First a small base from every layer, then objects with a priority w, then the rest. The value of w is chosen automatically for each scene. "
 "Stages one and two are done once, offline. Stage three needs no retraining, and the files stay compatible with LapisGS.")
stg = [("Stage 1\nGaussian semantics", "WHAT is each Gaussian?\no = object / background,\nq = confidence", "Formula 2", HEAD),
       ("Stage 2\nSemantic layers (E)", "WHICH layer?\ns = I × ω, ω = 0.5\nfor objects", "Formula 3", RGBColor(0x5E, 0x58, 0xA0)),
       ("Stage 3 (NEW)\nSemantic transmission", "WHEN is it sent?\nbase → objects (w) → rest\nw chosen automatically", "Formulas 4–6", ORANGE)]
rect(s, 0.45, 2.0, 1.55, 1.5, MGRAY, "Trained\n3DGS\nscene", size=13)
for k, (a, b, c, col) in enumerate(stg):
    x = 2.4 + k * 3.45
    arrow(s, x - 0.38, 2.55, 0.32, 0.4)
    rect(s, x, 1.7, 3.0, 0.95, col, a, size=14, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s, x, 2.75, 3.0, 1.45, b.split("\n"), size=13, align=PP_ALIGN.CENTER)
    tb(s, x, 4.25, 3.0, 0.3, [[(c, {"c": GRAY, "s": 11.5, "b": True})]], align=PP_ALIGN.CENTER)
tb(s, 2.4, 1.32, 6.5, 0.35, [[("offline (once per scene)", {"c": GRAY, "s": 12, "i": True})]])
tb(s, 9.3, 1.32, 3.5, 0.35, [[("online (while streaming)", {"c": ORANGE, "s": 12, "i": True})]])
box(s, 0.5, 4.75, 6.1, 1.2, [
 [("Old thesis", {"b": True, "c": NAVY, "s": 14})],
 "Stages 1–2 only: semantics decides the layer of each Gaussian.",
 [("Result: same as LapisGS in L0 and L1 (slide 10)", {"c": GRAY})]], size=13.5)
box(s, 6.75, 4.75, 6.1, 1.2, [
 [("New: SALS", {"b": True, "c": ORANGE, "s": 14})],
 "+ Stage 3 (new order) + automatic w.",
 "No retraining; the layer files are unchanged."], size=13.5, fill=RGBColor(0xFB, 0xEE, 0xE6), line=RGBColor(0xF0, 0xC0, 0xA0))

# =========================================================== 7 F1
fslide("Formula 1 — Importance score I (Eq. 3.1)", "f1.png",
 "how much colour Gaussian i paints into all training photos, a little more for bigger Gaussians. The trained model computes it; nobody sets it by hand.",
 [("i", "index of one Gaussian"), ("v, p", "one training view (photo), one pixel of it"),
  ("Σ_v Σ_p", "sum over all training views and all their pixels"),
  ("α_i(p)", "opacity of Gaussian i at pixel p after projection (0–1)"),
  ("T_i(p)", "transmittance: light that still passes the Gaussians in front of i (1 = nothing in front, 0 = hidden)"),
  ("V_i", "volume of Gaussian i = product of its three scales"),
  ("V_ref", "reference volume (fixed percentile of all volumes)"),
  ("β = 0.1", "keeps the volume effect weak: 2× volume → only ×1.07")],
 ["Gaussian seen in 2 pixels:", "  pixel 1: α = 0.6, T = 1.0 → 0.60", "  pixel 2: α = 0.5, T = 0.4 → 0.20", "  sum = 0.80",
  "V / V_ref = 2 → 2^0.1 = 1.07", [("I = 0.80 × 1.07 = 0.86", {"b": True})],
  "Hidden Gaussian (T ≈ 0 everywhere) → I ≈ 0 → last layer",
  [("Public LightGaussian formula, unchanged (illustrative numbers)", {"c": GRAY, "s": 11.5})]],
 "count_render(cam, g)['important_score']",
 "Formula 1 is the importance score from LightGaussian, used unchanged by LapisGS and by me. For every training photo and every pixel, the renderer knows how much each Gaussian contributes: its opacity alpha times the transmittance T, the light not yet blocked by Gaussians in front. "
 "We add this over all pixels of all photos and multiply by the volume ratio to the power 0.1, so bigger Gaussians count slightly more. Example: contributions 0.6 and 0.2 give 0.8; twice the reference volume gives a factor 1.07; so I is 0.86. A hidden Gaussian gets I close to zero.")

# =========================================================== 8 F2
fslide("Formula 2 — Which class is each Gaussian? Each photo votes (Eq. 3.2)", "f2.png",
 "every photo that sees the Gaussian looks at the pixel under its centre and votes for that class. Clearly visible → big vote; hidden → small vote. The class with most votes wins.",
 [("μ_i", "centre of Gaussian i (3D point)"), ("π_v", "camera projection of photo v: 3D point → pixel"),
  ("S_v", "Mask2Former segmentation of photo v (150 ADE20K classes)"), ("c", "one class (car, road, sky …)"),
  ("1[·]", "1 if the condition is true, else 0"), ("a_iv", "how visible Gaussian i is in photo v (α·T summed in that photo)"),
  ("votes_i(c)", "total vote for class c"), ("c_i, q_i", "winning class; confidence = its share of all votes (0–1)"),
  ("o_i", "object flag: 1 if c_i is one of 100 thing classes (car, person …), 0 for 50 stuff classes (wall, road, sky …)")],
 [[("car 3.0 vs road 0.2 → car, q = 0.94 → object", {"b": True})],
  [("hidden photo's wrong vote barely counts (illustrative)", {"c": GRAY, "s": 11.5})]],
 "votes.index_add_(...); label = votes.argmax(1)",
 "Formula 2 gives every Gaussian a meaning. In simple words: every training photo that sees the Gaussian looks at the pixel under the Gaussian's centre and votes for the class Mask2Former put there. "
 "A photo where the Gaussian is clearly visible gives a big vote, a photo where it is hidden gives a small vote. The class with the most votes wins, and its share of all votes is the confidence q. "
 "In the example, four photos say car with votes 0.9, 0.8, 0.7 and 0.6, together 3.0, and one photo where the Gaussian is hidden says road with 0.2. So the label is car with confidence 0.94. Car is a thing class, so the object flag o is one.",
 sym_size=12, eqh=1.55, fig=os.path.join(HERE, "explain", "fig_ex_vote.png"))

# =========================================================== 9 F3
fslide("Formula 3 — Semantic score and four equal layers (model E, Eq. 3.3)", "f3.png",
 "multiply the importance by the class weight, sort from largest to smallest, cut into four equal parts.",
 [("s_i", "new sorting score"), ("ω_i", "class weight in layer construction: A = 1 for all; C = 2 for objects; E = 0.5 for objects; background always 1"),
  ("argsort(−s)", "Gaussians from largest s to smallest"), ("M", "number of Gaussians in the model"),
  ("L_k", "k-th quarter of the sorted list = layer k (M/4 each)"),
  ("why ω < 1", "L0 is learned from 8× smaller images and frozen → object detail there stays blurry; ω < 1 moves it to sharper layers"),
  ("only the ratio matters", "ω = 0.5 → an object needs 2× the importance of background to rank equally")],
 ["wheel detail I = 9 → s = 4.5 < road 8 → moves to L1",
  [("Real: objects in L0 36.5% (A) → 26.4% (E)", {"b": True, "c": ORANGE})]],
 None,
 "Formula 3 is model E. The new score s is importance times the class weight omega: 0.5 for objects, 1 for background. Then we sort and cut into four equal quarters, so A and E send exactly the same number of Gaussians in every layer. "
 "Why smaller than one? L0 is learned from images eight times smaller and then frozen, so fine object detail put there stays blurry. Omega 0.5 moves it to later layers learned at higher resolution. Only the ratio matters. "
 "In the toy example, the wheel detail drops from 9 to 4.5, falls behind the road, and moves from L0 to L1. The chart shows the real effect over all 12 runs: the share of object Gaussians in L0 falls from 36.5 to 26.4 percent, and they move to L1 and L2, which are trained at higher resolution.", eqh=1.4, fig=os.path.join(HERE, "explain", "fig_ex_layers_share.png"), fig_w=4.05)

# =========================================================== 10 layer methods
s = new("Semantics in layer construction alone: all methods A–E",
 "This is the old work in one slide. I tried several rules for building layers. B uses visibility, C pushes objects into L0 with weight 2, D combines both. On truck all three made objects worse, so I stopped them. "
 "C shows the mirror effect: objects worse, background better. E, with weight 0.5, makes the final objects sharper: object LPIPS at L3 is better in 12 of 12 runs. "
 "But look at L0 and L1: sent layer by layer, E is the same as LapisGS, 17.42 against 17.36 dB. So building the layers differently cannot make objects arrive earlier. The sending order must change. That is Stage 3.")
rows = [["Method", "Rule", "Run on", "Object L3 vs A (truck)", "Decision"],
 ["A (LapisGS)", "s = I", "4 scenes × 3 seeds", "reference", "baseline"],
 ["B", "s = I × visibility", "truck", "−0.19 dB *", "stopped"],
 ["C", "ω_obj = 2 (objects earlier)", "truck", "−0.23 dB * (bg +0.05)", "mirror effect"],
 ["D", "ω_obj = 2 × visibility", "truck", "−0.42 dB *", "stopped"],
 ["E", "ω_obj = 0.5 (objects later)", "4 scenes × 3 seeds", "+0.32 dB *", "kept → SALS"]]
def cf10(i, j, v, r):
    if j == 3 and v.startswith("−"): r.font.color.rgb = RED
    if j == 3 and v.startswith("+"): r.font.color.rgb = GREEN; r.font.bold = True
    if i == 5: r.font.bold = True
table(s, 0.45, 1.3, [1.7, 3.1, 2.2, 2.9, 2.4], rows, rh=0.4, size=13, color_fn=cf10)
tb(s, 0.5, 3.75, 12.3, 0.3, [[("Absolute values A / E, 12 runs, sent layer by layer (LapisGS order):", {"b": True, "s": 13.5, "c": NAVY})]])
rows = [["", "L0 (25%)", "L1 (50%)", "L2 (75%)", "L3 (100%)"],
 ["Object PSNR (dB)", "17.36 / 17.42", "20.93 / 20.90", "23.92 / 23.95", "24.92 / 25.02"],
 ["Object LPIPS ↓", "0.573 / 0.571", "0.449 / 0.448", "0.341 / 0.336", "0.308 / 0.301 (12/12)"]]
table(s, 0.45, 4.1, [2.7, 2.4, 2.4, 2.4, 2.4], rows, rh=0.4, size=13)
box(s, 0.5, 5.45, 12.35, 0.95, [[("Conclusion: ", {"b": True, "c": ORANGE}),
 ("E sharpens the final model, but in L0–L1 it equals LapisGS. Building layers differently cannot make objects arrive earlier → ", {}),
 ("the sending order must change (Stage 3).", {"b": True})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 0.5, 6.42, 9.0, 0.3, [[("Upper table: truck, seed 0, each layer at its own resolution, median per-view change vs A at L3, * p < 0.05.", {"c": GRAY, "s": 11})]])

# =========================================================== 11 new order picture
s = new("Stage 3: the new transmission order",
 "This is the new order. Orange is an object Gaussian, grey is background. LapisGS sends L0, then L1, then L2, then L3, and never mixes them. "
 "All my orders start with a base: the ten percent most important Gaussians of every layer, so the viewer quickly has a coarse but complete scene with detail from all resolutions. "
 "After the base, imp sends the rest by layer and importance, without semantics. sem sends all objects first, then all background. SALS lies in between: objects are pulled forward by the factor w. "
 "w equal to 1 is imp, w infinite is sem. This is exactly the order the professor suggested.")
import random
random.seed(3)
ORD = [("LapisGS (seq)", "seq"), ("imp  (w = 1)", "imp"), ("sem  (w = ∞)", "sem"), ("SALS (w = 8)", "w8")]
n = 40; objs = [random.random() < 0.35 for _ in range(n)]
layer_of = [k // 10 for k in range(n)]
base = [k % 10 == 0 for k in range(n)]
def seq_for(kind):
    if kind == "seq": return list(range(n))
    b = [k for k in range(n) if base[k]]; rest = [k for k in range(n) if not base[k]]
    if kind == "imp": return b + rest
    if kind == "sem": return b + [k for k in rest if objs[k]] + [k for k in rest if not objs[k]]
    t = {k: i / len(rest) for i, k in enumerate(rest)}
    return b + sorted(rest, key=lambda k: t[k] / (8 if objs[k] else 1))
y0 = 1.55; cw = 0.235
for r, (name, kind) in enumerate(ORD):
    y = y0 + r * 0.82
    tb(s, 0.4, y + 0.02, 2.1, 0.4, [[(name, {"b": True, "s": 13, "c": ORANGE if kind == "w8" else NAVY})]])
    sq = seq_for(kind)
    for i, k in enumerate(sq):
        col = ORANGE if objs[k] else LGRAY
        sh = rect(s, 2.55 + i * cw, y, cw - 0.03, 0.42, col, str(layer_of[k]) if kind != "seq" else "", size=8, color=WHITE if objs[k] else NAVY)
        if kind != "seq" and base[k]: sh.line.color.rgb = NAVY; sh.line.width = Pt(2)
    if kind == "seq":
        for k in range(4): tb(s, 2.55 + k * 10 * cw, y + 0.42, 10 * cw, 0.28, [[(f"L{k}", {"s": 11, "c": GRAY, "b": True})]], align=PP_ALIGN.CENTER)
    else:
        tb(s, 2.55, y + 0.42, 4 * cw, 0.28, [[("base", {"s": 11, "c": NAVY, "b": True})]], align=PP_ALIGN.CENTER)
tb(s, 2.55, 4.75, 9.5, 0.3, [[("■ object  ", {"c": ORANGE, "b": True, "s": 12}), ("■ background  ", {"c": MGRAY, "b": True, "s": 12}),
 ("number = layer of the Gaussian; framed = base;  → time / data received", {"c": GRAY, "s": 12})]])
box(s, 0.5, 5.15, 4.0, 1.1, [[("1. Base (Formula 4)", {"b": True, "c": NAVY})], "top 10% of EVERY layer → coarse but complete scene"], size=13)
box(s, 4.65, 5.15, 4.0, 1.1, [[("2. Queue position t (Formula 4)", {"b": True, "c": NAVY})], "the rest in one queue, by layer then importance"], size=13)
box(s, 8.8, 5.15, 4.05, 1.1, [[("3. Objects pulled forward by w (F. 5)", {"b": True, "c": ORANGE})], "w = 1 → imp,  w = ∞ → sem,  w* chosen per scene (F. 6)"], size=13)

# =========================================================== 12 F4 (base + queue)
fslide("Formula 4 — Base set and queue position t", "f45.png",
 "from each of the 4 layers send its 10% most important Gaussians first (the base); put all the others in one queue and note how far back each one is (t: 0 = front, almost 1 = end).",
 [("B", "base set (sent first); ∪_k = union over layers k = 0…3"), ("L_k, |L_k|", "layer k (Formula 3) and its number of Gaussians"),
  ("ρ = 0.1, n_k", "base fraction (10%) and how many are taken from layer k"),
  ("Top_n(L_k by I)", "the n Gaussians of L_k with the largest importance I"),
  ("r_i", "rank of Gaussian i in the queue (layer first, then larger I first)"), ("R = M − |B|", "number of Gaussians left after the base"),
  ("t_i ∈ [0, 1)", "relative queue position; does not depend on scene size, so one w works in every scene")],
 ["M = 2,000,000 → each layer 500,000", "n_k = 0.1 × 500,000 = 50,000 per layer",
  [("base = 4 × 50,000 = 200,000 = 10% of the data", {"b": True})],
  "→ after 10% the viewer has detail from L0, L1, L2 AND L3 (LapisGS: only part of L0)",
  "R = 1,800,000; rank 900,000 → t = 0.5 (middle)",
  [("Written by me (stream_eval.py); illustrative M", {"c": GRAY, "s": 11.5})]],
 "t[rest] = np.arange(len(rest)) / len(rest)",
 "Formula 4 is the first step of the new order. From each of the four layers, I take its ten percent most important Gaussians: with two million Gaussians that is fifty thousand per layer, two hundred thousand in total, ten percent of the data. So after ten percent the viewer already has detail from all four resolutions, not only part of L0 as in LapisGS. "
 "All the other Gaussians go into one queue, layer first and then importance. The queue position t is the rank divided by the number left: zero at the front, 0.5 in the middle. Because it is relative, one w works in every scene.", eqh=1.35)

# =========================================================== 14 F6
s = fslide("Formula 5 — Send time τ and the object priority w", "f6.png",
 "a background Gaussian keeps its place in the queue; an object Gaussian is moved w times closer to the front.",
 [("τ_i", "send time (smaller = sent earlier)"), ("t_i", "queue position (Formula 4)"),
  ("o_i", "object flag (Formula 2): 1 object, 0 background"), ("w", "object priority ≥ 1, chosen per scene (base share ρ = 0.1 is fixed)"),
  ("W_i", "factor of Gaussian i"), ("background", "W = 1 + (w−1)·0 = 1 → τ = t (place unchanged)"),
  ("object", "W = 1 + (w−1)·1 = w → τ = t / w"),
  ("limits", "w = 1 → τ = t for all = imp;  w → ∞ → objects τ → 0 = sem")],
 [], "wi = np.where(thing, 1+(w-1)*q, 1); argsort(t/wi)",
 "Formula 5 is the heart of the new order. Every remaining Gaussian gets a send time tau equal to t divided by W. For background, W is one, so tau equals t and it keeps its place. For an object, W equals w, so it is moved w times closer to the front. "
 "In the example with w equal to 8, object b at position 0.4 gets send time 0.05 and is sent first, before background a at 0.1. Object d, almost at the end with t 0.96, gets 0.12 and is sent third. "
 "With w equal to one nothing changes, which is imp. With w infinite every object goes first, which is sem.")
# replace example box content: table inside the box area
for sh in list(s.shapes):
    if sh.shape_type == 1 and sh.has_text_frame and sh.text_frame.text.startswith("Example"): ex = sh
top = ex.top / 914400
ex.text_frame.paragraphs[0].runs[0].text = "Example (w = 8, illustrative)"
rows = [["", "type", "t", "W", "τ = t/W", "sent"],
 ["a", "backgr.", "0.10", "1", "0.10", "2nd"], ["b", "object", "0.40", "8", "0.05", "1st"],
 ["c", "backgr.", "0.30", "1", "0.30", "4th"], ["d", "object", "0.96", "8", "0.12", "3rd"]]
def cf14(i, j, v, r):
    if v == "object": r.font.color.rgb = ORANGE; r.font.bold = True
    if j == 5 and v in ("1st", "3rd"): r.font.bold = True; r.font.color.rgb = ORANGE
table(s, 7.35, top + 0.45, [0.4, 1.0, 0.75, 0.6, 1.1, 0.75], rows, rh=0.36, size=12.5)
tb(s, 7.35, top + 0.45 + 0.36 * 5 + 0.1, 5.4, 1.2, [
 [("Without priority (imp): a, c, b, d", {"s": 12.5})],
 [("With w = 8: b, a, d, c → both objects earlier", {"b": True, "s": 12.5, "c": ORANGE})]], size=12.5)

# =========================================================== 15 w in numbers
s = new("w in pictures: a toy queue and the real truck",
 "Left, a toy example: after the base, eight Gaussians A to H wait in the queue, and three of them, B, G and H, are objects. With w equal to 1 only one object is in the first half of the queue. With w equal to 8, all three are. With sem, the objects go first of all. w never changes what is sent in the end, only when. "
 "Right, the real truck scene with the exact send orders: with LapisGS, 46 percent of the object Gaussians have arrived after a quarter of the data. With SALS and w equal to 8, the value chosen for truck, 85 percent have arrived. With sem, 99 percent have arrived.")
pic(s, os.path.join(HERE, "explain", "fig_ex_sendtime.png"), 0.35, 1.35, w=6.35)
pic(s, os.path.join(HERE, "explain", "fig_ex_delivered.png"), 6.85, 1.35, w=6.05)
box(s, 0.5, 4.9, 12.35, 0.95, [[("What w does: ", {"b": True, "c": NAVY}), ("larger w → objects earlier, background a little later. w never changes WHAT is sent, only WHEN.", {})],
 [("Truck at 25% of the data: ", {"b": True}), ("46% of the object Gaussians with LapisGS → ", {}), ("85% with SALS (w = 8)", {"b": True, "c": ORANGE}), (".   Left: illustrative queue. Right: real truck, seed 0.", {"c": GRAY, "s": 12})]], size=14)

# =========================================================== 18 F9
s = new("Formula 6 — Choosing w automatically for each scene",
 "Formula 6 chooses w. Q is the mean PSNR over the budgets 5 to 50 percent, the first two layers' data. Among w equal to 1, 2, 4, 8 and infinity, I take the one with the best object quality, but only if the whole image is at least as good as with the LapisGS layer order. The reference here is the final LapisGS model sent layer by layer, because the real LapisGS layer models exist only at 25, 50, 75 and 100 percent. "
 "In words: the strongest object priority that does not make the whole image worse. To be fair, the w for a scene is chosen only from the other three scenes, leave-one-scene-out. "
 "Example for truck, chosen from train, playroom and drjohnson: object quality grows with w, but sem breaks the rule in playroom, 20.36 below 20.67, so w equal to 8 is chosen. The picks are 8, 8, infinity and 8. The condition then holds on three of the four held-out scenes; on playroom the whole image is 0.3 dB below the reference.")
pic(s, EQ + "f9.png", 0.55, 1.3, h=1.3)
tb(s, 0.5, 2.7, 6.4, 3.5, [
 [("In words: ", {"b": True, "c": NAVY}), ("the strongest object priority that keeps the whole image at least as good as the LapisGS layer order.", {})],
 [("Symbols", {"b": True, "c": NAVY})],
 [("• Q_obj(w), Q_whole(w)", {"b": True, "s": 12.5}), (" — mean object / whole PSNR over b = 5, 10, …, 50% (10 budgets)", {"s": 12.5})],
 [("• Q_whole(LapisGS)", {"b": True, "s": 12.5}), (" — the same for the final LapisGS model A sent layer by layer (unsent layers hidden)", {"s": 12.5})],
 [("• argmax … s.t.", {"b": True, "s": 12.5}), (" — best Q_obj among the w that satisfy the condition", {"s": 12.5})],
 [("• leave-one-scene-out", {"b": True, "s": 12.5}), (" — w for a scene is chosen from the other 3 scenes only, so the test scene is never seen", {"s": 12.5})],
 [("Picks: truck 8 · train 8 · playroom ∞ · drjohnson 8", {"b": True, "c": ORANGE})],
 [("Check on the held-out scene: condition holds on 3 of 4; playroom misses it by 0.3 dB (20.36 vs 20.67)", {"c": RED, "s": 12.5})]], size=13.5, after=4)
pic(s, os.path.join(HERE, "explain", "fig_ex_autow_truck.png"), 7.05, 2.75, w=5.85)
tb(s, 7.1, 6.1, 5.7, 0.4, [[("Real values: model E, mean 5–50%, pooled over views and seeds of the 3 training scenes.", {"c": GRAY, "s": 11})]])
s18 = s

# =========================================================== 19 one Gaussian through SALS
s = new("From photo votes to send time: two truck Gaussians, step by step",
 "This slide connects the formulas. First, a small detail on the truck's wheel. Its importance is 0.86, and the photos vote car, so it is an object. In LapisGS it is in L0, trained on one-eighth-size images. In E its score is halved, so it moves to L1, trained at a quarter size. "
 "Inside L1 its importance is still among the highest, so it is in the base and is sent in the first ten percent of the data. In the real truck model this is true for all of the about 44 thousand object Gaussians that E moves from L0 to L1. "
 "Second, an object Gaussian that is not in the base. Its queue position is 0.4. With w equal to 8 its send time is 0.05. In the real truck model such a Gaussian arrives at about 23 percent of the data instead of 46 percent.")
steps = [("1", "Importance (F1)", "wheel detail: α·T sum 0.80, volume ×1.07 → I = 0.86"),
 ("2", "Vote (F2)", "car 3.0 vs road 0.2 → car, q = 0.94 → object, o = 1"),
 ("3", "Layer (F3)", "LapisGS: s = 0.86 → L0 (1/8 size)  ·  E: s = 0.43 → L1 (1/4 size, sharper)"),
 ("4", "Base? (F4)", "I = 0.86 is in the top 10% of L1 → YES → sent in the first 10% of the data"),
 ("5", "Queue (F4)", "another truck object in L1, NOT in the base: queue position t = 0.4"),
 ("6", "Send time (F5, F6)", "truck w* = 8 → τ = 0.4 / 8 = 0.05 → close to the front"),
 ("7", "Viewer", "it arrives at 23% of the data instead of 46% (w = 1)")]
for k, (n_, a, b) in enumerate(steps):
    y = 1.35 + k * 0.68
    rect(s, 0.6, y, 0.5, 0.5, ORANGE if k >= 3 else HEAD, n_, size=15, shape=MSO_SHAPE.OVAL)
    tb(s, 1.25, y + 0.05, 2.6, 0.45, [[(a, {"b": True, "s": 14, "c": NAVY})]])
    box(s, 3.85, y - 0.02, 9.0, 0.54, [[(b, {"s": 13.5})]], size=13.5, anchor=MSO_ANCHOR.MIDDLE)
tb(s, 0.6, 6.1, 9.6, 0.5, [[("Steps 1–3: illustrative numbers. Steps 4–7: checked on the real truck model (seed 0): all ≈ 44,000 objects that E moves from L0 to L1 are in the base. Orange = new in SALS.", {"c": GRAY, "s": 11})]])

# =========================================================== 20 F10
fslide("Formula 7 — How quality is measured", "f10.png",
 "error is measured only inside a mask: object pixels, background pixels, or the whole image. PSNR higher = better; LPIPS lower = better.",
 [("m", "pixel mask: object (thing pixels), background (stuff pixels) or whole image"), ("|m|", "number of pixels in the mask"),
  ("x_p, y_p", "rendered colour and true photo colour at pixel p (0–1)"), ("MSE_m", "mean squared error in the mask"),
  ("PSNR_m", "peak signal-to-noise ratio in dB"), ("D(p)", "LPIPS distance map (deep-feature difference) at pixel p"),
  ("Δ dB", "a gain of Δ dB multiplies the error by 10^(−Δ/10)"),
  ("masks", "Mask2Former on the test photos (100 things = object, 50 stuff = background)")],
 ["MSE on the object = 0.01", [("PSNR = 10·log₁₀(1/0.01) = 20 dB", {"b": True})],
  "+1 dB → error × 0.79 → 21% less error", [("+3.55 dB → error × 0.44 → 56% less error", {"b": True, "c": ORANGE})],
  "LPIPS 0.573 → 0.415: 28% smaller perceptual difference",
  [("Illustrative MSE; rule as in stream_eval.py measure()", {"c": GRAY, "s": 11.5})]],
 "psnr = 10*log10(1/se[m].mean())",
 "Formula 7 is how I measure quality. The error is computed only inside a mask: object pixels, background pixels, or the whole image. PSNR is ten times the log of one over the mean squared error; higher is better. LPIPS compares deep features; lower is better. "
 "To read the numbers: a gain of delta dB multiplies the error by ten to the minus delta over ten. So my main gain of 3.55 dB means 56 percent less error on the objects.", eqh=1.3)

# =========================================================== 22 main result
s = new("Main result: after the first layer (25% of the data)",
 "This is the main result. With a quarter of the data, objects are 3.55 dB sharper than with LapisGS: 20.91 against 17.36, with a 95 percent confidence interval from 2.32 to 4.79, and better in all 12 runs. "
 "Object LPIPS goes from 0.573 to 0.415, also in all 12 runs. The mean of the whole image is about equal, 18.91 against 18.80, but the scenes differ: truck is 2.5 dB better, and the other three scenes are 0.3 to 1.5 dB lower.")
cards = [("+3.55 dB", "object PSNR", "17.36 → 20.91 dB\n95% CI [+2.32, +4.79]\n12 / 12 runs better"),
         ("0.573 → 0.415", "object LPIPS (lower = better)", "28% smaller\n12 / 12 runs better"),
         ("18.80 → 18.91", "whole-image PSNR (dB)", "mean about equal, but by scene:\ntruck +2.5 · train −0.3\ndrjohnson −0.3 · playroom −1.5")]
for k, (big, lab, sub) in enumerate(cards):
    x = 0.5 + k * 4.15
    sh = box(s, x, 1.4, 3.95, 2.45, [[(big, {"b": True, "s": 34 if k == 0 else 28, "c": ORANGE if k < 2 else NAVY})],
        [(lab, {"b": True, "s": 14, "c": NAVY})]] + [[(l, {"s": 12.5, "c": GRAY})] for l in sub.split("\n")], size=13, align=PP_ALIGN.CENTER)
bar_chart(s, 0.5, 4.0, 6.1, 2.5, ["Object PSNR", "Whole PSNR", "Background PSNR"],
 [("LapisGS (L0 model)", (17.36, 18.80, 19.69)), ("SALS", (20.91, 18.91, 18.22))], [MGRAY, ORANGE], minv=10, maxv=23)
box(s, 6.75, 4.0, 6.1, 2.5, [[("Reading", {"b": True, "c": NAVY})],
 "• Objects: much sharper in every run",
 "• Whole image: mean equal; truck gains, the other 3 scenes lose 0.3–1.5 dB",
 [("• Background: −1.47 dB (the cost, slide 20)", {"c": RED})],
 [("Setup: truck, train, playroom, drjohnson × seeds 0, 1, 2 = 12 runs. LapisGS = real L0 stage model. SALS = final model E with automatic w, the first 25% of its order (unsent Gaussians hidden). Paired Wilcoxon per run, p < 0.05.", {"c": GRAY, "s": 11})]], size=13.5)

# =========================================================== 23 layer by layer objects
s = new("Layer by layer: objects (absolute values)",
 "Here are the objects layer by layer, absolute values. LapisGS reaches 17.36, 20.93, 23.92 and 24.92 dB after L0 to L3. E sent layer by layer is almost the same. "
 "SALS is 3.55 dB better after L0, 1.98 after L1 and 0.47 after L2, and at the end it equals the final model E. Object LPIPS is better at every layer in all 12 runs. "
 "At L2 the gain is not in every scene: on playroom the object is 0.2 dB below LapisGS. The chart shows the whole stream: the orange SALS curve is far above LapisGS in the slow-network zone, up to 50 percent.")
rows = [["Object PSNR (dB)", "L0 (25%)", "L1 (50%)", "L2 (75%)", "L3 (100%)"],
 ["LapisGS", "17.36", "20.93", "23.92", "24.92"],
 ["E, layer by layer", "17.42 (+0.06)", "20.90 (−0.02)", "23.95 (+0.03)", "25.02 (+0.10)"],
 ["SALS", "20.91 (+3.55, 12/0)", "22.91 (+1.98, 10/0)", "24.39 (+0.47, 8/0)", "25.02 (+0.10)"],
 ["Object LPIPS ↓", "", "", "", ""],
 ["LapisGS", "0.573", "0.449", "0.341", "0.308"],
 ["SALS", "0.415 (12/0)", "0.354 (12/0)", "0.318 (12/0)", "0.301 (12/0)"]]
def cf23(i, j, v, r):
    if i in (3, 6): r.font.bold = True; r.font.color.rgb = ORANGE if j > 0 else NAVY
    if i == 4: r.font.bold = True; r.font.color.rgb = NAVY
t23 = table(s, 0.45, 1.35, [1.55, 1.4, 1.4, 1.35, 1.15], rows, rh=0.5, size=11, color_fn=cf23)
for j in range(5):
    c = t23.cell(4, j); c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xD9, 0xD5, 0xEE)
pic(s, os.path.join(HERE, "..", "figures", "fig_sals_object_curve.png"), 7.4, 1.35, w=5.5)
tb(s, 0.5, 5.0, 6.8, 1.5, [
 [("(k/0) = runs significantly better / worse, paired Wilcoxon over test views, p < 0.05. Mean of 12 runs.", {"c": GRAY, "s": 11})],
 [("Gain is largest where it matters most: L0 +3.55 dB, L1 +1.98 dB; at L3 everything is the final model.", {"b": True, "s": 13})],
 [("By scene, L0 and L1 gain in all four scenes; at L2 playroom is −0.2 dB.", {"s": 12})]], size=12)
tb(s, 7.4, 4.35, 5.45, 0.6, [[("Object PSNR vs data received. LapisGS = real stage models; lavender = layer order on the final model E.", {"c": GRAY, "s": 10.5})]])

# =========================================================== 24 cost
s = new("Layer by layer: whole image and background (the cost)",
 "Here is the cost, reported honestly. Because objects go first, the background arrives later: at L0 the background is 1.47 dB lower than LapisGS, at L1 2.78 dB lower, at L2 0.80. "
 "The mean of the whole image is equal at L0, 1.26 dB lower exactly at 50 percent, and equal at the end. By scene, truck gains in the whole image, and the other three scenes lose, most on playroom: 1.5 dB at L0 and 3.6 dB at L1. The condition of Formula 6 uses another reference, the final LapisGS model sent layer by layer; against that one the whole image is 0.73 dB better on average over 5 to 50 percent. "
 "w controls this trade-off: a smaller w gives less background loss but also less object gain.")
rows = [["PSNR (dB)", "L0 whole / bg", "L1 whole / bg", "L2 whole / bg", "L3 whole"],
 ["LapisGS", "18.80 / 19.69", "22.17 / 22.99", "24.81 / 25.45", "25.67"],
 ["SALS", "18.91 / 18.22", "20.91 / 20.20", "24.48 / 24.65", "25.68"],
 ["Δ", "+0.11 / −1.47", "−1.26 / −2.78", "−0.33 / −0.80", "+0.01"]]
def cf24(i, j, v, r):
    if i == 3: r.font.bold = True
table(s, 0.45, 1.35, [2.2, 2.6, 2.6, 2.6, 2.3], rows, rh=0.5, size=14, color_fn=cf24)
bar_chart(s, 0.5, 3.5, 6.2, 2.95, ["L0", "L1", "L2", "L3"],
 [("Δ whole", (0.11, -1.26, -0.33, 0.01)), ("Δ background", (-1.47, -2.78, -0.80, -0.05))], [NAVY, MGRAY],
 title="SALS − LapisGS (dB)", numfmt='+0.00;-0.00', minv=-3.2, maxv=0.6, lsize=11)
box(s, 6.85, 3.5, 6.0, 2.95, [
 [("✘ ", {"c": RED, "b": True}), ("Background arrives later — the price of objects first; worst on playroom: −3.3 / −5.8 dB (L0 / L1)", {})],
 [("✘ ", {"c": RED, "b": True}), ("Exactly at 50%: whole −1.26 dB vs the LapisGS L0+L1 model", {})],
 [("✘ ", {"c": RED, "b": True}), ("By scene (whole, L0 / L1): truck +2.5 / +1.5 · train −0.3 / −0.7 · drjohnson −0.3 / −2.3 · playroom −1.5 / −3.6", {})],
 [("✔ ", {"c": GREEN, "b": True}), ("At the end (L3) everything is equal", {})],
 [("Formula 6 uses a different reference (final model A, layer by layer, 5–50%): there whole +0.73 dB", {"c": GRAY, "s": 12})],
 [("w controls the trade-off: smaller w → less background loss, less object gain (slide 23)", {"c": GRAY, "s": 12})]], size=13.5)

# =========================================================== 25 per scene + how much earlier
s = new("Per scene: objects after L0, and how much earlier they appear",
 "Per scene, mean of three seeds. SALS is better in every scene after the first layer: the gain is largest on truck, 6.7 dB, and smallest on train, 2.1 dB, where the object is dark. "
 "How much earlier? The object quality of the LapisGS L0 model, which needs 25 percent of the data, SALS reaches with 10 percent in every scene and seed, so 2.5 times earlier. The quality after two layers, 50 percent, SALS reaches with 10 percent on truck, 30 on drjohnson, 40 on playroom and 45 on train. So the advantage is large for the first layer, and for the second layer it depends on the scene.")
rows = [["Scene", "LapisGS L0", "SALS L0", "LapisGS L1", "SALS L1"],
 ["truck", "14.62", "21.34", "18.48", "22.91"], ["train", "14.25", "16.36", "17.49", "18.41"],
 ["playroom", "19.71", "22.05", "23.56", "24.86"], ["drjohnson", "20.87", "23.91", "24.18", "25.46"]]
def cf25(i, j, v, r):
    if j in (2, 4): r.font.bold = True; r.font.color.rgb = ORANGE
table(s, 0.45, 1.35, [1.55, 1.3, 1.15, 1.3, 1.15], rows, rh=0.42, size=13, color_fn=cf25)
tb(s, 0.5, 3.5, 6.5, 0.3, [[("Object PSNR (dB), mean of 3 seeds. Gain in every scene.", {"c": GRAY, "s": 11})]])
rows = [["Data SALS needs for", "L0 quality (25%)", "L1 quality (50%)"], ["truck", "10%  (2.5×)", "10%  (5×)"], ["drjohnson", "10%  (2.5×)", "30%  (1.7×)"], ["playroom", "10%  (2.5×)", "40%  (1.25×)"], ["train", "10%  (2.5×)", "45%  (1.1×)"]]
def cf25b(i, j, v, r):
    if j == 1: r.font.bold = True; r.font.color.rgb = ORANGE
table(s, 0.45, 3.9, [2.45, 2.0, 2.0], rows, rh=0.4, size=13, color_fn=cf25b)
tb(s, 0.5, 5.95, 6.6, 0.55, [[("Smallest data share (steps of 5%) at which SALS reaches the object PSNR of the real LapisGS L0 or L0+L1 model; the same in all 3 seeds. In brackets: how many times earlier.", {"c": GRAY, "s": 11})]])
bar_chart(s, 7.3, 1.35, 5.55, 5.1, ["truck", "train", "playroom", "drjohnson"],
 [("LapisGS L0", (14.62, 14.25, 19.71, 20.87)), ("SALS L0", (21.34, 16.36, 22.05, 23.91))], [MGRAY, ORANGE],
 title="Object PSNR after L0 (25%), dB", minv=10, maxv=26, lsize=11)

# =========================================================== 27b zoom
s = new("Visible differences: red-box zoom at 25% of the data, all four scenes",
 "This slide zooms into the red box of every scene at 25 percent of the data. Sent layer by layer the object is broken; with the semantic orders it is much closer to the ground truth. All pictures use the final model E with unsent Gaussians hidden. The real LapisGS L0 model looks better than the first column, by about 1 to 2.5 dB on average, so the fair numbers are in the tables on slides 18 to 21. "
 "Train is the hardest scene: the object is dark and all orders stay blurry, which matches its smaller gain in the tables.")
w, h = pic(s, os.path.join(HERE, "..", "figures", "sals_redbox_zoom_E.png"), 0.45, 1.3, h=5.2)
box(s, 0.45 + w + 0.2, 1.3, 12.9 - (0.45 + w + 0.2), 3.3, [
 [("Zoom on the object at 25%", {"b": True, "c": NAVY})],
 "seq = layer by layer (final model, unsent Gaussians hidden)", "imp = base + importance", "sem = objects first (w = ∞)",
 [("SALS: playroom = sem; truck, train, drjohnson = w 8 (between imp and sem)", {"b": True, "c": ORANGE})],
 [("Train is hardest: dark object, all orders blurry → smallest gain", {"c": GRAY})],
 [("The real LapisGS L0 model is better than the seq column (17.36 vs 15.49 dB on average). Fair comparison: slides 18–21.", {"c": RED})],
 [("Model E, one test view per scene, PSNR above each crop.", {"c": GRAY, "s": 11})]], size=12.5)

# =========================================================== 28 ablation all orders
s = new("All transmission orders on model E (ablation)",
 "This slide compares all the orders on model E at 25 percent of the data. The base alone, imp, already helps objects, whole image and background, compared with the layer order. "
 "Then w moves quality towards the objects: from w 1 to infinity, the object goes from 20.16 to 21.12 dB, and the background from 18.95 to 17.70. So w is a real control knob, and the automatic rule picks the point for each scene. "
 "Note: this table uses the final model with unsent Gaussians hidden, so the layer order gives 15.49 here, not the 17.36 of the real LapisGS L0 model.")
rows = [["Order (25% of data)", "Object", "Whole", "Background"],
 ["seq (layer order)", "15.49", "17.03", "18.03"], ["imp (w = 1)", "20.16", "19.30", "18.95"], ["w = 2", "20.41", "19.32", "18.88"],
 ["w = 4", "20.74", "19.26", "18.71"], ["w = 8", "20.94", "19.11", "18.47"], ["sem (w = ∞)", "21.12", "18.53", "17.70"],
 ["w(t), p = 3", "20.81", "19.16", "18.56"], ["w4c (w = 4, × q)", "—", "—", "—"]]
rows = rows[:-1]
table(s, 0.45, 1.3, [2.5, 1.2, 1.2, 1.45], rows, rh=0.37, size=13)
tb(s, 6.95, 1.3, 5.9, 1.0, [[("PSNR (dB), mean of 12 runs, final model E, unsent Gaussians hidden. That is why seq is 15.49 here and not 17.36 (real LapisGS L0 model, slides 18–21).", {"c": GRAY, "s": 11})]])
pic(s, os.path.join(HERE, "..", "figures", "fig_sals_tradeoff.png"), 6.95, 1.85, w=5.95)
tb(s, 6.95, 3.52, 5.95, 0.6, [[("Mean over 5–50%. Dashed = final model A layer by layer; star = w chosen from the other 3 scenes. On playroom the star falls 0.3 dB left of the line.", {"c": GRAY, "s": 11})]])
pic(s, os.path.join(HERE, "explain", "fig_ex_knob_truck.png"), 0.45, 4.35, h=2.4)
box(s, 7.75, 4.4, 5.1, 2.1, [
 [("Real truck (chart on the left)", {"b": True, "c": NAVY})],
 "Left: the truck gets sharper as w grows (w = 8 and sem reach 22 dB at 30%).",
 "Right: on truck the whole image stays above the layer order for every w (not so on playroom, top right).",
 [("• Larger w → sharper objects, less background: w is a real control knob", {"b": True})],
 ], size=12.5)

# =========================================================== 29 contributions
s = new("Contributions (novelty)",
 "My contributions. First, semantics in two places, layer construction and transmission, as one framework. Second, a new transmission order: base from all layers, then objects, then the rest, while LapisGS sends whole layers one after another. "
 "Third, w as an automatic object-priority knob: the strongest priority that keeps the whole image at least at the level of the LapisGS layer order, chosen per scene and tested on unseen scenes, where the condition held in three of four. "
 "Fourth, the evidence: semantics in layer construction alone gives no early gain, but together with semantic transmission objects are 3.55 dB sharper at 25 percent and reach the LapisGS L0 quality 2.5 times earlier.")
C4 = [("1", "Semantics in two places", "layer construction (E) AND transmission order, in one framework (SALS)"),
      ("2", "A new transmission order", "base from all layers → objects → rest; LapisGS sends whole layers one after another"),
      ("3", "w as an automatic priority knob", "strongest object priority that keeps the whole image ≥ the LapisGS layer order; tested on unseen scenes (held in 3 of 4)"),
      ("4", "Evidence", "layer construction alone: L0 +0.06 dB; with semantic transmission: +3.55 dB at 25% of the data; L0 object quality 2.5× earlier in every scene")]
for k, (n_, a, b) in enumerate(C4):
    x = 0.5 + (k % 2) * 6.25; y = 1.5 + (k // 2) * 2.4
    box(s, x, y, 6.1, 2.1, [[(n_ + "  ", {"b": True, "c": ORANGE, "s": 28}), (a, {"b": True, "c": NAVY, "s": 19})], [(b, {"s": 17})]], size=17)

# =========================================================== 30 limitations & conclusion
s = new("Limitations and conclusion",
 "Limitations: the background arrives later in the first two layers, 1.5 to 2.8 dB lower on average, and the whole image is lower in three of the four scenes. A slow network here means a small data budget, not a measured network trace. The bytes of LapisGS opacity updates are not counted, which favours LapisGS. And the w selection was checked on four scenes only, and the rule was defined after the results were known, although it is tested leave-one-scene-out; on playroom the condition was missed by 0.3 dB. "
 "Conclusion: with SALS, a viewer on a slow network sees the important objects earlier and sharper, in all twelve runs. The price is a later background.")
box(s, 0.5, 1.4, 6.1, 4.0, [[("Limitations", {"b": True, "c": RED, "s": 16})],
 "• Background later in L0–L1 (−1.5 / −2.8 dB); whole image lower in 3 of 4 scenes",
 "• \"Slow network\" = small data budget, not a real network trace",
 "• LapisGS opacity-update bytes not counted (favours LapisGS)",
 "• w selection on 4 scenes only; rule defined after the results, tested leave-one-scene-out (playroom misses it by 0.3 dB)"], size=17)
box(s, 6.75, 1.4, 6.1, 4.0, [[("Conclusion", {"b": True, "c": GREEN, "s": 16})],
 [("With SALS, a viewer on a slow network sees the important objects ", {}), ("earlier and sharper", {"b": True}), (" in all 12 runs", {})],
 "• L0: object +3.55 dB, LPIPS 0.573 → 0.415",
 "• LapisGS L0 object quality with 10% instead of 25% of the data, in every scene",
 "• price: a later background; w controls the balance"], size=17)
box(s, 0.5, 5.6, 12.35, 0.85, [[("Future work: ", {"b": True, "c": NAVY}), ("real network traces · user gaze / viewport · more scenes · finer w grid", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)

# drop original v16 slides except the title
lst=prs.slides._sldIdLst; ids=list(lst)
for el in ids[1:len(ids)-len(NEW)]:
    prs.part.drop_rel(el.rId); lst.remove(el)
page_numbers()
prs.save(OUT); print(len(prs.slides))
