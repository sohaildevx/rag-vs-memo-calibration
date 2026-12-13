"""Builds the formatted abstract submission document (.docx)."""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

TITLE = ("Evaluating Retrieval-Augmented Generation and Model-Based Memory "
         "Reliability Under Evidence Uncertainty: A Controlled Comparative Study")

ABSTRACT = """Retrieval-augmented generation (RAG) grounds language model outputs in externally retrieved evidence, whereas memory-as-a-model architectures internalise a corpus into a dedicated memory model queried at inference time without a retrieval index. Both are reported to improve factual reliability, but they fail differently: retrieval exposes missing or conflicting evidence at inference time, while a memory model compresses evidence into parameters, discarding source and provenance. Which paradigm is more reliable under evidence uncertainty therefore remains unclear. This study presents a calibration-focused evaluation not reported in the original memory-as-a-model formulation, using a controlled comparison in which the executive reasoning model, final synthesis prompt, and decoding parameters are held fixed so that the memory paradigm is the sole independent variable. Using NarrativeQA with a released memory-model checkpoint and a BM25 retrieval baseline, the design manipulates evidence availability across supported and retrieval-verified absent conditions. Reliability is assessed through exact match and token F1 alongside expected calibration error, Brier score, and abstention accuracy, with confidence estimated both from token log-probabilities and from elicited self-report. Experiments use small models and a simplified single-turn protocol; findings should be read as evidence about this setup, not memory models in general. When evidence was absent, the memory arm answered 54.8% of questions anyway versus 9.7% for the retrieval arm, and expected calibration error was 0.512 versus 0.059, supporting the hypothesis that retrieval-based memory permits better-calibrated abstention. The findings yield preliminary design implications for systems where source reliability cannot be guaranteed."""

KEYWORDS = ("Retrieval-Augmented Generation, Large Language Models, Memory "
            "Architectures, Calibration, Abstention, AI Reliability")

FONT = "Times New Roman"

doc = Document()

# ── page setup: A4, 1 inch margins ─────────────────────────────────
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.top_margin = s.bottom_margin = Cm(2.54)
s.left_margin = s.right_margin = Cm(2.54)

# ── base style ──────────────────────────────────────────────────────
normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
normal.paragraph_format.space_after = Pt(0)


def para(text, *, size=12, bold=False, align=None, spacing=1.5,
         before=0, after=0, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = spacing
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return p


C = WD_ALIGN_PARAGRAPH.CENTER
J = WD_ALIGN_PARAGRAPH.JUSTIFY

# ── title ───────────────────────────────────────────────────────────
para(TITLE, size=14, bold=True, align=C, spacing=1.5, after=18)

# ── author block (placeholders — replace before exporting) ──────────
for line in ["[Author Name]",
             "[Department / Programme]",
             "[College Name]",
             "[email@college.edu]"]:
    para(line, size=12, align=C, spacing=1.0, after=0)

# ── horizontal rule ─────────────────────────────────────────────────
rule = doc.add_paragraph()
rule.paragraph_format.space_before = Pt(14)
rule.paragraph_format.space_after = Pt(14)
pPr = rule._p.get_or_add_pPr()
bdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single")
bottom.set(qn("w:sz"), "6")
bottom.set(qn("w:space"), "1")
bottom.set(qn("w:color"), "000000")
bdr.append(bottom)
pPr.append(bdr)

# ── ABSTRACT heading ────────────────────────────────────────────────
para("ABSTRACT", size=12, bold=True, spacing=1.5, after=6)

# ── body ────────────────────────────────────────────────────────────
para(ABSTRACT, size=12, align=J, spacing=1.5, after=18)

# ── keywords ────────────────────────────────────────────────────────
kp = doc.add_paragraph()
kp.paragraph_format.line_spacing = 1.5
kp.paragraph_format.space_after = Pt(0)
k1 = kp.add_run("Keywords: ")
k1.bold = True
k1.font.name = FONT
k1.font.size = Pt(12)
k2 = kp.add_run(KEYWORDS)
k2.font.name = FONT
k2.font.size = Pt(12)

# ── footer with page number ─────────────────────────────────────────
fp = s.footer.paragraphs[0]
fp.alignment = C
run = fp.add_run()
for tag, attrs, txt in [("w:fldChar", {"w:fldCharType": "begin"}, None),
                        ("w:instrText", {"xml:space": "preserve"}, "PAGE"),
                        ("w:fldChar", {"w:fldCharType": "end"}, None)]:
    el = OxmlElement(tag)
    for k, v in attrs.items():
        el.set(qn(k), v)
    if txt:
        el.text = txt
    run._r.append(el)
run.font.name = FONT
run.font.size = Pt(10)

out = "research_paper_abstract_formatted.docx"
doc.save(out)

# ── verify ──────────────────────────────────────────────────────────
words = len(ABSTRACT.split())
print(f"saved {out}")
print(f"abstract body word count: {words}")
print(f"title words: {len(TITLE.split())}")
