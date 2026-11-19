"""Builds planning/GE2340_Group25_Code_Overview.pdf (group-facing summary of the code).

Usage:  .venv/bin/python planning/src/code_overview_pdf.py
Needs reportlab (pip install reportlab).
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

OUT = Path(__file__).resolve().parents[1] / "GE2340_Group25_Code_Overview.pdf"
REPO = "https://github.com/ashar-pyramid/ge2340-roommate-matching"
DATE = "Fri 20 Nov 2026"

NAVY = colors.HexColor("#1F3A68")
LIGHT = colors.HexColor("#E8EEF7")
GREEN = colors.HexColor("#E3F2E6")
AMBER = colors.HexColor("#FFF3D6")

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY)
sub = ParagraphStyle("sub", parent=body, textColor=colors.HexColor("#555555"))
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=NAVY,
                    spaceBefore=10, spaceAfter=4)
mono = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=8.5, leading=11)
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
boxs = ParagraphStyle("boxs", parent=cell, alignment=1)
arrow = ParagraphStyle("arrow", parent=body, alignment=1, fontSize=12, textColor=NAVY)


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items, style=body):
    return ListFlowable([ListItem(P(t, style), leftIndent=10) for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)


def table(rows, widths, header=True, shade=None):
    data = [[P(c, cellb if (header and r == 0) else cell) if isinstance(c, str) else c for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D6")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    for (r, c) in (shade or []):
        style.append(("BACKGROUND", (0, r), (-1, r), c))
    t.setStyle(TableStyle(style))
    return t


def flow(steps):
    cells, widths = [], []
    for k, (title, desc) in enumerate(steps):
        cells.append(P(f"<b>{title}</b><br/>{desc}", boxs)); widths.append(30 * mm)
        if k < len(steps) - 1:
            cells.append(P(">", arrow)); widths.append(5 * mm)
    t = Table([cells], colWidths=widths)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for c in range(0, len(cells), 2):
        st += [("BOX", (c, 0), (c, 0), 0.8, NAVY), ("BACKGROUND", (c, 0), (c, 0), LIGHT)]
    t.setStyle(TableStyle(st))
    return t


story = [
    P("GE2340 Phase 2: The Code", h1),
    P(f"Group 25 &middot; Roommate matching for Student Residence &middot; Status on {DATE}", sub),
    Spacer(1, 6),

    P("What the code is about", h2),
    P("The code takes the survey responses, removes bad answers, works out how well every pair of students "
      "would get along (a score from 0 to 1), and then splits students into roommate pairs. Pairs are always the "
      "same gender, and single rooms are supported. Each pair comes with a reason, such as <i>\"similar bedtime, "
      "different tidiness\"</i>. Three pairing methods (A, B, C) are compared, and the system also learns from "
      "students' own ratings which habits matter most."),

    P("How it works", h2),
    flow([("1. Load", "Read the Google Sheet export and turn answers into numbers"),
          ("2. Clean", "Remove bad answers; AI flags unusual ones"),
          ("3. Score", "Score every pair from 0 to 1 (weights fixed, or learned from ratings)"),
          ("4. Match", "Pair students with method A, B or C, per gender"),
          ("5. Results", "Scores, reasons, tables and charts")]),
    Spacer(1, 8),

    P("<b>Turning answers into numbers.</b> Every answer becomes a number on a fixed scale, e.g. bedtime "
      "'Before 11 PM' = 1 up to 'After 2 AM' = 5; temperature 'Cooler' = 1 to 'Warmer' = 3; 1 to 5 scale questions "
      "keep their number. Each student gets an anonymous ID (S001, S002, ...); no names or IDs are stored."),
    Spacer(1, 4),
    P("<b>Cleaning.</b> Names, emails, phone numbers and IDs are stripped from the free text. A response is removed if the person did not consent, failed the attention question, "
      "contradicted themselves on tidiness, or submitted twice. Every removal is counted for the report. "
      "'Prefer not to say' respondents are kept for the ratings check but not paired."),
    Spacer(1, 4),
    P("<b>The pair score.</b> For each of the 9 lifestyle questions, two students get 1 if they gave the same "
      "answer and 0 if they are at opposite ends. The pair score combines the 9 using weights: equal weights are "
      "the fixed main setting; learned weights are the extension (below). The questions where a pair agrees most "
      "and least are saved as the reason for the match."),

    P("The three methods", h2),
    table([
        ["Method", "How it pairs students", "Status"],
        ["A (baseline)", "Takes the best-scoring pair, then the next best among those left, until everyone is placed.", "Done"],
        ["B", "Groups similar students with K-Means first, then pairs them inside each group; leftovers are "
              "paired across groups and counted.", "Done"],
        ["C (main)", "Looks at everyone at once and picks the pairs with the highest total score (Edmonds' "
                     "algorithm), also using the self-descriptions and intended length of stay. Single rooms go "
                     "to whoever fits worst in a pair.", "Done"],
    ], [25 * mm, 120 * mm, 25 * mm], shade=[(1, GREEN), (2, GREEN), (3, GREEN)]),

    P("Where the AI is", h2),
    P("C is not \"AI only for the text\". The project uses five AI techniques, each doing a real job:"),
    table([
        ["AI technique", "Kind", "What it does here"],
        ["Neural text model (all-MiniLM-L6-v2, runs locally)", "Language understanding",
         "Compares two students' self-descriptions by meaning, not just shared words (method C)."],
        ["Edmonds' blossom algorithm", "Search and optimisation",
         "Searches an enormous number of possible pairings for the best total (method C)."],
        ["Learned weights (non-negative regression)", "Supervised learning",
         "Learns from students' ratings of the 5 profiles which habits matter most; tested on respondents "
         "it never saw."],
        ["K-Means", "Unsupervised learning",
         "Groups similar students for method B, and describes 'roommate types' for the slides."],
        ["Isolation Forest", "Unsupervised learning",
         "Flags unusual, possibly careless responses; checked against the two trap questions."],
    ], [52 * mm, 33 * mm, 85 * mm]),

    P("Example output (practice data)", h2),
    P("All numbers below come from <b>made-up</b> students, invented only to test the code. They mean nothing "
      "as results; the real numbers come from the survey on about 24 Nov.", small),
    Spacer(1, 4),
    table([
        ["Method", "Average score", "Lowest score", "Good pairs (0.7+)"],
        ["A (greedy)", "0.82", "0.67", "88%"],
        ["B (K-Means + greedy)", "0.80", "0.42", "81%"],
        ["C (max-weight matching)", "0.82", "0.64", "95%"],
        ["C (learned weights)", "0.81", "0.56", "95%"],
    ], [60 * mm, 35 * mm, 35 * mm, 40 * mm]),
    Spacer(1, 4),
    bullets([
        "<b>Learned weights:</b> on the practice data the model put bedtime, tidiness and wake-up time on top. "
        "That is correct, because those habits were used to invent the practice ratings, so the learning works. "
        "On held-out people it tied with equal weights (0.54 vs 0.55).",
        "<b>Roommate types:</b> 2 types found, e.g. \"early riser, early bedtime, dislikes noise\" (60%) and "
        "\"late riser, late bedtime, fine with noise\" (40%).",
        "<b>Unusual responses:</b> 5 of 101 flagged. On practice data the flags did not overlap with the trap "
        "failures, because the invented bad rows differ only slightly; real careless answers should stand out more.",
    ], small),

    P("The files", h2),
    table([
        ["File (in roommate/)", "What it does"],
        ["schema.py", "The survey questions and how each answer becomes a number; profiles A to E as numbers."],
        ["fake.py", "Makes up practice students in the same format as the Google Sheet, with some bad rows."],
        ["load.py, clean.py", "Read the CSV with anonymous IDs; apply the cleaning rules and count removals."],
        ["scoring.py", "The pair score and the reasons behind each pair."],
        ["approach_a.py, approach_b.py, approach_c.py", "Methods A, B and C."],
        ["text.py", "The local text model for self-descriptions (with a simple word-overlap backup)."],
        ["learn.py", "Learns the weights from ratings, with cross-validation and bootstrap ranges."],
        ["anomaly.py", "Isolation Forest flags for unusual responses."],
        ["roommate_types.py", "Names the K-Means roommate types."],
        ["matching.py", "Shared tools: per-gender runs, single rooms, validity checks."],
        ["run.py, evaluate.py", "One command for pairs; one command for every measurement (saved as tables)."],
        ["figures.py", "Draws all 13 charts (PNG for slides + one combined PDF) from the saved results."],
        ["demo_app.py", "The demo web page for the video: choose A, B or C, see pairs, reasons and the AI extras."],
        ["progress.py, delete_data.py", "Step-by-step row counts for the report; deletes real data after the course."],
        ["tests/", "77 automatic checks, all passing; e.g. C matches a brute-force search, learning recovers a "
                   "known rule, nobody is placed twice, no mixed-gender pairs, names and IDs are removed from text."],
    ], [52 * mm, 118 * mm]),

    P("Status and what is left", h2),
    bullets([
        "The code is complete: methods A, B, C, the AI extensions, all 13 charts (checked against the result "
        "tables on 20 Nov) and the demo page. Equal weights and a good-pair score of 0.7 are fixed as defaults.",
        "Before 23 Nov: one dry run on the current survey export, only to check the file format.",
        "24 to 25 Nov: run everything on the real survey responses with one command, and redraw the charts.",
        "Then the report, slides and video use those real tables and charts.",
    ]),

    KeepTogether([
        P("How to run it", h2),
        P(f'Repository: <link href="{REPO}" color="blue">{REPO}</link> (private; members have access).', small),
        Spacer(1, 3),
        table([[P("python3 -m venv .venv &amp;&amp; .venv/bin/pip install -r requirements.txt<br/>"
                  ".venv/bin/python -m roommate.text --download&nbsp;&nbsp;&nbsp;# once<br/>"
                  ".venv/bin/python -m roommate.fake --n 100<br/>"
                  ".venv/bin/python -m roommate.evaluate data/fake/fake_responses.csv --tag fake<br/>"
                  ".venv/bin/python -m pytest", mono)]], [170 * mm], header=False),
    ]),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(20 * mm, 10 * mm, f"GE2340 Group 25: the code, {DATE}")
    canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=16 * mm, bottomMargin=16 * mm,
                        title="GE2340 Phase 2: The Code", author="GE2340 Group 25")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
