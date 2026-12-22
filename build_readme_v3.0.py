# Builds README.pdf for the LC diplexer designer.
import os
import re as _re

# Version and revision date, read from diplexer.py so the README always matches the program
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diplexer.py"),
            encoding="utf-8").read()
VERSION = _re.search(r'^__version__ = "([^"]+)"', _src, _re.M).group(1)
REV_DATE = _re.search(r'^REVISION_DATE = "([^"]+)"', _src, _re.M).group(1)
from matplotlib.figure import Figure
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether, Preformatted)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = os.path.dirname(os.path.abspath(__file__))
FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FD + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FD + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", FD + "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK = colors.HexColor("#1d2330")
ACCENT = colors.HexColor("#1f5fa8")
MUTED = colors.HexColor("#5a6270")
RULE = colors.HexColor("#d5d9e0")
SHADE = colors.HexColor("#f3f5f8")

body = ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.4, leading=11.2, textColor=MUTED)
caption = ParagraphStyle("cap", parent=small, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=20, textColor=ACCENT,
                    spaceBefore=14, spaceAfter=8, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=INK,
                    spaceBefore=10, spaceAfter=5, keepWithNext=1)
bullet = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)
cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11.2, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")
code = ParagraphStyle("code", fontName="DVM", fontSize=8.2, leading=10.8, textColor=INK,
                      backColor=SHADE, borderPadding=(6, 6, 6, 6), leftIndent=6, rightIndent=6,
                      spaceBefore=4, spaceAfter=10)
note = ParagraphStyle("note", parent=body, backColor=colors.HexColor("#eef4fb"),
                      borderColor=colors.HexColor("#bcd3ee"), borderWidth=0.6,
                      borderPadding=(6, 7, 6, 7), leftIndent=7, rightIndent=7,
                      spaceBefore=4, spaceAfter=10)

EQ_DIR = os.path.join(HERE, "eq")
os.makedirs(EQ_DIR, exist_ok=True)
_eq_n = [0]


def eq(tex, number=True, size=12):
    """Renders a mathtext equation to PNG and returns a centered, numbered row."""
    _eq_n[0] += 1
    path = os.path.join(EQ_DIR, f"eq{_eq_n[0]}.png")
    fig = Figure(figsize=(0.01, 0.01), dpi=300)
    fig.text(0, 0, f"${tex}$", fontsize=size, color="#1d2330")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03, transparent=True)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    scale = 72 / 300
    img = Image(path, width=w * scale, height=h * scale)
    num = Paragraph(f"({_eq_n[0]})" if number else "", ParagraphStyle("n", parent=small, alignment=2))
    t = Table([["", img, num]], colWidths=[0.5 * inch, 5.5 * inch, 0.5 * inch])
    t.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def fig(name, width, cap):
    from PIL import Image as PILImage
    path = os.path.join(HERE, name)
    w, h = PILImage.open(path).size
    img = Image(path, width=width, height=width * h / w)
    return KeepTogether([img, Paragraph(cap, caption)])


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), cellb if (header and r == 0) else cell) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, RULE),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), SHADE))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 8)])


def KP(text, style):
    return KeepTogether([Preformatted(text, style)])


def P(text, style=body):
    return Paragraph(text, style)


def B(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


class Doc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            level = 0 if flowable.style.name == "h1" else 1
            text = flowable.getPlainText()
            key = f"h{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=False)
            self.notify("TOCEntry", (level, text, self.page, key))


def on_page(canv, doc):
    canv.saveState()
    canv.setFont("DV", 7.8)
    canv.setFillColor(MUTED)
    canv.drawString(doc.leftMargin, 0.5 * inch,
                    f"LC Diplexer Designer {VERSION} ({REV_DATE}) — README")
    canv.drawRightString(letter[0] - doc.rightMargin, 0.5 * inch, f"Page {doc.page}")
    canv.setStrokeColor(RULE)
    canv.setLineWidth(0.5)
    canv.line(doc.leftMargin, 0.62 * inch, letter[0] - doc.rightMargin, 0.62 * inch)
    canv.restoreState()


def on_first_page(canv, doc):
    pass


story = []
W = 6.5 * inch

# ------------------------------------------------------------------ title page
story += [Spacer(1, 1.3 * inch),
          P("LC Diplexer Designer", ParagraphStyle("t", fontName="DV-B", fontSize=28, leading=34,
                                                   textColor=INK)),
          Spacer(1, 6),
          P("Low-pass / high-pass diplexer and band-pass / band-stop duplexer synthesis, analysis and export",
            ParagraphStyle("st", fontName="DV", fontSize=13, leading=17, textColor=ACCENT)),
          Spacer(1, 18),
          P("README — capabilities, usage, and the theory behind the synthesis", body),
          Spacer(1, 6),
          P(f"<b>Version {VERSION}</b>, latest revision {REV_DATE}", body),
          Spacer(1, 0.35 * inch)]
story.append(fig("fig_schematic.png", 5.4 * inch,
                 "A 3rd-order Butterworth diplexer at 145 MHz, as drawn by the program."))
story += [Spacer(1, 0.2 * inch),
          P(f"Program file: <font name='DVM'>diplexer.py</font>, version {VERSION} of {REV_DATE} "
            "(single file; Python 3 with numpy and matplotlib, plus scipy for elliptic designs). "
            "The version and date also appear in the program's title bar and in the header of "
            "every exported file. Developed by Ray Anderson WB6TPU with assistance from "
            "Claude.ai; free software under the GNU General Public License, version 3 or later.",
            small),
          PageBreak()]

toc = TableOfContents()
toc.levelStyles = [ParagraphStyle("toc1", fontName="DV-B", fontSize=10.5, leading=16, leftIndent=0),
                   ParagraphStyle("toc2", fontName="DV", fontSize=9.5, leading=13.5, leftIndent=16,
                                  textColor=MUTED)]
story += [P("Contents", ParagraphStyle("toch", parent=h1, keepWithNext=0)), toc, PageBreak()]

# ------------------------------------------------------------------ 1 overview
story.append(P("1. What the tool does", h1))
story.append(P(
    "A diplexer splits one signal path into two frequency bands: everything below the crossover "
    "frequency goes to one port, everything above it to another. This program designs the classic "
    "lumped-element version—an LC low-pass filter and an LC high-pass filter joined at a common "
    "port—and then analyses the complete three-port network exactly. It also designs the "
    "band-pass / band-stop <b>duplexer</b>: a band-pass filter and its complementary band-stop "
    "filter from a common port, which separates one band (f<sub>1</sub> to f<sub>2</sub>) from "
    "everything above and below it (Sections 3.9 and 6.12), and the band-pass / band-pass "
    "duplexer: two band-pass filters, each specified on its own, that send two separate bands "
    "to two ports (Sections 3.12 and 6.15)."))
story.append(table([
    ["Capability", "Details"],
    ["Synthesis", "Butterworth (maximally flat), Chebyshev (equal-ripple), Bessel (maximally flat "
     "delay), Gaussian (no overshoot) or elliptic / Cauer (equal-ripple with stopband notches) responses, any crossover "
     "frequency and system impedance. "
     "Low-pass / high-pass diplexers and band-pass / band-stop duplexers (any band edges; all "
     "responses except elliptic), each on its own tab. A diplexer can also have separate "
     "low-pass and high-pass cutoffs. Band-pass / band-pass duplexers with two "
     "doubly-terminated arms, each with its own band, response, order and ripple, and "
     "optional junction compensation. "
     "Uses singly-terminated prototypes, the correct choice for a diplexer (Section 6). Chebyshev "
     "and elliptic designs can put either the 3 dB point (default, well matched) or the ripple "
     "edge at the crossover."],
    ["Component values", "Exact L and C for both arms, the nearest E24 (5%), E48 (2%) and E96 (1%) "
     "standard values, and the normalized prototype g-value for each element. One setting "
     "chooses exact, E24, E48 or E96 values for the whole analysis: plots, Smith chart, schematic, "
     "SPICE netlist and Touchstone file all use the same parts."],
    ["Analysis", "Full 3×3 S-matrix of the assembled diplexer at every frequency, by nodal analysis "
     "with all ports terminated."],
    ["Component Q", "Finite inductor and capacitor Q (constant-Q model), globally per type and "
     "individually per part, used in every analysis and export but never in the synthesis: the "
     "part values do not change."],
    ["Monte Carlo", "Tolerance analysis: every part varied at random within its own tolerance "
     "(uniform or Gaussian), hundreds of trials drawn over the nominal response, with statistics "
     "of the −3 dB edges, crossover, return loss, isolation and yield, and each part's "
     "sensitivity and share of the spread in S21, S31 and S11."],
    ["Voltages and currents", "Peak and rms voltage across and current through every part, "
     "worst case over the sweep with its frequency, and the loss in each part with finite Q. "
     "Any port can be driven at a given power; each other port is loaded with Z0, R + jX, an "
     "open, a short or a Touchstone file. Plots, CSV export and batch mode."],
    ["Response plot", "S21 (low-pass), S31 (high-pass), S11 (common-port return loss) and S23 "
     "(isolation between outputs) in dB, with zoom, pan and cursor read-out."],
    ["Group delay", "Group delay in ns of the through paths S21, S31 and S23 and of the reflection "
     "at each port (S11, S22, S33), computed exactly from the nodal solution rather than by "
     "differencing the phase. Plot with markers, Data-table columns and CSV export."],
    ["Limit lines", "Spec masks on the Response (dB) and Group delay (ns) plots: any number of "
     "max or min lines of two or more points, each tied to one S-parameter, with PASS / FAIL, "
     "margins and the failing stretch of the trace marked; saved and loaded as JSON."],
    ["Markers", "Up to six markers on the Response and Group delay plots and the Smith chart, "
     "each set by a frequency "
     "or by a level on a trace (for example where S21 crosses −20 dB), with readout tables of "
     "the values at each exact marker frequency. They are also drawn on the Monte Carlo plot."],
    ["Data table", "Scrolling table of the S-parameters at every sweep frequency in dB/angle, "
     "magnitude/angle or real/imaginary form, with copy to clipboard and CSV export."],
    ["Smith chart", "S11, S22 and S33 on an impedance chart with start, stop and crossover markers, "
     "and a hover read-out of frequency, impedance, |Γ|, return loss and VSWR."],
    ["Schematic", "Publication-quality ladder schematic with designators and values; PNG, SVG or PDF."],
    ["Touchstone export", "3-port <font name='DVM'>.s3p</font> file in MA, RI or DB format for "
     "import into circuit and EM simulators."],
    ["SPICE export", "LTspice / ngspice / PSpice netlist: a <font name='DVM'>DIPLEXER</font> "
     "subcircuit plus a ready-to-run AC test bench."],
    ["LTspice schematic", "Fully wired, ready-to-simulate LTspice schematic (.asc) of the diplexer "
     "and its test bench, laid out with both arms drawn from the common port."],
    ["uSimmics schematic", "uSimmics 5.9 / QucsStudio schematic (.sch) with three 50 Ω (Z0) "
     "power ports and an S-parameter simulation over the sweep, ready to simulate."],
    ["Two ways to run", "Interactive GUI (default) or batch mode (<font name='DVM'>--cli</font>) "
     "for scripted use."],
    ["Configurations", "The complete set-up saved to a file and restored from it (File menu), "
     "to archive projects or hand other users a preset (Section 3.13)."],
], [1.45 * inch, 5.05 * inch]))

# ------------------------------------------------------------------ 2 install
story.append(P("2. Requirements and installation", h1))
story += B([
    "Python 3.8 or newer with <b>numpy</b> and <b>matplotlib</b>. Elliptic designs also need "
    "<b>scipy</b>. All three ship with Anaconda and Spyder; without scipy, everything except the "
    "elliptic response still works.",
    "The GUI also needs <b>tkinter</b>, which is included with the standard Windows and macOS "
    "Python installers and with Anaconda. On some Linux distributions it is a separate package "
    "(for example <font name='DVM'>python3-tk</font>). Without it, batch mode and "
    "<font name='DVM'>import diplexer</font> still work, and the program says so if you try "
    "to open the GUI.",
    "No installation step: copy <font name='DVM'>diplexer.py</font> into any folder.",
])

# ------------------------------------------------------------------ 3 GUI
story.append(P("3. Using the GUI", h1))
story.append(P(
    "Run <font name='DVM'>python diplexer.py</font>, or open the file in Spyder and press Run. "
    "The window opens with a 3rd-order Butterworth design at 145 MHz, 50 Ω. The three tabs at "
    "the top left choose the kind of design: <b>LP / HP</b>, the low-pass / high-pass diplexer "
    "(crossover frequency); <b>BP / BS</b>, the band-pass / band-stop duplexer (band edges, "
    "Section 3.9); and <b>BP / BP</b>, the band-pass / band-pass duplexer (two bands, each arm "
    "specified on its own, Section 3.12). Everything else in the window works the same way for "
    "all three. (Some screenshots in this README predate the third tab.) A diplexer can also be given separate low-pass and high-pass cutoffs "
    "(Section 3.10), and <b>Voltages &amp; currents…</b> shows the stress on every part "
    "(Section 3.11)."))
story.append(fig("gui_response.png", W, "Figure 1. Main window, Response tab. M1 is set at 145 MHz; "
                 "M2 and M3 are level markers at the −20 dB points of S21 and S31. The readout table "
                 "is below the plot."))
story.append(P("3.1 Inputs", h2))
story.append(table([
    ["Field", "Meaning"],
    ["Response", "Butterworth, Chebyshev, Bessel, Gaussian or Elliptic. Butterworth gives a "
     "perfectly matched common port; Chebyshev gives steeper skirts with a slightly imperfect "
     "match (Section 6.6); Bessel gives gentle skirts and is very tolerant of part errors "
     "(Section 6.7); Gaussian has the gentlest skirts and a step response without overshoot "
     "(Section 6.8); elliptic "
     "adds notches in each stopband for the steepest skirts (Section 6.9)."],
    ["Ripple / stop (dB)", "Passband ripple (Chebyshev and elliptic) and, for elliptic only, the "
     "minimum stopband attenuation. Disabled where they do not apply."],
    ["Crossover at", "Chebyshev and elliptic. <b>3 dB point</b> (default): each arm is 3 dB down at the "
     "crossover frequency, and the common port is well matched. <b>Ripple edge</b>: the textbook "
     "convention, which mismatches the common port to about −10 dB (Section 6.6)."],
    ["Crossover (MHz)", "LP / HP tab. The frequency where the two arms cross. "
     "Butterworth arms are always 3.01 dB down here."],
    ["LP / HP (MHz)", "LP / HP tab, optional. Tick the box to give the low-pass arm "
     "and the high-pass arm separate cutoffs; the crossover box is then grayed out "
     "(Section 3.10)."],
    ["Band f1 / f2 (MHz)", "BP / BS tab. The lower and upper band edges, where both "
     "arms are 3 dB down (or, with <i>Ripple edge</i>, the Chebyshev ripple edges). The line "
     "below shows the center f<sub>0</sub> = √(f<sub>1</sub>f<sub>2</sub>) and the bandwidth."],
    ["Port 2 / Port 3 (BP / BP)", "BP / BP tab: each arm's band (lower and upper edge, MHz), "
     "response, order and ripple, and <i>Junction compensation</i> (Section 3.12). On this tab "
     "the Response, Ripple and Order rows of the Design box are hidden."],
    ["Impedance (Ω)", "System impedance at all three ports (Z0)."],
    ["Order", "Order of each arm (1–12). Elliptic needs an odd order, 1–11; its shunt positions "
     "are L-C traps, so an arm has more parts than its order."],
    ["Q  L / C", "Unloaded Q of every inductor and every capacitor, for the analysis only (blank = "
     "ideal). Individual parts can have their own Q (Section 3.7)."],
    ["Start / Stop / Points", "Frequency sweep for the plots, Touchstone file and SPICE .AC analysis."],
    ["Plot checkboxes", "Which traces appear on the Response tab. <i>Overlay exact response</i> "
     "adds the exact-value response as dashed lines when E-series parts are selected. Plot floor "
     "sets the bottom of the dB axis. <i>Band zones</i> shades every band of the current band "
     "set inside the sweep in light amber and names it along the bottom of the plot (a name "
     "that would overlap its neighbor is left out). The default set is the US amateur bands: "
     "160 m (1.8–2.0 MHz), 80 m (3.5–4.0), 40 m (7.0–7.3), 20 m (14.0–14.35), 15 m "
     "(21.0–21.45), 10 m (28.0–29.7), 6 m (50–54), 2 m (144–148), 1.25 m (222–225), 70 cm "
     "(420–450), 33 cm (902–928) and 23 cm (1240–1300 MHz). The Monte Carlo and voltage / "
     "current windows have their own <i>Band zones</i> check box; all three are off by "
     "default and share one band set."],
    ["Edit bands…", "Opens the band editor (also the <i>…</i> button next to <i>Band zones</i> "
     "in the Monte Carlo and voltage / current windows), for other countries' amateur "
     "allocations or any other bands: commercial, satcom, a customer's channels. Each band "
     "has a name (may be blank: no label), a start and a stop in MHz; bands may overlap and are "
     "kept sorted by start. Select a band to edit it in the boxes below the list and click "
     "<i>Update</i>, or type a new one and click <i>Add</i>; <i>Delete</i> removes the "
     "selected bands and <i>Clear all</i> every band. <i>Save as…</i> writes the set, with "
     "its name, to a JSON file; <i>Load…</i> reads one, or a text / CSV file with one band "
     "per line: <i>name, start MHz, stop MHz</i> (a header line and # comments are skipped). "
     "<i>US default</i> restores the built-in set. <i>Apply</i> or <i>OK</i> puts the set in "
     "use, redraws the open plots and saves it in the settings file, so it is the set the "
     "next time the program starts."],
], [1.45 * inch, 5.05 * inch]))
story.append(P(
    "Press <b>Enter</b> or click <b>Calculate</b> after editing a field. Invalid entries produce a "
    "red message in the status area instead of an error. The status area also reports S21 and S31 "
    "at the crossover and the worst common-port S11 over the sweep, all for the selected part "
    "values. When E24, E48 or E96 parts are selected (Section 3.5), it also gives the worst S11 of the "
    "exact design for comparison. For an elliptic design it lists the notch (trap resonance) "
    "frequencies of both arms, <i>LPF notches</i> and <i>HPF notches</i>, for the selected part "
    "values. The status area takes whatever space is left at the bottom of the panel; when a "
    "message is longer, a scroll bar appears beside it."))

story.append(P("3.2 Tabs", h2))
story.append(P(
    "<b>Response</b> plots the selected S-parameters in dB for the selected part values. The "
    "matplotlib toolbar under the plot zooms, pans, reads the cursor position and saves the plot "
    "as an image."))
story.append(P(
    "<b>Markers.</b> The M1–M6 boxes above the Response plot, the Group delay plot or the Smith "
    "chart each take either "
    "a frequency in MHz or a level on a trace; a blank box turns that marker off. Press Enter or "
    "move to another box to apply. <i>M1 = fc</i> puts M1 on the crossover, and <i>Clear</i> "
    "removes all markers. All three tabs share the same markers."))
story.append(P(
    "<b>Dragging a marker.</b> On the Response plot a marker can be moved with the mouse: point "
    "at its dotted line (the cursor turns into a double arrow), press the left button, drag along "
    "the traces and release. While dragging, the line, the dots on the traces and the readout "
    "table follow the mouse; on release the marker's box holds the new frequency (rounded to "
    "1/5000 of the sweep span) and the Group delay plot, the Smith chart and an open Monte Carlo "
    "window update. The marker stays inside the sweep. A level marker that is dragged becomes a "
    "frequency marker at the new frequency. Dragging is off while the toolbar's zoom or pan is "
    "on. The same works on the Monte Carlo plot (Section 3.6), which moves the main window's "
    "marker, and on the voltage / current plot for its own markers (Section 3.11)."))
story.append(P(
    "<b>Level markers</b> find where a trace crosses a chosen level. Typing "
    "<font name='DVM'>S21=-20</font> puts the marker where S21 crosses −20 dB, giving the "
    "low-pass arm's 20 dB point. Any S-parameter S11–S33 can be used, '@' may replace '=', and a "
    "trailing dB is allowed. When a trace crosses the level more than once, the marker goes to the "
    "first crossing (lowest frequency); <font name='DVM'>S11=-20:2</font> picks the second. The "
    "<i>Level markers</i> row does this for you: choose a trace, enter a level and click "
    "<i>Add</i>, and every crossing is placed in the free marker boxes. Crossings are found on the "
    "sweep and then refined on the exact S-parameters, so the frequency is exact and does not "
    "depend on the number of points; two crossings closer together than one sweep step can be "
    "missed. Level markers follow the design: change the order, crossover or part values and they "
    "move to the new crossing. A dotted horizontal line marks each level, the table's "
    "<i>Set by</i> column shows how each marker is defined, and a level that is never reached "
    "shows “not reached in sweep”."))
story.append(P(
    "On the Response plot each marker is a labeled dotted "
    "line with a dot on every visible trace, and a table under the plot lists S21, S31, S11 and S23 "
    "in dB. On the Smith chart each marker is a labeled point on each trace, and the table lists "
    "the impedance at each port and the VSWR at the common port. Values are calculated at the exact "
    "marker frequency, not the nearest sweep point, and follow the selected part values. A marker "
    "outside the sweep still appears in the tables, flagged with *. Levels below −200 dB (numerical "
    "nulls) are shown as “&lt; −200”."))
story.append(P(
    "<b>Group delay</b> plots τ = −dφ/dω in nanoseconds. The checkboxes choose the through paths "
    "S21 (common port to low-pass output), S31 (common port to high-pass output) and S23 (between "
    "the outputs), and the reflections S11, S22 and S33 at each port with the other ports "
    "terminated. The diplexer is reciprocal, so τ<sub>12</sub> = τ<sub>21</sub> and so on. The "
    "Y-axis is automatic unless <i>min</i> and/or <i>max</i> are entered (in ns; a blank box "
    "means automatic). The automatic range shows S21 and S31 in full over the whole sweep: in a "
    "lossless ladder their delay is smooth everywhere, since a transmission zero only flips the "
    "phase by π. Reflections and S23 can have nulls just off the jω axis, where the delay spikes "
    "and means little, so for those only the points within 30 dB of the trace's own peak set the "
    "range. The result does not depend on the number of sweep points. With standard part values, the "
    "exact-value delays are overlaid dashed, as on the Response tab. Markers appear on every shown "
    "trace, and the table under the plot lists all six delays at each marker. <i>Save plot…</i> "
    "writes PNG, SVG or PDF. Where an S-parameter is exactly zero its phase is undefined, so its "
    "delay is left blank (“—”): S11 at the crossover null, and S11 at every frequency for an "
    "exact-value Butterworth design, whose common port is perfectly matched."))
story.append(fig("gui_gd.png", W,
                 "Figure 2. Group delay tab, 5th-order 0.1 dB Chebyshev. The through-path delays "
                 "peak near the crossover, where S21 and S31 are both 9.27 ns (M1). S11's delay "
                 "swings sharply where |S11| passes near zero; at the crossover null it is undefined."))
story.append(P(
    "Reflection group delay is not a signal delay: it describes how fast the reflection "
    "coefficient's angle turns, and it goes negative or very large wherever |S| passes close to "
    "zero. It is useful for comparing designs or fitting a measured S11, while S21 and S31 are the "
    "delays a signal sees through each arm."))
story.append(P(
    "<b>Smith chart</b> plots the reflection coefficients S11 (common port), S22 (low-pass output) "
    "and S33 (high-pass output), each with the other two ports terminated in Z0. An open circle "
    "marks the sweep start, a filled square the stop, and a yellow diamond the crossover. Move the "
    "mouse near a trace to read frequency, impedance, |Γ| and angle, return loss and VSWR. Markers "
    "appear here too, and are included when the chart is saved."))
story.append(fig("gui_smith.png", W,
                 "Figure 3. Smith chart tab for a 3rd-order 0.5 dB Chebyshev design with the 3 dB "
                 "point at the crossover. The hover read-out shows S11 at its worst point "
                 "(81.18 MHz: 53.20 − j5.74 Ω, 23.9 dB return loss). S11 passes through the "
                 "center of the chart at the crossover."))
story.append(P(
    "With a Butterworth design, S11 collapses to a single dot at the center of the chart, because "
    "the common port is exactly Z0 at every frequency. S22 and S33 still move, since each output is "
    "matched only within its own passband."))
story.append(P(
    "<b>Data</b> lists the S-parameters as a scrolling table, one row per sweep frequency, for the "
    "selected part values. <i>Format</i> chooses dB/angle, magnitude/angle or real/imaginary. The "
    "checkboxes choose which of S11, S21, S31, S22, S33 and S23 to show; the diplexer is reciprocal, "
    "so these six cover all nine (S12 = S21, S13 = S31, S32 = S23). <i>+ group delay</i> adds a "
    "delay column in ns after each chosen parameter. The row nearest the crossover is "
    "highlighted, and <i>Go to fc</i> scrolls to it. <i>Copy</i> puts the table on the clipboard as "
    "tab-separated text, ready to paste into a spreadsheet; <i>Save CSV…</i> writes it to a file. "
    "The table is rebuilt only while the tab is showing, so even a 20,001-point sweep stays quick "
    "(under a second)."))
story.append(fig("gui_data.png", 0.78 * W, "Figure 4. Data tab, 5th-order elliptic design in dB/angle "
                 "format, scrolled to the crossover row with <i>Go to fc</i>."))
story.append(P(
    "<b>Schematic</b> draws the circuit. <i>Part values</i> labels the parts with exact, E24, "
    "E48 or E96 values, each with the tolerance of its series under it (±5 %, ±2 % or ±1 %; "
    "exact values carry no tolerance); <i>Save schematic…</i> writes PNG, SVG or PDF."))
story.append(fig("gui_schematic.png", W, "Figure 5. Schematic tab, 3rd-order Butterworth labeled "
                 "with E48 values and their ±2 % tolerance. The tables list exact, E24, E48 and E96 values for every part."))

story.append(P("3.3 Component tables", h2))
story.append(P(
    "Below the tabs, one table per arm lists each part in order from the common port outward: "
    "its reference designator (L1, C1, …), type, exact value, nearest E24 (5%), E48 (2%) and "
    "E96 (1%) values, "
    "and normalized prototype value. The designators match the schematic and the SPICE netlist. "
    "An elliptic trap takes two rows, <i>trap L</i> and <i>trap C</i>; the tables scroll when a "
    "design has more parts than fit. The last column, <b>Q</b>, is the Q each part has in the "
    "analysis: ∞ for ideal, and a star for a part with its own setting. Double-click a row to "
    "enter that part's own value or Q (Section 3.7); <i>Clear values</i> and <i>Clear Qs</i>, "
    "under the tables, remove all entered values or all individual Qs. A click on the header "
    "of a value column (<i>Exact</i>, <i>E24 5%</i>, <i>E48 2%</i> or <i>E96 1%</i>) in either "
    "table selects those part values for the analysis, the schematic and every output, exactly "
    "as the <i>Part values</i> selector does (Section 3.5); the column in use is marked ▸ in "
    "both tables, and the selector follows."))

story.append(P("3.4 Buttons and outputs", h2))
story.append(table([
    ["Button", "Output"],
    ["Monte Carlo…", "Next to Calculate; opens the tolerance-analysis window (Section 3.6)."],
    ["Voltages &amp; currents…", "Under Calculate; opens the window of part voltages and "
     "currents for a chosen drive and loads (Section 3.11)."],
    ["Save Touchstone (.s3p)…", "3-port S-parameters over the sweep (Section 5.1). The box beside "
     "the button chooses the data format: MA (magnitude/angle, default), RI (real/imaginary) or "
     "DB (dB/angle)."],
    ["Save schematic…", "Schematic as PNG, SVG or PDF (beside <i>Copy parts list</i>)."],
    ["Save SPICE file…", "The box beside the button chooses the format: <b>cir</b>, a netlist with "
     "subcircuit and test bench (Section 5.2), <b>asc</b>, a wired LTspice schematic (Section 5.3), "
     "or <b>sch</b>, a uSimmics / QucsStudio schematic (Section 5.4)."],
    ["Save plot…", "On the Group delay tab; PNG, SVG or PDF of the delay plot as shown, with "
     "markers and limit lines."],
    ["Limit lines…", "On the Response and Group delay tabs; opens the limit-line editor "
     "(Section 3.8)."],
    ["Save Smith chart…", "On the Smith chart tab; PNG, SVG or PDF of the traces shown."],
    ["Copy parts list", "Plain-text parts list on the clipboard, with E24, E48 and E96 values, and "
     "the component Q when one is set."],
    ["Part values", "Exact, E24 (5%), E48 (2%) or E96 (1%). The analysis is re-run with these values, so the "
     "Response plot, Smith chart, status figures, schematic, SPICE netlist and Touchstone file all "
     "describe the same circuit. The same control appears on the Schematic tab. The component "
     "tables always list exact, E24, E48 and E96 values side by side."],
], [1.9 * inch, 4.6 * inch]))

story.append(P("3.5 Standard part values: E24, E48 or E96", h2))
story.append(P(
    "Rounding a part to the nearest standard value moves it by up to about ±7% for E24 (its steps "
    "are uneven: 2.7 to 3.0 is an 11% gap), ±2.6% for E48 and ±1.5% for E96. The table shows the "
    "effect on the common-port match at 145 MHz, 50 Ω (worst S11 over 5–600 MHz):"))
story.append(table([
    ["Design", "Exact values", "E24 (5%)", "E48 (2%)", "E96 (1%)"],
    ["Butterworth, n = 3", "ideal (< −100 dB)", "−30.8 dB", "−35.4 dB", "−55.4 dB"],
    ["Butterworth, n = 5", "ideal (< −100 dB)", "−19.8 dB", "−27.7 dB", "−38.6 dB"],
    ["Chebyshev 0.1 dB, n = 3", "−31.1 dB", "−24.4 dB", "−27.7 dB", "−28.7 dB"],
    ["Chebyshev 0.1 dB, n = 5", "−28.8 dB", "−17.7 dB", "−31.1 dB", "−28.9 dB"],
    ["Chebyshev 0.1 dB, n = 7", "−28.1 dB", "−17.2 dB", "−21.0 dB", "−30.4 dB"],
], [1.8 * inch, 1.4 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch]))
story.append(P(
    "Finer series generally give a better match, and E96 stays close to the exact design in most "
    "cases. But rounding errors are effectively random, so the outcome varies from design to "
    "design: for 5th-order Chebyshev, E48 happens to beat both E96 and the exact design. So check "
    "the design you are actually building: choose a series under <i>Part values</i>, and the "
    "plots, Smith chart and status area show the response with those values, with the exact "
    "response dashed for comparison (Figure 6). Higher orders have more parts to round, so they "
    "benefit most from a finer series. Note that the series only sets the nominal value: 2% or 1% "
    "tolerance parts are needed to stay close to it, and inductors that tight are uncommon, so "
    "adjustable inductors are often the practical choice."))
story.append(fig("gui_parts_e24.png", W,
                 "Figure 6. 5th-order 0.1 dB Chebyshev analyzed with E24 parts. Solid: the E24 "
                 "response; dashed: the exact design. The status area compares the worst S11 "
                 "for both: −17.7 dB with E24 parts against −28.8 dB exact."))

story.append(P("3.6 Monte Carlo tolerance analysis", h2))
story.append(P(
    "Real parts are never exactly their marked value. <b>Monte Carlo…</b>, next to Calculate, "
    "shows what that does to the diplexer. Each trial gives every inductor and capacitor its own "
    "random error within its tolerance, analyses the whole three-port, and draws the result over "
    "the nominal response. Hundreds of trials show the spread to expect from a batch of real "
    "boards. The method is the one used by the companion RF filter designer (rev34 and later): "
    "per-part tolerances, a uniform or Gaussian distribution, and all curves or the min/max "
    "extremes. The nominal values are chosen in the Monte Carlo window itself: click the header "
    "of the nominal-value column in the part list (it shows the current choice, <i>Exact ▾</i> "
    "when the window opens) and pick Exact, E24 (5%), E48 (2%) or E96 (1%). With a series, the "
    "exact design values are rounded to it, so the tolerance is applied around the standard "
    "values you would actually fit, independently of the main window's <i>Part values</i>. "
    "Elliptic traps count as two parts, an inductor and a capacitor. The common tolerance "
    "follows the nominal series: ±5 % for E24, ±2 % for E48, ±1 % for E96 and ±5 % for exact "
    "values; parts with their own setting keep it. Changing the series starts a new nominal "
    "run (earlier trials are dropped)."))
story.append(fig("gui_mc.png", W,
                 "Figure 7. Monte Carlo window: 500 trials of a 5th-order 0.1 dB Chebyshev diplexer "
                 "with ±2 % inductors (blue, individual setting) and ±5 % capacitors. Blue and red: "
                 "S21 and S31 trials; green: S11; black: nominal. Dotted lines M1–M3 are the "
                 "Response-tab markers (145 MHz, S21 = −20 dB, S31 = −20 dB). 73.0 % of the trials "
                 "(seed 1) keep the worst S11 at or below −20 dB."))
story.append(P(
    "<b>Markers.</b> The frequency markers set on the Response tab (Section 3.2) are copied onto "
    "the Monte Carlo plot as labeled dotted lines through every panel, in the same colors, so you "
    "can read the spread of the trials at a band edge or channel frequency. A level marker such "
    "as <i>S21=-20</i> is placed where the nominal response crosses that level, and its level is "
    "also drawn as a dotted horizontal line on the panel that shows that trace. Adding, changing "
    "or clearing markers on the main window redraws the Monte Carlo plot at once. A marker can "
    "also be dragged on the Monte Carlo plot (not while trials are running): only its line and "
    "label move while dragging, and on release the main window's marker takes the new "
    "frequency and every plot is redrawn. In batch mode "
    "the MARKERS setting is drawn on the saved Monte Carlo plot the same way.", note))
story.append(table([
    ["Control", "What it does"],
    ["Nominal (column header)", "Click it for a drop-down: <i>Exact</i>, <i>E24 (5%)</i>, "
     "<i>E48 (2%)</i> or <i>E96 (1%)</i>, the values the trials vary around. The header shows "
     "the choice; Exact each time the window opens. The plot title adds the series."],
    ["Part tolerances", "One row per part: designator, position, nominal value and ± %. Type a "
     "tolerance and apply it to the selected parts (double-click a row, or Ctrl/Shift-click "
     "several), to all parts, or to all inductors or all capacitors. Blue rows have their own "
     "setting; the rest use the common value, which starts at the tolerance of the "
     "nominal series (5 % for exact values). Settings are kept by designator, so they survive "
     "a recalculation."],
    ["Iterations / Seed", "Up to 5000 trials. A whole-number seed repeats a run exactly; blank gives "
     "a new random run each time."],
    ["Distribution", "<b>Uniform</b>: every error equally likely within ±tol. <b>Gaussian</b>: "
     "normal with σ = tol/3, clipped at ±tol, which puts most parts near nominal."],
    ["Show / Display", "Panels for S21 and S31 together, S11 and S23; <i>Band zones</i> shades "
     "the bands of the band set on every panel, and <i>…</i> opens the band editor (Section "
     "3.1). <i>All curves</i> draws every "
     "trial (the first 1000 when there are more); <i>Extremes</i> shades the min/max envelope of "
     "all trials; <i>Sensitivity</i> replaces the plot with the component-sensitivity bar charts "
     "once the run has finished."],
    ["Sensitivity", "What the bar charts show. The first box picks the results: the −3 dB edges "
     "and S11, the S21 and S31 levels at f<sub>c</sub> and S11, all five, or the limit-line "
     "margins. The second picks the "
     "value: <i>Effect (1σ)</i>, <i>Share of variance</i> or <i>Slope per 1 %</i>. Changing "
     "either switches the plot to the charts."],
    ["Yield spec", "A limit on the worst S11 over the sweep. The statistics report the share of "
     "trials that meet it. Leave it blank to omit the yield line."],
    ["Limit lines", "Tests every shown limit line (Section 3.8) in every trial, for a mask "
     "yield. Grayed out when no lines are defined. The lines in force when Run is pressed are "
     "used for the whole run."],
    ["Run / Stop / Clear", "Trials are drawn as they are computed, and Stop keeps what has run so "
     "far. Recalculating the design starts afresh with the new nominal."],
], [1.45 * inch, 5.05 * inch]))
story.append(P(
    "The statistics panel lists the nominal value, mean, standard deviation σ, minimum and maximum "
    "of: the −3 dB frequency of each arm, the frequency where S21 = S31, S21 and S31 at "
    "f<sub>c</sub>, and the worst S11 and S23 over the sweep. Then come the yield and, for each "
    "marker, S21, S31 and S11 at the marker's nominal frequency. The −3 dB and crossover "
    "frequencies are refined on the exact S-parameters, so they do not depend on the sweep "
    "spacing. Marker and f<sub>c</sub> values are calculated exactly at those frequencies in every "
    "trial. <i>Copy table</i> puts the table on the tab being shown on the clipboard. A run of "
    "500 trials over "
    "401 points takes about 2 s, including drawing. To keep memory in check, iterations × sweep "
    "points is limited to 4,000,000."))
story.append(P(
    "The table shows how the yield for worst S11 ≤ −20 dB depends on the part tolerance "
    "(145 MHz, 50 Ω, uniform distribution, 2000 trials each):"))
story.append(table([
    ["Design", "±1 %", "±2 %", "±5 %", "σ of LPF −3 dB at ±5 %"],
    ["Butterworth, n = 3", "100 %", "100 %", "100 %", "2.74 MHz"],
    ["Butterworth, n = 5", "100 %", "100 %", "97.3 %", "2.50 MHz"],
    ["Bessel, n = 5", "100 %", "100 %", "99.8 %", "3.98 MHz"],
    ["Gaussian, n = 5", "100 %", "100 %", "100 %", "3.86 MHz"],
    ["Chebyshev 0.1 dB, n = 5", "100 %", "100 %", "56.0 %", "2.01 MHz"],
    ["Elliptic 0.1/40 dB, n = 5", "100 %", "97.4 %", "37.9 %", "1.91 MHz"],
], [2.0 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 1.65 * inch]))
story.append(P(
    "<b>Reading the results:</b> the nominal match of a Chebyshev or elliptic design depends on "
    "the two arms being almost exactly complementary, and random part errors break that first. "
    "The match therefore degrades much faster than the crossover frequency moves. Butterworth and "
    "Bessel are the most forgiving: a Bessel match starts lower but hardly changes with part errors. "
    "For the steeper responses, plan on ±2 % parts or better, or adjustable "
    "parts. Statistics from N trials carry sampling error: with 500 trials a yield is good to "
    "about ±2 %.", note))

story.append(P("<b>Component sensitivity.</b> When a run finishes, the <i>Component sensitivity</i> "
    "tab under the plot shows how much each part contributes to the spread, and "
    "<i>Display: Sensitivity</i> draws it as bar charts (Figure 8). Every trial records each part's "
    "deviation δ<sub>i</sub> and the results, so each result can be fitted to all the deviations "
    "at once by least squares (Section 6.11). Five results are analyzed:"))
story.append(table([
    ["Result", "Slope (per part)", "Share (per part)"],
    ["LPF −3 dB (S21), HPF −3 dB (S31)", "Normalized sensitivity in %/%: how many % the frequency "
     "moves for +1 % on the part. The slopes add up to about −1.",
     "The part's fraction of the variance of that frequency."],
    ["S21 at f<sub>c</sub>, S31 at f<sub>c</sub>", "dB per +1 % on the part.",
     "Fraction of the variance of that level."],
    ["S11 response", "The rms reflection, in dB, that +1 % on the part adds across the sweep "
     "(−45 dB means a 1 % error adds about 0.6 % reflection).",
     "Fraction of the mean square change of the complex S11 over the sweep."],
], [1.75 * inch, 2.6 * inch, 2.15 * inch]))
story.append(P(
    "The shares of each result add up to about the fit's R², shown under the table with the σ of each "
    "result. An R² close to 1 means the result is linear in the part errors at these "
    "tolerances, so the shares are exact; below 0.9 the program flags them as approximate. The "
    "largest share of each result is starred, and the three largest are listed at the end. At "
    "least the number of parts + 10 trials are needed, but a few hundred give stable shares (to "
    "about ±1 % with 500 trials)."))
story.append(P(
    "<b>Sensitivity charts.</b> Each result gets a panel with one bar per part on a light track, "
    "in the same order as the tolerance list. The bars are scaled to the largest part in the "
    "panel, which is drawn darker with its value in bold, and the value is printed at the right. "
    "<i>Effect (1σ)</i>, the default, is the spread a part causes on its own at its tolerance: "
    "|b<sub>i</sub>|·σ(δ<sub>i</sub>), in MHz for a −3 dB frequency or dB for a level. For S11 it "
    "is the rms change in S11 that the part causes, in dB. This is the most direct answer to "
    "“which part do I tighten”, because it includes the tolerance: halving a part's tolerance "
    "halves its effect. The effects add in root-sum-square to roughly the total σ shown above "
    "each panel. <i>Share of variance</i> shows the same as a fraction of the total, and "
    "<i>Slope per 1 %</i> shows the sensitivity without the tolerance, so it is the same at any "
    "tolerance. The charts can be saved with the toolbar's save button."))
story.append(fig("gui_mc_sens.png", W,
                 "Figure 8. Component sensitivity of the 5th-order 0.1 dB Chebyshev diplexer at ±5 % "
                 "on every part, 500 trials, showing the effect of each part. C1 and L4, the shunt "
                 "elements next to the common port, each move the crossover by about 1 MHz (1σ) of "
                 "the 1.86 MHz total, 53 % of its variance between them. L4, C3 and C4 most affect "
                 "S11. L3 and C5, at the outer ends, hardly matter."))
story.append(P(
    "<b>Why S11 is treated differently:</b> the worst S11 is a maximum over the sweep. It jumps "
    "from one ripple peak to another as the parts vary, and for a Butterworth design, whose "
    "nominal match is perfect, it gets worse for an error of either sign. A straight-line fit to "
    "it explains almost nothing (R² of 0.01 for a 3rd-order Butterworth). The complex S11 at each "
    "frequency, though, changes linearly with the part errors, so its fit has R² ≈ 0.99 and the "
    "shares show which parts disturb the match. Typically the parts next to the common port, and "
    "those that set both arms' cutoff, dominate both results; parts at the far ends of the "
    "ladders matter least. Tighten the tolerance of the top few first.", note))

story.append(P(
    "<b>Limit lines in Monte Carlo.</b> With limit lines defined (Section 3.8) and <i>Limit "
    "lines</i> ticked, every trial is tested against every shown line, exactly as the nominal "
    "design is on the Response and Group delay tabs: at the sweep points, with the trial's part "
    "values and component Q. Group delay is computed only when a delay line needs it. The "
    "statistics then gain a limit-line section: for each line, the worst margin of the nominal "
    "and its mean, σ, minimum and maximum over the trials (positive = inside the limit), and the "
    "line's own yield. Below them, the <b>mask yield</b> is the share of trials that pass every "
    "line, and, with a yield spec set, the share that pass the mask and the worst-S11 spec "
    "together. Response limit lines on S21, S31, S11 or S23 are drawn on the matching panel, and "
    "the mask yield appears above the plot (Figure 9)."))
story.append(fig("gui_mc_lim.png", W,
                 "Figure 9. Monte Carlo with the limit set of Figure 13 (its low-pass stopband line "
                 "relaxed by 4 dB), 500 trials at ±5 %. Every stopband and passband line passes in "
                 "every trial; the delay line fails in 2 trials, so the mask yield is 99.6 %. With "
                 "worst S11 ≤ −20 dB as well, the yield falls to 53 %."))
story.append(P(
    "The worst margin of each line is also a result for the component sensitivity. Choose "
    "<i>Limit-line margins</i> in the first <i>Sensitivity</i> box to see, for each line, how "
    "much each part moves its margin (Figure 10); the sensitivity table lists the slope (dB or "
    "ns per +1 % on the part; positive = more margin) and the share, line by line. This shows "
    "which parts to tighten, or trim, to pass a given mask. A margin that is set by the same "
    "point of the line in every trial fits a straight line well (R² close to 1); one whose worst "
    "point moves along a flat line, as for a passband limit, gives a lower R², and its shares "
    "are approximate."))
story.append(fig("gui_mc_lim_sens.png", 0.85 * W,
                 "Figure 10. Effect of each part on the worst margin of each limit line (same run). "
                 "C2, L2 and C1 set most of the low-pass stopband margin, C4, L5 and L4 the high-pass "
                 "stopband margin, and C1 the delay margin."))

story.append(P("3.7 Component Q (losses) and entered part values", h2))
story.append(P(
    "Real inductors and capacitors have losses. <b>Q  L / C</b> in the Design box sets the unloaded "
    "Q of every inductor and every capacitor; leave a box blank (or enter inf or 0) for ideal "
    "parts. To give one part a different Q, double-click its row in a component table and enter a "
    "number, <i>inf</i> for an ideal part, or nothing to return it to the global value. The Q "
    "column shows the value each part has, starred where it has its own setting, and "
    "<i>Clear Qs</i> removes all individual settings. Settings are kept by designator, so "
    "they survive a recalculation, and they apply with exact or E-series values alike."))
story.append(P(
    "Q is used <b>only in the analysis</b>. The synthesis, the component values, the g-values, "
    "the schematic and the standard-value rounding are exactly as for ideal parts; only the "
    "simulated response changes. Everything that analyses the circuit uses it: the Response, Group "
    "delay, Smith chart and Data tabs, the markers, the status figures, the Touchstone file, the "
    "SPICE netlist and LTspice schematic (as loss resistors, Section 5.2), and the Monte Carlo "
    "trials, where each varied part keeps its Q. With a finite Q set, the plot titles show it, and "
    "the status area replaces its design tip with the passband loss: S21 at f<sub>c</sub>/2 and S31 "
    "at 2 f<sub>c</sub>."))
story.append(P(
    "<b>Entering a part value.</b> The same double-click dialog takes a value for the part, to "
    "try a part you have on hand, a measured value, or a hand-tuned one. Type it with or without a "
    "prefix and unit: <i>1.25uH</i>, <i>1.25 µH</i>, <i>330pF</i>, <i>0.33nF</i>; a bare number "
    "is nH for an inductor and pF for a capacitor (below 0.001 it is taken as henries or farads). "
    "Leave it blank, or click <i>Design value</i>, to return to the designed value, which the "
    "dialog shows. An entered value replaces the designed one everywhere: the tables (blue, "
    "marked ✎), the schematic (marked <i>(set)</i>, with no tolerance), every analysis, the "
    "Monte Carlo and voltage / current windows, and every exported file. It is used "
    "<b>as entered</b>, never rounded: with E24, E48 or E96 selected, the other parts take their "
    "standard values and the entered part keeps its value, so its three E-series columns show "
    "the same value. The Touchstone file and <i>Copy parts list</i> note the entered values. "
    "<i>Clear values</i> returns every part to its designed value. Entered values are kept by "
    "designator, like the individual Qs, so they survive a recalculation; one whose designator "
    "no longer exists (after lowering the order, say) is ignored. In batch mode, "
    "PART_VALUES_SET does the same, e.g. {\"L1\": \"1.25uH\", \"C2\": \"330pF\"}."))
story.append(fig("gui_q.png", W,
                 "Figure 11. 5th-order 0.1 dB Chebyshev with inductor Q 80 and capacitor Q 500; L1 "
                 "has been set ideal individually (∞ *). The component values are unchanged; the "
                 "loss rounds the crossover and costs about 0.1 dB in each passband."))
story.append(P(
    "The loss model is constant Q, as in the companion RF filter designer: an inductor is "
    "jωL in series with R = ωL/Q, and a capacitor is jωC in parallel with G = ωC/Q, so Q does not "
    "change with frequency (Section 6.10). For the 5th-order 0.1 dB Chebyshev diplexer at 145 MHz "
    "with capacitor Q 500:"))
story.append(table([
    ["Inductor Q", "S21 at f<sub>c</sub>/2", "S21 / S31 at f<sub>c</sub>", "Worst S11",
     "Elliptic notch depth*"],
    ["ideal (and ideal C)", "−0.001 dB", "−3.01 / −3.01 dB", "−28.8 dB", "below −200 dB"],
    ["200", "−0.07 dB", "−3.26 / −3.27 dB", "−29.1 dB", "−62 / −77 dB"],
    ["100", "−0.12 dB", "−3.43 / −3.45 dB", "−29.2 dB", "−58 / −72 dB"],
    ["50", "−0.21 dB", "−3.77 / −3.81 dB", "−29.3 dB", "−53 / −67 dB"],
], [1.35 * inch, 1.1 * inch, 1.45 * inch, 1.0 * inch, 1.6 * inch]))
story.append(P(
    "* S21 at the two notches of the 5th-order 0.1/40 dB elliptic diplexer (196 and 290 MHz), with "
    "the same Q values. Loss is greatest near the crossover, where the arms store the most "
    "energy, and finite trap Q limits how deep an elliptic notch can go (Figure 12). The match "
    "barely changes, because the loss is shared between both arms.", small))
story.append(fig("fig_q.png", W,
                 "Figure 12. Effect of component Q. Left: S21 and S31 of the 5th-order 0.1 dB "
                 "Chebyshev diplexer. Right: the low-pass notches of a 5th-order 0.1/40 dB elliptic "
                 "diplexer fill in as the trap inductors' Q falls."))

story.append(P("3.8 Limit lines", h2))
story.append(P(
    "Limit lines draw a specification onto the Response or Group delay plot and test the design "
    "against it, as a go/no-go check. <b>Limit lines…</b> on either tab opens the editor "
    "(Figure 13). Each line has:"))
story.append(table([
    ["Property", "Meaning"],
    ["Name", "Shown on the plot and in the results."],
    ["Plot", "<i>Response (dB)</i> or <i>Group delay (ns)</i>: which plot it belongs to and "
     "which unit its levels are in."],
    ["Target", "The S-parameter it tests: S21, S31, S11, S23, S22 or S33 (S12, S13 and S32 are "
     "the same by reciprocity). It is tested whether or not that trace is shown."],
    ["Type", "<b>Max</b>: the trace must stay at or below the line (a stopband, return-loss or "
     "delay limit). <b>Min</b>: at or above it (a passband limit)."],
    ["Points", "Two or more (frequency in MHz, level). They are joined by straight lines in "
     "frequency order, and the line applies only between its first and last frequency. Two "
     "points at the same frequency make a vertical step, as in a stepped mask."],
    ["Color, Show", "Line color; a hidden line is neither drawn nor tested. Click a line's "
     "<i>Show</i> cell in the list to switch it quickly."],
], [1.2 * inch, 5.3 * inch]))
story.append(P(
    "In the editor, <i>Add</i> creates a line for the plot the editor was opened from (a "
    "stopband line from 1.5 f<sub>c</sub>, or a delay line), which you then edit. Select a line to "
    "change its properties; select a point to load it into the boxes, then <i>Update point</i>, "
    "or type new values and <i>Add point</i>. <i>Offset</i> with <i>Shift levels</i> moves every "
    "point of the line up or down, for example to add a guard band. <i>Duplicate</i> copies a "
    "line, a quick way to make the matching high-pass line. Every change redraws the plots at "
    "once."))
story.append(P(
    "<b>Showing and hiding all lines.</b> Two controls act on every line at once:"))
story += B([
    "<b>Show all</b> and <b>Hide all</b>, in the editor and on the ▾ menu, set every line's own "
    "<i>Show</i> setting. It is saved with the limit set, and it also decides which lines a "
    "Monte Carlo run tests. <i>Show all</i> also turns the <i>Limits</i> box back on.",
    "The <b>Limits</b> box beside <i>Limit lines…</i> on the Response and Group delay tabs (also "
    "<i>Draw limit lines on the plots</i> on the ▾ menu) is a master switch for the plots. "
    "Unticked, the plots show no limit lines, badges or failure marks, but each line keeps its "
    "own setting, so ticking it again restores exactly what was shown. It does not change the "
    "limit set or the Monte Carlo test, which has its own <i>Limit lines</i> box.",
])
story.append(fig("gui_lim_dialog.png", 0.62 * W,
                 "Figure 13. Limit-line editor with a stopband, passband and delay specification, "
                 "saved as the limit set spec_145MHz.json. The selected line has three points; the "
                 "results list each line's worst margin."))
story.append(P(
    "On the plot, each line is drawn with short ticks on its forbidden side: above a max line, "
    "below a min line. Every stretch of the target trace that breaks a line gets an amber glow, "
    "and the worst point of each failing line is marked × with its margin. A badge above the top "
    "right corner shows <b>PASS</b> or <b>FAIL</b> with the number of lines passed out of those "
    "tested on that plot (Figure 14). The editor's <i>Results</i> box lists every line with its "
    "worst margin (positive = inside the limit), the frequency where it occurs, and how many "
    "sweep points are over; <i>Copy results</i> puts it on the clipboard."))
story.append(fig("gui_lim_resp.png", W,
                 "Figure 14. The specification of Figure 13 on a 5th-order 0.1 dB Chebyshev "
                 "diplexer: the low-pass stopband line fails by 2.27 dB near 300 MHz, so the badge "
                 "reads FAIL 3/4. The delay line is on the Group delay tab."))
story.append(P(
    "Lines are tested at the sweep frequencies, on the analyzed response, so they follow the "
    "part values and component Q. A narrow violation between two sweep points can be missed: use "
    "enough points for the steepest part of the response. Limit lines are kept for the session; "
    "save them as a limit set to reuse the specification with other designs. The Monte Carlo "
    "analysis can test them in every trial for a mask yield (Section 3.6).", note))

story.append(P("<b>Saving and recalling limit sets.</b> All the limit lines together, with an "
    "optional description, form a <i>limit set</i>, stored as one JSON file. A set can be "
    "recalled in any later session, applied to any design, shared, or used in batch mode. The "
    "editor's top line shows the set's file name, with a star while it has unsaved changes. The "
    "same commands are on the small <b>▾</b> menu beside each <i>Limit lines…</i> button, so a "
    "set can be opened without opening the editor."))
story.append(table([
    ["Command", "What it does"],
    ["Open set…", "Replaces the current lines with those of a saved set. If the current lines have "
     "unsaved changes, it offers to save them first."],
    ["Add from…", "Adds a set's lines to the current ones, to combine, for example, a stopband "
     "set and a delay set."],
    ["Save / Save as…", "Save writes back to the set's own file; Save as… (and the first Save) asks "
     "for a file name. Incomplete lines (fewer than two points) are left out, after a warning."],
    ["Recent limit sets", "On the ▾ menu: the last six sets opened or saved, one click to reopen."],
    ["Load this set when the program starts", "The set opens automatically each time the program "
     "starts (also on the ▾ menu). Turning it on offers to save pending changes first."],
    ["Import CSV… / Export CSV…", "Under Points: reads a line's points from a CSV or text file, two "
     "numbers per row (MHz, level; commas, tabs, semicolons or spaces; header and comment rows are "
     "skipped), or writes them out. With no line selected, Import CSV… makes a new line named after "
     "the file. Useful for masks kept in a spreadsheet."],
    ["Draw limit lines on the plots", "On the ▾ menu: the same master switch as the Limits box."],
    ["Show all / Hide all limit lines", "On the ▾ menu and in the editor: sets every line's Show "
     "setting."],
    ["Clear all limit lines", "On the ▾ menu: removes every line, after a confirmation."],
], [1.85 * inch, 4.65 * inch]))
story.append(P(
    "When the program is closed with unsaved limit-line changes, it offers to save them. A set "
    "that contains an unusable line still opens: the other lines load, and a message lists what "
    "was skipped. Recent files, the folder last used and the start-up set are remembered in a "
    "small settings file, <font name='DVM'>.diplexer_designer.json</font> in your home folder; "
    "deleting it resets them. The file format is plain JSON and easy to write by hand:"))
story.append(KP(
    '{\n'
    '  "diplexer_limit_lines": 1,\n'
    '  "saved": "2026-10-20 09:15",\n'
    '  "description": "145 MHz diplexer, receive-band spec",\n'
    '  "lines": [\n'
    '    {"name": "LPF stopband", "plot": "response", "target": "S21",\n'
    '     "type": "max", "color": "#d00000", "show": true,\n'
    '     "points": [[220, -25], [300, -45], [400, -50]]},\n'
    '    {"name": "LPF delay", "plot": "gd", "target": "S21",\n'
    '     "type": "max", "color": "#d00000", "show": true,\n'
    '     "points": [[10, 6], [100, 6]]}\n'
    '  ]\n'
    '}', code))
story.append(P(
    "<font name='DVM'>plot</font> is <font name='DVM'>response</font> (levels in dB) or "
    "<font name='DVM'>gd</font> (ns); <font name='DVM'>color</font> and "
    "<font name='DVM'>show</font> may be left out. In batch mode, "
    "<font name='DVM'>LIMIT_LINES = \"spec_145MHz.json\"</font> uses a saved set directly."))

story.append(P("3.9 Band-pass / band-stop duplexers", h2))
story.append(P(
    "A duplexer here means the band-pass / band-stop pair: port 2 receives the band from "
    "f<sub>1</sub> to f<sub>2</sub>, port 3 everything below f<sub>1</sub> and above "
    "f<sub>2</sub>. (In radio, \"duplexer\" also names the transmit / receive filter pair of a "
    "repeater; that is two band-pass filters and is not what this tab designs.) The design is "
    "the low-pass / high-pass diplexer of the same response and order, transformed to the band "
    "(Section 6.12), so it keeps the diplexer's properties: S21 and S31 cross at −3.01 dB at both "
    "band edges, Butterworth designs are perfectly matched, and a Chebyshev design has exactly "
    "the common-port match of its low-pass / high-pass counterpart (−28.8 dB for 5th order, "
    "0.1 dB)."))
story += B([
    "<b>Select the BP / BS tab</b> and enter f<sub>1</sub> and f<sub>2</sub>. Each tab keeps "
    "its own sweep: switching tabs restores the sweep last used for that kind of design "
    "(40–200 MHz, 801 points the first time on the duplexer tab). Elliptic is not offered for "
    "duplexers.",
    "<b>Every element is an L-C pair</b> resonant at f<sub>0</sub>. Band-pass arm: series "
    "resonators (L and C in series) in the signal path and parallel tanks to ground. Band-stop "
    "arm: parallel tanks in the signal path and series resonators to ground. The tables list "
    "the L and the C of each pair on separate rows (series L / series C, shunt L / shunt C, tank "
    "L / tank C) with the prototype g-value of the pair.",
    "<b>Labels follow the design:</b> traces and tables read BPF / BSF instead of LPF / HPF, "
    "the dashed lines on the plots mark f<sub>1</sub> and f<sub>2</sub>, <i>M1 = f0</i> and "
    "<i>Go to f0</i> replace their crossover versions, and the status area gives S21 and S31 at "
    "both band edges. With component Q it reports the band-pass loss at f<sub>0</sub>.",
    "<b>Outputs</b>—Touchstone, SPICE netlist, LTspice and uSimmics schematics, schematic "
    "image, Monte Carlo and limit lines—all work as for a diplexer. File names start with "
    "<font name='DVM'>duplexer_</font> and carry the band, for example "
    "<font name='DVM'>duplexer_chebyshev_5_90-110MHz.s3p</font>.",
    "<b>Monte Carlo</b> reports the lower and upper −3 dB edges of both arms, the two S21 = S31 "
    "crossings and S21 / S31 at f<sub>1</sub> and f<sub>2</sub>; its sensitivity views are "
    "<i>Pass-band edges + S11</i> and <i>Stop-band edges + S11</i>.",
])
story.append(fig("gui_duplexer.png", W, "Figure 15. BP / BS duplexer tab: 5th-order 0.1 dB "
                 "Chebyshev, 90–110 MHz, 50 Ω. The component values agree with the Marki "
                 "Microwave and Tonne Software designs to all four printed digits (Section 6.12)."))
story.append(P(
    "<b>Tolerances matter much more</b> than in a low-pass / high-pass diplexer. Every resonator "
    "of a duplexer is tuned to f<sub>0</sub>, and a 1 % error in one part moves its resonance by "
    "0.5 %, which is a large fraction of a narrow band. The 20 % bandwidth design of Figure 15 "
    "keeps its band edges within ±0.6 % at ±1 % parts, but its worst S11 spreads from −28.8 dB "
    "to between −28 and −10 dB, and only about one trial in ten stays below −20 dB (Figure 16). "
    "The same 5th-order Chebyshev as a low-pass / high-pass diplexer passes in every trial at "
    "±1 % and ±2 %. Figure 29 shows how the yield grows with bandwidth: narrow duplexers need "
    "1 % (or tighter) parts and tuning, typically with trimmer capacitors on each resonator."))
story.append(fig("gui_dup_mc.png", W, "Figure 16. Monte Carlo of the duplexer of Figure 15 "
                 "with ±1 % parts: 500 trials, 11 % yield for worst S11 ≤ −20 dB."))

story.append(P("3.10 Separate low-pass and high-pass cutoffs", h2))
story.append(P(
    "Normally both arms are designed for one crossover frequency. Ticking <b>LP / HP (MHz)</b> on "
    "the LP / HP tab gives each arm its own cutoff instead: the low-pass arm is the "
    "prototype scaled to the LP frequency, and the high-pass arm the same prototype scaled to "
    "the HP frequency. The two boxes start at the current crossover; with both equal the design "
    "is exactly the ordinary one. The line under the boxes reports the <i>guard band</i> between "
    "the cutoffs (LP below HP) or the <i>overlap</i> (HP below LP)."))
story.append(fig("gui_split.png", W,
                 "Figure 17. 5th-order 0.1 dB Chebyshev with separate cutoffs, LP 140 MHz and HP "
                 "150 MHz. <i>M1 = fc</i> has put M1 and M2 on the two cutoffs. Each arm is only "
                 "1.68 dB down at its own cutoff, the arms cross at −3.18 dB near 144.9 MHz, and "
                 "the worst S11 has risen from −28.8 dB to −14.1 dB."))
story.append(P(
    "<b>The cost is the match.</b> The common port of a diplexer is matched because the two arms "
    "are complementary (Section 6.6), and that holds only when both are scaled to the same "
    "frequency. Separate cutoffs break it, and the match falls quickly with the spacing "
    "(Section 6.13). Each arm is also no longer 3 dB down at its own cutoff, since the other "
    "arm now loads the common port differently. For the design of Figure 17:"))
story.append(table([
    ["LP / HP cutoffs (MHz)", "Spacing", "Worst S11", "Where S21 = S31"],
    ["145 / 145", "—", "−28.8 dB", "−3.01 dB at 145.0 MHz"],
    ["142 / 148", "4 % guard band", "−18.8 dB", "−3.07 dB at 145.0 MHz"],
    ["140 / 150", "7 % guard band", "−14.1 dB", "−3.18 dB at 144.9 MHz"],
    ["150 / 140", "7 % overlap", "−16.2 dB", "−3.12 dB at 144.9 MHz"],
    ["135 / 155", "14 % guard band", "−7.8 dB", "−3.79 dB at 144.7 MHz"],
    ["130 / 160", "21 % guard band", "−4.6 dB", "−4.85 dB at 144.2 MHz"],
], [1.6 * inch, 1.4 * inch, 1.2 * inch, 2.3 * inch]))
story += B([
    "The status area gives S21 at the LP cutoff, S31 at the HP cutoff and the frequency and level "
    "where S21 = S31, with a reminder that the arms are no longer complementary.",
    "Dashed lines on the plots mark both cutoffs, and <i>M1 = fc</i> sets M1 on the LP cutoff and "
    "M2 on the HP cutoff. The Smith chart's highlighted point, <i>Go to fc</i> on the Data tab "
    "and the Monte Carlo levels at f<sub>c</sub> use the geometric mean √(f<sub>LP</sub> "
    "f<sub>HP</sub>).",
    "Titles, file names and the headers of every exported file carry both cutoffs, for example "
    "<font name='DVM'>diplexer_chebyshev_5_LP140_HP150MHz.s3p</font>.",
    "Use it for a small offset, for example to move one arm's edge away from a signal that must "
    "not leak into it, and check the match in the status area. For a wide guard band between "
    "two bands, a diplexer with one crossover and steeper arms (higher order, or elliptic "
    "notches placed in the gap) keeps the common port matched.",
])

story.append(P("3.11 Voltages and currents", h2))
story.append(P(
    "<b>Voltages &amp; currents…</b> under Calculate opens a window that shows the RF voltage "
    "across, and the current through, every inductor and capacitor, for a chosen drive power and "
    "port loading (Figure 18). It answers the questions that decide which parts can be used at a "
    "given power: what voltage each capacitor must withstand, what current each inductor must "
    "carry, and how much power each lossy part dissipates. It follows the design in the main "
    "window, including the part values (exact or E-series), component Q, duplexer or diplexer "
    "and separate cutoffs, and recalculates whenever the design changes. The method is the one "
    "of the companion RF filter designer (rev51), extended to three ports."))
story.append(fig("gui_vi.png", W,
                 "Figure 18. Voltages and currents of the 5th-order 0.1 dB Chebyshev diplexer with "
                 "100 W available at port 2 and Z0 at ports 1 and 3, over the full 10–400 MHz "
                 "sweep. Five parts are selected for the plot. The red rows are the parts with the "
                 "highest voltage (L2, 362 V peak) and current (C2, 6.6 A peak)."))
story.append(table([
    ["Control", "What it does"],
    ["Driven port", "Port 1 (common), port 2 or port 3. The driven port has a generator whose "
     "internal resistance is Z0, delivering the given <i>available</i> power (the power it would "
     "put into a matched load): peak EMF V<sub>g</sub> = √(8 P Z0), 63.25 V for 10 W into 50 Ω. "
     "The line under the power shows the EMF."],
    ["Power", "In W or dBm; switching the unit converts the number."],
    ["Port loads", "For each port that is not driven: <i>R0 (design)</i>, <i>R + jX</i> (any "
     "constant impedance), <i>Open</i>, <i>Short</i> or <i>Touchstone file</i>, whose S11 is "
     "turned into a load impedance at each frequency (an .s1p, or port 1 of a larger file with "
     "the other ports in their reference impedance). A file limits the analysis to its own "
     "frequency range."],
    ["Frequency ranges", "<i>Range 1</i> and <i>Range 2</i>, from / to in MHz, for example the "
     "operating bands below and above the crossover (Figure 19). The analysis sweeps from the "
     "low end of range 1 to the high end of range 2 (3.5–29 MHz for 3.5–7.3 and 14–29 MHz), "
     "with 401 points in each range and 201 between them. One range: that range only. Both "
     "blank: the whole main-window sweep. The ranges may lie outside the main sweep."],
    ["Entire sweep / Both ranges / Range 1 only / Range 2 only", "Which part of the sweep is "
     "active (the last three need two ranges). <i>Entire sweep</i>: all of it. <i>Both "
     "ranges</i>: only the two ranges; the region between them is still plotted, in gray on a "
     "gray background marked <i>inactive</i>. <i>Range 1 only</i>, <i>Range 2 only</i>: that "
     "range alone, its traces across the full width of the plot. Maxima are found, refined "
     "and marked only in the active region, and the table shows only the maxima and the "
     "clicked points there; the summary follows the choice."],
    ["Table", "For every part: type, value, peak and rms voltage and the frequency of the "
     "peak, peak and rms current and its frequency, and the loss in watts with its frequency "
     "(parts with finite Q only). Red rows mark the parts with the highest voltage or current. "
     "Each maximum is refined on a fine grid around its sweep point, so a narrow resonance "
     "between points is not missed."],
    ["Summary", "Below the table: the power into each loaded port and the largest voltage at "
     "every port, the input power at the driven port, and the total loss in the parts."],
    ["Plot", "|V| and |I| against frequency for the selected rows (all parts when none is "
     "selected), with a dot at each maximum; <i>Log frequency axis</i> is optional, and "
     "<i>Band zones</i> shades the bands of the band set on both panels, and <i>…</i> opens "
     "the band editor (Section 3.1; Figure 19)."],
    ["Markers", "M1–M6 above the plot, as on the Response tab. Each takes a frequency in MHz "
     "or a level on a part: <font name='DVM'>C4=100V</font> puts the marker where the peak "
     "voltage across C4 crosses 100 V, <font name='DVM'>L4=2.5A</font> where the peak current "
     "through L4 crosses 2.5 A (mV and mA allowed, '@' may replace '=', <font name='DVM'>:2</font> "
     "picks the second crossing). Each marker is a labeled dotted line on both panels with a "
     "dot on every plotted part, and a readout table under the strip gives the peak voltage "
     "and current of each plotted part at the exact marker frequency. A marker in the inactive "
     "region (or outside the range shown) gets its line only, and <i>inactive</i> in place of "
     "its values; a level marker is searched for only in the active region. <i>From main</i> copies the main window's marker "
     "frequencies; <i>Clear</i> removes them all. The readout is included in Copy table and "
     "the CSV file."],
    ["Dragging markers", "Point at a marker's dotted line (the cursor becomes a double arrow), "
     "press the left button and drag: the line, the dots on the plotted parts and the readout "
     "follow the mouse, and on release the marker's box holds the new frequency (rounded to "
     "1/5000 of the plotted span). The marker stays inside the plotted range; a level marker "
     "becomes a frequency marker. A press on a marker line drags it; a press anywhere else adds "
     "a clicked point."],
    ["Clicked points", "Click the plot (with zoom and pan off) to add a frequency point P1, "
     "P2 … (up to 20). Each is a labeled dashed brown line on both panels with a diamond on "
     "every plotted part, and adds a row under every part in the table with that part's peak "
     "and rms voltage and current and its loss at the point's frequency. These rows are "
     "flagged in yellow, marked ↳ in the Part column and <i>P1 (clicked)</i> in the Type "
     "column, with the point's frequency in the <i>at</i> columns, so they cannot be mistaken "
     "for the worst-case rows. A click in the gray inactive region adds no point. Points "
     "outside the active region are kept but hidden, and come back in a view that includes "
     "them (the summary counts the hidden ones). A right-click removes the nearest shown "
     "point; <i>Clear points</i> removes them all. The points are kept when the drive, loads "
     "or ranges change and are recalculated; the shown ones are included in Copy table and "
     "in the CSV "
     "file (a <i>point</i> section, one line per point and part)."],
    ["Copy table / Export CSV…", "The table shown, with its title, drive and summary, as "
     "tab-separated text on the clipboard; or a CSV file, which with two ranges holds all four "
     "views with a <i>range</i> column (sweep, both, 1, 2)."],
], [1.45 * inch, 5.05 * inch]))
story.append(P(
    "Values are CW steady state, peak = √2 × rms. Driving a port with Z0 at the other ports "
    "gives exactly the power division of the S-parameters: with 10 W into port 1, port 2 "
    "receives 10 |S21|² W. Some figures for 5th-order 0.1 dB Chebyshev designs:"))
story += B([
    "<b>Diplexer, 10 W into the common port</b>, Z0 elsewhere, 10–400 MHz: no part sees more "
    "than 66 V peak or 1.44 A peak, the highest near the crossover.",
    "<b>Transmitter on the low-pass port</b> (Figure 18): 100 W into port 2. Over 10–130 MHz, "
    "below the crossover, the worst part is L2 at 218 V peak and C1 carries 4.9 A peak. With the "
    "antenna port (port 1) <i>open</i>, the stress rises to 315 V on C3 and 5.5 A in L4, and the "
    "high-pass port receives up to 39 W instead of 11 W, because the power that cannot leave "
    "through port 1 is reflected into the other arm. The open-port case is worth checking for "
    "any transmitter application.",
    "<b>Duplexer, 90–110 MHz, 10 W into the common port</b>: the band-pass series resonators "
    "carry 372 V peak near the band edges and the first shunt tank 8.4 A peak, more than five "
    "times the low-pass / high-pass diplexer at the same power. A narrow band means high loaded "
    "Q, and the stored energy rises in proportion (Section 6.14).",
])
story.append(P(
    "<b>Operating bands instead of the crossover.</b> A diplexer is rarely driven at its "
    "crossover: a 10.5 MHz design, for example, serves a transmitter that works from 3.5 to "
    "7.3 MHz through the low-pass arm and from 14 to 29 MHz through the high-pass arm. The "
    "stress on every part peaks near the crossover, where both arms carry current and the "
    "resonant energy is highest, so a broadband analysis over-states what the parts see in "
    "service. Entering the two operating bands as Range 1 and Range 2 gives the worst case "
    "where the diplexer is actually used (Figure 19). For a 5th-order 0.1 dB Chebyshev "
    "diplexer at 10.5 MHz with 100 W into the common port and 50 Ω at the outputs:"))
story.append(table([
    ["Worst case", "1–40 MHz (broadband)", "3.5–7.3 and 14–29 MHz", "3.5–7.3 MHz only", "14–29 MHz only"],
    ["Highest voltage", "208 V (L1, C3)", "154 V (C4, at 14 MHz)", "139 V (L2, at 7.3 MHz)", "154 V (C4)"],
    ["Highest current", "4.57 A (C1, L4)", "3.23 A (L4, at 14 MHz)", "2.89 A (C1, at 7.3 MHz)", "3.23 A (L4)"],
    ["L1 (LPF series L)", "208 V, 2.75 A", "136 V, 2.25 A", "122 V, 2.25 A", "136 V, 1.30 A"],
    ["C1 (LPF shunt C)", "135 V, 4.57 A", "115 V, 2.89 A", "115 V, 2.89 A", "35 V, 1.70 A"],
], [1.35 * inch, 1.35 * inch, 1.45 * inch, 1.3 * inch, 1.05 * inch]))
story.append(P(
    "In the operating bands the largest voltage is a quarter lower and the largest current "
    "nearly 30 % lower than at the crossover, and each band's worst case sits at the band edge "
    "nearest the crossover (7.3 and 14 MHz). The per-range tables also show that the low-pass "
    "parts are hardly stressed in the high band, and the other way round. Leave a margin for "
    "anything that can put power near the crossover, such as a mistuned transmitter or a "
    "harmonic."))
story.append(fig("gui_vi_bands.png", W,
                 "Figure 19. Voltages and currents of a 10.5 MHz 5th-order 0.1 dB Chebyshev "
                 "diplexer with 100 W into the common port, over the operating bands 3.5–7.3 and "
                 "14–29 MHz in the <i>Both ranges</i> view. The sweep runs from 3.5 to 29 MHz; "
                 "the crossover region between the bands is plotted gray and is inactive, so the "
                 "table gives each part's worst case in either band, with the frequency. Markers "
                 "M1 and M2 sit on the band edges nearest the crossover, and M3 where C4 falls to "
                 "100 V (19.6 MHz). Points P1 and P2 were clicked on the plot at 5.3 and 21.5 "
                 "MHz: their values are the yellow rows under each part. <i>Band zones</i> is on "
                 "with the default set: the amber zones are the 80, 40, 20, 15 and 10 m bands."))
story.append(P(
    "<b>Choosing parts:</b> capacitor voltage ratings apply to the peak voltage, with margin; "
    "the current a capacitor carries also heats it through its ESR, so use the loss column with "
    "a realistic Q. Inductors carry the rms current, and the loss column shows the heat in each "
    "lossy part. These are ideal-circuit values: they do not include harmonics from the "
    "transmitter, mismatch beyond the loads entered, or the parasitic resonances of real parts.",
    note))

story.append(P("3.12 Band-pass / band-pass duplexers", h2))
story.append(P(
    "The <b>BP / BP</b> tab designs the other common kind of duplexer: two band-pass filters "
    "from a common port, each passing its own band, for example a transmit and a receive band, "
    "or an FM-broadcast / airband splitter as in Figure 20. Unlike the complementary designs "
    "above, the two bands are separated by a gap, and each arm is specified on its own:"))
story += B([
    "<b>Band (MHz)</b>: the lower and upper edge of each arm's band; port 2 gets the first, "
    "port 3 the second, in either order of frequency. The bands may not overlap. The line under "
    "the inputs shows each band's center and the gap.",
    "<b>Response, Order, Ripple</b>: per arm. Butterworth, Chebyshev, Bessel or Gaussian, "
    "orders 1–12 (Chebyshev odd orders only, Bessel and Gaussian up to 8). The two arms can "
    "differ, for example a 7th-order Chebyshev transmit arm with a 3rd-order receive arm.",
    "<b>Band edges at</b> (the Design box): <i>Ripple edge</i>, the default on this tab, makes "
    "each band a Chebyshev arm's equal-ripple pass band, which is how duplexer bands are "
    "normally specified; <i>3 dB point</i> puts the 3 dB points on the band edges. Butterworth, "
    "Bessel and Gaussian arms are always 3 dB down at their band edges, so their S11 reaches "
    "−3 dB at the edges whichever is chosen.",
    "<b>Junction compensation</b> (on by default) retunes the first resonator of each arm for "
    "the loading of the other arm (Section 6.15). The status area says how far the parts moved.",
])
story.append(fig("gui_bpbp.png", W,
                 "Figure 20. BP / BP tab: 5th-order 0.1 dB Chebyshev arms for 88–108 MHz (port 2) "
                 "and 118–137 MHz (port 3), ripple edges on the band edges, with junction "
                 "compensation. In each band the loss is below 0.17 dB and S11 below −14.2 dB; "
                 "the other port is at least 39 dB down."))
story.append(P(
    "Each arm is a <b>doubly-terminated</b> band-pass filter: a series resonator at the common "
    "port, then shunt tanks and series resonators alternately, every pair resonant at its band "
    "center (except the compensated first pair). The status area reports, for each band, the "
    "lowest S21 or S31 in the band, the worst S11 in the band and the highest level reaching "
    "the other port (isolation). The plots, markers, limit lines, voltages and currents, "
    "schematic and all exports work as for the other designs; dashed lines mark the four band "
    "edges, and the traces are labeled BPF1 and BPF2. File names start with "
    "<font name='DVM'>bpbp_</font> and carry both arms, for example "
    "<font name='DVM'>bpbp_chebyshev5_88-108_chebyshev5_118-137MHz.s3p</font>."))
story.append(P(
    "<b>Monte Carlo</b> reports the lower and upper −3 dB edges of both arms, the frequency "
    "where S21 = S31 between the bands, S21 at the band-1 edges and S31 at the band-2 edges. "
    "The worst S11, its yield and its sensitivity are taken <i>inside the two bands</i> only, "
    "since outside them a duplexer reflects by design. The sensitivity views are <i>Band 1 "
    "edges + S11</i> and <i>Band 2 edges + S11</i>. Like the BP / BS duplexer, a BP / BP "
    "duplexer is sensitive to part errors: for Figure 20 at ±1 % parts the worst S11 in the "
    "bands spreads from −14.2 dB to between −13.5 and −5.1 dB (mean −10.1 dB), and 59 % of "
    "trials stay below −10 dB; at ±2 % only 3 % do. The −3 dB edges move by σ ≈ 0.2 MHz at "
    "±1 %."))
story.append(P(
    "<b>Choosing the gap:</b> the closer the bands, the more each arm loads the other. Without "
    "compensation the match of Figure 20 is only −9 dB, and with a 2 MHz gap −2.7 dB; "
    "compensation recovers −14.2 dB and −10.6 dB (Figure 30). For bands that touch or "
    "overlap, use the LP / HP or BP / BS designs, whose arms are complementary and match at "
    "the crossover. For widely separated bands (144–148 / 430–440 MHz, say) the arms hardly "
    "interact, and the match is the arms' own (−16.4 dB for 0.1 dB ripple) even without "
    "compensation.", note))

story.append(P("3.13 Saving and opening configurations", h2))
story.append(P(
    "The whole set-up of the program can be saved to a configuration file and restored from it "
    "later: to archive a project, to come back to it, or to give other users a preset to start "
    "from. The <b>File</b> menu has <i>New configuration</i>, <i>Open configuration…</i> "
    "(Ctrl+O), <i>Recent configurations</i>, <i>Save configuration</i> (Ctrl+S) and <i>Save "
    "configuration as…</i> (Ctrl+Shift+S). The window title shows the file in use. "
    "<i>Save configuration</i> is grayed out until a configuration file is in use: after "
    "<i>Save configuration as…</i>, <i>Open configuration…</i> or a recent configuration "
    "(and again after <i>New configuration</i>), so the file name and folder are always "
    "chosen knowingly. Until then Ctrl+S opens the <i>Save configuration as…</i> dialog."))
story.append(table([
    ["Saved", "What"],
    ["Design", "The design-type tab and the inputs of all three tabs (crossover or separate "
     "LP / HP cutoffs, BP / BS band, both BP / BP arms and junction compensation), response, "
     "ripple / stop, impedance, order, and each tab's own sweep and band-edge setting"],
    ["Parts", "Part values (Exact or E-series), the global inductor and capacitor Q, every "
     "individual Q and every entered part value"],
    ["Plots", "Traces, plot floor, exact overlay, band zones on / off, limit lines on / off, "
     "group delay scale, Data tab format, level-marker settings, markers M1–M6 and the output "
     "tab shown"],
    ["Limit lines", "The limit lines themselves, with their description, in the file"],
    ["Band zones", "The band set in use, in the file"],
    ["Monte Carlo", "Iterations, seed, distribution, nominal series, common and individual "
     "tolerances, yield spec, panels, display, band zones, limit-line test and sensitivity "
     "choices"],
    ["Voltages and currents", "Drive port, power, the load on each port, both ranges, the view, "
     "log axis, band zones, markers M1–M6 and the clicked points. A Touchstone load file is "
     "copied into the configuration (up to 20 MB), so the file works on another computer"],
    ["Exports", "The Touchstone and SPICE format choices"],
], [1.35 * inch, 5.15 * inch]))
story.append(P(
    "Results are not saved: the S-parameters, the worst-case tables and the Monte Carlo trials "
    "are recalculated when a configuration is opened, and come out the same (Monte Carlo "
    "trials too, when a seed is set). The file is plain JSON text (extension "
    "<font name='DVM'>.dpx.json</font>) and holds data only: opening one never runs anything "
    "from it, and every value goes through the same checks as one typed in."))
story.append(P(
    "<b>Opening.</b> The settings are put in place in the same order a user would set them, "
    "then the design is recalculated once. Anything missing from the file keeps its start-up "
    "value, anything this version does not know is ignored, and a value that is not valid is "
    "skipped; a list of such notes is shown after opening (also when a file was written by a "
    "newer version). An open Monte Carlo or voltage / current window is closed and opened "
    "again with the restored settings; a closed one stays closed and shows them when opened. "
    "The Monte Carlo nominal series is the one saved, the next time the window opens; after "
    "that it starts at Exact again as usual."))
story.append(P(
    "<b>Touchstone load files brought by a configuration.</b> If a port-load file is no longer "
    "where it was when the configuration was saved (on another user's computer, say), or has "
    "changed since, the copy inside the configuration is written out under its own name and "
    "used, and the notes after opening say where. By default it goes to the folder that holds "
    "<font name='DVM'>diplexer.py</font>; <b>File › Folder for extracted files…</b> chooses "
    "another folder (Browse…, or type it; <i>Program folder</i> returns to the default), which "
    "is kept as a preference. A file of the same name holding the same data is reused rather "
    "than written again; one holding different data is left alone and the copy gets a "
    "numbered name (<font name='DVM'>load_1.s1p</font>). If the folder cannot be written, the "
    "copy goes to <font name='DVM'>diplexer_designer_files</font> in your home folder."))
story.append(P(
    "<b>The configuration's own limit lines and band set.</b> A configuration brings its limit "
    "lines and band set with it and uses them while it is open; your saved start-up limit set "
    "and default band set (Sections 3.1 and 3.8) are not changed by opening one. These "
    "personal preferences, with the recent-file lists and the folder for extracted files, stay in the settings file "
    "<font name='DVM'>.diplexer_designer.json</font> in your home folder, separate from any "
    "configuration."))
story.append(P(
    "<b>Unsaved changes.</b> While a configuration file is in use, the program compares the "
    "settings with the file before it opens another configuration, starts a new one or closes, "
    "and offers to save when they differ. <i>New configuration</i> returns every setting to its "
    "start-up value."))

# ------------------------------------------------------------------ 4 batch
story.append(P("4. Batch mode and scripting", h1))
story.append(P(
    "<font name='DVM'>python diplexer.py --cli</font> runs without a window. It uses the settings in "
    "the USER CONFIGURATION PANEL inside <font name='DVM'>run_cli()</font> at the end of the file:"))
story.append(KP(
    'RESPONSE = "chebyshev"    # "butterworth", "chebyshev", "bessel", "gaussian", "elliptic"\n'
    'PASSBAND_RIPPLE = 0.5     # Chebyshev and elliptic only\n'
    'STOPBAND_DB = 40.0        # Elliptic only: minimum stopband attenuation\n'
    'CROSSOVER = "3db"         # Chebyshev: "3db" or "ripple_edge"\n'
    'DESIGN = "diplexer"       # "diplexer" (LP / HP), "duplexer" (BP / BS) or "bpbp"\n'
    'FC_MHZ = 145.0            # Diplexer: crossover frequency (MHz)\n'
    'FC_LP_MHZ = None          # Diplexer, separate cutoffs: low-pass arm (MHz) ...\n'
    'FC_HP_MHZ = None          # ... and high-pass arm; both set = FC_MHZ not used\n'
    'F1_MHZ = 90.0             # Duplexer: lower band edge (MHz)\n'
    'F2_MHZ = 110.0            # Duplexer: upper band edge (MHz)\n'
    'BAND1_MHZ = (88.0, 108.0) # DESIGN = "bpbp": port 2 band (MHz) ...\n'
    'BAND2_MHZ = (118.0, 137.0)    # ... and port 3 band\n'
    'ARM_SPECS = [(5, "chebyshev", 0.1), (5, "chebyshev", 0.1)]  # (order, type, ripple)\n'
    'JUNCTION_COMPENSATION = True  # retune the first resonator of each arm\n'
    'SWEEP_MHZ = None          # (start, stop); None = 10-400 MHz, or 0.4-2 f0 (duplexer)\n'
    'R0_OHMS = 50.0            # System impedance (ohms)\n'
    'ORDER = 3                 # Filter order\n'
    'OUTPUT_FILENAME = None    # None = "<DESIGN>_response_output.s3p"\n'
    'TOUCHSTONE_FORMAT = "MA"  # Touchstone data: "MA", "RI" or "DB"\n'
    'SPICE_FORMAT = "cir"      # "cir", "asc", "sch" (uSimmics), "both" (cir+asc) or "all"\n'
    'HAM_BANDS_SHOWN = False   # band zones on the response, MC and V / I plots\n'
    'BAND_ZONES = None         # None = US amateur bands; a band-set file (.json from\n'
    '                          #   the GUI, or .csv / .txt "name, start, stop") or a\n'
    '                          #   list, e.g. [("40m", 7.0, 7.2), ("Sat", 435, 438)]\n'
    'MARKERS = []              # Up to 6, e.g. [145, "S21=-20"] (also on the MC plot)\n'
    'LIMIT_LINES = []          # spec limits, or the path of a saved .json file, e.g.\n'
    '    # [{"name": "LPF stop", "target": "S21", "type": "max",\n'
    '    #   "points": [(200, -20), (400, -45)]},\n'
    '    #  {"name": "GD", "plot": "gd", "target": "S21", "type": "max",\n'
    '    #   "points": [(10, 6), (100, 6)]}]\n'
    'GROUP_DELAY = ["S21", "S31"]  # delay plot traces (S21 S31 S23 S11 S22 S33); [] = off\n'
    'Q_INDUCTOR = None         # analysis only (None = ideal), e.g. 100\n'
    'Q_CAPACITOR = None        # constant-Q model; part values unchanged\n'
    'Q_PARTS = {}              # per part, e.g. {"L1": 150, "C2": float("inf")}\n'
    'PART_VALUES_SET = {}      # values entered by hand, used as entered (never\n'
    '                          #   rounded), e.g. {"L1": "1.25uH", "C2": "330pF"}\n'
    'PART_VALUES = "exact"     # All outputs: "exact", "E24", "E48" or "E96"\n'
    'MC_ITERATIONS = 0         # Monte Carlo trials (0 = off, up to 5000)\n'
    'MC_TOLERANCE_PCT = None   # ± % of every part; None follows PART_VALUES\n'
    '                          #   (E24 5, E48 2, E96 1, exact 5)\n'
    'MC_TOLERANCES = {}        # per part, e.g. {"L1": 2, "C1": 1}\n'
    'MC_DISTRIBUTION = "uniform"   # or "gaussian" (tolerance = 3 sigma)\n'
    'MC_SEED = None            # a whole number makes the run repeatable\n'
    'MC_S11_SPEC_DB = -20.0    # yield limit on the worst S11 (None = off)\n'
    'MC_SENS_RESULTS = "main"  # sensitivity chart: "main", "fc", "all" or "limits"\n'
    'MC_SENS_VALUE = "effect"  # bars: "effect" (1 sigma), "share" or "slope"\n'
    'VI_DRIVE_PORT = 0         # voltages and currents: driven port 1, 2 or 3 (0 = off)\n'
    'VI_POWER_W = 10.0         # available drive power (W)\n'
    'VI_RANGES_MHZ = []        # e.g. [(3.5, 7.3), (14, 29)]: sweep 3.5-29, middle gray;\n'
    '                          #   [] = the whole sweep\n'
    'VI_MARKERS = []           # V / I plot markers, e.g. [7.3, 14, "C4=100V"]\n'
    'VI_LOADS = {}             # other ports: "R0", "open", "short", ohms, "25+30j" or a\n'
    '                          # Touchstone file, e.g. {1: "R0", 3: "open"}', code))
story.append(P(
    "It prints the component values and writes the Touchstone file, "
    "<font name='DVM'>diplexer_schematic.png</font>, <font name='DVM'>diplexer_smith.png</font> and "
    "<font name='DVM'>diplexer.cir</font> and/or <font name='DVM'>diplexer.asc</font> (as set by "
    "SPICE_FORMAT) to the current folder. If MARKERS lists any frequencies "
    "or levels, it also prints a marker table and marks them on the Smith chart. It prints the "
    "group delay of all six S-parameters at the crossover (and at each marker), and saves the "
    "traces in GROUP_DELAY as <font name='DVM'>diplexer_group_delay.png</font>. It also saves "
    "<font name='DVM'>diplexer_response.png</font> (S21, S31 and S11). With LIMIT_LINES set, both "
    "plots carry the limit lines, and it prints the overall PASS / FAIL and each line's result. If MC_ITERATIONS "
    "is set, it runs a Monte Carlo analysis (testing LIMIT_LINES in every trial, if set), "
    "prints the statistics, mask yield and component-sensitivity tables, and saves <font name='DVM'>diplexer_monte_carlo.png</font> and "
    "<font name='DVM'>diplexer_mc_sensitivity.png</font>. In Spyder, pass "
    "<font name='DVM'>--cli</font> under Run → Configuration per file → Command line options."))
story.append(P(
    "With <font name='DVM'>DESIGN = \"duplexer\"</font> it designs the band-pass / band-stop "
    "duplexer from F1_MHZ to F2_MHZ instead (FC_MHZ is then ignored), and every output file "
    "name starts with <font name='DVM'>duplexer</font> instead of "
    "<font name='DVM'>diplexer</font>: <font name='DVM'>duplexer_response_output.s3p</font>, "
    "<font name='DVM'>duplexer.cir</font>, <font name='DVM'>duplexer_monte_carlo.png</font> and so "
    "on. The group delay is printed at f<sub>0</sub>, and MC_SENS_RESULTS \"main\" and \"fc\" select "
    "the pass-band and stop-band edges."))
story.append(P(
    "With <font name='DVM'>DESIGN = \"bpbp\"</font> it designs the band-pass / band-pass "
    "duplexer from BAND1_MHZ, BAND2_MHZ and ARM_SPECS (ORDER, RESPONSE and PASSBAND_RIPPLE are "
    "then not used); set <font name='DVM'>CROSSOVER = \"ripple_edge\"</font> to make the bands "
    "the Chebyshev pass bands, as on the GUI tab. The output files start with "
    "<font name='DVM'>bpbp</font>, and the default sweep runs from 0.6 times the lowest band edge "
    "to 1.4 times the highest."))
story.append(P(
    "With FC_LP_MHZ and FC_HP_MHZ both set, the diplexer has separate cutoffs (Section 3.10). "
    "With VI_DRIVE_PORT set, it prints the voltage and current table for that drive and the "
    "loads in VI_LOADS (a port left out has Z0), with the summary of each port, and saves "
    "<font name='DVM'>diplexer_VI_port1.csv</font> (or the driven port's number) and a plot "
    "of all parts, <font name='DVM'>diplexer_VI_port1.png</font>. The worst case is taken over "
    "the analysis sweep, or over the one or two ranges in VI_RANGES_MHZ. With two ranges it "
    "sweeps from the low end of range 1 to the high end of range 2 and prints the table for "
    "both ranges (the region between them inactive, plotted gray), the entire sweep and each "
    "range; the CSV file holds all four. "
    "VI_MARKERS puts markers on the plot and prints each part's voltage and current at them."))
story.append(P("The functions can also be called from your own scripts:", body))
story.append(table([
    ["Function", "Purpose"],
    ["get_prototype_g_values(order, type, ripple, crossover, stopband_db)", "Singly-terminated prototype g-values, listed from the source end. crossover is \"3db\" (default) or \"ripple_edge\". For elliptic, shunt positions hold (gL, gC) trap pairs."],
    ["elliptic_prototype(order, ripple, stopband_db, crossover)", "Elliptic ladder and its normalized notch frequencies (Section 6.9)."],
    ["calculate_diplexer_elements(fc_hz, r0, order, type, ripple, crossover, stopband_db, fc_hp_hz=None)", "Returns (lpf, hpf), each a list of (element type, value in H or F). A trap is ('shunt_LC', (L, C)). With fc_hp_hz, fc_hz is the low-pass cutoff and fc_hp_hz the high-pass cutoff (Section 3.10); the export functions then take fc_mhz = (f_lp, f_hp)."],
    ["calculate_duplexer_elements(f1_hz, f2_hz, r0, order, type, ripple, crossover)", "Returns (bpf, bsf) for a band-pass / band-stop duplexer (Section 6.12). Each element is an L-C pair: ('series_LC', (L, C)) series resonator, ('shunt_LCp', (L, C)) tank to ground, ('series_LCp', (L, C)) tank in the path, ('shunt_LC', (L, C)) series resonator to ground. design_elements(kind, …) calls either function."],
    ["calculate_bpbp_elements(band1_hz, band2_hz, r0, spec1, spec2, crossover, compensate)", "Returns (arm 2, arm 3) of a band-pass / band-pass duplexer; spec = (order, type, ripple) per arm. doubly_terminated_g_values() gives the doubly-terminated prototype, bandpass_arm() the band-pass ladder and bpbp_compensate() the junction compensation (Section 6.15)."],
    ["compute_full_3port_s_matrix(lpf, hpf, f_hz, r0)", "3×3 complex S-matrix at one frequency."],
    ["sweep_s_params(lpf, hpf, freqs_hz, r0, derivative=False)", "S-matrices for a whole sweep in one batched solve (Section 6.10); with derivative=True also the exact dS/dω."],
    ["sweep_group_delay(lpf, hpf, freqs_hz, r0)", "Returns (S, τ): τ[k, i, j] is the group delay of S<sub>ij</sub> in seconds (NaN where S<sub>ij</sub> = 0). marker_group_delays() gives τ in ns at exact marker frequencies; save_group_delay_plot() saves the plot."],
    ["MonteCarloRun(lpf, hpf, r0, freqs_mhz, tolerances_pct, dist, seed, fc_mhz, …, band=None)", "A Monte Carlo run: run(n) adds trials and statistics(spec) returns the table; mc_draw(fig, run, …) plots it. band=(f1, f2) in MHz for a duplexer."],
    ["mc_sensitivity(run)", "Slopes, shares and R² of each part for the S21, S31 and S11 results; mc_sensitivity_text() and mc_draw_sensitivity(fig, …) present them."],
    ["export_touchstone(…, data_format=\"MA\")", "Writes the .s3p file and prints the design. data_format is \"MA\", \"RI\" or \"DB\"."],
    ["export_spice_netlist(filename, lpf, hpf, r0, fc_mhz, …)", "Writes the SPICE netlist. All four export functions take band=(f1, f2) in MHz for a duplexer (fc_mhz = f0)."],
    ["export_usimmics_sch(filename, lpf, hpf, r0, fc_mhz, …)", "Writes the uSimmics / QucsStudio schematic; build_usimmics_diplexer() returns it as a UsimSchematic object (to_string(), save())."],
    ["export_ltspice_asc(filename, lpf, hpf, r0, fc_mhz, …)", "Writes the LTspice schematic; build_diplexer_asc() returns its text and the netlist it draws."],
    ["resolve_marker_specs([\"145\", \"S21=-20\", …], lpf, hpf, r0, freqs_mhz)", "Turns marker entries (frequencies or levels) into frequencies; level_crossings() finds every crossing of one level."],
    ["apply_component_q(lpf, hpf, q_inductor, q_capacitor, overrides)", "Returns element lists whose values carry a Q for the analysis (QValue, a float with a .q attribute); every analysis and export function then includes the losses. The values themselves are unchanged."],
    ["element_vi(lpf, hpf, freqs_hz, r0, drive_port, p_avail_w, loads)", "Peak voltage and current phasors of every part (by designator), with the port voltages, currents and powers, for one port driven at the available power p_avail_w and loads = {port: Z array} (np.inf = open). vi_summary() gives the worst case of each part with refined maxima; vi_ranges() the worst case over several separate ranges (vi_range_grid() makes each range's frequencies); resolve_vi_markers() and draw_vi_markers() handle the plot markers; TouchstoneLoad(path) is a load from a Touchstone file."],
    ["marker_s_params(lpf, hpf, r0, [f_mhz, …])", "S-matrices at exact marker frequencies, for readouts and save_smith_chart(…, markers=…)."],
    ["save_schematic(filename, lpf, hpf, r0, title, series=…)", "Saves the schematic image. series is \"exact\", \"E24\", \"E48\" or \"E96\"; export_spice_netlist and export_touchstone take the same option."],
    ["nearest_standard(value, series) / standardize_elements(els, series)", "Rounds one value, or a whole element list, to E24, E48 or E96."],
    ["save_smith_chart(filename, f_mhz, s, r0, fc_mhz, …)", "Saves a Smith chart image."],
    ["check_limits(lines, f_mhz, s, gd_ns)", "Tests limit lines (dicts as in Section 3.8; normalize_limit_line() validates one) and returns each line with its result: passed, margin, f_worst, n_fail. draw_limit_lines() draws them; save_response_plot() saves a response plot with them."],
    ["save_limit_lines(file, lines, description) / load_limit_lines(file, strict, with_info)", "Write and read a limit set (JSON). strict=False skips unusable lines; with_info=True also returns the description and what was skipped. import_limit_points_csv() / export_limit_points_csv() read and write one line's points."],
], [3.0 * inch, 3.5 * inch]))
story.append(KP(
    "import diplexer as dp\n"
    "lpf, hpf = dp.calculate_diplexer_elements(145e6, 50, 5, 'butterworth', 0)\n"
    "s = dp.compute_full_3port_s_matrix(lpf, hpf, 100e6, 50)\n"
    "print(abs(s[1, 0]))     # |S21| at 100 MHz", code))

# ------------------------------------------------------------------ 5 files
story.append(P("5. Output file formats", h1))
story.append(P("5.1 Touchstone (.s3p)", h2))
story.append(P(
    "The option line gives the frequency unit (MHz), the parameter type (S), the data format and "
    "the reference impedance Z0, for example <font name='DVM'># MHz S MA R 50</font>. Three data "
    "formats are available; all describe the same S-parameters:"))
story.append(table([
    ["Format", "Each S-parameter written as", "Typical use"],
    ["MA (default)", "Magnitude (linear) and angle in degrees", "Most simulators; the classic default"],
    ["RI", "Real part and imaginary part", "Exact arithmetic in other tools; no angle wrapping"],
    ["DB", "Magnitude in dB (20 log<sub>10</sub>|S|) and angle in degrees", "Reading the file by eye; "
     "comparing against network-analyzer exports"],
], [1.1 * inch, 2.75 * inch, 2.65 * inch]))
story.append(P(
    "Magnitudes and real/imaginary parts are written in scientific notation to nine significant "
    "digits, so deep stopband values (−200 dB and below at an elliptic notch) are kept rather than "
    "rounded to zero. dB values have six decimals and angles four. "
    "Each frequency is written as three "
    "lines holding rows 1, 2 and 3 of the S-matrix. The port map is recorded in the header "
    "comments: Port 1 = common, Port 2 = low-pass output, Port 3 = high-pass output. A header "
    "line also records whether exact, E24, E48 or E96 part values were used, and another the "
    "component Q. The file "
    "imports directly into Qucs, LTspice (as an S-parameter block), AWR, ADS, Sonnet and similar tools."))
story.append(P("5.2 SPICE netlist (.cir)", h2))
story.append(P(
    "The netlist holds a <font name='DVM'>.SUBCKT DIPLEXER P1 P2 P3</font> containing the L and C "
    "elements, followed by a test bench:"))
story.append(KP(
    "VSRC SRC 0 AC 2          ; 2 V source ...\n"
    "RSRC SRC P1 50           ; ... behind Z0, so the incident wave is 1 V\n"
    "XDIP P1 P2 P3 DIPLEXER\n"
    "RL2  P2 0 50\n"
    "RL3  P3 0 50\n"
    ".AC LIN 401 10meg 400meg", code))
story.append(P(
    "Elliptic traps are written as an inductor and a capacitor in series through an internal node, "
    "with the notch frequency as a comment. In an elliptic high-pass arm, the nodes between series "
    "capacitors have no DC path to ground, which makes SPICE report a singular matrix; the netlist "
    "adds a 1 GΩ resistor (<font name='DVM'>RDC</font>) from each such node to ground, which has no "
    "effect at RF."))
story.append(P(
    "With a component Q set, each lossy part gets a loss resistor named <font name='DVM'>RQ</font> "
    "plus its designator: an inductor has R = 2πf·L/Q in series (through an internal node "
    "<font name='DVM'>L1_R</font>), and a capacitor R = Q/(2πf·C) in parallel, with the Q as a "
    "comment. SPICE resistors are fixed, so they are sized at the crossover frequency; the "
    "header says so. The netlist then matches the program exactly at f<sub>c</sub> (to "
    "1 × 10<super>−6</super>) and closely elsewhere: within about 0.3 dB of passband loss for Q = "
    "60, less for higher Q."))
story.append(P(
    "With a 2 V source behind Z0, the incident wave at Port 1 is exactly 1 V. The node voltages "
    "therefore read directly as S-parameters: <b>V(P2) = S21</b>, <b>V(P3) = S31</b> and "
    "<b>V(P1) − 1 = S11</b>. In LTspice, plot V(P2) and V(P3) and they appear in dB. Values use "
    "SPICE suffixes; note that megahertz is written <font name='DVM'>meg</font>, because in SPICE "
    "<font name='DVM'>M</font> means milli."))

story.append(P("5.3 LTspice schematic (.asc)", h2))
story.append(P(
    "Choosing <b>asc</b> beside <i>Save SPICE file…</i> writes a fully wired LTspice schematic "
    "that opens and simulates as it is. It uses the same drawing method as the companion script "
    "<font name='DVM'>ladder_asc.py</font>: every element type has a fixed template built from the "
    "pin positions of LTspice's own symbols (res, ind, cap, voltage), on LTspice's 16-unit grid, so "
    "the wiring is correct by construction. Series parts sit on a horizontal rail with their name "
    "above and value below. Shunt parts drop to their own ground flag, and an elliptic trap is "
    "drawn as its inductor above its capacitor. A part with finite Q carries it in its SpiceLine: "
    "<font name='DVM'>Rser</font> for an inductor and <font name='DVM'>Rpar</font> for a "
    "capacitor, sized at the crossover as in the netlist, with a note on the sheet."))
story.append(P(
    "A diplexer has two arms, so the schematic has two rails. The low-pass arm runs along the top "
    "rail and the high-pass arm along a second rail below it, joined to the common port by a "
    "vertical wire. The test bench is the same as the netlist's: VSRC (AC 2) behind RS drives the "
    "common port, and RL2 and RL3 load the outputs. The nets are named "
    "<font name='DVM'>common</font>, <font name='DVM'>lpf_out</font> and "
    "<font name='DVM'>hpf_out</font>, so <b>V(lpf_out) = S21</b>, <b>V(hpf_out) = S31</b> and "
    "<b>V(common) − 1 = S11</b>. Part names (L1, C1, …) match the program's schematic, tables "
    "and netlist, and the part values follow the <i>Part values</i> setting. An "
    "<font name='DVM'>.ac</font> directive covers the GUI's sweep, and comment lines record the "
    "design."))
story.append(P(
    "In an elliptic high-pass arm, the nodes between series capacitors have no DC path to ground. "
    "The netlist adds RDC resistors for this; the schematic instead gives those capacitors "
    "<font name='DVM'>Rpar=1G</font> in their SpiceLine (LTspice's built-in parallel resistance, "
    "not drawn on the sheet), and a comment on the schematic lists which capacitors carry it."))
story.append(fig("fig_asc.png", 0.85 * W,
                 "Figure 21. Layout of a generated .asc file for a 5th-order elliptic diplexer with E48 "
                 "parts, drawn from the file's own coordinates (a preview, not an LTspice "
                 "screenshot). Each trap is drawn as L over C."))

story.append(P("5.4 uSimmics schematic (.sch)", h2))
story.append(P(
    "Choosing <b>sch</b> beside <i>Save SPICE file…</i> writes a schematic for uSimmics 5.9 "
    "(QucsStudio), using the same writer as the companion RF filter designer (rev44 and later). "
    "It opens in uSimmics as a finished circuit: press <i>Simulate</i> and plot the results. The "
    "layout matches the LTspice schematic: the common port P1 at the left feeds the low-pass arm "
    "along the top rail to P2 and the high-pass arm along a second rail to P3. Series parts sit "
    "on the rail, shunt parts and elliptic traps (L over C) hang down to ground symbols, and "
    "every part has the name and value used in the tables, schematic and SPICE files, rounded "
    "to the selected standard values."))
story += B([
    "<b>Ports:</b> three power sources (Pac), P1 = common, P2 = low-pass output and P3 = "
    "high-pass output, each of impedance Z0. In uSimmics, <b>S[2,1]</b> is the low-pass "
    "response, <b>S[3,1]</b> the high-pass response, <b>S[1,1]</b> the common-port match and "
    "<b>S[3,2]</b> the isolation, the same numbering as the Touchstone file.",
    "<b>Simulation:</b> an S-parameter simulation (.SP), linear from the sweep start to stop "
    "with the same number of points as the GUI.",
    "<b>Notes:</b> a text block with the design, the port numbering and the traces to plot.",
    "<b>Component Q:</b> uSimmics' L and C are ideal here. When a component Q is set in the "
    "designer, the note says so and lists it; the .cir and .asc files carry the loss resistors "
    "(Section 5.2).",
])
story.append(P(
    "uSimmics matches component properties by position, not by name, so the writer keeps each "
    "line exactly as uSimmics 5.9 writes it (L, C, Pac, GND and .SP), and wires join only at their "
    "end points, so wires are split wherever a pin or another wire meets them. Values are written "
    "with six significant digits, for example <font name='DVM'>66.5284 nH</font>."))
story.append(KP(
    "<QucsStudio Schematic 5.9>\n"
    "...\n"
    "<Components>\n"
    "Pac P1 1 100 280 18 -26 0 \"1\"1\"50\"1\"0 dBm\"0\"1 GHz\"0\"26.85\"0\"con_2\"0\n"
    "GND * 1 100 310 0 0 0\n"
    "L L1 1 230 200 -26 10 0 \"68.1 nH\"1\"0\"0\"\"0\"inductor_1mH\"0\n"
    "...\n"
    ".SP SP1 1 100 740 0 9 0 \"lin\"1\"10MHz\"1\"400MHz\"1\"391\"1...", code))
story.append(fig("fig_usim.png", 0.85 * W,
                 "Figure 22. Layout of a generated .sch file for the 5th-order elliptic diplexer with "
                 "E48 parts, drawn from the file's own coordinates (a preview, not a uSimmics "
                 "screenshot)."))
story.append(P(
    "The file opens and simulates in uSimmics 5.9 as it is (Figure 23). Each line of the note is "
    "written as a separate text item, because uSimmics shows a line break inside one text "
    "literally."))
story.append(fig("usim_result.png", 0.55 * W,
                 "Figure 23. The file of Figure 22 simulated in uSimmics 5.9: dB(S[2,1]), the "
                 "low-pass arm, and dB(S[1,3]), the high-pass arm, with the elliptic notches at "
                 "196 and 290 MHz (low-pass) and 73 and 107 MHz (high-pass)."))

# ------------------------------------------------------------------ 6 theory
story.append(P("6. Theory of the diplexer synthesis", h1))
story.append(P("6.1 Topology", h2))
story.append(P(
    "The two filters are connected in parallel at the common port. Each arm begins with a "
    "<i>series</i> element—an inductor for the low-pass arm, a capacitor for the high-pass arm. "
    "This matters: in its stopband, each arm's first element presents a high impedance, so the "
    "arm barely loads the common node, and the signal is steered into the other arm. A shunt "
    "element at the junction would instead short the node in its stopband and spoil the other "
    "filter."))
story.append(P(
    "Because the arms are in parallel, the admittances seen looking into them simply add:"))
story.append(eq(r"Y_{in}(j\omega) \;=\; Y_{LP}(j\omega) + Y_{HP}(j\omega)"))
story.append(P(
    "The design goal is a <b>constant-resistance</b> diplexer: one where Y<sub>in</sub> equals "
    "1/Z0 at every frequency, so the source sees a perfect match regardless of how the power "
    "divides between the outputs."))

story.append(P("6.2 Why singly-terminated prototypes", h2))
story.append(P(
    "A conventional <i>doubly-terminated</i> filter is designed to sit between a Z0 source and a "
    "Z0 load. In a diplexer that assumption fails: looking back from either filter into the common "
    "port, it sees the source <i>in parallel with the other filter</i>, which is anything but Z0 "
    "near crossover. Simply paralleling two doubly-terminated filters therefore mismatches the "
    "common port badly—about 6.6 dB return loss at the crossover for the original design."))
story.append(P(
    "The correct prototype is <i>singly-terminated</i>: designed to be driven from an ideal "
    "voltage source (zero source impedance) into a resistive load. Think of the common node as "
    "the voltage source. If the combined input admittance is exactly 1/Z0, the source and the "
    "diplexer form a matched divider, so the node voltage is V<sub>S</sub>/2 at all frequencies. "
    "Each arm then sees what it was designed for: a fixed voltage driving it, with its own load "
    "at the far end."))

story.append(P("6.3 The transfer function", h2))
story.append(P(
    "Let Ω = ω/ω<sub>c</sub> be the normalized frequency. The two response families are defined by "
    "their power transfer:"))
story.append(eq(r"|H(j\Omega)|^2_{\mathrm{Butterworth}} = \dfrac{1}{1+\Omega^{2n}}"
                r"\qquad\qquad |H(j\Omega)|^2_{\mathrm{Chebyshev}} = \dfrac{1}{1+\varepsilon^2\,T_n^2(\Omega)}"))
story.append(eq(r"\varepsilon = \sqrt{10^{A_{dB}/10}-1}\,,\qquad T_n(\Omega)=\cos(n\,\arccos\Omega)"
                r"\quad\mathrm{(Chebyshev\ polynomial)}"))
story.append(P(
    "where A<sub>dB</sub> is the passband ripple. For a ladder of n reactive elements, "
    "H(s) = 1/D(s) with D(s) a Hurwitz polynomial whose roots are the left-half-plane poles:"))
story.append(eq(r"\theta_k = \dfrac{(2k-1)\pi}{2n},\quad k = 1\ldots n"))
story.append(eq(r"s_k = -\sin\theta_k + j\cos\theta_k \quad\mathrm{(Butterworth)}"))
story.append(eq(r"s_k = -\sinh a\,\sin\theta_k + j\cosh a\,\cos\theta_k,\qquad "
                r"a = \dfrac{1}{n}\,\sinh^{-1}\!\dfrac{1}{\varepsilon}\quad\mathrm{(Chebyshev)}"))
story.append(eq(r"D(s) = c\,\prod_{k=1}^{n}(s-s_k),\qquad c = 1\ \mathrm{(Butterworth)},\quad "
                r"c = 2^{\,n-1}\varepsilon\ \mathrm{(Chebyshev)}"))
story.append(P("The program builds D(s) numerically from these poles in "
               "<font name='DVM'>_denominator_polynomial()</font>.", small))

story.append(P("6.4 Ladder synthesis (Cauer continued fraction)", h2))
story.append(P(
    "Describe the lossless ladder by its ABCD matrix, terminated in a 1 Ω load. With an ideal "
    "voltage source at the input, V<sub>load</sub>/V<sub>S</sub> = 1/(A + B). For a lossless "
    "reciprocal ladder, A is an even polynomial in s and B is odd, so A and B are simply the even "
    "and odd parts of D(s):"))
story.append(eq(r"D(s) = A(s) + B(s),\qquad A = \mathrm{Ev}\,D(s),\quad B = \mathrm{Od}\,D(s)"))
story.append(P(
    "The impedance seen looking back from the load, with the source shorted (an ideal voltage "
    "source is a short circuit), is"))
story.append(eq(r"Z_{back}(s) = \dfrac{B(s)}{A(s)} = \dfrac{\mathrm{Od}\,D(s)}{\mathrm{Ev}\,D(s)}"))
story.append(P(
    "This is a reactance function, and it can be expanded as a continued fraction about s = ∞. "
    "Each step removes a pole at infinity, which is one ladder element, working from the load "
    "end toward the source:"))
story.append(eq(r"Z_{back}(s) = g_1 s + \dfrac{1}{g_2 s + \dfrac{1}{g_3 s + \dfrac{1}{\ddots\; + \dfrac{1}{g_n s}}}}",
                size=13))
story.append(P(
    "For odd n the ratio Od/Ev has a pole at infinity, so the expansion starts with a series "
    "inductor at the load. For even n the program expands the reciprocal, Ev/Od, which starts with "
    "a shunt capacitor at the load. Either way the element at the source end is a series element, "
    "as the diplexer topology requires. The g-values are then reversed so that "
    "g<sub>1</sub> is listed at the common port. This is implemented in "
    "<font name='DVM'>get_prototype_g_values()</font>; it works for any order and ripple without "
    "tables or closed-form recursions."))
story.append(P("The results reproduce the published singly-terminated tables:", body))
story.append(table([
    ["Prototype", "g-values, common port → load", "Matches"],
    ["Butterworth, n = 3", "1.5000, 1.3333, 0.5000", "Matthaei et al. singly-terminated table"],
    ["Butterworth, n = 5", "1.5451, 1.6944, 1.3820, 0.8944, 0.3090", "Matthaei et al."],
    ["Chebyshev 0.1 dB, n = 3", "1.0895, 1.0864, 0.5158", "Matthaei et al."],
    ["Chebyshev 0.5 dB, n = 3", "1.3465, 1.3001, 0.7981", "Matthaei et al."],
], [1.65 * inch, 2.75 * inch, 2.1 * inch]))
story.append(P("The Chebyshev rows are the textbook (ripple-edge) values. Section 6.5 explains the "
               "extra frequency scaling applied when the 3 dB point is placed at the crossover.", small))
story.append(P(
    "Note the reversed shape compared with a doubly-terminated filter: the largest element is at "
    "the source end and the smallest at the load. For Butterworth n = 3 the doubly-terminated "
    "values are symmetric (1, 2, 1); the singly-terminated ones are not."))

story.append(P("6.5 Frequency and impedance scaling", h2))
story.append(P(
    "The prototype is normalized to ω<sub>c</sub> = 1 rad/s and a 1 Ω load. Scaling to the "
    "crossover frequency and system impedance Z0 = R<sub>0</sub> gives the low-pass arm:"))
story.append(eq(r"L_k = \dfrac{g_k\,R_0}{\omega_c}\quad\mathrm{(series)},\qquad "
                r"C_k = \dfrac{g_k}{R_0\,\omega_c}\quad\mathrm{(shunt)},\qquad \omega_c = 2\pi f_c"))
story.append(P(
    "The high-pass arm uses the low-pass-to-high-pass transformation s → ω<sub>c</sub>/s. Every "
    "series inductor becomes a series capacitor and every shunt capacitor becomes a shunt "
    "inductor, with the same g-values:"))
story.append(eq(r"C_k = \dfrac{1}{g_k\,R_0\,\omega_c}\quad\mathrm{(series)},\qquad "
                r"L_k = \dfrac{R_0}{g_k\,\omega_c}\quad\mathrm{(shunt)}"))
story.append(P(
    "Because both arms come from the same prototype, the high-pass response is the low-pass "
    "response mirrored about f<sub>c</sub> on a logarithmic frequency axis: "
    "|H<sub>HP</sub>(jΩ)| = |H<sub>LP</sub>(j/Ω)|."))
story.append(P(
    "<b>Where the crossover sits (Chebyshev).</b> The textbook Chebyshev prototype has its "
    "ripple-band edge at Ω = 1. Its 3 dB point is higher, where ε<super>2</super>T<sub>n</sub><super>2</super>(Ω) = 1:"))
story.append(eq(r"\Omega_{3dB} = \cosh\!\left(\dfrac{1}{n}\,\cosh^{-1}\dfrac{1}{\varepsilon}\right)"))
story.append(P(
    "With the default <i>3 dB point</i> setting, every g-value is multiplied by Ω<sub>3dB</sub> "
    "before scaling, which moves the 3 dB point onto the crossover frequency. For 0.1 dB ripple "
    "and n = 3, Ω<sub>3dB</sub> = 1.38899, and the g-values become 1.5133, 1.5090 and 0.7164. "
    "The <i>ripple edge</i> setting uses the unscaled values. Butterworth needs no scaling, "
    "because its 3 dB point is already at Ω = 1."))

story.append(P("6.6 Power complementarity and the common-port match", h2))
story.append(P(
    "With the common node held at a fixed voltage V, each lossless arm delivers all the power it "
    "accepts to its load. So the real part of each arm's input admittance is set by its transfer "
    "function:"))
story.append(eq(r"\mathrm{Re}\{Y_{LP}\} = \dfrac{|H_{LP}|^2}{R_0},\qquad "
                r"\mathrm{Re}\{Y_{HP}\} = \dfrac{|H_{HP}|^2}{R_0}"))
story.append(P(
    "A perfect match therefore requires two things: the real parts must sum to 1/R<sub>0</sub>, "
    "and the imaginary parts must cancel. The first condition is <b>power complementarity</b>. "
    "For Butterworth it holds exactly:"))
story.append(eq(r"|H_{LP}|^2 + |H_{HP}|^2 = \dfrac{1}{1+\Omega^{2n}} + \dfrac{1}{1+\Omega^{-2n}} = 1"))
story.append(P(
    "For the singly-terminated Butterworth pair the reactive parts cancel as well, so "
    "Y<sub>in</sub> = 1/R<sub>0</sub> at all frequencies. This is the classical constant-resistance "
    "diplexer. The program confirms it numerically: |S11| is below 10<super>−14</super> (round-off "
    "level) for every order from 1 to 9."))
story.append(fig("fig_power.png", 0.9 * W,
                 "Figure 24. Where the incident power goes. Butterworth (left): the outputs sum to "
                 "exactly 1. Chebyshev with the ripple edge at f<sub>c</sub> (center): the outputs fall "
                 "short near crossover and the rest is reflected. Chebyshev with the 3 dB point at "
                 "f<sub>c</sub> (right): the outputs sum to almost exactly 1."))
story.append(P(
    "Chebyshev responses are not exactly power-complementary, and where the crossover is placed "
    "makes a large difference. Consider first the textbook choice, the ripple edge at "
    "f<sub>c</sub>. At the band edge Ω = 1, "
    "T<sub>n</sub>(1) = 1 for every order, so each arm's prototype would deliver "
    "1/(1 + ε<super>2</super>) of the power: together almost twice the available power. That is "
    "impossible for a passive network, so the common port is mismatched instead. At Ω = 1 the "
    "reactive parts cancel by symmetry, giving R<sub>0</sub>·Y<sub>in</sub> = 2/(1 + ε<super>2</super>) "
    "and hence"))
story.append(eq(r"|S_{11}|_{\,\Omega=1} = \dfrac{1-\varepsilon^2}{3+\varepsilon^2}"))
story.append(P(
    "This depends only on the ripple, not on the order, and <i>smaller</i> ripple gives a "
    "<i>worse</i> match: about −11.0 dB for 0.5 dB ripple and −9.8 dB for 0.1 dB, exactly as the "
    "program's full analysis finds."))
story.append(P(
    "<b>The cure is to put the 3 dB point at the crossover.</b> Then each arm passes exactly "
    "half the power at Ω = 1, so the two halves sum to 1 there and S11 is exactly zero at "
    "f<sub>c</sub>. Away from the crossover the sum departs from 1 only slightly (Figure 24, right), "
    "and the mismatch is small. Now <i>smaller</i> ripple gives a <i>better</i> match, as one "
    "would expect, since the response approaches the perfectly complementary Butterworth case:"))
story.append(table([
    ["Worst S11, 3 dB point at f<sub>c</sub>", "0.01 dB", "0.05 dB", "0.1 dB", "0.25 dB", "0.5 dB", "1.0 dB"],
    ["n = 3", "−37.8", "−33.1", "−31.1", "−27.9", "−23.9", "−18.6"],
    ["n = 4", "−34.3", "−29.6", "−27.1", "−23.1", "−19.4", "−15.2"],
    ["n = 5", "−33.4", "−30.2", "−28.8", "−26.5", "−23.4", "−18.5"],
    ["Ripple edge at f<sub>c</sub>, any n", "−9.3", "−9.7", "−9.8", "−10.2", "−11.0", "−12.9"],
], [1.75 * inch] + [0.79 * inch] * 6))
story.append(P("Values in dB, 5–600 MHz sweep, 145 MHz crossover. Odd orders match a little better "
               "than even orders.", small))
story.append(fig("fig_s11.png", 0.9 * W,
                 "Figure 25. Common-port return loss. With the ripple edge at f<sub>c</sub> (dashed) "
                 "the match is about −10 dB. With the 3 dB point at f<sub>c</sub> (solid) the same "
                 "filter reaches −31 dB, with a perfect null at the crossover. Butterworth with E24 "
                 "parts is shown for comparison."))
story.append(P(
    "This is the convention used by Tonne Software's <i>Diplexer</i> program. For 0.1 dB ripple, "
    "n = 3 and 145 MHz, both programs give the same first and last elements in each arm "
    "(83.05 nH, 39.32 nH, 14.51 pF and 30.64 pF). Tonne's middle element differs by about 0.5% "
    "(33.30 pF against 33.13 pF here). That difference does not come from any standard formula and "
    "has no practical effect: the worst S11 is −31.08 dB with Tonne's value and −31.10 dB with the "
    "pure Chebyshev value.", body))
story.append(P(
    "<b>Practical guidance:</b> for Chebyshev designs, keep the default 3 dB point at the "
    "crossover. Use Butterworth when the common port must be essentially perfect, or when the "
    "match must survive E24 rounding with the most margin. Use Chebyshev with small ripple "
    "(0.01–0.1 dB) for steeper skirts with a match of roughly −27 to −38 dB. Raise the order for more "
    "stopband rejection, not for a better match.", note))

story.append(P("6.7 Bessel diplexers", h2))
story.append(P(
    "A Bessel (Thomson) response is maximally flat in group delay rather than in magnitude. Its "
    "denominator is the reverse Bessel polynomial θ<sub>n</sub>(s), normalized to unit delay at DC:"))
story.append(eq(r"\theta_n(s) = \sum_{k=0}^{n} \dfrac{(2n-k)!}{2^{\,n-k}\,k!\,(n-k)!}\,s^k,\qquad "
                r"D(s) = \dfrac{\theta_n(\Omega_{3dB}\,s)}{\theta_n(0)}"))
story.append(P(
    "The program finds the 3 dB frequency Ω<sub>3dB</sub> of θ<sub>n</sub> by bisection and "
    "rescales it, so that every Bessel design, like Butterworth, is exactly 3.01 dB down at the "
    "crossover; the <i>Crossover at</i> setting does not apply. D(s) has no finite zeros, so the "
    "singly-terminated ladder comes from the same continued fraction as Butterworth and Chebyshev "
    "(Section 6.4). For n = 3 the g-values are 1.4631, 0.8427, 0.2926, and for n = 5 they are "
    "1.5125, 1.0232, 0.7531, 0.4729, 0.1618. For every order from 1 to 12 the ladder reproduces "
    "<font name='DVM'>scipy.signal.besselap(n, norm='mag')</font> to within 5 × 10<super>−15</super> "
    "in magnitude and 3 × 10<super>−13</super> (relative) in group delay."))
story.append(table([
    ["Bessel, 145 MHz", "n = 2", "n = 3", "n = 5", "n = 7", "n = 9"],
    ["Worst S11, exact (dB)", "−32.1", "−27.2", "−24.4", "−24.3", "−24.6"],
    ["Worst S11, E24 (dB)", "−31.6", "−25.6", "−23.3", "−23.4", "−25.0"],
    ["Worst S11, E96 (dB)", "−32.1", "−27.1", "−25.4", "−24.4", "−23.8"],
], [1.9 * inch] + [0.92 * inch] * 5))
story.append(P(
    "Bessel arms are not power-complementary, so the common port is not perfectly matched; with the "
    "3 dB points at f<sub>c</sub> the worst S11 settles near −24 dB from 5th order up, with an exact "
    "null at the crossover. The match barely moves with standard-value rounding or random part "
    "errors (Section 3.6), because the response has no sharp features to detune. The price is in "
    "the skirts: at 5th order the low-pass arm rejects 7.1 / 13.6 / 28.0 dB at 1.5 / 2 / 3 "
    "f<sub>c</sub>, against 17.7 / 30.1 / 47.7 dB for Butterworth and 26.4 / 41.1 / 59.9 dB for "
    "0.1 dB Chebyshev."))
story.append(fig("fig_bessel.png", W,
                 "Figure 26. Left: S21 and S31 of 5th-order Butterworth, Chebyshev and Bessel diplexers. "
                 "Right: low-pass group delay, relative to its value at DC. The Bessel prototype "
                 "(dotted) is flat, but in the diplexer (solid green) the high-pass arm's loading "
                 "of the common node adds a 16 % bump. Butterworth keeps exactly its own arm delay."))
story.append(P(
    "<b>Delay in a diplexer.</b> A Bessel arm on its own holds its group delay flat to 0.02 % up "
    "to 0.7 f<sub>c</sub> (5th order). In the diplexer, S21's delay varies by about 16 % over the "
    "same range, and by 5.6 % already below 0.3 f<sub>c</sub>. The cause is the same mismatch as "
    "in Section 6.6: because the arms are not complementary, the common-node voltage is not a fixed "
    "fraction of the source, and its phase varies with frequency, adding to the arm's own phase. "
    "Butterworth is immune, since its common port is exactly R<sub>0</sub>: its outputs keep "
    "precisely the arm's own delay, but that delay is not flat (33 % to 0.7 f<sub>c</sub>).", body))
story.append(table([
    ["Low-pass delay variation", "to 0.3 f<sub>c</sub>", "to 0.5 f<sub>c</sub>", "to 0.7 f<sub>c</sub>"],
    ["Bessel n = 5, arm alone", "0.00 %", "0.00 %", "0.02 %"],
    ["Bessel n = 5, in the diplexer", "5.6 %", "16.6 %", "16.7 %"],
    ["Bessel n = 7, in the diplexer", "4.6 %", "14.4 %", "14.4 %"],
    ["Butterworth n = 5, in the diplexer", "3.7 %", "12.4 %", "32.6 %"],
    ["Chebyshev 0.1 dB n = 5, in the diplexer", "4.0 %", "12.8 %", "33.5 %"],
], [2.6 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
story.append(P(
    "<b>When to choose Bessel:</b> for a diplexer that must stay well matched with ordinary "
    "±5 % parts and needs no sharp band separation. It still has the flattest delay across the "
    "whole passband, but not the near-perfect flatness of a stand-alone Bessel filter. Where "
    "constant delay at the outputs matters, add delay equalization.", note))

story.append(P("6.8 Gaussian diplexers", h2))
story.append(P(
    "An ideal Gaussian filter has |H(jω)|² = e<super>−aω²</super>: its impulse response is a "
    "Gaussian pulse and its step response rises without any overshoot. That magnitude cannot be "
    "built from a finite ladder, so the program uses the standard all-pole approximation, which "
    "truncates the Taylor series of 1/|H|² after n terms:"))
story.append(eq(r"|D(j\omega)|^2 = \sum_{k=0}^{n} \dfrac{(a\,\omega^2)^k}{k!},\qquad "
                r"\sum_{k=0}^{n} \dfrac{a^k}{k!} = 2"))
story.append(P(
    "The second condition puts the 3 dB point at ω = 1, as for every other response, so the "
    "diplexer is again exactly 3.01 dB down at the crossover and the <i>Crossover at</i> setting "
    "does not apply. The program finds a by bisection (0.6989 for n = 3, 0.6932 for n = 5; it "
    "tends to ln 2 = 0.6931), substitutes ω² = −s², and keeps the n left-half-plane roots as "
    "D(s), normalized to D(0) = 1. D(s) has no finite zeros, so the ladder comes from the same "
    "continued fraction (Section 6.4). For n = 3 the g-values are 1.4179, 0.7167, 0.2347, and for "
    "n = 5 they are 1.4655, 0.8934, 0.6109, 0.3684, 0.1239. For orders 1–12 the ladder reproduces "
    "1/D(jω) to 1.3 × 10<super>−15</super>, and every diplexer is lossless to "
    "5 × 10<super>−15</super>."))
story.append(table([
    ["Gaussian, 145 MHz", "n = 3", "n = 5", "n = 7", "n = 9"],
    ["Worst S11, exact (dB)", "−28.3", "−26.1", "−25.8", "−25.7"],
    ["Worst S11, E24 (dB)", "−27.4", "−25.5", "−23.7", "−24.3"],
    ["Worst S11, E96 (dB)", "−27.6", "−25.7", "−26.2", "−25.6"],
], [1.9 * inch] + [1.15 * inch] * 4))
story.append(P(
    "Like Bessel, the arms are not power-complementary, and the match settles near −26 dB from "
    "5th order up; it hardly changes with standard values or part errors (100 % yield at ±5 % "
    "in Section 3.6). The skirts are the gentlest of all five responses: at 5th order the "
    "low-pass arm rejects 6.5 / 11.4 / 22.9 dB at 1.5 / 2 / 3 f<sub>c</sub>, against "
    "7.1 / 13.6 / 28.0 dB for Bessel and 17.7 / 30.1 / 47.7 dB for Butterworth. The low-pass "
    "prototype's step response overshoots by 0.06 % at 3rd order and 0.001 % at 5th, against "
    "0.75 % for Bessel and 13 % for Butterworth (Figure 27). In the diplexer its S21 group delay "
    "varies by 7.4 / 14.3 / 14.3 % up to 0.3 / 0.5 / 0.7 f<sub>c</sub>, much like Bessel "
    "(5.6 / 16.6 / 16.7 %), for the same reason (Section 6.7)."))
story.append(fig("fig_gauss.png", W,
                 "Figure 27. Left: S21 and S31 of 5th-order Butterworth, Bessel and Gaussian "
                 "diplexers. Right: step response of each low-pass prototype on its own, in time "
                 "normalized to the 3 dB frequency. The Gaussian settles without overshoot."))
story.append(P(
    "<b>When to choose Gaussian:</b> where pulse shape matters more than selectivity, for "
    "example to split a band without ringing on fast edges, and where a very gentle crossover "
    "is acceptable. For band separation, choose Butterworth or one of the steeper responses.",
    note))

story.append(P("6.9 Elliptic (Cauer) diplexers", h2))
story.append(P(
    "An elliptic response ripples equally in both the passband and the stopband. Its "
    "characteristic function is a rational Chebyshev (elliptic) function R<sub>n</sub>, which "
    "places n − 1 transmission zeros (notches) at finite frequencies above the passband for odd n:"))
story.append(eq(r"|H(j\Omega)|^2 = \dfrac{1}{1+\varepsilon^2\,R_n^2(\Omega)},\qquad "
                r"H(s) = \dfrac{N(s)}{D(s)},\quad N(s) = \prod_k \left(s^2+\Omega_k^2\right)"))
story.append(P(
    "For a given order this gives the steepest possible transition from passband to stopband. "
    "The program obtains the poles and zeros from <font name='DVM'>scipy.signal.ellipap</font>, "
    "given the passband ripple and the minimum stopband attenuation A<sub>s</sub>."))
story.append(P(
    "<b>Topology.</b> Each finite zero is realized by a shunt series-LC trap that resonates at "
    "Ω<sub>k</sub> = 1/√(L<sub>k</sub>C<sub>k</sub>) and shorts the signal to ground there. The "
    "low-pass arm is series L, trap, series L, trap, …, series L, so it still begins with a series "
    "inductor at the common port, as Section 6.1 requires. The high-pass arm is the s → 1/s mirror "
    "image: series capacitors with traps whose notches lie below the crossover. Only odd orders are "
    "supported; even-order elliptic responses cannot be built as plain LC ladders without a "
    "modified response."))
story.append(P(
    "<b>Synthesis by zero shifting.</b> The continued fraction of Section 6.4 can only remove poles "
    "at infinity, so it cannot create finite notches. Instead, starting from Z<sub>back</sub> = "
    "Od D / Ev D at the load end, the program repeats two steps for each zero Ω<sub>k</sub>. First "
    "it removes only part of the pole at infinity, a series inductor chosen so that the remainder "
    "has a zero at jΩ<sub>k</sub>:"))
story.append(eq(r"L = \dfrac{X(\Omega_k)}{\Omega_k}\quad\mathrm{where}\quad Z_{back}(j\Omega_k) = jX(\Omega_k),"
                r"\qquad Z' = Z_{back} - sL"))
story.append(P(
    "Then the admittance Y' = 1/Z' has a pole at jΩ<sub>k</sub>, which is removed completely as the trap:"))
story.append(eq(r"Y' = \dfrac{2k\,s}{s^2+\Omega_k^2} + Y'',\qquad L_{trap} = \dfrac{1}{2k},\qquad "
                r"C_{trap} = \dfrac{2k}{\Omega_k^2}"))
story.append(P(
    "After the last zero, the remainder is a single series inductor. Different extraction orders give "
    "different but equivalent ladders, and some give negative elements. The program tries every "
    "order, keeps the realizable ladders, and picks the one with the smallest spread of element "
    "values. It then checks the ladder against the target response; agreement is within "
    "10<super>−8</super> for every odd order from 1 to 11. Placing the 3 dB point at the crossover "
    "works as for Chebyshev, except that Ω<sub>3dB</sub> is found numerically (Section 6.5)."))
story.append(fig("gui_elliptic.png", W,
                 "Figure 28. 5th-order elliptic diplexer, 0.1 dB ripple and 40 dB stopband, 3 dB point "
                 "at 145 MHz. Each arm has two notches: the low-pass at 195.9 and 289.6 MHz, the "
                 "high-pass at 107.4 and 72.6 MHz. The tables list each trap as two rows."))
story.append(P(
    "<b>How well it diplexes.</b> Elliptic arms are not exactly power-complementary either, but "
    "with the 3 dB point at the crossover the common port matches about as well as Chebyshev. "
    "The gain is in the skirts:"))
story.append(table([
    ["Design (0.1 dB ripple)", "Parts", "Worst S11 (dB) exact / E24 / E48 / E96", "LPF rejection at 1.25 / 1.5 / 2 f<sub>c</sub>"],
    ["Elliptic n = 3, A<sub>s</sub> = 30 dB", "8", "−34.4 / −24.3 / −28.0 / −32.7", "10 / 18 / 40 dB"],
    ["Elliptic n = 5, A<sub>s</sub> = 40 dB", "14", "−31.3 / −21.2 / −26.5 / −31.0", "30 / 40 / 86 dB"],
    ["Elliptic n = 7, A<sub>s</sub> = 60 dB", "20", "−29.4 / −15.9 / −17.6 / −20.8", "57 / 83 / 62 dB"],
    ["Chebyshev n = 5", "10", "−28.8 / −17.7 / −31.1 / −28.9", "16 / 26 / 41 dB"],
    ["Chebyshev n = 7", "14", "−28.1 / −17.2 / −21.0 / −30.4", "26 / 41 / 62 dB"],
], [1.7 * inch, 0.5 * inch, 2.35 * inch, 1.95 * inch]))
story.append(P(
    "At an equal 14 parts, the 5th-order elliptic beats the 7th-order Chebyshev mostly between "
    "1.25 and 2 f<sub>c</sub>. The large gains come at higher orders (57 dB at 1.25 f<sub>c</sub> "
    "for 7th order) and from placing notches on known interferers. In the stopband the response "
    "rises between notches to roughly A<sub>s</sub>, rather than falling steadily as Chebyshev does.", body))
story.append(P(
    "<b>Sensitivity:</b> each notch depends on two parts, so elliptic designs are more sensitive to "
    "rounding than Chebyshev. Use E96 parts from 5th order up; even then a 7th-order design only "
    "reaches about −21 dB, so expect to trim the traps: "
    "the schematic and netlist show each trap's notch frequency so it can be tuned with a signal "
    "generator or network analyzer.", note))

story.append(P("6.10 Network analysis", h2))
story.append(P(
    "To compute the S-matrix, the program builds the nodal admittance matrix Y<sub>N</sub> of the "
    "entire diplexer: node 0 is the common port, and every series element adds a new node. Each "
    "element contributes the standard stamp; each port node also gets 1/R<sub>0</sub> to ground for "
    "its termination. To find column j of the S-matrix, port j is driven with a Norton current "
    "source of 2/R<sub>0</sub>, which is a 2 V source behind R<sub>0</sub>, so the incident wave is "
    "exactly 1 V:"))
story.append(eq(r"\mathbf{Y}_N\,\mathbf{V} = \mathbf{I},\qquad I_j = \dfrac{2}{R_0},\qquad "
                r"S_{ij} = V_i - \delta_{ij}"))
story.append(P(
    "This approach is robust where Y- or Z-parameter methods are not. For some even orders, a "
    "branch's series reactances cancel exactly at the crossover, and its two-port Y-parameters "
    "become infinite. The terminated nodal matrix is always non-singular, and the result is "
    "lossless to machine precision: S<super>H</super>S = I within 10<super>−15</super>."))
story.append(P(
    "The whole sweep is solved at once: the nodal matrices for every frequency are stacked and "
    "passed to a single batched linear solve. The results are identical, bit for bit, to solving "
    "each frequency on its own, and 7–20 times faster. That is what makes Monte Carlo runs of "
    "hundreds of complete analyses practical."))
story.append(P(
    "<b>Losses.</b> A part with finite Q enters the same stamps with a complex admittance. The "
    "constant-Q model keeps Q independent of frequency:"))
story.append(eq(r"Y_L = \dfrac{1}{\omega L\,(j + 1/Q_L)},\qquad Y_C = \omega C\,(j + 1/Q_C),"
                r"\qquad Z_{trap} = \omega L\,(j + 1/Q_L) + \dfrac{1}{\omega C\,(j + 1/Q_C)}"))
story.append(P(
    "that is, R = ωL/Q in series with the inductor and G = ωC/Q across the capacitor. The values "
    "carry their Q (a float subclass), so the synthesis, rounding and drawing code never sees it, "
    "while every analysis does. With losses the network is no longer lossless: "
    "1 − Σ|S<sub>i1</sub>|² is the fraction of the incident power dissipated in the parts."))
story.append(P(
    "<b>Group delay</b> is τ<sub>ij</sub> = −dφ<sub>ij</sub>/dω, where φ<sub>ij</sub> is the "
    "angle of S<sub>ij</sub>. Differencing the phase between sweep points would depend on the "
    "spacing and need phase unwrapping, so the program differentiates the nodal equations "
    "instead. Since the source currents do not depend on frequency,"))
story.append(eq(r"\mathbf{Y}_N\,\dfrac{d\mathbf{V}}{d\omega} = -\dfrac{d\mathbf{Y}_N}{d\omega}\,\mathbf{V},"
                r"\qquad \tau_{ij} = -\dfrac{d\varphi_{ij}}{d\omega} = "
                r"-\,\mathrm{Im}\!\left(\dfrac{1}{S_{ij}}\dfrac{dS_{ij}}{d\omega}\right)"))
story.append(P(
    "dY<sub>N</sub>/dω is assembled from the same stamps, with each element's exact derivative: "
    "Y/ω for a capacitor, −Y/ω for an inductor and −Y<super>2</super>·dZ<sub>trap</sub>/dω for a "
    "trap, all of which hold with constant-Q losses too. The second solve reuses the same matrix, so the delay costs little more than the "
    "S-parameters and is exact at any sweep spacing. Where S<sub>ij</sub> = 0 (below −200 dB) the "
    "phase is undefined, and τ is returned as NaN."))

story.append(P("6.11 Tolerance analysis", h2))
story.append(P(
    "In each Monte Carlo trial every part value x<sub>i</sub> is multiplied by its own random "
    "factor, drawn independently for each part:"))
story.append(eq(r"x_i = x_{i0}\,(1+\delta_i),\qquad \delta_i \sim U(-t_i,\,t_i)\quad\mathrm{or}\quad "
                r"\delta_i \sim N\!\left(0,\,(t_i/3)^2\right)\ \mathrm{clipped\ at}\ \pm t_i"))
story.append(P(
    "where t<sub>i</sub> is the tolerance as a fraction. The standard deviation of δ is "
    "t/√3 for the uniform distribution and about 0.987·t/3 for the clipped Gaussian. For small "
    "tolerances, the spread of any frequency f in the response (a −3 dB edge, say) follows from "
    "its sensitivities S<sub>i</sub> to the individual parts:"))
story.append(eq(r"\dfrac{\sigma_f}{f} \approx \sqrt{\sum_i \left(S_i\,\sigma_{\delta,i}\right)^2},"
                r"\qquad S_i = \dfrac{\partial \ln f}{\partial \ln x_i},\qquad \sum_i S_i = -1"))
story.append(P(
    "The sum is −1 because scaling every L and C by the same factor k scales every frequency by "
    "1/k. Monte Carlo needs no linearization: it captures large tolerances, the non-linear "
    "behavior of the return loss near its nulls, and the shift of the mean. The first-order "
    "formula is used only as an independent check (Section 7)."))
story.append(P(
    "<b>Sensitivity from the trials.</b> The same relation is used in reverse to find the "
    "sensitivities. With n trials, the deviations δ<sub>ki</sub> (trial k, part i) and a result "
    "y<sub>k</sub>, both centered on their means, are fitted by least squares:"))
story.append(eq(r"y_k - \bar y \approx \sum_i b_i\,(\delta_{ki} - \bar\delta_i),\qquad "
                r"\mathrm{effect}_i = |b_i|\,\sigma(\delta_i),\qquad "
                r"\mathrm{share}_i = \dfrac{\mathrm{effect}_i^2}{\sum_j \mathrm{effect}_j^2 + "
                r"\sigma_{res}^2}"))
story.append(P(
    "b<sub>i</sub> is ∂y/∂δ<sub>i</sub>; for a frequency it is divided by the nominal to give "
    "S<sub>i</sub>. σ<sub>res</sub><super>2</super> is the variance the fit leaves unexplained. "
    "Because the δ<sub>i</sub> are drawn independently, the variance of y is the sum of the "
    "individual terms; the chance correlations between them in a finite sample are left out, so "
    "the shares add up to about R². For S11 the fit is done for the complex S11 at every "
    "frequency f, with complex coefficients g<sub>i</sub>(f), and a part's share is "
    "Σ<sub>f</sub>|g<sub>i</sub>|²var(δ<sub>i</sub>) / Σ<sub>f</sub> E|ΔS11|². Unlike a "
    "derivative at the nominal design, the fit averages over the actual spread of trials, so it "
    "reflects the tolerances you set; for small tolerances the two agree."))

story.append(P("6.12 Band-pass / band-stop duplexers", h2))
story.append(P(
    "The duplexer is obtained from the normalized low-pass / high-pass diplexer (3 dB point at "
    "Ω = 1, R<sub>0</sub> = 1) by the classical low-pass to band-pass transformation, applied to "
    "both arms at once:"))
story.append(eq(r"s \rightarrow \dfrac{s^2+\omega_0^2}{s\,B},\qquad "
                r"\omega_0 = 2\pi\sqrt{f_1 f_2},\qquad B = 2\pi\,(f_2-f_1)"))
story.append(P(
    "On the jω axis this maps Ω = (ω² − ω<sub>0</sub>²)/(ωB). Ω = 0 lands at f<sub>0</sub>, "
    "Ω = ±1 at f<sub>1</sub> and f<sub>2</sub>, and Ω = ∞ at 0 and ∞. The low-pass arm becomes a "
    "band-pass filter and the high-pass arm its complementary band-stop filter. Because the "
    "mapping only relabels frequencies, every S-parameter of the duplexer at f equals the "
    "diplexer's at Ω(f): S21 = S31 = −3.01 dB at both band edges, the arms stay power "
    "complementary, and the common-port match is exactly that of Section 6.6 (Figure 29, left; "
    "the program agrees with the mapped diplexer to 10<super>−13</super>). The response is "
    "geometrically symmetric about f<sub>0</sub>: f and f<sub>0</sub>²/f see the same "
    "attenuation. Each element of the prototype becomes an L-C pair resonant at f<sub>0</sub>:"))
story.append(table([
    ["Prototype element", "Becomes", "L", "C"],
    ["LP series L = g", "BP series resonator", "g R<sub>0</sub>/B", "B / (ω<sub>0</sub>² g R<sub>0</sub>)"],
    ["LP shunt C = g", "BP shunt tank (L ∥ C)", "R<sub>0</sub>B / (ω<sub>0</sub>² g)", "g / (R<sub>0</sub>B)"],
    ["HP series C = 1/g", "BS series tank (L ∥ C)", "g R<sub>0</sub>B / ω<sub>0</sub>²", "1 / (g R<sub>0</sub>B)"],
    ["HP shunt L = 1/g", "BS shunt series resonator", "R<sub>0</sub> / (g B)", "g B / (R<sub>0</sub>ω<sub>0</sub>²)"],
], [1.45 * inch, 1.75 * inch, 1.5 * inch, 1.8 * inch]))
story.append(P(
    "For the 5th-order 0.1 dB Chebyshev design from 90 to 110 MHz, 50 Ω, the program gives the "
    "same values as the Marki Microwave online diplexer designer and Tonne Software's "
    "<i>Diplexer</i>, which produce identical designs:"))
story.append(table([
    ["Pair", "Band-pass arm (this program)", "Marki / Tonne", "Band-stop arm (this program)", "Marki / Tonne"],
    ["1", "621.20 nH + 4.1188 pF", "621.2 nH, 4.119 pF", "25.099 nH ∥ 101.94 pF", "25.10 nH, 101.9 pF"],
    ["2", "8.8972 nH ∥ 287.58 pF", "8.897 nH, 287.6 pF", "220.21 nH + 11.619 pF", "220.2 nH, 11.62 pF"],
    ["3", "702.62 nH + 3.6415 pF", "702.6 nH, 3.642 pF", "28.389 nH ∥ 90.128 pF", "28.39 nH, 90.13 pF"],
    ["4", "11.343 nH ∥ 225.57 pF", "11.34 nH, 225.6 pF", "280.74 nH + 9.1138 pF", "280.7 nH, 9.114 pF"],
    ["5", "258.89 nH + 9.8831 pF", "258.9 nH, 9.883 pF", "10.460 nH ∥ 244.61 pF", "10.46 nH, 244.6 pF"],
], [0.45 * inch, 1.6 * inch, 1.15 * inch, 1.65 * inch, 1.15 * inch]))
story.append(P(
    "<b>Why elliptic is not offered.</b> An elliptic shunt trap (series L-C) would become a "
    "four-element branch (two resonators) in each arm, and the transformed band-stop traps "
    "need still more parts; the result is rarely practical, so the duplexer tab offers "
    "Butterworth, Chebyshev, Bessel and Gaussian only. (A Bessel or Gaussian duplexer keeps the "
    "gentle skirts of its prototype but not a flat delay: the band-pass transform does not "
    "preserve linear phase.)"))
story.append(P(
    "<b>Tolerance sensitivity.</b> The loaded Q of the resonators is about f<sub>0</sub>/BW "
    "times the prototype g-value, so the band edges move by a fraction of f<sub>0</sub> that is "
    "comparable to the part errors, while the band itself is only (f<sub>2</sub> − "
    "f<sub>1</sub>)/f<sub>0</sub> wide. The Σ slope rule still holds (all parts 1 % high move "
    "every frequency 1 % down), but the shape of the response, and with it the common-port match, "
    "depends on the difference between neighboring resonances. Figure 29 (right) shows the "
    "result for a 5th-order 0.1 dB Chebyshev duplexer: at ±1 % parts the yield for worst "
    "S11 ≤ −20 dB is zero up to 10 % bandwidth, 8 % at 20 %, 63 % at 40 % and 98 % at 80 %, "
    "whereas the low-pass / high-pass diplexer passes every trial at ±1 % and ±2 %."))
story.append(fig("fig_duplexer.png", W,
                 "Figure 29. Left: 5th-order 0.1 dB Chebyshev duplexer, 90–110 MHz (lines), and the "
                 "normalized low-pass / high-pass diplexer evaluated at Ω(f) (circles). Right: "
                 "Monte Carlo yield (worst S11 ≤ −20 dB, 400 uniform trials) against fractional "
                 "bandwidth at ±1, ±2 and ±5 % parts; dotted lines: the 145 MHz low-pass / high-pass "
                 "diplexer of the same response and order."))

story.append(P("6.13 Separate low-pass and high-pass cutoffs", h2))
story.append(P(
    "With separate cutoffs ω<sub>L</sub> and ω<sub>H</sub>, the low-pass arm is scaled to "
    "ω<sub>L</sub> and the high-pass arm to ω<sub>H</sub> (Section 6.5). In the normalized "
    "frequency of the low-pass arm, the high-pass response becomes"))
story.append(eq(r"|H_{HP}(j\Omega)|^2 = |H_{LP}(j\,\rho/\Omega)|^2,\qquad "
                r"\rho = \omega_H/\omega_L"))
story.append(P(
    "and power complementarity (Section 6.6) holds only for ρ = 1. For Butterworth, "
    "|H<sub>LP</sub>|² + |H<sub>HP</sub>|² = 1/(1 + Ω<super>2n</super>) + 1/(1 + "
    "(ρ/Ω)<super>2n</super>), which falls below 1 between the cutoffs when ρ &gt; 1 (a guard band, "
    "where both arms reject and the power is reflected) and rises above 1 when ρ &lt; 1 (an "
    "overlap, where the arms together would accept more than is available, so the common port "
    "is again mismatched). The reactive parts no longer cancel either. The mismatch grows "
    "quickly with the spacing: for 5th order and a 7 % guard band the worst S11 is already "
    "−14 dB (table in Section 3.10). An overlap of the same size matches somewhat better than a "
    "guard band, because near the crossover both arms still pass part of the power."))

story.append(P("6.14 Element voltages and currents", h2))
story.append(P(
    "The voltages and currents come from the same nodal equations as the S-parameters "
    "(Section 6.10), with the actual terminations instead of Z0 at every port. The driven port "
    "has a Norton source V<sub>g</sub>/Z0 in parallel with 1/Z0; each other port k has its load "
    "admittance 1/Z<sub>k</sub> (zero for an open; a short is a 1 nΩ load), and every node has "
    "10<super>−12</super> S to ground so that no node floats when a port is open:"))
story.append(eq(r"\left(\mathbf{Y}_N + \mathbf{Y}_{ports}\right)\mathbf{V} = \mathbf{I},\qquad "
                r"I_d = \dfrac{V_g}{Z_0},\qquad V_g = \sqrt{8\,P_{av}\,Z_0}"))
story.append(P(
    "The voltage across an element is the difference of its two node voltages. Within an L-C "
    "pair the split follows the connection: a series resonator or trap carries one current, "
    "I = Y<sub>pair</sub>V, and its parts see V<sub>L</sub> = Z<sub>L</sub>I and "
    "V<sub>C</sub> = Z<sub>C</sub>I, which can each be many times V; a parallel tank has one "
    "voltage, and its parts carry I<sub>L</sub> = V/Z<sub>L</sub> and I<sub>C</sub> = "
    "Y<sub>C</sub>V. With finite Q the loss in each part is ½Re(V I*). The power into each "
    "port's load is ½Re(V<sub>k</sub> I<sub>k</sub>*), and the input power equals the load "
    "powers plus the part losses."))
story.append(P(
    "<b>Why narrow bands stress parts.</b> A resonator of loaded Q stores Q times the energy it "
    "passes per radian, so its reactive voltage or current is about Q times that at the port. "
    "In a duplexer the loaded Q is about g·f<sub>0</sub>/(f<sub>2</sub> − f<sub>1</sub>), five "
    "times g for the 20 % band of Section 3.9, which is why its series resonators see several "
    "hundred volts at 10 W while the low-pass / high-pass diplexer's parts stay below 70 V."))

story.append(P("6.15 Band-pass / band-pass duplexers", h2))
story.append(P(
    "The arms of the LP / HP and BP / BS designs are singly-terminated and complementary: "
    "together they always accept the incident power, so the common port is matched across the "
    "crossover. Two band-pass arms with a gap between their bands cannot be complementary, "
    "since in the gap both reject. Each arm must instead be matched to R<sub>0</sub> on its "
    "own, in its own band, which is a <b>doubly-terminated</b> filter. Out of its band the "
    "arm's first element, a series resonator, is a large reactance, so the arm hardly loads the "
    "common port where the other arm is passing. For the example of Figure 20, singly-terminated "
    "arms match to only −6 dB in the bands and lose up to 1.25 dB; doubly-terminated ones match "
    "to −9 dB and lose 0.6 dB, before compensation."))
story.append(P(
    "<b>Darlington synthesis.</b> The doubly-terminated prototype is found from the same "
    "transfer function, |S<sub>21</sub>|² = 1/|D(jω)|². The reflection is S<sub>11</sub> = "
    "E(s)/D(s) with"))
story.append(eq(r"E(s)\,E(-s) = D(s)\,D(-s) - 1,\qquad "
                r"Z_{in}(s) = \dfrac{D(s)+E(s)}{D(s)-E(s)}"))
story.append(P(
    "For Butterworth E(s) = s<super>n</super>, for Chebyshev E(s) = ε 2<super>n−1</super> "
    "∏(s − j cos θ<sub>k</sub>); for Bessel and Gaussian the program factors "
    "D(s)D(−s) − 1 numerically and keeps the left-half-plane roots. With the leading "
    "coefficients of D and E equal, Z<sub>in</sub> has a pole at infinity, and its continued "
    "fraction (as in Section 6.4, removing two leading terms per element) gives the ladder from "
    "the series element at the common port to a 1 Ω load. An even-order Chebyshev filter has "
    "|S<sub>21</sub>| &lt; 1 at DC, so its load would not be 1 Ω; hence odd orders only. "
    "Each prototype is then transformed to its band exactly as in Section 6.12 (series element "
    "→ series resonator, shunt element → shunt tank), with ω<sub>0</sub> = 2π√(f<sub>1</sub>f"
    "<sub>2</sub>) and B = 2π(f<sub>2</sub> − f<sub>1</sub>) of that arm."))
story.append(P(
    "<b>Junction compensation.</b> In its own band, arm 1 sees the other arm in parallel at the "
    "common port. That arm's input is dominated by its first series resonator, far from "
    "resonance, which adds a reactive admittance that shifts the match. The program compensates "
    "it by retuning the L and C of the first resonator of each arm (four values) to minimize "
    "the largest <i>excess</i> reflection over both bands, the amount by which the duplexer's "
    "|S<sub>11</sub>|² exceeds that of each arm on its own:"))
story.append(eq(r"\min_{L_1, C_1, L_1', C_1'}\ \max_{f\,\in\,\mathrm{bands}}\ "
                r"\left(|S_{11}(f)|^2 - |S_{11,\,\mathrm{arm}}(f)|^2\right)"))
story.append(P(
    "This target does not depend on the response type: it asks only that the junction be "
    "transparent. The search (Nelder–Mead, scipy) takes 0.1–0.5 s, and retuning is limited to "
    "about ±30 %. For Figure 20 the band-1 first resonator moves from 456.3 nH / 5.841 pF to "
    "537.7 nH / 5.125 pF and the band-2 one from 480.3 nH / 3.262 pF to 520.8 nH / 2.929 pF; "
    "the worst S11 in the bands improves from −9.0 to −14.2 dB, against −16.4 dB for each arm "
    "alone (Figure 30). The table compares the three approaches for this example:"))
story.append(table([
    ["5th-order 0.1 dB arms, 88–108 / 118–137 MHz", "Worst S11, band 1 / 2", "Lowest S21 / S31 in band"],
    ["Singly-terminated arms", "−6.5 / −6.0 dB", "−1.11 / −1.25 dB"],
    ["Doubly-terminated, no compensation", "−10.1 / −9.0 dB", "−0.45 / −0.59 dB"],
    ["Doubly-terminated, junction compensation", "−14.2 / −14.2 dB", "−0.17 / −0.17 dB"],
    ["Each arm on its own (limit)", "−16.4 / −16.4 dB", "−0.10 / −0.10 dB"],
], [2.9 * inch, 1.8 * inch, 1.8 * inch]))
story.append(fig("fig_bpbp.png", W,
                 "Figure 30. Left: common-port S11 of the duplexer of Figure 20 with "
                 "singly-terminated arms, doubly-terminated arms, and doubly-terminated arms with "
                 "junction compensation, against each arm on its own. Right: worst S11 in the bands "
                 "against the gap between them (band 1 88–108 MHz, band 2 19 MHz wide)."))

# ------------------------------------------------------------------ 7 verification
story.append(P("7. Verification", h1))
story += B([
    "<b>Prototype values</b> reproduce the singly-terminated tables of Matthaei, Young and Jones "
    "(Section 6.4).",
    "<b>Butterworth match:</b> |S11| below 10<super>−14</super> for orders 1–9, the round-off "
    "limit, confirming the constant-resistance property.",
    "<b>Losslessness:</b> S<super>H</super>S = I to within 10<super>−15</super> across the sweep.",
    "<b>Level markers:</b> for a 3rd-order Butterworth diplexer at 145 MHz, |S21|<super>2</super> = "
    "1/(1 + (f/f<sub>c</sub>)<super>6</super>), so S21 = −20 dB at exactly f<sub>c</sub>·99<super>1/6</super> "
    "= 311.870192 MHz. The marker lands within 10<super>−13</super> MHz of this for sweeps of 41, 401 "
    "and 4001 points, and every elliptic S11 crossing it finds sits at the requested level to six "
    "decimals.",
    "<b>Component sensitivity:</b> for a 5th-order 0.1 dB Chebyshev design, the slopes fitted "
    "from 500 trials at ±5 % match the derivatives found by changing each part by 0.1 % to within "
    "0.004 %/%, and the S11 shares from 1000 trials at ±2 % match those from the exact "
    "derivatives ∂S11/∂x<sub>i</sub> to within 0.7 % for every part.",
    "<b>Monte Carlo:</b> with zero tolerance every trial reproduces the nominal; a fixed seed "
    "repeats a run exactly; one trial recomputed with the per-frequency solver matches to six "
    "decimals. The draws for ±5 % have σ = 0.02883 (uniform, theory 0.02887) and 0.01665 "
    "(Gaussian, theory 0.01667). Scaling every part by 1.05 moves the −3 dB edge of a 145 MHz "
    "design to 138.09523 MHz (exact: 145/1.05 = 138.09524). For ±1 % tolerances, the Monte Carlo "
    "σ of the −3 dB edges agrees with the first-order sensitivity prediction of Section 6.11 to "
    "within 0.6–2.5 % for Butterworth, Chebyshev and elliptic designs and both distributions "
    "(3000 trials each), consistent with sampling error.",
    "<b>Batched sweep:</b> sweep_s_params() matches the per-frequency solver exactly (zero "
    "difference) for every response type, including frequencies that fall exactly on an "
    "elliptic notch.",
    "<b>Touchstone files:</b> MA, RI and DB files were read back with scikit-rf, an independent "
    "Touchstone reader, and with a separate parser. Both recover the program's S-parameters to "
    "within 10<super>−6</super> (relative), including a value of 3 × 10<super>−12</super> at an "
    "elliptic notch.",
    "<b>uSimmics schematics:</b> a generated file opens and simulates in uSimmics 5.9 "
    "(Figure 23). For Butterworth, Chebyshev, Bessel, Gaussian and elliptic "
    "designs of orders 1–7 with exact, E24, E48 and E96 values, the .sch file was read back, "
    "its circuit rebuilt from the wire and pin coordinates alone, and simulated in ngspice: "
    "every pin is connected, no wire end is left open, and S21, S31 and S11 agree with the "
    "program to 5 × 10<super>−6</super> (the seven-digit values).",
    "<b>LTspice schematics:</b> generated .asc files (Butterworth, Chebyshev and elliptic, orders "
    "1–9, exact and E-series parts) were read back by an independent parser. It rebuilds the "
    "connectivity purely from the wire end points, symbol pin positions and flags, then writes a "
    "netlist. Every file had no unconnected pins and no dangling wires, and simulated in ngspice "
    "without warnings. The results agree with the program to within 10<super>−5</super> (the "
    "7-digit part values).",
    "<b>SPICE cross-check:</b> generated netlists were simulated in ngspice for orders 2–5 with both "
    "responses. S11, S21 and S31 agree with the program to within 10<super>−6</super>, the "
    "rounding of part values to seven digits.",
    "<b>Chebyshev, ripple edge at f<sub>c</sub>:</b> the mismatch agrees with the closed-form "
    "result of Section 6.6 to four digits.",
    "<b>Chebyshev, 3 dB point at f<sub>c</sub>:</b> component values match Tonne Software's "
    "<i>Diplexer</i> program for the first and last element of each arm (Section 6.6), and S11 "
    "is zero at the crossover.",
    "<b>Bessel:</b> for orders 1–12, each ladder matches scipy.signal.besselap (normalized for "
    "3 dB at 1 rad/s) to 5 × 10<super>−15</super> in magnitude and 3 × 10<super>−13</super> in "
    "relative group delay. A 5th-order Bessel netlist and .asc schematic agree with the program in "
    "ngspice to within 2 × 10<super>−5</super>, without warnings.",
    "<b>Group delay:</b> for Butterworth, Chebyshev, Bessel and elliptic designs of order 3, 5 and 7, "
    "the exact delay of all nine S-parameters agrees with a ±10<super>−6</super> phase difference "
    "to within 10<super>−5</super> ns wherever |S| is above −60 dB. A Butterworth diplexer's S21 delay equals "
    "that of its own low-pass prototype to 3 × 10<super>−9</super> (relative), as power "
    "complementarity requires (Section 6.6), and the Bessel delay variations in Section 6.7 are "
    "reproduced.",
    "<b>Gaussian:</b> for orders 1–12, each ladder reproduces its truncated-Taylor target "
    "1/D(jω) to 1.3 × 10<super>−15</super>, with S21 = S31 = −3.0103 dB at the crossover. A "
    "5th-order netlist run in ngspice agrees with the program to 1 × 10<super>−5</super>.",
    "<b>Component Q:</b> with no Q set, every S-parameter is identical, bit for bit, to the "
    "lossless analysis. With Q set, the netlist and LTspice schematic of 5th-order Chebyshev and "
    "elliptic diplexers with E24 parts and inductor Q 60, capacitor Q 300 and one individual "
    "setting agree with the program at the crossover to 1 × 10<super>−6</super> in ngspice. The "
    "exact group delay with losses agrees with a phase difference to 3 × 10<super>−6</super> ns.",
    "<b>Limit lines in Monte Carlo:</b> each trial's stored margins equal a direct test of the "
    "trial's circuit against the lines, and a run without limit lines gives the same statistics "
    "as before.",
    "<b>Limit lines:</b> interpolation, vertical steps (the stricter level applies at the step), "
    "lines outside the sweep, incomplete lines and a JSON save / load round trip were checked "
    "against hand-calculated cases. Limit sets were tested for save, reopen, adding to the "
    "current lines, the start-up set across a restart, the recent list, CSV import with mixed "
    "separators and comment rows, files with an unusable line, and files that are not JSON. Margins equal the difference between the trace and the line "
    "at each sweep point.",
    "<b>Duplexers:</b> the 5th-order 0.1 dB Chebyshev 90–110 MHz design reproduces the Marki "
    "Microwave and Tonne Software values (Section 6.12), and every L-C pair resonates at "
    "f<sub>0</sub> = 99.499 MHz. For Butterworth, Chebyshev, Bessel and Gaussian duplexers, the "
    "S-parameters equal those of the frequency-mapped diplexer to 10<super>−13</super>; "
    "S21 = S31 = −3.0103 dB at f<sub>1</sub> and f<sub>2</sub>; the network is lossless to "
    "2 × 10<super>−15</super>; and the exact group delay agrees with a phase difference to "
    "10<super>−5</super> ns. Netlists, LTspice and uSimmics schematics (orders 1–7, exact and "
    "E-series parts) simulate in ngspice with every pin connected and agree with the program to "
    "5 × 10<super>−6</super>; the Touchstone file to 5 × 10<super>−7</super>. In Monte Carlo, "
    "scaling every part by 1.01 moves all four band edges by −0.990 %.",
    "<b>Voltages and currents:</b> part voltages and currents were compared with ngspice for "
    "Butterworth, elliptic and Chebyshev diplexers and a Chebyshev duplexer, each port driven in "
    "turn, with and without Q, and with Z0, complex, open and short loads: they agree to "
    "7 × 10<super>−6</super> (ngspice's print precision). The input power equals the load "
    "powers plus the part losses, and with Z0 loads the load powers equal P·|S<sub>k,d</sub>|². "
    "With two ranges, each part's combined worst case is the larger of its per-range values, "
    "and every reported frequency lies inside one of the ranges. A level marker lands on its "
    "level to 10<super>−12</super> (C4 = 100.000 V at 19.5968 MHz in Figure 19).",
    "<b>Separate cutoffs:</b> with equal cutoffs the design is identical to the single-crossover "
    "one; each arm equals the ordinary design at its own cutoff; and netlists with a guard band "
    "or an overlap (Butterworth, Chebyshev and elliptic) agree with ngspice to "
    "6 × 10<super>−7</super>.",
    "<b>Band-pass / band-pass duplexers:</b> the doubly-terminated g-values reproduce the "
    "tables (Butterworth n = 3: 1, 2, 1; n = 10: 0.3129, 0.9080, 1.4142, …; Chebyshev 0.1 dB "
    "n = 5: 1.1468, 1.3712, 1.9750, 1.3712, 1.1468), and every synthesized ladder is checked "
    "against 1/|D(jω)|² to 10<super>−6</super> before use. Netlists, LTspice schematics and "
    "uSimmics schematics of Chebyshev, Butterworth, Bessel and Gaussian arms (exact and "
    "E-series values) were rebuilt from their own coordinates and simulated in ngspice, every "
    "pin connected: they agree with the program to 5 × 10<super>−9</super> with E-series values "
    "and 5 × 10<super>−5</super> with exact values (the seven-digit rounding of narrow-band "
    "resonators). In Monte Carlo, the edge slopes of each arm add up to −1.00 ± 0.01.",
    "<b>Elliptic:</b> for orders 1–11, each synthesized ladder matches the scipy reference response "
    "to within 10<super>−8</super>. Each diplexer is lossless, crosses at −3.01 dB, nulls "
    "completely at every notch, and holds the low-pass stopband within 0.4 dB of A<sub>s</sub>. "
    "Elliptic netlists, exact and rounded, agree with ngspice to within 8 × 10<super>−5</super> "
    "and run without warnings.",
])

# ------------------------------------------------------------------ 8 limitations
story.append(P("8. Limitations and practical notes", h1))
story += B([
    "<b>Component models.</b> Losses are modeled by a constant Q (Section 3.7); parasitics are "
    "not. Real inductors have self-resonance and a Q that varies with frequency, and capacitors "
    "have ESR and lead inductance. Enter the parts' Q near the crossover frequency. At VHF "
    "and above, layout and interconnect matter. Verify a build with a network analyzer, or by "
    "simulating the SPICE netlist with real component models.",
    "<b>Standard values.</b> Rounding to E24, E48 or E96 shifts the crossover slightly and degrades the "
    "match (Section 3.5). For the 3rd-order 145 MHz Butterworth design, S21/S31 at 145 MHz become "
    "−3.31/−2.74 dB with E24 parts, −2.95/−3.08 dB with E48 and −3.05/−2.97 dB with E96. "
    "Check the status area "
    "before building; trimmer capacitors or adjustable inductors can recover the ideal response.",
    "<b>Chebyshev diplexers</b> cannot match the common port perfectly. With the default "
    "3 dB crossover the match is −24 to −38 dB for 3rd order, depending on ripple (Section 6.6).",
    "<b>Crossover definition.</b> With the 3 dB point at f<sub>c</sub>, both Butterworth and "
    "Chebyshev arms cross at −3.01 dB. With the ripple edge at f<sub>c</sub>, the Chebyshev arms "
    "cross lower (−3.37 dB for 0.5 dB, n = 3), because part of the power is reflected. Ripple "
    "must be below 3.01 dB for the 3 dB setting.",
    "<b>Bessel diplexers</b> keep their gentle skirts and tolerance to part errors, but not the flat "
    "delay of the Bessel prototype at their outputs (Section 6.7).",
    "<b>Elliptic designs</b> need odd orders (1–11) and a stopband attenuation of at least the "
    "ripple + 3 dB. Because the common port is not perfectly matched, the low-pass stopband can fall "
    "up to about 0.4 dB short of A<sub>s</sub>; specify a little extra if the figure is critical. "
    "Real trap inductors have finite Q, which limits how deep the notches go.",
    "<b>Monte Carlo</b> varies only the L and C values, independently for each part; each part "
    "keeps its Q. It does not vary the Q, or model parasitics, temperature drift, or correlated parts (for example capacitors "
    "from one reel), and real tolerance distributions are neither exactly uniform nor exactly "
    "Gaussian. Use it to compare tolerance grades and designs, not as a guaranteed yield.",
    "<b>Duplexers</b> are very sensitive to part tolerances, the more so the narrower the band "
    "(Section 6.12): plan on 1 % parts or tuning. Every resonator is a pair of ideal L and C; a "
    "real inductor's self-resonance can fall close to f<sub>0</sub> for the large series "
    "inductors of a narrow band-pass arm, and the tank capacitors of the band-stop arm can get "
    "large. Elliptic duplexers are not supported.",
    "<b>Separate cutoffs</b> make the arms non-complementary, so the common port is matched "
    "only for a small spacing (Section 3.10).",
    "<b>Voltages and currents</b> are ideal CW values for the loads entered. They do not include "
    "transmitter harmonics, transients, the parasitic resonances of real parts or a load that "
    "changes with power. Leave a margin on every rating.",
    "<b>Band-pass / band-pass duplexers</b> need a gap between the bands (Section 3.12). "
    "Chebyshev arms need an odd order, and Bessel and Gaussian arms are limited to order 8. "
    "The junction compensation retunes only the first resonator of each arm, so close bands "
    "still match worse than either arm alone.",
    "<b>Orders above about 12</b> are allowed by the synthesis but are limited in the GUI. "
    "Polynomial expansion loses precision at very high orders.",
])

# ------------------------------------------------------------------ 9 refs
story.append(P("9. References", h1))
for r in [
    "G. L. Matthaei, L. Young and E. M. T. Jones, <i>Microwave Filters, Impedance-Matching "
    "Networks, and Coupling Structures</i>, McGraw-Hill, 1964. Prototype tables and "
    "singly-terminated designs.",
    "A. I. Zverev, <i>Handbook of Filter Synthesis</i>, Wiley, 1967. Element tables and "
    "complementary diplexer design.",
    "A. B. Williams and F. J. Taylor, <i>Electronic Filter Design Handbook</i>, McGraw-Hill.",
    "W. E. Thomson, \u201cDelay networks having maximally flat frequency characteristics,\u201d "
    "<i>Proc. IEE</i>, Part III, vol. 96, pp. 487–490, 1949. The Bessel (Thomson) response.",
    "R. Saal and E. Ulbrich, \u201cOn the design of filters by synthesis,\u201d <i>IRE Trans. Circuit "
    "Theory</i>, vol. CT-5, pp. 284–327, Dec. 1958. Zero-shifting synthesis of ladders with "
    "finite transmission zeros.",
    "RF_filter_LC_designer_GUI (rev34 and later), the companion RF filter designer whose Monte "
    "Carlo method (per-part tolerances, uniform or Gaussian draws, all curves or extremes) the "
    "diplexer's tolerance analysis follows.",
    "ladder_asc.py, the companion LTspice ladder-schematic generator whose drawing method the "
    ".asc export uses.",
    "D. M. Pozar, <i>Microwave Engineering</i>, Wiley. Insertion-loss method, scaling and "
    "S-parameters.",
]:
    story.append(Paragraph(r, bullet, bulletText="•"))

# Keep each heading (or run of headings) together with the block that follows it,
# so a heading never ends a page on its own.
def _is_heading(fl):
    return isinstance(fl, Paragraph) and fl.style.name in ("h1", "h2")

_fixed, _i = [], 0
while _i < len(story):
    if _is_heading(story[_i]):
        group = []
        while _i < len(story) and _is_heading(story[_i]):
            group.append(story[_i]); _i += 1
        if _i < len(story):
            group.append(story[_i]); _i += 1
        _fixed.append(KeepTogether(group))
    else:
        _fixed.append(story[_i]); _i += 1
story = _fixed

doc = Doc(os.path.join(HERE, "README.pdf"), pagesize=letter,
          leftMargin=inch, rightMargin=inch, topMargin=0.85 * inch, bottomMargin=0.9 * inch,
          title=f"LC Diplexer Designer {VERSION} — README", subject="Capabilities, usage and theory",
          author="LC Diplexer Designer")
doc.multiBuild(story, onFirstPage=on_first_page, onLaterPages=on_page)
print("built")
