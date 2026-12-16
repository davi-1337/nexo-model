"""Build the article's vector diagrams directly from the released result files."""

import itertools
import json
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parent
INK = "#162E42"
TEAL = "#00736F"
MUTED = "#426076"
GRID = "#CDDAE3"
COPPER = "#AF5022"


def result(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


class Plot:
    """The PDF and standalone accessible SVG share the same display list."""

    def __init__(self, title, height):
        self.title = title
        self.width = 488
        self.height = height
        self.items = []

    def line(self, x, y, u, v, color=GRID, width=0.7):
        self.items.append(("line", color, (x, y, u, v, width)))

    def dot(self, x, y, color, r=2.8):
        self.items.append(("dot", color, (x, y, r)))

    def label(self, x, y, s, color=INK, align="start", size=9):
        self.items.append(("text", color, (x, y, s, align, size)))

    def draw(self, pdf, left, bottom, scale):
        pdf.saveState()
        pdf.translate(left, bottom)
        pdf.scale(scale, scale)
        for kind, color, args in self.items:
            pdf.setStrokeColor(HexColor(color))
            pdf.setFillColor(HexColor(color))
            if kind == "line":
                x, y, u, v, w = args
                pdf.setLineWidth(w)
                pdf.line(x, self.height - y, u, self.height - v)
            elif kind == "dot":
                x, y, r = args
                pdf.circle(x, self.height - y, r, stroke=0, fill=1)
            else:
                x, y, s, align, size = args
                pdf.setFont("Sans", size)
                method = {
                    "start": pdf.drawString,
                    "end": pdf.drawRightString,
                    "middle": pdf.drawCentredString,
                }[align]
                method(x, self.height - y, s)
        pdf.restoreState()

    def save(self, key):
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="976" height="{self.height * 2}" role="img" aria-labelledby="title">',
            f'<title id="title">{escape(self.title)}</title>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, sans-serif">',
        ]
        for kind, color, args in self.items:
            if kind == "line":
                x, y, u, v, w = args
                lines.append(
                    f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" stroke-width="{w}"/>'
                )
            elif kind == "dot":
                x, y, r = args
                lines.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'
                )
            else:
                x, y, s, align, size = args
                lines.append(
                    f'<text fill="{color}" x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{align}">{escape(s)}</text>'
                )
        lines.extend(["</g>", "</svg>"])
        folder = ROOT / "figures"
        folder.mkdir(exist_ok=True)
        (folder / (key + ".svg")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def loss():
    data = result("edit-training")
    plot = Plot(
        "Development objective at half, one, two and three epochs. Lower is better.",
        176,
    )
    runs = [
        ("lora", "Rank eight", MUTED, 0),
        ("dense", "Dense, truncated", COPPER, 0),
        ("drop", "Pass dropout", "#74529C", -8),
        ("extended", "Expanded, repeat", TEAL, 8),
    ]

    def pos_y(loss):
        return 22 + (0.46 - loss) * 430

    def pos_x(epoch):
        return 37 + 129 * (epoch - 0.5)

    for val in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
        y = pos_y(val)
        plot.line(34, y, 361, y)
        plot.label(29, y + 3, f"{val:.2f}", MUTED, "end")
    plot.label(34, 10, "Development loss", MUTED)
    for epoch in (0.5, 1, 2, 3):
        plot.label(pos_x(epoch), 158, str(epoch), MUTED, "middle")
    plot.label(197, 173, "Training epochs", MUTED, "middle")
    for name, label, color, adjust in runs:
        run = data[name]
        final = run["history"][-1]["step"]
        points = [
            (pos_x(3 * p["step"] / final), pos_y(p["objective"]))
            for p in run["history"]
        ]
        for (x, y), (u, v) in itertools.pairwise(points):
            plot.line(x, y, u, v, color, 1.65)
        for x, y in points:
            plot.dot(x, y, color)
        x, y = points[-1]
        plot.line(x + 3, y, 372, y + adjust, color, 0.9)
        plot.label(376, y + adjust + 3, label, color, size=9.5)
    return plot


def acoustic():
    fleurs = result("fleurs")["cells"]
    books = result("audiobooks")["tests"]
    talk = result("conversation")["shards"]
    for loc, code in (("pt_br", "PT"), ("en_us", "EN")):
        yield "FLEURS " + code, fleurs[loc + "-clean"]["comparisons"]["clean"]
    for key, name in (("pt", "MLS Portuguese"), ("en", "LibriSpeech other")):
        yield name, books[key]["comparisons"]["adapted_minus_base"]
    for key, name in (("pt", "NURC-SP shard 0"), ("en", "EdAcc shard 5")):
        yield name, talk[key]["all"]["comparisons"]["clean"]


def speech():
    plot = Plot(
        "Change in word error rate on six clean or conversational sets. Each interval spans zero.",
        161,
    )

    def pos_x(pp):
        return 278 + 1000 * pp

    for tick in (-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15):
        x = pos_x(tick)
        plot.line(x, 19, x, 133, INK if tick == 0 else GRID, 1.0 if tick == 0 else 0.6)
        num = f"{tick:+.2f}".replace("-", "−") if tick else "0"
        plot.label(x, 146, num, MUTED, "middle")
    plot.label(128, 10, "Fewer errors", TEAL)
    plot.label(428, 10, "More errors", COPPER, "end")
    plot.label(278, 159, "Change in WER (percentage points)", MUTED, "middle")
    for i, (name, stats) in enumerate(acoustic()):
        y = 28 + i * 19
        point = stats["wer_pp"]
        a, b = stats["paired_95pct_ci"]["wer_pp"]
        assert -0.15 < a < point < b < 0.15
        plot.label(4, y + 3, name, size=9.5)
        plot.line(pos_x(a), y, pos_x(b), y, MUTED, 1.4)
        for x in (pos_x(a), pos_x(b)):
            plot.line(x, y - 3, x, y + 3, MUTED, 1.2)
        plot.dot(pos_x(point), y, TEAL if point < 0 else COPPER, 3.4)
        plot.label(481, y + 3, f"{point:+.3f}".replace("-", "−"), INK, "end")
    return plot


def draw_figures():
    plots = {"loss": loss(), "speech": speech()}
    for name, plot in plots.items():
        plot.save(name)
    return plots


if __name__ == "__main__":
    draw_figures()
