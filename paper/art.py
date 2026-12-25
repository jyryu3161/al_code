"""Plotting helpers for the four primary-screen figures."""

import xml.etree.ElementTree as ET

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from ng_plot_kit import NG_PALETTE, add_panel_label, apply_ng_style, save_dual

apply_ng_style()
C = NG_PALETTE
NAVY, BLUE, TEAL, RED, AMBER, PURPLE, SKY, SLATE, LIGHT, INK = [
    C[k]
    for k in [
        "navy",
        "blue",
        "teal",
        "vermilion",
        "amber",
        "purple",
        "sky",
        "slate",
        "light_gray",
        "ink",
    ]
]
GREEN = "#007B61"
PALE = "#F2F6F9"
GRAY = "#8494A5"
MUTED = "#476279"
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "aldock-01",
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "text.color": INK,
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": SLATE,
        "axes.unicode_minus": True,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.labelpad": 3,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.3,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0.2,
        "savefig.dpi": 500,
        "savefig.bbox": None,
        "savefig.pad_inches": 0,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "lines.linewidth": 1.25,
        "lines.markersize": 3.6,
        "mathtext.fontset": "dejavusans",
    }
)
TARGETS = ["STK33", "MAP2K4"]


def start(height=118):
    return plt.figure(figsize=(180 / 25.4, height / 25.4), dpi=130)


def axis(fig, rect, letter=None, title="", dx=0.067, pad=7):
    ax = fig.add_axes(rect)
    if letter:
        add_panel_label(
            ax,
            letter,
            x=-dx / rect[2],
            y=1 + pad / (fig.get_figheight() * 72 * rect[3]),
            fontsize=9.5,
        )
    if title:
        ax.set_title(title, loc="left", pad=pad, fontsize=8.2, fontweight="bold", color=NAVY)
    return ax


def label_header(fig, y, letter, title, x=0.024):
    fig.text(x, y, letter, size=9.5, ha="left", va="baseline", weight="bold")
    fig.text(
        x + 0.036,
        y,
        title,
        size=8.5,
        ha="left",
        va="baseline",
        weight="bold",
        color=NAVY,
    )


def grid(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(True, axis=direction, which="major", color=LIGHT, linewidth=0.48, alpha=0.78)


def line(fig, x1, y1, x2, y2, color=LIGHT, width=0.55):
    fig.add_artist(
        Line2D([x1, x2], [y1, y2], color=color, linewidth=width, transform=fig.transFigure)
    )


def draw_structure(ax, smi, width=580, height=300):
    """Use RDKit vector shapes in the plot, preserving the graph's bond orders."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from svgpath2mpl import parse_path

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError("Invalid depicted molecule")
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opt = drawer.drawOptions()
    opt.padding = 0.035
    opt.bondLineWidth = 2.7
    opt.minFontSize = 19
    opt.clearBackground = False
    opt.updateAtomPalette(
        {
            6: (0.08, 0.17, 0.28),
            7: (0, 0.38, 0.66),
            8: (0.76, 0.25, 0),
            16: (0.62, 0.43, 0.01),
            9: (0, 0.48, 0.36),
        }
    )
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    root = ET.fromstring(drawer.GetDrawingText())
    for el in root.iter():
        if not el.tag.endswith("path"):
            continue
        props = dict(
            part.strip().split(":", 1) for part in el.get("style", "").split(";") if ":" in part
        )
        fc = el.get("fill", props.get("fill", "none"))
        ec = el.get("stroke", props.get("stroke", "none"))
        lw = float(props.get("stroke-width", "0").replace("px", ""))
        scale = (ax.get_position().width * ax.figure.get_figwidth() * 72) / width
        ax.add_patch(
            PathPatch(
                parse_path(el.attrib["d"]),
                edgecolor=ec,
                facecolor=fc,
                lw=max(lw * scale, 0.45),
                capstyle="round",
                joinstyle="round",
            )
        )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")


def finish(f, num, out):
    stem = out / f"Figure_{num}"
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    for node in f.findobj(mpl.text.Text):
        if not node.get_visible() or not node.get_text().strip():
            continue
        box = node.get_window_extent(renderer=renderer)
        if (
            box.width > 1
            and box.height > 1
            and not f.bbox.contains(box.x0, box.y0)
            or (box.width > 1 and box.height > 1 and not f.bbox.contains(box.x1, box.y1))
        ):
            raise ValueError(f"Figure {num} text outside: {node.get_text()}")
    f.savefig(
        stem.with_suffix(".pdf"),
        dpi=500,
        metadata={"CreationDate": None, "Creator": "ALDock"},
    )
    save_dual(f, str(stem), dpi=600)
    print(stem.name, flush=True)
