"""Figure style of the paper: sizes, fonts, colours, and saving with a text check."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.text import Text  # noqa: E402

MM = 1 / 25.4
DOUBLE = 190 * MM  # full page width (inches)
TICK, LABEL, PANEL = 7, 8, 9  # font sizes (pt)

_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Helvetica") if f in _fonts), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": TICK, "axes.labelsize": LABEL, "axes.titlesize": LABEL,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": TICK, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "legend.columnspacing": 1.0, "legend.handletextpad": 0.4,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 0.9, "lines.markersize": 3.5,
    "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",  # embed TrueType fonts
    "figure.constrained_layout.h_pad": 2 / 72, "figure.constrained_layout.w_pad": 2 / 72,
    "figure.constrained_layout.hspace": 0.04, "figure.constrained_layout.wspace": 0.04,
})

# Colours: Paul Tol's colour-blind safe schemes.
MODEL_COLOR = {"xgboost_scaled": "#332288", "lstm": "#44AA99"}
RIDGE_COLOR = "#EE7733"
RAIN_COLOR = "#77AADD"
REGIME_COLOR = {"mixed": "#4477AA", "snowmelt-dominated": "#EE6677"}
REGIME_LABEL = {"mixed": "Mixed", "snowmelt-dominated": "Snowmelt-dominated"}
CHANGE_COLOR = {"forcing": "#4477AA", "architecture": "#AA3377", "representation": "#228833", "protocol": "#CC6677",
                "soil": "#CCBB44"}
_cividis = plt.get_cmap("cividis")
VARIABLE_COLOR = {"logQ": "black", "P": "#77AADD", "T2m": "#EE8866", "SM1": _cividis(0.2), "SM2": _cividis(0.42),
                  "SM3": _cividis(0.64), "SM4": _cividis(0.86)}
PERSISTENCE = dict(color="black", ls=(0, (3.5, 2)), lw=0.9)
OBSERVED = dict(color="black", ls="-", lw=1.0)


def figure(height_mm: float):
    return plt.figure(figsize=(DOUBLE, height_mm * MM), layout="constrained")


def panel_letters(axes, shift: bool = True) -> None:
    """(a), (b), ... in bold above each axes; with shift, moved left over the y tick labels when saving."""
    for ax, letter in zip(axes, "abcdefgh"):
        ax.set_title(f"({letter})", loc="left", fontsize=PANEL, fontweight="bold", pad=7, x=0)
    axes[0].figure._letter_axes = list(axes) if shift else []


def _shift_letters(fig) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in getattr(fig, "_letter_axes", []):
        box = ax.yaxis.get_tightbbox(r) or ax.get_window_extent(r)
        x0 = min(box.x0, ax.get_window_extent(r).x0)
        ax._left_title.set_x(ax.transAxes.inverted().transform((x0, 0))[0])


def check_text(fig) -> dict:
    """Smallest font size and overlapping labels of the drawn figure (tick labels outside the view excluded)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            drawn = set(axis._update_ticks()) if axis.get_visible() and ax.get_visible() else set()
            hidden |= {id(t) for tk in axis.get_major_ticks() + axis.get_minor_ticks() if tk not in drawn
                       for t in (tk.label1, tk.label2)}
    boxes = [(t, t.get_window_extent(r)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    boxes = [(t, b) for t, b in boxes if b.width > 0 and b.height > 0]
    overlaps = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:]
                if min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 0.5 and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 0.5]
    return {"min_font_pt": min(t.get_fontsize() for t, _ in boxes), "overlapping_labels": overlaps}


def save(fig, path: Path) -> dict:
    """PDF (vector, fonts embedded) and PNG at 600 dpi."""
    _shift_letters(fig)
    check = check_text(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=600)
    plt.close(fig)
    return check
