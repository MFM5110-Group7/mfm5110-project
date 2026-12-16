"""Two aligned charts of paired volatility forecast losses."""

import os
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.dates as md
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt

from .comparisons import OUT

if os.getenv("TNR_DIR"):
    for path in Path(os.environ["TNR_DIR"]).glob("*.[Tt][Tt][Ff]"):
        fm.fontManager.addfont(path)
font = "Times New Roman" if "Times New Roman" in fm.get_font_names() else "DejaVu Serif"
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 9.4,
        "text.color": "black",
        "axes.unicode_minus": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "lines.solid_capstyle": "round",
    }
)
teal, rust = "#006E70", "#AB4622"


def draw(df, field, filename, limits, ticks, title, fmt):
    f, ax = plt.subplots(figsize=(6.28, 1.82))
    f.subplots_adjust(left=0.081, right=0.932, top=0.813, bottom=0.169)
    dates = df.index
    s = df[field]
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_yticklabels([fmt.format(x).replace("-", "−") if x else "0" for x in ticks])
    xs = [
        "2023-01-03",
        "2023-05-04",
        "2023-09-01",
        "2024-01-02",
        "2024-05-06",
        "2024-09-02",
        "2024-12-31",
    ]
    ax.set_xticks(pd.to_datetime(xs), ["Jan 2023", "May", "Sep", "Jan 2024", "May", "Sep", "Dec"])
    ax.tick_params(length=0, pad=4, labelsize=9)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#d6dcde", linewidth=0.45)
    ax.axvspan(pd.Timestamp("2024-09-01"), pd.Timestamp("2024-10-31"), color="#e9edef", zorder=0)
    ax.axhline(0, lw=0.7, color="#54595c")
    ax.fill_between(dates, s, 0, where=s.ge(0), interpolate=True, facecolor=teal, alpha=0.15)
    ax.fill_between(dates, s, 0, where=s.lt(0), interpolate=True, facecolor=rust, alpha=0.13)
    for a, b, c in [(0, limits[1], teal), (limits[0], 0, rust)]:
        (line,) = ax.plot(dates, s, color=c, lw=1.3)
        line.set_clip_path(
            mpl.patches.Rectangle(
                (md.date2num(dates[0]), a),
                md.date2num(dates[-1]) - md.date2num(dates[0]),
                b - a,
                transform=ax.transData,
            )
        )
    f.text(0.02, 0.923, title, weight="bold", ha="left", va="center", size=10)
    for x, c, st in [(0.51, teal, "EGARCH-t ahead"), (0.786, rust, "EWMA ahead")]:
        f.add_artist(
            mpl.lines.Line2D([x, x + 0.027], [0.923, 0.923], lw=2.5, c=c, transform=f.transFigure)
        )
        f.text(x + 0.04, 0.923, st, size=9.3, va="center")

    def label(date, desc, offset, vert="center"):
        y = s.loc[date]
        ax.scatter(
            [pd.Timestamp(date)],
            [y],
            s=15,
            c=teal if y > 0 else rust,
            edgecolors="white",
            linewidths=0.55,
            zorder=5,
        )
        ax.annotate(
            desc,
            xy=(pd.Timestamp(date), y),
            xytext=offset,
            textcoords="offset points",
            ha="right",
            va=vert,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "lw": 0.58, "color": "#333", "shrinkB": 3},
            bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.92},
        )

    if field == "cum_gain":
        label(s.idxmin(), f"{s.idxmin().day} {s.idxmin():%b}   −{abs(s.min()):.2f}", (-38, 5))
        lead = s[s > 0].index[0]
        label(lead, f"{lead:%d %b}   First lead", (-30, 13))
        ax.text(
            1.006,
            (s.iloc[-1] - limits[0]) / (limits[1] - limits[0]),
            f"{s.iloc[-1]:+.2f}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=8.5,
        )
    else:
        label(s.idxmax(), f"{s.idxmax():%d %b}   {s.max():+.2f}", (-39, -3))
        label(s.idxmin(), f"{s.idxmin().day} {s.idxmin():%b}   −{abs(s.min()):.2f}", (-33, -1))
    f.savefig(OUT / filename, dpi=400, facecolor="white")
    plt.close(f)


def main():
    df = pd.read_csv(OUT / "figure_paths.csv", index_col="date", parse_dates=True)
    draw(
        df,
        "relative_RMSE",
        "figure5.png",
        (-0.265, 0.549),
        [-0.2, 0, 0.2, 0.4],
        "22-day RMSE gap (percentage points)",
        "{:.1f}",
    )
    draw(
        df,
        "cum_gain",
        "figure6.png",
        (-52, 20),
        [-45, -30, -15, 0, 15],
        "Cumulative squared-error gap (pp²)",
        "{:.0f}",
    )
