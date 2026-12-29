"""Draw the README figures from docs/figures/data.json.

uv run --no-project --with matplotlib==3.10.3 python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, GRAY = "#257de0", "#b4b4b4"
PALE_BLUE, PALE_GRAY, EDGE = "#e8f1fd", "#f5f5f5", "#d0d0d0"

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, metadata={"Software": None})
    plt.close(fig)


def canvas(height):
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, width, height, title, text="", blue=False):
    shape = "round,pad=0,rounding_size=0.1"
    fill, edge = (PALE_BLUE, BLUE) if blue else (PALE_GRAY, EDGE)
    ax.add_patch(
        FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor=fill, edgecolor=edge)
    )
    ax.text(x + 0.14, y + height - 0.17, title, fontsize=10.5, fontweight="bold", va="top")
    ax.text(
        x + 0.14, y + height - 0.5, text, fontsize=9, color="#444444", va="top", linespacing=1.5
    )


def arrow(ax, start, end, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            color=SOFT,
            linewidth=1.3,
            linestyle="--" if dashed else "-",
            shrinkA=0,
            shrinkB=0,
        )
    )


def pipeline():
    fig, ax = canvas(5.35)
    ax.text(
        0.2, 5.15, "From a question to a cited report", fontsize=15, fontweight="bold", va="top"
    )
    note = "Blue steps ask a language model. Gray steps use only public databases or fixed rules."
    ax.text(0.2, 4.78, note, fontsize=10.5, color=SOFT, va="top")
    width, height, step = 2.1, 1.3, 2.5
    top, middle, bottom = 3.1, 1.45, 0.2
    first = [
        ("1. Understand", "Splits the question into\nsearch terms", True),
        ("2. Search PubMed", "Finds studies and\nabstracts", False),
        ("3. Add details", "DOI, publisher and\ncitations from CrossRef", False),
        ("4. Read", "Takes the facts from\neach abstract", True),
    ]
    for i, (title, text, blue) in enumerate(first):
        box(ax, 0.2 + i * step, top, width, height, title, text, blue)
        if i:
            arrow(ax, (0.2 + i * step - 0.36, top + 0.65), (0.2 + i * step - 0.04, top + 0.65))
    second = [
        ("8. Report", "Shown in the web page\nor sent by the API", False),
        ("7. Write and check", "Citations outside the\nfound studies are removed", True),
        ("6. Compare", "Where the studies agree\nand disagree", True),
        ("5. Grade", "Level by fixed rules,\nrisk of bias by the model", True),
    ]
    for i, (title, text, blue) in enumerate(second):
        box(ax, 0.2 + i * step, middle, width, height, title, text, blue)
        if i:
            arrow(
                ax, (0.2 + i * step - 0.04, middle + 0.65), (0.2 + i * step - 0.36, middle + 0.65)
            )
    x = 0.2 + 3 * step + width / 2
    arrow(ax, (x, top - 0.04), (x, middle + height + 0.04))
    shape = "round,pad=0,rounding_size=0.1"
    ax.add_patch(
        FancyBboxPatch((0.2, bottom), 9.6, 0.85, boxstyle=shape, facecolor="white", edgecolor=EDGE)
    )
    stack = (
        "FastAPI and Streamlit   |   PostgreSQL for results   |   Redis cache   |   Docker Compose"
    )
    ax.text(5, bottom + 0.56, "Runs on", fontsize=9, color=SOFT, ha="center", va="center")
    ax.text(5, bottom + 0.28, stack, fontsize=10, ha="center", va="center")
    save(fig, "pipeline.png")


def models(data):
    rows = data["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.96, top=0.68, bottom=0.1, wspace=0.12)
    title = "gpt-6-luna: the lowest price, and few unsupported statements"
    fig.text(0.02, 0.955, title, fontsize=15, fontweight="bold", va="top")
    note = (
        "19 real reports with 5 studies each. List prices. Read by an AI model, not by a clinician."
    )
    fig.text(0.02, 0.865, note, fontsize=10.5, color=SOFT, va="top")
    cents = [row["cost_usd"] * 100 for row in rows]
    wrong = [row["unsupported"] / row["reports"] for row in rows]
    counts = [
        f"{w:.1f}  ({row['unsupported']} in {row['reports']} reports)"
        for w, row in zip(wrong, rows)
    ]
    panels = [
        ("Cost per report, US cents", cents, [f"{c:.1f}" for c in cents], 7),
        ("Unsupported statements per report", wrong, counts, 12.5),
    ]
    for ax, (title, values, labels, limit) in zip(axes, panels):
        colors = [BLUE if "luna for everything" in row["name"] else GRAY for row in rows]
        ax.barh(range(len(rows)), values, height=0.55, color=colors)
        for y, (value, label) in enumerate(zip(values, labels)):
            ax.text(value + limit * 0.015, y, label, va="center")
        ax.set_title(title, loc="left", fontsize=10.5, pad=8)
        ax.set_xlim(0, limit)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
    names = [row["name"].replace(", final", ",\nfinal") for row in rows]
    axes[0].set_yticks(range(len(rows)), names)
    axes[0].invert_yaxis()
    save(fig, "models.png")


def full_runs(data):
    fig, ax = canvas(4.7)
    title = "Nine full runs: each failure led to a fix"
    ax.text(0.2, 4.5, title, fontsize=15, fontweight="bold", va="top")
    note = "The same question every time, with my local model for extraction. Pass rules written first."
    ax.text(0.2, 4.13, note, fontsize=10.5, color=SOFT, va="top")
    marks = {"passed": "Passed", "failed": "Failed", "not scored": "Not scored"}
    for row, runs in enumerate(data["rounds"]):
        y = 2.6 - row * 1.2
        ax.text(0.2, y + 0.52, f"Round {row + 1}", fontsize=11, fontweight="bold", va="center")
        for column, (state, reason) in enumerate(runs):
            x = 1.3 + column * 2.87
            box(ax, x, y, 2.75, 1.05, marks[state], reason, state == "passed")
    save(fig, "full_runs.png")


if __name__ == "__main__":
    data = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
    pipeline()
    models(data["models"])
    full_runs(data["full_runs"])
