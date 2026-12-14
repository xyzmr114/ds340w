"""System diagram for the DS 340W final report.

Single-column figure: the data path from open Sentinel-2 scenes to the scored
forecast, with the model families and the evaluation mask. Styling matches the
result and study-area figures (same ink colours, DejaVu Sans).

Usage: python -B fig_pipeline.py -> ../figures/fig_pipeline.{pdf,png}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(OUT, exist_ok=True)

ink, ink2 = "#0b0b0b", "#52514e"
blue, green = "#2a78d6", "#1baf7a"
wash = "#f7f6f3"

W, H = 3.5, 4.3
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(y, h, text, edge=ink2, fill="white", size=6.4):
    ax.add_patch(FancyBboxPatch((0.04, y), 0.92, h,
                                boxstyle="round,pad=0.010,rounding_size=0.018",
                                linewidth=0.9, edgecolor=edge, facecolor=fill, zorder=2))
    ax.text(0.5, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=ink, linespacing=1.45, zorder=3)


def arrow(y0, y1):
    ax.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.9, color=ink2, zorder=1))


box(0.870, 0.105,
    "Sentinel-2 L2A scenes, 2018 to 2025\nEarth Search STAC, 20 m, five-day revisit\ncloud mask with the scene classification layer",
    edge=blue)
arrow(0.870, 0.820)

box(0.715, 0.105,
    "Per block and season: 14 dekadal\nmedian composites of NDTI, NDVI and\nfour bands over clear observations",
    edge=blue)
arrow(0.715, 0.665)

box(0.530, 0.135,
    "Inputs: NDTI, NDVI and bands for six dekads,\nclear counts, season-to-date NDVI maximum\nTarget: NDTI at lead 1, 2 or 3 dekads\nscored where cropland is clear and NDVI below 0.30",
    fill=wash)
arrow(0.530, 0.485)

box(0.310, 0.175,
    "Training-free: persistence, climatology, non-green persistence,\nsix-dekad mean, seasonal persistence\n\nFeature models: ridge, quantile gradient boosting\n\nNeural models: ConvLSTM (759k), Earthformer (8.7M)",
    size=5.9)
arrow(0.310, 0.265)

box(0.130, 0.135,
    "Pooled MAE, RMSE, bias and 80% coverage\nBlock-level Wilcoxon tests and a super-block bootstrap\n50.1 million scored pixel forecasts on 32 test blocks",
    edge=green)

ax.text(0.5, 0.075, "Train 2018 to 2022   |   Validation 2023   |   Test 2024 and 2025",
        fontsize=5.8, color=ink2, ha="center")
ax.text(0.5, 0.035, "Super-block split by seed 340, fixed before any target was examined",
        fontsize=5.5, color=ink2, ha="center", style="italic")

fig.savefig(os.path.join(OUT, "fig_pipeline.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=400, bbox_inches="tight", pad_inches=0.02)
print("wrote", os.path.join(OUT, "fig_pipeline.pdf"))
