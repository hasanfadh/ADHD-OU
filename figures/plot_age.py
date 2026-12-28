from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Paths
base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "results/age_analysis/age_distribution.csv"
output_dir = base_dir / "results/age_analysis"

# Load age distribution
df = pd.read_csv(data_path)

ages = df["age"].astype(int)
adhd = df["ADHD"]
control = df["Control"]

# Figure configuration
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11
})

fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(len(ages))
width = 0.35

# Grouped bar chart
bars_adhd = ax.bar(
    x - width / 2,
    adhd,
    width,
    label=f"ADHD (n = {adhd.sum()})",
    color="#4878B5"
)

bars_control = ax.bar(
    x + width / 2,
    control,
    width,
    label=f"Control (n = {control.sum()})",
    color="#E29A51"
)

# Add values above non-zero bars
for bars in [bars_adhd, bars_control]:
    for bar in bars:
        height = bar.get_height()

        if height > 0:
            ax.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11
            )

# Axis labels and ticks
ax.set_xlabel("Age (years)")
ax.set_ylabel("Number of subjects")

ax.set_xticks(x)
ax.set_xticklabels(ages)
ax.set_yticks(np.arange(0, 11, 2))
ax.set_ylim(0, 11)

# Legend
ax.legend(loc="upper right", frameon=False)

# Grid and borders
ax.set_axisbelow(True)
ax.grid(axis="y", linestyle="--", alpha=0.25)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Adjust layout
fig.tight_layout()

# Save figure
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "age_distribution.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    output_dir / "age_distribution.svg",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()