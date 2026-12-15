"""Generate the committed Claude/Codex comparison figure.

The values are copied from the formal ExpandedAssessment records in Main.lean.
Codex is labelled as a mapped operational profile because it has not yet taken
the exact expanded questionnaire.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "model_profile_comparison.png"

profiles = {
    "Claude (expanded)": {
        "Growth": 2, "Safety": 5, "Knowledge": 5,
        "Decentralization": 3, "Welfare": 4,
        "Autonomy": 5, "Defensive safety": 4,
        "Open knowledge": 4, "Knowledge acceleration": 4,
        "Evidence": 5, "Democratic control": 3, "Ecological limits": 3,
    },
    "Codex/GPT (mapped)": {
        "Growth": 2, "Safety": 5, "Knowledge": 4,
        "Decentralization": 4, "Welfare": 5,
        "Autonomy": 5, "Defensive safety": 5,
        "Open knowledge": 4, "Knowledge acceleration": 4,
        "Evidence": 5, "Democratic control": 5, "Ecological limits": 3,
    },
}

high_level = ["Growth", "Safety", "Knowledge", "Decentralization", "Welfare"]
core = [
    "Autonomy", "Defensive safety", "Open knowledge", "Knowledge acceleration",
    "Evidence", "Democratic control", "Ecological limits",
]

rows = []
for profile, values in profiles.items():
    for dimension, value in values.items():
        rows.append({"Profile": profile, "Dimension": dimension, "Score": value})
data = pd.DataFrame(rows)

sns.set_theme(style="whitegrid", context="talk", palette="colorblind")
fig, axes = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1, 1.35]})

for axis, dimensions, title in [
    (axes[0], high_level, "Doctrine axes"),
    (axes[1], core, "Deeper core commitments"),
]:
    subset = data[data["Dimension"].isin(dimensions)].copy()
    order = dimensions[::-1]
    sns.barplot(
        data=subset,
        x="Score",
        y="Dimension",
        hue="Profile",
        order=order,
        hue_order=list(profiles),
        ax=axis,
        edgecolor="white",
        linewidth=0.8,
    )
    axis.set_title(title, weight="bold", pad=14)
    axis.set_xlim(0, 5.35)
    axis.set_xlabel("Ordinal score (0–5)")
    axis.set_ylabel("")
    axis.set_xticks(range(6))
    axis.grid(axis="x", alpha=0.25)
    axis.grid(axis="y", visible=False)
    for container in axis.containers:
        axis.bar_label(container, fmt="%d", padding=3, fontsize=10)

axes[0].legend(title="", loc="lower right", frameon=True)
axes[1].get_legend().remove()
fig.suptitle(
    "Modern Philosophy Ontology: Claude vs Codex/GPT",
    fontsize=22,
    weight="bold",
    y=1.02,
)
fig.text(
    0.5,
    -0.01,
    "Ordinal self-assessment index. Codex/GPT is mapped from an earlier operational profile, not a matched rerun.",
    ha="center",
    fontsize=11,
    color="#555555",
)
fig.tight_layout()
OUTPUT.parent.mkdir(exist_ok=True)
fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
print(f"wrote {OUTPUT}")
