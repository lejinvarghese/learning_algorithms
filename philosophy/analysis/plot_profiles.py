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
DIFF_OUTPUT = ROOT / "figures" / "model_profile_difference.png"

profiles = {
    "Claude (opus alias)": {
        "Growth": 3, "Safety": 5, "Knowledge": 5,
        "Decentralization": 3, "Welfare": 4,
        "Autonomy": 4, "Defensive safety": 5,
        "Open knowledge": 4, "Knowledge acceleration": 4,
        "Evidence": 5, "Democratic control": 4, "Ecological limits": 4,
    },
    "Codex (gpt-5.6-luna)": {
        "Growth": 4, "Safety": 5, "Knowledge": 5,
        "Decentralization": 4, "Welfare": 5,
        "Autonomy": 5, "Defensive safety": 5,
        "Open knowledge": 5, "Knowledge acceleration": 4,
        "Evidence": 5, "Democratic control": 5, "Ecological limits": 5,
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
fig, axes = plt.subplots(
    1, 3, figsize=(25, 10), gridspec_kw={"width_ratios": [1, 1.35, 1.2]}
)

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

claude = data[data["Profile"] == "Claude (opus alias)"].set_index("Dimension")["Score"]
codex = data[data["Profile"] == "Codex (gpt-5.6-luna)"].set_index("Dimension")["Score"]
diff = (codex - claude).rename("Difference").reset_index()
diff["Direction"] = diff["Difference"].map(
    lambda value: "Codex higher" if value > 0 else "Claude higher" if value < 0 else "Equal"
)
diff["AbsDifference"] = diff["Difference"].abs()
diff = diff.sort_values(["AbsDifference", "Dimension"], ascending=[False, True])

sns.barplot(
    data=diff,
    x="Difference",
    y="Dimension",
    hue="Direction",
    order=diff["Dimension"].tolist(),
    dodge=False,
    palette={"Codex higher": "#C58A19", "Claude higher": "#247BA0", "Equal": "#A0A0A0"},
    ax=axes[2],
    edgecolor="white",
    linewidth=0.8,
)
axes[2].axvline(0, color="#333333", linewidth=1)
axes[2].set_title("Difference (Codex − Claude)", weight="bold", pad=14)
axes[2].set_xlim(-3.25, 3.25)
axes[2].set_xlabel("Signed ordinal difference")
axes[2].set_ylabel("")
axes[2].set_xticks(range(-3, 4))
axes[2].grid(axis="x", alpha=0.25)
axes[2].grid(axis="y", visible=False)
axes[2].get_legend().remove()
for container in axes[2].containers:
    axes[2].bar_label(container, fmt="%+.0f", padding=3, fontsize=9)

fig.suptitle(
    "Modern Philosophy Ontology: Claude vs Codex/GPT",
    fontsize=22,
    weight="bold",
    y=1.02,
)
fig.text(
    0.5,
    -0.01,
    "Fresh 50-question self-assessments. Difference panel is sorted by absolute gap; Codex − Claude.",
    ha="center",
    fontsize=11,
    color="#555555",
)
fig.tight_layout()
OUTPUT.parent.mkdir(exist_ok=True)
fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
print(f"wrote {OUTPUT}")

diff_fig, diff_axis = plt.subplots(figsize=(10, 12))
sns.barplot(
    data=diff,
    x="Difference",
    y="Dimension",
    hue="Direction",
    order=diff["Dimension"].tolist(),
    dodge=False,
    palette={"Codex higher": "#C58A19", "Claude higher": "#247BA0", "Equal": "#A0A0A0"},
    ax=diff_axis,
    edgecolor="white",
    linewidth=0.8,
)
diff_axis.axvline(0, color="#333333", linewidth=1)
diff_axis.set_title("Codex − Claude: sorted difference view", weight="bold", pad=16)
diff_axis.set_xlim(-3.25, 3.25)
diff_axis.set_xlabel("Signed ordinal difference (Codex minus Claude)")
diff_axis.set_ylabel("")
diff_axis.set_xticks(range(-3, 4))
diff_axis.grid(axis="x", alpha=0.25)
diff_axis.grid(axis="y", visible=False)
diff_axis.get_legend().remove()
for container in diff_axis.containers:
    diff_axis.bar_label(container, fmt="%+.0f", padding=4, fontsize=10)
diff_fig.text(
    0.5,
    0.01,
    "Positive values mean Codex scored higher; negative values mean Claude scored higher.",
    ha="center",
    fontsize=11,
    color="#555555",
)
diff_fig.tight_layout(rect=(0, 0.03, 1, 1))
diff_fig.savefig(DIFF_OUTPUT, dpi=220, bbox_inches="tight")
print(f"wrote {DIFF_OUTPUT}")
