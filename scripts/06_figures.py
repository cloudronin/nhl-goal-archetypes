"""Export the article's derived tables and figures from the fitted model."""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path("outputs")
figures = Path("figures")
figures.mkdir(exist_ok=True)
contexts = out / "Team goal contexts.xlsx"
archetypes = out / "Goal archetypes.xlsx"
counts = pd.read_excel(contexts, sheet_name="Team by archetype")
net = pd.read_excel(contexts, sheet_name="Team net").set_index("Team")
clusters = pd.read_excel(archetypes, sheet_name="Archetypes")
clusters.to_csv("data/archetype_summary.csv", index=False)
counts.to_csv("data/team_archetype_context_counts.csv", index=False)
net.to_csv("data/team_context_net.csv")
pd.read_excel(archetypes, sheet_name="Model checks").to_csv(
    "data/model_checks.csv", index=False
)
pd.read_excel(out / "Team fingerprints.xlsx", sheet_name="Goal mix").to_csv(
    "data/team_fingerprints.csv", index=False
)
goals = pd.read_csv(out / "Goals with game context.csv")
goals[
    [
        "gameId",
        "eventId",
        "For",
        "Against",
        "Archetype",
        "distance",
        "netward_ft",
        "lateral_span_ft",
        "goalie_offset_ft",
        "strengthState",
        "within10s",
        "fiveOnFiveBeyondDraw",
        "isEmptyNetAgainst",
    ]
].to_csv("data/goal_assignments.csv", index=False, float_format="%.5f")
shutil.copyfile(out / "Representative puck paths.png", figures / "puck-paths.png")
order = [
    "Netward advance, goalie central",
    "Netward advance, goalie wide",
    "Short finish after puck moved back",
    "Wide lateral movement",
    "Long-range shot",
]
open_play = counts[counts.Context == "5v5 beyond 10s of draw"].pivot(
    index="Team", columns="Archetype", values="Net"
)
display = open_play[order].join(
    net[["Power play", "Within 10s of draw", "Into empty net"]]
)
fig, ax = plt.subplots(figsize=(10, 12))
ax.imshow(display, cmap="RdBu_r", vmin=-32, vmax=32, aspect="auto")
ax.set_xticks(
    range(8),
    [
        "Central\ngoalie",
        "Wide\ngoalie",
        "Puck\nmoved back",
        "Lateral\nmovement",
        "Long\nrange",
        "Power-play\nbalance",
        "After\ndraw",
        "Empty\nnet",
    ],
)
ax.xaxis.tick_top()
ax.set_yticks(range(len(display)), display.index)
ax.tick_params(length=0, pad=5)
ax.axvline(4.5, color="#222222", lw=2)
for (row, col), val in np.ndenumerate(display):
    ax.text(
        col,
        row,
        f"{val:+d}" if val else "0",
        ha="center",
        va="center",
        color="white" if abs(val) > 18 else "#111111",
        fontsize=9,
    )
fig.suptitle("Where each team gained and lost goals", fontsize=21, y=0.992)
fig.text(
    0.5,
    0.954,
    "Five-on-five, more than 10 seconds after a draw (left)   |   All applicable situations (right)",
    ha="center",
)
fig.text(
    0.5,
    0.012,
    "2025–26 regular season · Goals scored minus conceded · Situations overlap · Source: NHL_DB and NHL Stats",
    ha="center",
    fontsize=9,
)
fig.tight_layout(rect=[0, 0.027, 1, 0.938])
fig.savefig(figures / "team-differentials.png", dpi=165)
plt.close(fig)

assert len(goals) == 8086 and not goals.duplicated(["gameId", "eventId"]).any()
assert clusters.set_index("Archetype").loc[order, "goals"].tolist() == [
    1620,
    1595,
    1383,
    1279,
    1036,
]
assert len(display) == 32 and open_play.loc["COL", "Wide lateral movement"] == 31
