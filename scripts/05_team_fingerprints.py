from pathlib import Path
import pandas as pd, numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from openpyxl.utils import get_column_letter

p = Path("outputs")
d = pd.read_csv(p / "Goal archetype assignments.csv")
names = [
    "Netward advance, goalie central",
    "Netward advance, goalie wide",
    "Short finish after puck moved back",
    "Wide lateral movement",
    "Long-range shot",
]
short = [
    "Central advance",
    "Wide-goalie advance",
    "Puck moved back",
    "Lateral movement",
    "Long range",
]
g = d[d.Archetype.isin(names)].copy()


def fingerprint(df):
    counts = [
        pd.crosstab(df[side], df.Archetype)[names].sort_index()
        for side in ["For", "Against"]
    ]
    return counts, np.hstack([x.div(x.sum(axis=1), axis=0) for x in counts])


counts, x = fingerprint(g)
teams = counts[0].index.to_numpy()


def mixdist(a, b):
    return cdist(a, b, "cityblock") * 25


base = g.Archetype.value_counts(normalize=True)[names].to_numpy()
dev = 100 * (x - np.tile(base, 2))
dist = mixdist(x, x)
np.fill_diagonal(dist, np.inf)
peer = dist.argmin(1)
league = mixdist(x, np.tile(base, 2)[None, :]).ravel()
early = g.gameId <= 2025020656
_, a = fingerprint(g[early])
_, b = fingerprint(g[~early])
ab = mixdist(a, b)
rank = (ab < ab.diagonal()[:, None]).sum(axis=1) + 1
rng = np.random.default_rng(42)
rr = np.arange(32)
null = np.array([ab[rr, rng.permutation(32)].mean() for _ in range(10000)])
print(
    "same",
    ab.diagonal().mean(),
    "null",
    null.mean(),
    "p",
    (1 + (null <= ab.diagonal().mean()).sum()) / 10001,
    "ranks",
    np.median(rank),
    sum(rank == 1),
)
summary = []
for i, t in enumerate(teams):

    def label(j):
        return f"{short[j % 5]} ({dev[i, j]:+.1f} pp)"

    summary.append(
        [
            t,
            *[int(tab.iloc[i].sum()) for tab in counts],
            label(abs(dev[i, :5]).argmax()),
            label(5 + abs(dev[i, 5:]).argmax()),
            league[i],
            teams[peer[i]],
            dist[i, peer[i]],
            int(rank[i]),
        ]
    )
s = pd.DataFrame(
    summary,
    columns=[
        "Team",
        "Classified GF",
        "Classified GA",
        "Scoring vs league",
        "Conceding vs league",
        "Distance from league (pp)",
        "Closest team",
        "Peer distance (pp)",
        "Half-season match rank / 32",
    ],
)
print(s.sort_values(s.columns[5], ascending=False).head(10).to_string(index=False))
print("nearest", np.unravel_index(dist.argmin(), dist.shape), dist.min())
cols = [f"{side} | {n}" for side in ["Score", "Concede"] for n in short]


def table(values):
    return (
        pd.DataFrame(values, index=teams, columns=cols)
        .rename_axis("Team")
        .reset_index()
    )


notes = [
    "2025–26 NHL regular season, including overtime. The five archetypes are fixed from the league-wide replay analysis. Shootouts excluded.",
    "Each side sums to 100% of its classified goals. The sample contains 6,913 classified goals, 665 other non-empty-net goals and 508 empty-net goals.",
    "Central advance and wide-goalie advance describe rapid netward puck movement with the goalie near center or farther wide. Puck moved back means a short finish after net backward movement. Lateral movement means a wide side-to-side span.",
    "Distance is the average of scoring and conceding total-variation distances, expressed in percentage points. Zero means identical. Profiles and closest peers use full-season observed shares, without smoothing.",
    "A half-season match compares the first 656 scheduled game IDs with the last 656, choosing the closest later profile among all 32. Each NHL game belongs to only one half. Archetypes stay fixed.",
    "Random label test compares mean same-team distance to 10,000 permutations of later-half team identities. It evaluates the profiles collectively. Team pace, manpower and opponents are unadjusted.",
]
with pd.ExcelWriter(p / "Team fingerprints.xlsx", engine="openpyxl") as w:
    for title, df in [
        ("Team guide", s),
        (
            "Goal mix",
            pd.concat(
                [
                    pd.DataFrame(
                        [["League", *np.tile(base, 2)]], columns=["Team", *cols]
                    ),
                    table(x),
                ]
            ),
        ),
        ("Difference in pp", table(dev)),
        ("Goal counts", table(np.hstack(counts))),
        ("First half mix", table(a)),
        ("Second half mix", table(b)),
        (
            "Pair distances pp",
            pd.DataFrame(
                np.where(np.isfinite(dist), dist, 0), index=teams, columns=teams
            )
            .rename_axis("Team")
            .reset_index(),
        ),
        ("Methods", pd.DataFrame({"Notes": notes})),
    ]:
        df.to_excel(w, sheet_name=title, index=False)
        ws = w.sheets[title]
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws.columns:
            ws.column_dimensions[c[0].column_letter].width = min(
                115, max(len(str(z.value)) for z in c) + 3
            )
            for z in c[1:]:
                if isinstance(z.value, float):
                    z.number_format = "0.0%" if "mix" in title else "0.0"
                if title == "Methods":
                    from openpyxl.styles import Alignment

                    z.alignment = Alignment(wrap_text=True)
                    ws.row_dimensions[z.row].height = 44
fig, axes = plt.subplots(1, 2, figsize=(11, 13), sharey=True)
for i, ax in enumerate(axes):
    arr = dev[:, 5 * i : 5 * i + 5]
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-12, vmax=12, aspect="auto")
    ax.set_xticks(
        range(5),
        [
            "Central\nadvance",
            "Wide-goalie\nadvance",
            "Puck moved\nback",
            "Lateral\nmovement",
            "Long\nrange",
        ],
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(32), teams)
    ax.set_title(["Goals scored", "Goals conceded"][i], pad=33, fontweight="bold")
    for (r, c), v in np.ndenumerate(arr):
        ax.text(
            c,
            r,
            f"{v:+.1f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(v) > 6 else "#151515",
        )
fig.suptitle("How each team’s goal mix differs from the league", fontsize=20, y=0.985)
fig.text(
    0.5,
    0.95,
    "2025–26 regular season   •   Percentage points above (red) or below (blue) the league share",
    ha="center",
)
fig.subplots_adjust(top=0.87, bottom=0.045, wspace=0.08, left=0.08, right=0.97)
fig.savefig(p / "Team fingerprint chart.png", dpi=155)
assert len(pd.read_excel(p / "Team fingerprints.xlsx")) == 32
for t in ["WSH", "FLA", "COL"]:
    i = list(teams).index(t)
    print(t, x[i].round(3), a[i].round(3), b[i].round(3))
