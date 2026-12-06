import pandas as pd, numpy as np, duckdb
from pathlib import Path
from scipy.stats import fisher_exact, false_discovery_control
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

p = Path("outputs")
g = pd.read_csv(p / "Goal events.csv")
d = pd.read_pickle(".cache/nhlcluster.pkl")
names = [
    "Long-range shot",
    "Netward advance, goalie wide",
    "Wide lateral movement",
    "Short finish after puck moved back",
    "Netward advance, goalie central",
]
d["Archetype"] = d.k5.map(dict(enumerate(names)))
summary = d.groupby("Archetype").agg(
    goals=("key", "size"),
    shot_ft=("distance", "median"),
    netward_ft=("netward_ft", "median"),
    lateral_span_ft=("lateral_span_ft", "median"),
    goalie_offset_ft=("goalie_offset_ft", "median"),
    rebound_share=("rebound", "mean"),
    screen_share=("screen", "mean"),
    screen_denominator=("screen", "count"),
)
summary["share"] = summary.goals / len(d)
print(summary.to_string())
rows = []
for side in ["For", "Against"]:
    for team, v in d.groupby(side):
        eligible = len(g[(g[side] == team) & ~g.isEmptyNetAgainst])
        for name, n in v.Archetype.value_counts().items():
            N = summary.at[name, "goals"]
            other = len(d) - len(v)
            hits = N - n
            rows.append(
                [
                    team,
                    side,
                    name,
                    n,
                    len(v),
                    eligible,
                    n / len(v),
                    N / len(d),
                    (n / len(v) - N / len(d)) * 100,
                    fisher_exact([[n, len(v) - n], [hits, other - hits]]).pvalue,
                ]
            )
team = pd.DataFrame(
    rows,
    columns=[
        "Team",
        "Side",
        "Archetype",
        "Goals",
        "Classified",
        "Non-empty-net goals",
        "Team share",
        "League share",
        "Difference (pp)",
        "p",
    ],
)
team["q"] = false_discovery_control(team.p)
print(team.sort_values("p").head(9).to_string(index=False))
tim = pd.crosstab(d.Archetype, d.periodNumber)
tim.columns = ["P1", "P2", "P3", "OT"]
f = ["distance", "netward_ft", "lateral_span_ft", "goalie_offset_ft"]
z = StandardScaler().fit_transform(
    d[f].clip(d[f].quantile(0.01), d[f].quantile(0.99), axis=1)
)
d["centroid_distance"] = np.sqrt(
    (
        (z - pd.DataFrame(z).groupby(d.k5.to_numpy()).transform("mean").to_numpy()) ** 2
    ).sum(axis=1)
)
examples = d.sort_values("centroid_distance").groupby("k5").head(1).copy()
goal_rows = g[
    [
        "gameId",
        "eventId",
        "For",
        "Against",
        "periodNumber",
        "secondsElapsedInPeriod",
        "isEmptyNetAgainst",
    ]
].merge(d[["gameId", "eventId", "Archetype"] + f], how="left")
goal_rows["Archetype"] = goal_rows.Archetype.fillna(
    goal_rows.isEmptyNetAgainst.map(
        {True: "Empty net", False: "Tracking insufficient or ambiguous"}
    )
)
goal_rows.to_csv(p / "Goal archetype assignments.csv", index=False)
with pd.ExcelWriter(p / "Goal archetypes.xlsx", engine="openpyxl") as w:
    for title, df in [
        ("Archetypes", summary.reset_index()),
        ("Teams", team),
        ("Timing", tim.reset_index()),
        ("Model checks", pd.read_csv(".cache/nhlks.csv")),
        (
            "Representative goals",
            examples[["Archetype", "gameId", "eventId", "For", "Against", "key"] + f],
        ),
        (
            "Methods",
            pd.DataFrame(
                {
                    "Notes": [
                        "2025–26 regular season. Shootouts excluded. Empty nets reported separately.",
                        "Replay anchor: unique forward crossing of x=89 ft inside 3 ft of center, with opposing goalie within 20 ft longitudinally of goal line. Require 3 seconds of continuous puck tracking.",
                        "Features: event shot distance; signed puck advance toward goal line and total lateral span from 3.0 to 0.5 seconds before crossing; absolute lateral offset of defending goalie at -0.5 seconds. All distances in feet.",
                        "Clip features at season 1st and 99th percentiles, standardize to unit variance, then fit k-means (25 restarts). Medians in summary use original units.",
                        "Compare k=2–7 using silhouette on a fixed 2,500-goal sample and adjusted Rand index between predictions from five paired half-game-sample fits (each fit on disjoint games, predicts all rows).",
                        "Team shares use classified goals for each side. p: two-sided Fisher exact vs rest of league. q: Benjamini–Hochberg correction across 320 tests. Team mix is descriptive and unadjusted for schedule and manpower.",
                        "Timing counts include overtime. Screen shares use evaluated goals. Rebound shares use all classified goals.",
                        "Sources: NHL_DB snapshot 3106adec, NHL_ScreenAssists, and MoneyPuck team codes from the previous analysis.",
                    ]
                }
            ),
        ),
    ]:
        df.to_excel(w, sheet_name=title, index=False)
        ws = w.sheets[title]
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                128, max(len(str(c.value)) for c in col) + 3
            )
            for c in col[1:]:
                if isinstance(c.value, float):
                    c.number_format = (
                        "0.0%" if "share" in col[0].value.lower() else "0.000"
                    )
                if title == "Methods":
                    from openpyxl.styles import Alignment

                    c.alignment = Alignment(wrap_text=True)
                    ws.row_dimensions[c.row].height = 38
# Plot an actual goal closest to each standardized cluster centroid.
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
axes = axes.ravel()
for ax, (_, r) in zip(axes, examples.sort_values("k5").iterrows()):
    b = duckdb.sql(
        f"select puckXCoord,puckYCoord from '.cache/nhlreplays.parquet' where gameId={r.gameId} and eventId={r.eventId} order by timeStamp"
    ).df()
    x, y = b.to_numpy().T
    sign = np.sign(r.xCoord)

    def anchor(sign):
        a = x * sign
        with np.errstate(divide="ignore", invalid="ignore"):
            yy = y[:-1] + (89 - a[:-1]) / (a[1:] - a[:-1]) * np.diff(y)
        return np.where((a[:-1] < 89) & (a[1:] >= 89) & (abs(yy) <= 3))[0] + 1

    ids = anchor(sign)
    if len(ids) != 1:
        sign = -sign
        ids = anchor(sign)
    i = ids[-1]
    x = x * sign
    y = y * sign
    xs = x[i - 30 : i + 1]
    ys = y[i - 30 : i + 1]
    ax.plot(xs, ys, color="#126c80", lw=2)
    ax.scatter(xs[0], ys[0], color="#126c80")
    ax.scatter(xs[-1], ys[-1], marker="*", s=90, color="#b45126")
    ax.plot([89, 89], [-3, 3], lw=4, color="#444")
    ax.axhline(0, lw=0.4, color="#777")
    ax.set(xlim=(min(-5, xs.min() - 3), 101), ylim=(-43, 43), aspect="equal")
    ax.set_title(r.Archetype, fontsize=10, loc="left")
    ax.set_xlabel(
        f"{r.For} vs {r.Against}  ·  game {r.gameId}  ·  event {r.eventId}", fontsize=8
    )
axes[-1].axis("off")
fig.suptitle("Three seconds of puck movement before a goal", fontsize=19)
axes[-1].text(
    0.02,
    0.55,
    "One representative goal per cluster.\nDot = three seconds before goal crossing.\nStar = first frame across the goal line.\nBoth axes in feet; attack is to the right.",
    transform=axes[-1].transAxes,
)
fig.tight_layout()
fig.savefig(p / "Representative puck paths.png", dpi=150)
print(tim.to_string())
print(
    pd.read_excel(p / "Goal archetypes.xlsx", sheet_name="Teams").shape,
    goal_rows.Archetype.value_counts(),
)
