import pandas as pd, numpy as np, duckdb
from scipy.stats import fisher_exact, false_discovery_control
from pathlib import Path

out = Path("outputs")
d = duckdb.sql(
    """select gameId,eventId,isHome,periodNumber,secondsElapsedInPeriod,distance,xCoord,yCoord,isEmptyNetAgainst,isRebound,shotType,scoringPlayerId from '.cache/pbp.parquet' where gameTypeId=2 and eventTypeDescKey='goal' and periodType in ('REG','OT')"""
).df()
games = (
    pd.read_csv(
        ".cache/nhlshots.zip",
        usecols=["game_id", "homeTeamCode", "awayTeamCode", "isPlayoffGame"],
    )
    .query("isPlayoffGame==0")
    .drop_duplicates()
)
assert len(games) == 1312
games["gameId"] = 2025000000 + games.game_id
d = d.merge(games, on="gameId", validate="m:1")
d["For"] = np.where(d.isHome, d.homeTeamCode, d.awayTeamCode)
d["Against"] = np.where(d.isHome, d.awayTeamCode, d.homeTeamCode)
d["key"] = d.gameId.astype(str) + "_" + d.eventId.astype(str)
status = pd.read_csv(".cache/goal-status.csv")
d = d.merge(status[["key", "status"]], on="key", validate="1:1")
assert len(d) == 8086
s = pd.read_csv(".cache/screen-assists.csv").query("conservative==1")
d["screen"] = d.key.isin(s.key).astype(float).where(d.status == "evaluated")
d["close"] = (d.distance <= 20).astype(float).where(~d.isEmptyNetAgainst)
d["rebound"] = d.isRebound.astype(float).where(~d.isEmptyNetAgainst)
d["empty"] = d.isEmptyNetAgainst.astype(float)
for i in range(1, 4):
    d["P" + str(i)] = (d.periodNumber == i).astype(float).where(d.periodNumber <= 3)
features = {
    "P1": "First period",
    "P2": "Second period",
    "P3": "Third period",
    "close": "Within 20 ft",
    "rebound": "Rebound",
    "screen": "Screen flagged",
    "empty": "Empty net",
}
rows = []
for side in ["For", "Against"]:
    for team, g in d.groupby(side):
        for col, name in features.items():
            n = g[col].count()
            k = int(g[col].sum())
            total = d[col].count()
            hits = int(d[col].sum())
            rows.append(
                [
                    team,
                    side,
                    name,
                    k,
                    n,
                    k / n,
                    hits / total,
                    (k / n - hits / total) * 100,
                    fisher_exact([[k, n - k], [hits - k, total - n - hits + k]]).pvalue,
                ]
            )
r = pd.DataFrame(
    rows,
    columns=[
        "Team",
        "Side",
        "Measure",
        "Goals",
        "Eligible goals",
        "Team share",
        "League share",
        "Difference (pp)",
        "p",
    ],
)
r["q"] = false_discovery_control(r.p)
print(r.sort_values("q").head(16).to_string(index=False))
tim = (
    d.groupby(["For", "periodNumber"])
    .size()
    .unstack(fill_value=0)
    .add_prefix("GF P")
    .join(
        d.groupby(["Against", "periodNumber"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("GA P")
    )
    .rename_axis("Team")
    .reset_index()
)
summary = []
for _, row in tim.iterrows():
    team = row.Team

    def phrase(side, style):
        subset = r[
            (r.Team == team)
            & (r.Side == side)
            & (
                r.Measure.isin(
                    list(features.values())[3:]
                    if style
                    else list(features.values())[:3]
                )
            )
        ]
        v = subset.loc[subset["Difference (pp)"].abs().idxmax()]
        return f"{v.Measure} {v['Team share']:.0%} ({v['Difference (pp)']:+.1f} pp)"

    summary.append(
        [
            team,
            *[
                phrase(side, style)
                for side in ["For", "Against"]
                for style in [False, True]
            ],
        ]
    )
profiles = pd.DataFrame(
    summary,
    columns=[
        "Team",
        "Scoring timing",
        "Scoring style",
        "Conceding timing",
        "Conceding style",
    ],
)
d["window"] = np.where(
    d.periodNumber == 4,
    "OT",
    "P"
    + d.periodNumber.astype(str)
    + " "
    + np.where(d.secondsElapsedInPeriod < 600, "first 10", "last 10"),
)
bins = pd.concat(
    [
        d.groupby([side, "window"])
        .size()
        .unstack(fill_value=0)
        .rename_axis("Team")
        .assign(Side=side)
        .reset_index()
        for side in ["For", "Against"]
    ]
)
notes = [
    "2025–26 NHL regular season | 32 clubs, 1,312 games, 8,086 regulation and overtime goals. Shootout attempts excluded.",
    "Profiles show the largest absolute percentage-point departure from the league for timing and style separately. Small differences can occur by chance.",
    "Timing percentages use regulation goals only. P4 in Period counts means overtime. Windows are elapsed period time; 10:00 starts the second half.",
    "Within 20 ft and rebound shares exclude goals into an empty net. Distance is shot location to net; rebounds use the play-by-play flag.",
    "Empty net share uses all goals. Screen share uses goals evaluated by Rento Saijo’s replay model. Count each goal once if any offensive teammate met the conservative threshold.",
    "A screen flag estimates traffic in the goalie’s sightline. It cannot establish what the goalie saw. Categories can overlap.",
    "Detail compares each team with the rest of the league by two-sided Fisher exact test. q adjusts all 448 comparisons using Benjamini–Hochberg. Differences use the full-league baseline.",
    "Goals share is descriptive. Ice time, opponents, manpower, score state and repeatability across seasons are not controlled.",
    "Sources: NHL_DB archived play-by-play and replays (RentoSaijo, snapshot 3106adec); NHL_ScreenAssists goal-status and screen-assists CSV; MoneyPuck shot archive for home/away team codes.",
]
with pd.ExcelWriter(out / "Team profiles.xlsx", engine="openpyxl") as w:
    for sheet, df in [
        ("Profiles", profiles),
        ("Period counts", tim),
        ("10 minute windows", bins),
        ("Detail", r),
        ("Methods", pd.DataFrame({"Reading the workbook": notes})),
    ]:
        df.to_excel(w, sheet_name=sheet, index=False)
        ws = w.sheets[sheet]
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws.columns:
            width = max(len(str(cell.value)) for cell in c) + 2
            ws.column_dimensions[c[0].column_letter].width = min(width, 135)
        if sheet == "Detail":
            for line in list(ws.rows)[1:]:
                for j in [5, 6]:
                    line[j].number_format = "0.0%"
                for j in [7, 8, 9]:
                    line[j].number_format = "0.000"
        if sheet == "Methods":
            from openpyxl.styles import Alignment

            for c in ws["A"]:
                c.alignment = Alignment(wrap_text=True)
                ws.row_dimensions[c.row].height = 34
d.drop(columns=["game_id", "isPlayoffGame"]).to_csv(
    out / "Goal events.csv", index=False
)
print(r[r.Team == "ANA"][["Measure", "League share"]].head(7))
print(tim.to_string(index=False))
