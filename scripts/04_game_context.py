import duckdb, pandas as pd, numpy as np, json
from pathlib import Path

p = Path("outputs")
g = pd.read_csv(p / "Goal archetype assignments.csv")
q = """with plays as (select *,last_value(case when eventTypeDescKey='faceoff' then struct_pack(t:=secondsElapsedInPeriod,owner:=eventOwnerTeamId,z:=zoneCode) when eventTypeDescKey in ('stoppage','penalty','goal','period-start') then struct_pack(t:=NULL,owner:=NULL,z:=NULL) end ignore nulls) over(partition by gameId,periodNumber order by sortOrder rows between unbounded preceding and 1 preceding) f from '.cache/pbp.parquet' where gameTypeId=2 and periodType!='SO') select gameId,eventId,strengthState,isEmptyNetFor as ownGoaliePulled,homeSkaterCount,awaySkaterCount,eventOwnerTeamId,secondsElapsedInPeriod-f.t as secondsAfterDraw,f.owner=eventOwnerTeamId as scoringTeamWonDraw,case when f.z='N' or f.owner=eventOwnerTeamId then f.z when f.z='O' then 'D' when f.z='D' then 'O' end as drawZoneForScorer from plays where eventTypeDescKey='goal'"""
g = g.merge(duckdb.sql(q).df(), validate="1:1")
assert len(g) == 8086 and g.secondsAfterDraw.dropna().min() >= 0
g["powerPlay"] = g.strengthState.eq("power-play")
g["within10s"] = g.secondsAfterDraw.between(0, 10).fillna(False)
g["wonOZoneDraw10s"] = (
    g.within10s & g.scoringTeamWonDraw & g.drawZoneForScorer.eq("O")
).fillna(False)
g["fiveOnFive"] = (
    ~g.isEmptyNetAgainst
    & ~g.ownGoaliePulled
    & g.homeSkaterCount.eq(5)
    & g.awaySkaterCount.eq(5)
    & g.strengthState.eq("even-strength")
)
g["fiveOnFiveBeyondDraw"] = g.fiveOnFive & g.secondsAfterDraw.gt(10).fillna(False)
pp = pd.DataFrame(json.load(open(".cache/ppverify.json"))["data"])
pk = pd.DataFrame(json.load(open(".cache/pkverify.json"))["data"])
mapping = (
    g[["For", "eventOwnerTeamId"]]
    .drop_duplicates()
    .rename(columns={"eventOwnerTeamId": "teamId", "For": "Team"})
)
rates = (
    mapping.merge(
        pp[["teamId", "powerPlayGoalsFor", "ppOpportunities", "powerPlayPct"]]
    )
    .merge(pk[["teamId", "ppGoalsAgainst", "timesShorthanded", "penaltyKillPct"]])
    .sort_values("Team")
)
labels = {
    "All goals": g.gameId.notna(),
    "Power play": g.powerPlay,
    "Short handed": g.strengthState.eq("penalty-kill"),
    "Into empty net": g.isEmptyNetAgainst,
    "Own goalie pulled": g.ownGoaliePulled,
    "Within 10s of draw": g.within10s,
    "Won offensive draw within 10s": g.wonOZoneDraw10s,
    "PP within 10s of draw": g.powerPlay & g.within10s,
    "PP into empty net": g.powerPlay & g.isEmptyNetAgainst,
    "5v5 beyond 10s of draw": g.fiveOnFiveBeyondDraw,
}


def summarize(df, keys=[]):
    def count(side):
        return (
            df.groupby([side] + keys, dropna=False).size().rename_axis(["Team"] + keys)
        )

    return (
        pd.concat([count("For").rename("GF"), count("Against").rename("GA")], axis=1)
        .fillna(0)
        .astype(int)
        .assign(Net=lambda x: x.GF - x.GA)
        .reset_index()
    )


teams = sorted(g.For.unique())


def complete(df, keys):
    idx = pd.MultiIndex.from_product(
        [teams] + [sorted(g[k].unique()) for k in keys], names=["Team"] + keys
    )
    return df.set_index(["Team"] + keys).reindex(idx, fill_value=0).reset_index()


team = pd.concat(
    [
        summarize(g[m])
        .set_index("Team")
        .reindex(teams, fill_value=0)
        .reset_index()
        .assign(Context=k)
        for k, m in labels.items()
    ]
)
assert (
    team.query("Context=='Power play'").sort_values("Team")[["GF", "GA"]].values
    == rates[["powerPlayGoalsFor", "ppGoalsAgainst"]].values
).all()
cross = pd.concat(
    [
        complete(summarize(g[m], ["Archetype"]), ["Archetype"]).assign(Context=k)
        for k, m in labels.items()
    ]
)
counts = pd.DataFrame(
    {"Context": labels.keys(), "Goals": [int(m.sum()) for m in labels.values()]}
)
overview = team.pivot(index="Team", columns="Context", values="Net")
print(counts.to_string(index=False))
print(
    overview[
        [
            "Power play",
            "Into empty net",
            "Within 10s of draw",
            "Won offensive draw within 10s",
        ]
    ].to_string()
)
print(
    "windows", [(s, int(g.secondsAfterDraw.between(0, s).sum())) for s in [5, 10, 15]]
)
print(rates.nlargest(2, "powerPlayPct").to_string(index=False))
print(
    cross.query(
        "Context=='5v5 beyond 10s of draw' and Team in ['WSH','DAL','COL']"
    ).to_string(index=False)
)
mix = (
    g.groupby(["strengthState", "isEmptyNetAgainst", "ownGoaliePulled", "within10s"])
    .size()
    .rename("Goals")
    .reset_index()
)
notes = [
    "2025–26 regular season including overtime. Shootouts excluded. Every goal has one row in the CSV and one joint-state combination. Context views overlap.",
    "Strength is the archived NHL play-by-play strengthState from the scoring team perspective. Power-play GF and GA reconcile for all 32 clubs to NHL team power-play and penalty-kill reports. Official percentages and opportunity counts are in Special teams.",
    "Into empty net means the defending team had no goalie. Own goalie pulled means the scoring team had no goalie, including delayed penalties.",
    "Within 10s is inclusive of 0 and 10 elapsed game seconds after the last faceoff in the same period without an intervening recorded stop, penalty or goal. Either team can win. It measures proximity only.",
    "Won offensive draw within 10s further requires the scoring team to have won the faceoff in its attacking zone. Zone is relative to scoring team.",
    "5v5 beyond 10s requires five skaters and a goalie per team, even strength, and a known draw more than 10 seconds earlier.",
    "Original replay archetypes remain fixed, including Empty net and Tracking insufficient or ambiguous accounting rows. Net is GF minus GA. Team-by-archetype rows give counts within each context.",
    "Sources: RentoSaijo NHL_DB snapshot 3106adec; NHL stats team/powerplay and team/penaltykill, 20252026 regular season.",
]
out = p / "Team goal contexts.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as w:
    for title, df in [
        ("League", counts),
        ("Team net", overview.reset_index()),
        ("Team counts", team),
        ("Special teams", rates),
        ("Team by archetype", cross),
        ("Joint states", mix),
        ("Methods", pd.DataFrame({"Notes": notes})),
    ]:
        df.to_excel(w, sheet_name=title, index=False)
        ws = w.sheets[title]
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws.columns:
            ws.column_dimensions[c[0].column_letter].width = min(
                118, max(len(str(v.value)) for v in c) + 3
            )
            if c[0].value in ["powerPlayPct", "penaltyKillPct"]:
                for v in c[1:]:
                    v.number_format = "0.0%"
            if title == "Methods":
                from openpyxl.styles import Alignment

                for v in c[1:]:
                    v.alignment = Alignment(wrap_text=True)
                    ws.row_dimensions[v.row].height = 42
g.to_csv(p / "Goals with game context.csv", index=False)
assert len(pd.read_excel(out, sheet_name="Team net")) == 32 and mix.Goals.sum() == 8086
