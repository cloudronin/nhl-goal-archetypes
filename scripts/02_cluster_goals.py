import numpy as np, pandas as pd, duckdb
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

p = Path("outputs")
g = pd.read_csv(p / "Goal events.csv")
pb = duckdb.sql(
    """select gameId,eventId,goalieInNetId from '.cache/pbp.parquet' where gameTypeId=2 and eventTypeDescKey='goal' and periodType!='SO'"""
).df()
goals = g[~g.isEmptyNetAgainst].merge(pb)


def goalie(axis):
    return (
        "case "
        + " ".join(
            f"when player{i}PlayerId=goalieInNetId then player{i}{axis}Coord"
            for i in range(1, 37)
        )
        + " end"
    )


q = f"""select gameId,eventId,timeStamp,puckXCoord x,puckYCoord y,{goalie("X")} gx,{goalie("Y")} gy from '.cache/nhlreplays.parquet' join goals using(gameId,eventId) order by 1,2,3"""
frames = duckdb.sql(q).df()
features = []
for (game, event), frame in frames.groupby(["gameId", "eventId"], sort=False):
    t, x, y, gx, gy = frame.iloc[:, 2:].to_numpy().T
    if not np.isfinite(gx).any():
        continue
    sign = np.sign(np.nanmedian(gx))
    x = x * sign
    # Find an uninterrupted crossing of the goal plane inside the posts.
    with np.errstate(invalid="ignore", divide="ignore"):
        cross_y = y[:-1] + (89 - x[:-1]) / (x[1:] - x[:-1]) * (y[1:] - y[:-1])
    hits = (
        np.where(
            (x[:-1] < 89)
            & (x[1:] >= 89)
            & (np.abs(cross_y) <= 3)
            & (np.diff(t) == 1)
            & (np.abs(gx[1:] - sign * 89) < 20)
        )[0]
        + 1
    )
    if len(hits) != 1:
        continue
    i = hits[0]
    if i < 30 or not (np.diff(t[i - 30 : i + 1]) == 1).all():
        continue
    if not np.isfinite([*x[i - 30 : i + 1], *y[i - 30 : i + 1], gy[i - 5]]).all():
        continue
    features.append(
        (game, event, x[i - 5] - x[i - 30], np.ptp(y[i - 30 : i - 4]), abs(gy[i - 5]))
    )
d = goals.merge(
    pd.DataFrame(
        features,
        columns=[
            "gameId",
            "eventId",
            "netward_ft",
            "lateral_span_ft",
            "goalie_offset_ft",
        ],
    )
)
print("coverage", len(d))
cols = ["distance", "netward_ft", "lateral_span_ft", "goalie_offset_ft"]
A = d[cols].clip(d[cols].quantile(0.01), d[cols].quantile(0.99), axis=1)
X = StandardScaler().fit_transform(A)
results = []
for k in range(2, 8):
    m = KMeans(k, n_init=25, random_state=7).fit(X)
    scores = []
    for seed in range(5):
        games = np.random.default_rng(seed).permutation(d.gameId.unique())
        half = games[: len(games) // 2]
        a = d.gameId.isin(half)
        labels = [
            KMeans(k, n_init=12, random_state=seed).fit(X[mask]).predict(X)
            for mask in [a, ~a]
        ]
        scores.append(adjusted_rand_score(*labels))
    results.append(
        [
            k,
            silhouette_score(X, m.labels_, sample_size=2500, random_state=11),
            np.mean(scores),
            min(scores),
        ]
    )
    d[f"k{k}"] = m.labels_
    print(
        k,
        results[-1],
        d.groupby(f"k{k}")[cols + ["rebound", "screen"]]
        .median()
        .round(1)
        .to_numpy()
        .tolist(),
    )
d.to_pickle(".cache/nhlcluster.pkl")
pd.DataFrame(
    results, columns=["k", "silhouette", "mean split ARI", "min split ARI"]
).to_csv(".cache/nhlks.csv", index=False)
