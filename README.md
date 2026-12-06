# NHL goal archetypes, 2025–26

[Read the illustrated article](ARTICLE.md). The analysis covers all 32 NHL clubs and 8,086 regular-season goals, including overtime. Five replay-derived clusters cover 6,913 goals. Shootouts are excluded.

## Explore the results

- [Goal assignments](data/goal_assignments.csv) includes one row per game/event pair. Team codes identify scorer and opponent. The four spatial features use feet. Blank derived features identify unclassified and empty-net goals.
- [Cluster medians and shares](data/archetype_summary.csv) and [model checks](data/model_checks.csv) document the five-group choice.
- [Team fingerprints](data/team_fingerprints.csv) gives fractions of classified goals scored and conceded. Each side sums to one. [Team archetypes by context](data/team_archetype_context_counts.csv) gives GF, GA and differential for each team, situation and archetype. [Overall context differentials](data/team_context_net.csv) includes all goals.
- [Representative goals and NHL clips](data/representative_clips.csv) records the game and event IDs, shot distances, tracking features, and the NHL highlight URL returned by the official gamecenter landing endpoint for each event. Clock times are elapsed within the period.

## Reproduce

Use Python 3.12, curl, and a few GB of free disk and memory. Run from this directory:

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
~~~

The runner retrieves roughly 550 MB of inputs, checks SHA-256 digests, and runs the numbered scripts in order. It writes private caches to .cache/, spreadsheets and full event exports to outputs/, and the publication tables and images to data/ and figures/. Render the Markdown to a standalone HTML file with Pandoc:

~~~sh
pandoc --standalone --embed-resources --metadata pagetitle="Three seconds before an NHL goal" ARTICLE.md -o article.html
~~~

The model compares k=2–7 using fixed seeds and 25 restarts for the full-sample fit. Input features are clipped at the 1st and 99th percentiles and standardized. Repeatability tests use disjoint samples of games with the fitted preprocessing held fixed. The five labels are tied to this pinned fit, with expected counts checked during export. Team distances give equal weight to total-variation distances for GF and GA. All comparisons are observational, without opponent or roster adjustment. Game-state breakdowns overlap. Faceoff windows include either winner and require uninterrupted play after a recorded draw. PP totals reconcile by team against official figures. Empty-net context refers to the defending goalie.

## Data sources and reuse

Exact URLs, upstream revisions where available, and SHA-256 digests for the input files are in [the download manifest](data/sources.json). The repository includes derived research data and linked official highlights. Upstream raw archives are fetched from their respective publishers.

- [Rento Saijo’s NHL_DB](https://huggingface.co/datasets/RentoSaijo/NHL_DB) provides the 20252026 replay and play-by-play Parquet snapshots. NHL tracking and Gamecenter are the original sources.
- [NHL_ScreenAssists](https://github.com/RentoSaijo/NHL_ScreenAssists) provides evaluation status and conservative offensive screen estimates.
- [MoneyPuck.com](https://moneypuck.com/data.htm) supplies the season shot archive used to identify home and away team codes. MoneyPuck specifies non-commercial use and ad-hoc journalistic use with credit. Check the publisher’s terms for other uses.
- NHL Stats provides team power-play and penalty-kill totals. NHL Gamecenter supplies the five external video links. Source files, broadcasts, branding, and highlights remain subject to their respective owners’ terms.

Original analysis code is available under the [MIT License](LICENSE). The license applies to the code. Please credit the data providers when reusing figures or results.
