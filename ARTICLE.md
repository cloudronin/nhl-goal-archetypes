# Three seconds before an NHL goal

Washington scored 29 goals and conceded 13 on a particular kind of five-on-five play in 2025–26. The puck moved rapidly toward the goal line, and half a second before it crossed, the defending goalie was off to one side. On a similar sequence with the goalie nearer the center, Washington scored 37 and conceded 38. Put those plays in the same bucket and the Capitals appear to have a general advantage on rapid advances. Keep them separate and almost the entire advantage comes from one.

That difference raises a question a shot map leaves open. Can the last few seconds of puck and goalie movement tell us how a team scored, and whether its opponents scored the same way?

## Five ways the puck got there

The NHL recorded 8,086 regulation and overtime goals across 1,312 regular-season games. I matched goal events to public replays that locate the puck and players ten times a second. I set aside 508 empty-net goals because there was no defending goalie to locate. Another 665 goals lacked an unambiguous goal-line crossing or sufficient tracking for the measurements. That left **6,913 goals, or 91% of the goals scored with a goalie in net**. All 8,086 remain in the game-context analysis. [Tracking archive](https://huggingface.co/datasets/RentoSaijo/NHL_DB/tree/3106adec4df1933dbef4f8bb6d3675504b7a6fa7/data/event/replays)

I measured how far the puck advanced toward the goal line and how much of the rink’s width it spanned from three seconds to half a second before crossing. I added the recorded shot distance and the goalie’s lateral distance from the center of the goal at the end of that window. I then grouped similar goals with k-means, leaving team identity out. The names below describe the resulting groups. The measurements are group medians, so a 42-foot release is typical of the long-range group, rather than an admission requirement.

| Goal archetype | Goals | What to look for | Representative NHL highlight |
|---|---:|---|---|
| Advance with the goalie central | 1,620 (23.4%) | The puck advances 44 ft. The goalie is about 1 ft off center and the finish comes from 11 ft. Watch the goalie relative to the posts. | [Taylor Hall against Tampa Bay](https://www.nhl.com/video/tbl-car-hall-scores-goal-against-jonas-johansson-6390016495112) |
| Advance with the goalie wide | 1,595 (23.1%) | The puck advances a similar 45 ft. This time the goalie is 3.4 ft off center and the finish comes from 19 ft. | [Brad Marchand against Vegas](https://www.nhl.com/video/fla-vgk-marchand-scores-goal-against-carl-lindbom-6384933661112) |
| Short finish after the puck moves back | 1,383 (20.0%) | The puck ends the buildup 8 ft farther from the goal line than it began. The finish still comes from only 14 ft. Follow the puck before the shooter receives it. | [Anton Lundell against Edmonton](https://www.nhl.com/video/fla-edm-lundell-scores-ppg-against-connor-ingram-6391223318112) |
| Wide lateral movement | 1,279 (18.5%) | The puck spans 49 ft side to side in the buildup. A pass, a carry, or several touches can contribute to that span. | [Adrian Kempe against St. Louis](https://www.nhl.com/video/stl-lak-kempe-scores-ppg-against-jordan-binnington-6392405794112) |
| Long-range shot | 1,036 (15.0%) | The shot comes from 42 ft. Locate the release point on the replay, then follow the traffic between shooter and goalie. | [Rasmus Andersson against Buffalo](https://www.nhl.com/video/buf-cgy-andersson-scores-ppg-against-ukko-pekka-luukkonen-6386212105112) |

![Five tracked puck paths, each moving toward the goal at right. A dot marks three seconds before the goal and a star marks the crossing.](figures/puck-paths.png)

*Each panel shows the actual goal in the corresponding highlight, selected for being closest to its group’s center. The two advance examples cover similar ground toward the net. The goalie’s position, visible in the clips, helps distinguish them.*

Two features held out of the clustering help interpret it. Rebounds accounted for 28% of the central-goalie advances. In the long-range group, a separate tracking model flagged an offensive teammate in the goalie’s sightline on 32% of the 1,015 goals it could evaluate. Across the other groups that share ranged from about 2% to 7%. The model estimates traffic from positions; it cannot tell what the goalie saw. [Screen-assist method and data](https://github.com/RentoSaijo/NHL_ScreenAssists)

## Where teams gained and lost goals

For each club I calculated the share of its goals scored and conceded in each group. Shares describe a style. To see where that style paid off on the scoreboard, I also counted goals for minus goals against. I repeated the comparison at five-on-five with both goalies in net and more than ten seconds since a faceoff. This subset contained 4,918 goals, including goals whose replay could not be classified.

![Goal differentials for all 32 NHL teams across the five five-on-five archetypes, power plays, faceoff windows, and empty nets.](figures/team-differentials.png)

*Read across a team’s row. Red means it scored more than it conceded in that situation. The five columns on the left cover classified five-on-five goals after the faceoff window. The columns on the right include all qualifying goals. A power-play goal can follow a faceoff, so those columns overlap.*

**Colorado’s lateral advantage survived the change in game situation.** The Avalanche outscored opponents by 32 on wide lateral plays across all classified goals. At five-on-five beyond the faceoff window, the score was still **43–12**. For Dallas, the filter mattered more. Its +30 advantage on short finishes after the puck moved back became **31–15**, still favorable but substantially smaller.

**Edmonton and Pittsburgh gained ground in different moments.** Edmonton converted 68 of 222 power plays (30.6%) and finished +19 when comparing its power-play goals with opponents’ power-play goals against it. In five-on-five play beyond the faceoff window, it was −15. Pittsburgh finished +15 within ten seconds of *any* draw, but only +4 on the narrower measure where the scoring team had won an offensive-zone draw. A video review restricted to set plays after offensive-zone wins would miss much of Pittsburgh’s margin.

**Empty nets change the timing story.** The third period led regulation with 2,835 goals, ahead of the second period’s 2,740. All 508 empty-net goals came in the third. Removing them drops the third-period count to 2,327, putting the second period first. Across all periods, 1,595 goals came on power plays and 699 within ten seconds of a draw. Of those 699, 188 were also power-play goals. [NHL power-play totals](https://api.nhle.com/stats/rest/en/team/powerplay?cayenneExp=seasonId%3D20252026%20and%20gameTypeId%3D2)

## How much of a team fingerprint lasts?

I split the schedule at its midpoint by scheduled game ID and asked a blind matching question. Given each club’s early distribution of five scoring and five conceding shares, which late distribution looked most similar? On average, a team resembled itself more than a randomly paired club (permutation p = 0.0053). Yet **only one of the 32 teams was its own closest match**. The median self-match ranked between eighth and ninth. That makes a fingerprint a better description of a season than a way to identify a team from an unfamiliar sample.

The boundaries between plays are also soft. I tested two through seven clusters. Five produced the highest silhouette score (0.220) and the highest mean agreement between fits to disjoint half-samples of games (adjusted Rand index 0.838). The first number indicates substantial overlap. The second says the broad partition tended to recur. Holding the archetypes fixed, only Washington’s unusually small share of goals conceded on wide-goalie advances cleared a 5% false-discovery threshold across 320 team-by-archetype comparisons. That test concerns shares across all classified goals; the five-on-five margins above are descriptive.

There is precedent for both halves of this analysis. Ryan Stimson clustered NHL teams by their offensive and defensive passing styles. Stat Trick Hockey classifies goal setups with explicit rules for rushes, rebounds and cross-slot passes. Edgehalla has examined how goal types repeat across seasons. Here the categories emerge from four measured features, and separating the two netward advances makes a particular matchup visible. [Hockey Graphs](https://hockey-graphs.com/2017/05/15/identifying-team-playing-styles-with-clustering/) · [Stat Trick Hockey](https://neanalytics.ca/setups/) · [Edgehalla](https://www.edgehalla.com/nhl/data-stories/nhl-goal-anatomy)

The Washington result leaves a concrete hockey question. Did the Capitals allow fewer advances with their goalie wide, or did their goalie stop more of those chances? Goal replays show the 13 plays that went in. Answering why there were only 13 requires counting the same sequences when they ended in a save, miss, or broken play.

[Source code, downloadable tables and reproduction instructions](README.md)
