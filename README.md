# CSE490D Project

**Passing Under Pressure and Network Resilience in Football**

The project answers one question: **is a team's passing good or bad?** Two outputs help to decide.

| | Output 1: passing under pressure | Output 2: network resilience |
|---|---|---|
| Job | **decides** GOOD or BAD | **warns** if the team depends on one player |
| Score | completed passes / expected completions | network left without the key player / network expected to be left |
| "Expected" means | what the other teams of the tournament would complete with the same passes under the same pressure | what the other teams would keep with the same number of passes per player |
| Above 1.00 | completes more than expected | the others can play without him |
| Below 1.00 | completes less than expected | the team depends on him |

Scores go up and down from match to match: other opponents, other line-ups, good and bad days. That is
luck here, and it is measured from the matches. The verdict asks how often luck alone would give such a score:

| Verdict | Luck alone gives this | Euro 2024 | World Cup 2022 |
|---|---|---|---|
| GOOD | less than 1 time in 100 | Germany | none |
| PROBABLY GOOD | less than 5 times in 100 | Spain | Germany, England, Brazil, Spain |
| AVERAGE | more often | the other 20 teams | the other 23 teams |
| PROBABLY BAD | less than 5 times in 100 | Romania | Japan, Morocco |
| BAD | less than 1 time in 100 | Slovenia | Iran, Australia, Wales |
| Warning: (probably) depends on one player | | England | Spain |

![Both outputs for the 24 teams of Euro 2024](outputs/FINAL/final_verdict_map.png)

**Start with the folder `outputs/FINAL/`.** It has both outputs (table and figure) and three short texts:
`final_verdict.txt`, `answers_to_the_research_questions.txt` and `how_safe_are_the_verdicts.txt`.

## Answers to the four research questions

The unit is a 10-minute window of one team: 817 windows of Euro 2024. World Cup 2022 (1,037) and Euro 2020 (826)
show whether an answer also holds elsewhere. Windows are compared with windows of the same team and the same
opponent, at the same score, time of the match and number of passes.

| Question | Answer |
|---|---|
| 1. What changes under pressure? | **Pass efficiency falls:** -0.008 for every 10 more of 100 passes under pressure (95% range -0.013 to -0.004). Players also choose less valuable passes. xT over expected and the network hardly change. |
| 2. How much depends on the key player? | Without the most central player **59.6%** of the passing network is left, without a random player **77.7%**. Without two players it is 33.4% against 58.5%. |
| 3. Does a resilient network bring more threat? | **Not clearly.** 10 points more of the network left go with +0.06 xT per 100 possessions (95% range -0.06 to +0.18). The average is 1.59. |
| 4. Do decision value and retained efficiency improve the estimate of xT? | **No.** In matches it has not seen, Model 3 makes the same error as Model 2 (+0.5% in Euro 2024, +0.1% in World Cup 2022). |

![The four answers in pictures](outputs/FINAL/answers_to_the_research_questions.png)

## Run it on a Mac

The first time:

```bash
cd "CSE490D Project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

Later:

```bash
cd "CSE490D Project"
source .venv/bin/activate
python run_all.py
```

The first run downloads about 210 MB from StatsBomb. Files that are already in `data/raw` are not
downloaded again. Tested with Python 3.12, 3.13 and 3.15.

`python run_all.py --from 6` starts at a later phase, `python run_all.py --only 11` runs one phase.

## Where the football values come from

None of them is typed in. Phase 3 measures them on Euro 2020 and saves them in
`data/processed/measured_values.json`.

| Value | Measured | How |
|---|---|---|
| Ball time | for example 1.49 s for 20 m on the ground | length and recorded time of completed passes |
| Running speed | 8.1 m/s | distance / time of 6,053 runs with the ball of at least 10 m |
| Reaction time, passing team | 0.96 s | distance to the ball, ball travel time and who got the ball |
| Reaction time, defending team | 1.48 s | the same |
| Spread of arrival times | 0.46 s | the same |
| Pressure distance | 3.0 m | the line that separates "under pressure" from "free" best |

The reaction times include the time a player needs to get up to speed. They are found by trying
values until the model best explains who got the ball in Euro 2020.

Each player's own velocity (distance between two photos / time between them) was tested as well.
It made the predictions worse, because the photos are 1.2 seconds apart and not exact enough. See
`outputs/04_pass_model/check_own_velocity.csv`.

`src/textbook_values.py` holds the values from the literature. They are used in one comparison
only ("textbook or measured?"), never for a result.

What is still fixed in `config.py`:

- **Size of the pitch and the box, names of events:** these are definitions.
- **10-minute windows and how many passes they need:** rules of the proposal. Other rules give the same answers.
- **"Top speed" = the speed only 1 in 20 long runs beats:** the real maximum is useless, because one
  wrong time stamp gives hundreds of metres per second.
- **1 and 5 times in 100:** the usual limits in statistics.
- **Number of repeats, random seed, 16 x 12 grid for expected threat:** settings of the calculation.

## How the pass model works

Every pass is judged by what the passer faced at the moment of the kick, never by how the pass ended.

1. **Receiver.** Which team-mate was the pass meant for? Completed pass: the man who got it. Failed pass:
   StatsBomb records the intended receiver for most of them (81% in Euro 2020, 76% in Euro 2024, 63% in World
   Cup 2022). For the others it is the team-mate closest to the line of the kick. Where we can check this rule,
   it finds the recorded receiver in 77 to 79% of the cases.
2. **Positions.** A player needs *reaction time + distance / running speed* to reach the ball. If that is
   less than the ball's time, he is probably there. The chance for the passing team is its share of all
   these chances at the receiver (Spearman et al., 2017, with immediate control of the ball).
3. **Pass type and pressure.** A logistic regression adds that high passes, passes to a team-mate close to the
   opponents' goal and passes with an opponent close to the passer fail more often. It is fitted separately for
   ground, low and high passes, with four numbers each. Pressure goes in as metres between the passer and the
   nearest opponent.

On tournaments it has never seen, this model is as good as machine learning with the same information (Brier score
on Euro 2024: 0.0721 for both).

Spearman's control rate (lambda) is not needed: the data fit better the larger it gets, and then it drops
out of the formula. Opponents on the way of the ball were tested too and change almost nothing. Both
checks are in `outputs/04_pass_model/`.

## Three choices, and the data behind them

- **Output 1 alone decides GOOD or BAD.** Over 56 teams it goes together with the expected-goals difference
  (correlation 0.52). Output 2 does not (-0.24), and mixing both hides the link (0.19).
- **All passes count, each judged at its own level of pressure.** The score for passes under pressure alone
  stands next to it. Over all passes luck moves the score only half as much, and it foretells how a team
  passes under pressure in another tournament just as well (0.59 against 0.56).
- **Failed passes are judged at the intended receiver.** Then the same team gets a similar score in another
  tournament (average correlation 0.70). Judged where the ball was lost, it is only 0.41.

See `outputs/08_supporting/`.

## How safe are the verdicts?

Phase 11 works out every verdict again with one thing changed: 11 tests of output 1 and 5 of output 2. Some of
the changes: another running speed, one rule for finding every receiver, machine learning instead of the formula,
a correction for strong and weak opponents, no photos at all, one match less.

**No team ever moves from the good side to the bad side or back.** But some verdicts become AVERAGE in some
tests. This table shows in how many tests each team stays on the same side:

| | Output 1 (11 tests) | Output 2 (5 tests) |
|---|---|---|
| Euro 2024 | Germany 11, Slovenia 11, Romania 9, Spain 8 | Albania 4, England 3, Switzerland 2 |
| World Cup 2022 | Australia 11, Iran 11, England 10, Wales 10, Spain 9, Brazil 8, Japan 8, Germany 5, Morocco 3 | Croatia 4, Spain 4 |

So in Euro 2024 Germany stays on the good side and Slovenia on the bad side whatever we change. The weakest verdicts
are those of Germany and Morocco in World Cup 2022 and the network of Switzerland.

Germany also played Euro 2024 at home. That does not explain its verdict: teams of Euro 2020 completed only 0.2
passes per 100 more at home (95% range -0.9 to +1.2), and with the same help Germany is still GOOD.

## What changed since the poster

The poster showed preliminary results. All four points of its "Future Work" are done.

| On the poster | Now | Why |
|---|---|---|
| Model 3 has 5.4% less error than Model 2 | no gain in any of three tournaments | The poster valued passes where they ended. That place already tells whether the pass worked. Now they are valued at the player they were meant for. |
| Retained efficiency is not linked to net xT; control for opponent strength | still no clear link, with the opponents taken into account | Each window is compared with windows of the same team and the same opponent. |
| Test on another 360 tournament | World Cup 2022 | All answers and verdicts are tested there too. |
| The path of the ball, lambda at the edge of its grid (30) | both tested, both not needed | See phase 4. |
| Only 11 of 817 windows had high pressure | 169 of 817 | The pressure distance is measured (3.0 m), not set to 2 m. |
| The pressure effect depended on the version of the model | it shows in all three tournaments and with seven definitions | The model is now right on average in every kind of pass. |
| 10 more of 100 passes under pressure: pass efficiency -0.011 | -0.008 | Pressure within 3.0 m instead of 2 m, and a better model. |
| Most central player missing: 59.8% of the network left, random player 77.7% | 59.6% and 77.7% | |

## The eleven phases

| Phase | What it does | Results |
|---|---|---|
| 1 | Downloads Euro 2020, Euro 2024 and World Cup 2022 | `outputs/01_download` |
| 2 | Cleans the data, shows what is kept, removed and why, finds the receiver of every pass | `outputs/02_eda` |
| 3 | Measures ball time, speed, reaction times, spread and pressure distance | `outputs/03_measured_values` |
| 4 | Finishes the pass model and tests it on tournaments it has never seen | `outputs/04_pass_model` |
| 5 | Gives every pass its expected completion and its value | `outputs/05_scored_passes` |
| 6 | **Output 1** | `outputs/06_output1` |
| 7 | **Output 2** | `outputs/07_output2` |
| 8 | Supporting results: effect of pressure, choice of passes, link to results, same teams in other tournaments | `outputs/08_supporting` |
| 9 | The two outputs and the final verdict | `outputs/FINAL` |
| 10 | The four research questions, and a table of the players | `outputs/10_research_questions`, `outputs/FINAL` |
| 11 | Rechecks everything in other ways, PASS or FAIL, and tests how safe each verdict is | `outputs/11_recheck`, `outputs/FINAL` |

Every phase writes its tables as csv, its log as txt and its figures as png. Most phases also write a correlation
matrix (csv) with its heatmap (png).

## Limits

- Photos show only the players in the camera view and give no speeds.
- The receiver of 19 to 37% of the failed passes is worked out, not recorded.
- A verdict is about one tournament. Teams play only 3 to 7 matches and meet different opponents.
- With 24 teams, one PROBABLY verdict per output can still be luck.
- Output 2 hardly repeats from one tournament to the next. It describes this tournament only.
- The answers describe what goes together. They do not prove what causes what.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data). When you publish work based on it, such as a poster,
they ask you to name StatsBomb as the source and to show their logo.
