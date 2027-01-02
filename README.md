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

| Verdict | Luck alone gives this |
|---|---|
| GOOD or BAD | less than 1 time in 100 |
| PROBABLY GOOD or PROBABLY BAD | less than 5 times in 100 |
| AVERAGE | more often |

**Start with the folder `outputs/FINAL/`:** both outputs (table and figure), `final_verdict.txt`, and
`how_safe_are_the_verdicts.txt`, which shows how much each verdict can be trusted.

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
downloaded again. Tested with Python 3.12, 3.13 and 3.15 on Linux.

`python run_all.py --from 6` starts at a later phase, `python run_all.py --only 10` runs one phase.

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

## What is still fixed in `config.py`, and why

- **Size of the pitch and the box, names of events:** these are definitions.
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
3. **Pass type and pressure.** A logistic regression adds that high passes, passes to the box and passes
   with an opponent close to the passer fail more often. It is fitted separately for ground, low and high
   passes. Pressure goes in as metres between the passer and the nearest opponent.

On tournaments it has never seen, this model is almost as good as machine learning with the same
information (Brier score on Euro 2024: 0.0726 against 0.0721).

Spearman's control rate (lambda) is not needed: the data fit better the larger it gets, and then it drops
out of the formula. Interceptions on the way of the ball were tested too and change almost nothing. Both
checks are in `outputs/04_pass_model/`.

## Three choices, and the data behind them

- **Output 1 alone decides GOOD or BAD.** Over 56 teams it goes together with the expected-goals difference
  (correlation 0.50). Output 2 does not (-0.24), and mixing both hides the link (0.18).
- **All passes count, each judged at its own level of pressure.** The score for passes under pressure alone
  stands next to it. Over all passes luck moves the score only half as much, and it foretells how a team
  passes under pressure in another tournament just as well (0.57 against 0.53).
- **Failed passes are judged at the intended receiver.** Then the same team gets a similar score in another
  tournament (average correlation 0.68). Judged where the ball was lost, it is only 0.40.

See `outputs/08_supporting/`.

## How safe are the verdicts?

Phase 10 works out every verdict again with one thing changed: 11 tests of output 1 and 5 of output 2. Some of
the changes: another running speed, one rule for finding every receiver, machine learning instead of the formula,
a correction for strong and weak opponents, no photos at all, one match less.

**No team ever moves from the good side to the bad side or back.** But some verdicts become AVERAGE in some
tests. This table shows in how many tests each team stays on the same side:

| | Output 1 (11 tests) | Output 2 (5 tests) |
|---|---|---|
| Euro 2024 | Germany 11, Slovenia 11, Romania 9, Spain 8 | Albania 4, England 3, Switzerland 2 |
| World Cup 2022 | England 11, Australia 11, Iran 11, Wales 10, Spain 9, Japan 9, **Morocco 4** | Croatia 4, Spain 4 |

So Germany stays on the good side and Slovenia on the bad side whatever we change, and PROBABLY BAD for Morocco
is a weak verdict. The tables, the figure and a list of all tests are in `outputs/FINAL/how_safe_are_the_verdicts`.

Germany also played Euro 2024 at home. That does not explain its verdict: teams of Euro 2020 completed only 0.2
passes per 100 more at home (95% range -0.9 to +1.2), and with the same help Germany is still GOOD.

## The ten phases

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
| 10 | Rechecks everything in other ways, PASS or FAIL, and tests how safe each verdict is | `outputs/10_recheck`, `outputs/FINAL` |

Every phase writes its tables as csv, its log as txt, and its figures, with a correlation matrix and
heatmap, as csv and png.

## What was wrong before, and what changed

| Problem in the version before | Now |
|---|---|
| Verdicts were too sure. They only knew the luck of single passes and shuffled partners, not how much a team changes from match to match. With really equal teams, output 2 still gave 18 to 27% of them a verdict and output 1 8 to 12%, instead of 5%. | Luck is measured from the matches. Equal teams get a verdict about 5% of the time (phase 10 tests this). |
| Failed passes were judged where the ball was lost. An interceptor stands there, so bad passes looked like hard ones. Passes that went out of play were left out. | They are judged at the intended receiver, and passes out of play count as failed. |
| The final verdict added the points of both outputs and had no link with how teams played (0.03). | Output 1 decides (0.50), output 2 warns. |
| Output 1 was called "under pressure", but 59% of its passes were free, and its verdict did not say so. | Passes under pressure have their own score and verdict next to it. |
| Numbers were rounded twice, so two files could show 1.009 and 1.010 for the same team. | Rounded once. |
| On the World Cup map the names Brazil and Qatar stood at each other's dots. | Every name is closest to its own dot. |
| Full legal names (Kléper Laveran Lima Ferreira). | Known names (Pepe). |
| Nothing showed which verdicts are safe. The World Cup verdicts were never tested with other choices. | Every verdict of both tournaments is tested in 16 ways. No verdict changed because of this. |
| The test "only known receivers" left out failed passes but no completed ones, which is unfair to some teams. | One receiver rule for every pass, completed or not. |
| The commands in this file had remarks behind a `#`. The Mac terminal reads those as part of the command. | No remarks in the commands. |

The poster and the proposal still describe the first version.

## Limits

- Photos show only the players in the camera view.
- The receiver of 19 to 37% of the failed passes is worked out, not recorded.
- A verdict is about one tournament. Teams play only 3 to 7 matches and meet different opponents.
- With 24 teams, one PROBABLY verdict per output can still be luck.
- Output 2 hardly repeats from one tournament to the next. It describes this tournament only.

## Put the new version on GitHub

```bash
cd "CSE490D Project"
git init -b main
git remote remove origin
git remote add origin https://github.com/rafin-noor/CSE490D-Project.git
git fetch origin
git reset origin/main
git checkout origin/main -- .gitignore
git add -A
git commit -m "New version with two outputs and safety tests"
git push -u origin main
```

This also works if the folder was not connected to GitHub before, and it takes the old files off the page. The
message "No such remote" in the third line can be ignored.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data). When you publish work based on it, such as a poster,
they ask you to name StatsBomb as the source and to show their logo.
