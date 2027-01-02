"""
PHASE 3 - Measure every football value from the matches. Nothing is typed in.

Only Euro 2020 is used, so Euro 2024 and World Cup 2022 stay untouched for testing.

  ball time          how long a ball needs for a distance, from the recorded time of completed passes
  running speed      distance / time of long runs with the ball
  reaction times     from distance to the ball, ball travel time and who got the ball
  spread             how much arrival times vary, from the same fit
  pressure distance  the distance that separates "under pressure" from "free" best

Results: outputs/03_measured_values/ and data/processed/measured_values.json
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

import config as C
from src import model as M
from src.utils import (AQUA, BLUE, MUTED, ORANGE, SEQUENTIAL, Logger, correlation_outputs, histogram, label, load_table,
                       phase_dir, save_values, savefig)

OUT = phase_dir("03_measured_values")
HEIGHTS = {"Ground Pass": BLUE, "Low Pass": AQUA, "High Pass": ORANGE}


def measure_ball(passes: pd.DataFrame, log) -> dict:
    """Ball speed for information, and the time a ball needs for a distance, which the model uses."""
    speed = passes.length / passes.travel_time
    t = speed.groupby(passes.height).describe(percentiles=[0.05, 0.5, 0.95])[["count", "5%", "50%", "95%"]]
    t.columns = ["passes", "slowest_5pct", "typical", "fastest_5pct"]
    t.reset_index().to_csv(OUT / "ball_speed.csv", index=False, float_format="%.1f")
    log("\nA. BALL. Speed = pass length / time from kick to arrival (metres per second)")
    log.table(t.reset_index(), 1)
    histogram(speed.clip(upper=40), "Ball speed of each pass = length / travel time", OUT / "ball_speed.png",
              "metres per second (faster ones are counted at 40)")

    law = M.fit_ball_time(passes)
    metres = [5, 10, 20, 30, 40]
    t = pd.DataFrame({"height": list(law), **{f"{m} m": M.ball_time(law, list(law), np.full(len(law), m)) for m in metres}})
    t.to_csv(OUT / "ball_time_by_distance.csv", index=False, float_format="%.2f")
    log("   Time a ball needs for a distance (seconds), fitted on completed passes: seconds = a * metres ^ b")
    log.table(t, 2)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    done = passes[passes.completed == 1]
    for height, color in HEIGHTS.items():
        q = done[done.height == height]
        g = q.groupby(pd.cut(q.length, [0, 5, 10, 15, 20, 25, 30, 40, 50, 60]), observed=True).agg(
            m=("length", "mean"), s=("travel_time", "median"), n=("length", "size"))
        g, x = g[g.n >= 30], np.linspace(3, 60, 100)
        ax.plot(g.m, g.s, "o", ms=7, mec="white", color=color, label=height.lower())
        x = x[x <= g.m.max() + 2]
        ax.plot(x, M.ball_time(law, np.repeat(height, len(x)), x), color=color, lw=1.5)
    ax.grid(axis="y")
    ax.set_ylim(0, None)
    ax.set_xlabel("length of the pass (m)")
    ax.set_ylabel("seconds from kick to arrival")
    ax.set_title(f"How long a ball needs: measured (dots) and fitted (lines), {label(C.FIT_TAG)}")
    ax.legend(loc="lower right")
    savefig(fig, OUT / "ball_time_by_distance.png")
    return law


def measure_speed(runs: pd.DataFrame, log) -> float:
    speed = M.top_speed(runs)
    long_runs = runs[runs.distance >= C.MIN_RUN_METRES]
    rows = [{"shortest_run_m": d, "runs": int((runs.distance >= d).sum()),
             **{f"percentile_{p}": M.top_speed(runs, p, d) for p in (90, 95, 98)}} for d in (5, 8, 10, 15, 20, 30)]
    pd.DataFrame(rows).to_csv(OUT / "running_speed_checks.csv", index=False, float_format="%.2f")
    log(f"\nB. RUNNING SPEED = distance / time of {len(long_runs):,} runs of at least {C.MIN_RUN_METRES} m")
    log(f"   top running speed ({C.TOP_SPEED_PERCENTILE}th percentile): {speed:.2f} m/s")
    log("   other lengths of run and other percentiles (metres per second):")
    log.table(pd.DataFrame(rows), 2)
    histogram(long_runs.speed.clip(upper=14), "Running speed = distance / time of each long run", OUT / "running_speed.png",
              "metres per second (faster ones are timing errors, counted at 14)", bins=56,
              line=(speed, f"top running speed\n  {speed:.1f} m/s"))
    return speed


def reaction_figure(geo: dict, done, v: dict) -> None:
    """Completion by who has time to reach the ball: what happened, and what the model says."""
    x, y = M.spare_time(geo, "opp", v["speed"]), M.spare_time(geo, "own", v["speed"])
    edges = np.arange(-1.5, 2.51, 0.25)
    n = np.histogram2d(y, x, [edges, edges])[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, values, title in ((axes[0], done, "What happened"), (axes[1], M.positions(geo, v), "What the fitted model says")):
        with np.errstate(invalid="ignore"):
            rate = np.where(n >= 20, 100 * np.histogram2d(y, x, [edges, edges], weights=values)[0] / n, np.nan)
        im = ax.pcolormesh(edges, edges, rate, cmap=SEQUENTIAL, vmin=0, vmax=100)
        ax.axvline(v["react_opp"], color=MUTED, ls=(0, (6, 4)), lw=1.5)
        ax.axhline(v["react_own"], color=MUTED, ls=(0, (6, 4)), lw=1.5)
        ax.text(v["react_opp"] + 0.06, -1.43, f"opponents\nreact in\n{v['react_opp']:.2f} s", fontsize=9, va="bottom")
        ax.text(2.46, v["react_own"] - 0.08, f"team-mates\nreact in\n{v['react_own']:.2f} s", fontsize=9, ha="right", va="top")
        ax.set_xlabel("nearest opponent: ball time minus running time (s)")
        ax.set_title(title)
    axes[0].set_ylabel("nearest team-mate: ball time minus running time (s)")
    fig.colorbar(im, ax=axes, label="% of passes completed", fraction=0.03, pad=0.02)
    fig.savefig(OUT / "reaction_times.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ pressure
def pressure_search(passes, p1, done) -> pd.DataFrame:
    """Try every distance from 0.5 to 8 m: how well does "an opponent is this close" explain completion?"""
    rows, beta = [], None
    for d in np.round(np.arange(0.5, 8.01, 0.1), 1):
        X = M.inputs(passes, p1, M.pressured(passes, d))
        beta = M.fit_logistic(X, done, start=beta)            # start from the last answer: saves time
        rows.append({"distance_m": d, "log_likelihood": -M.log_loss(expit(X @ beta), done) * len(done)})
    return pd.DataFrame(rows)


def best(search: pd.DataFrame) -> float:
    return float(search.distance_m[search.log_likelihood.idxmax()])


def measure_pressure(passes, p1, done, log) -> float:
    """Keep the distance that explains completion best."""
    t = t_search = pressure_search(passes, p1, done)
    t.to_csv(OUT / "pressure_distance_search.csv", index=False, float_format="%.2f")
    X, metres = M.inputs(passes, p1), M.inputs(passes, p1, M.space(passes))
    nothing, metres = (-M.log_loss(expit(x @ M.fit_logistic(x, done)), done) * len(done) for x in (X, metres))
    log(f"\nD. PRESSURE DISTANCE: {best(t):.1f} m. This line separates \"under pressure\" from \"free\" best.")
    log("   But pressure is not only yes or no: the exact distance explains completion even better (gain in log-likelihood"
        f"\n   {metres - nothing:.0f} against {t.log_likelihood.max() - nothing:.0f}). So the model uses metres, and the line is used to name a pass \"under pressure\".")

    free = expit(X @ M.fit_logistic(X, done))
    edges = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]
    t = pd.DataFrame({"d": passes.rival_distance.to_numpy(), "gap": 100 * (done - free)})
    g = t.groupby(pd.cut(t.d, edges), observed=True).agg(passes=("gap", "size"), distance_m=("d", "mean"),
                                                         actual_minus_expected=("gap", "mean"), se=("gap", "sem"))
    g.to_csv(OUT / "pressure_by_distance.csv", index_label="band", float_format="%.2f")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.errorbar(g.distance_m, g.actual_minus_expected, 1.96 * g.se, fmt="o", ms=7, color=BLUE, mec="white", elinewidth=2)
    ax.axvline(best(t_search), color=MUTED, ls=(0, (6, 4)), lw=1.5)
    ax.text(best(t_search) + 0.15, ax.get_ylim()[0] * 0.95, f"pressure distance {best(t_search):.1f} m", fontsize=9.5)
    ax.grid(axis="y")
    ax.set_xlabel("distance from the passer to the nearest opponent (m)")
    ax.set_ylabel("completed minus expected\n(per 100 passes)")
    ax.set_title(f"Close opponents make passes fail more than positions explain, {label(C.FIT_TAG)}")
    savefig(fig, OUT / "pressure_distance.png")
    return best(t_search)


# ------------------------------------------------------------------ all of it
def measure_reaction(tag: str) -> tuple[pd.DataFrame, dict, dict]:
    """Passes, their geometry and the values of one tournament, without printing anything."""
    p = load_table(f"passes_{tag}")
    p = p[p.measure].reset_index(drop=True)
    geo = M.geometry(p)
    speed = M.top_speed(load_table(f"runs_{tag}"))
    return p, geo, {"speed": speed, **M.fit_reaction(geo, p.completed.to_numpy(float), speed), "ball_time": M.fit_ball_time(p)}


def main():
    log = Logger(OUT / "measured_values_log.txt", f"PHASE 3 - MEASURE ALL VALUES FROM {label(C.FIT_TAG).upper()}")
    runs = load_table(f"runs_{C.FIT_TAG}")
    passes, geo, fit = measure_reaction(C.FIT_TAG)
    done = passes.completed.to_numpy(float)
    v = {"speed": fit["speed"], "ball_time": measure_ball(passes, log)}
    measure_speed(runs, log)
    v.update({k: fit[k] for k in ("react_own", "react_opp", "spread")})
    log("\nC. REACTION TIMES, from distance, ball travel time and who got the ball")
    log("   (they include the time a player needs to get up to speed)")
    log(f"   passing team   {v['react_own']:.2f} s\n   defending team {v['react_opp']:.2f} s\n"
        f"   spread of arrival times {v['spread']:.2f} s")
    reaction_figure(geo, done, v)

    judged = load_table(f"passes_{C.FIT_TAG}")
    judged = judged[judged.kept].reset_index(drop=True)
    at_kick = M.situation(judged, v["ball_time"])
    v["pressure_distance"] = measure_pressure(judged, M.positions(at_kick, v), judged.completed.to_numpy(float), log)

    ball_20m = lambda law: float(M.ball_time(law, ["Ground Pass"], [20])[0])

    # How certain are these values? Measure them again on resampled matches.
    draws = M.resampled_matches(passes.match_id)
    samples = []
    for _, count in draws.iterrows():
        speed = float(np.percentile(np.repeat(runs.speed, runs.match_id.map(count))[np.repeat(
            runs.distance, runs.match_id.map(count)) >= C.MIN_RUN_METRES], C.TOP_SPEED_PERCENTILE))
        times = passes.match_id.map(count).to_numpy()
        f = M.fit_reaction(geo, done, speed, times.astype(float), [v["react_own"], v["react_opp"], v["spread"]], tol=1e-3)
        law = M.fit_ball_time(passes.loc[np.repeat(passes.index, times)])
        q = np.repeat(judged.index, judged.match_id.map(count))
        found = pressure_search(judged.loc[q], M.positions(at_kick, {"speed": speed, **f})[q], judged.completed.to_numpy(float)[q])
        samples.append({"speed": speed, **{k: f[k] for k in ("react_own", "react_opp", "spread")},
                        "ball_20m": ball_20m(law), "pressure_distance": best(found)})
    s = pd.DataFrame(samples)
    s.to_csv(OUT / "values_on_resampled_matches.csv", index=False, float_format="%.3f")

    # The same measurements on the other tournaments. For comparison only, never used for a verdict.
    other = {C.FIT_TAG: {**v, "ball_20m": ball_20m(v["ball_time"])}}
    for tag in C.TEST_TAGS:
        f = measure_reaction(tag)[2]
        q = load_table(f"passes_{tag}")
        q = q[q.kept].reset_index(drop=True)
        found = pressure_search(q, M.positions(M.situation(q, f["ball_time"]), f), q.completed.to_numpy(float))
        other[tag] = {**f, "ball_20m": ball_20m(f["ball_time"]), "pressure_distance": best(found)}

    now = other[C.FIT_TAG]
    names = [("speed", "top running speed", "m/s", "distance / time of long runs with the ball"),
             ("react_own", "reaction time, passing team", "s", "distance, ball travel time and who got the ball"),
             ("react_opp", "reaction time, defending team", "s", "distance, ball travel time and who got the ball"),
             ("spread", "spread of arrival times", "s", "distance, ball travel time and who got the ball"),
             ("ball_20m", "ball time for 20 m on the ground", "s", "length and recorded time of completed passes"),
             ("pressure_distance", "pressure distance", "m", "distance to the passer and completion")]
    rows = [{"value": name, "measured": now[k], "low_95": now[k] - 1.96 * s[k].std(), "high_95": now[k] + 1.96 * s[k].std(),
             "unit": unit, "from": how, **{f"same_in_{label(t)}": other[t][k] for t in C.TEST_TAGS}}
            for k, name, unit, how in names]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "measured_values.csv", index=False, float_format="%.2f")
    log("\nALL MEASURED VALUES (low and high: 95% range)")
    log.table(table.drop(columns="from"), 2)

    save_values({"measured_on": C.FIT_TAG, "passes": len(passes), "runs": int((runs.distance >= C.MIN_RUN_METRES).sum()),
                 **v, "same_in_other_tournaments": {t: {k: other[t][k] for k in v} for t in C.TEST_TAGS}}, "measured_values")
    correlation_outputs(pd.DataFrame({
        "completed": done, "ball_travel_time": geo["time"], "nearest_mate_m": geo["own"].min(1),
        "nearest_opponent_m": np.where(np.isinf(geo["opp"].min(1)), np.nan, geo["opp"].min(1)),
        "opponent_to_passer_m": passes.rival_distance, "p_positions": M.positions(geo, v)}),
        f"What decides who gets the ball, {label(C.FIT_TAG)}", OUT, "measurement")
    log.close()


if __name__ == "__main__":
    main()
