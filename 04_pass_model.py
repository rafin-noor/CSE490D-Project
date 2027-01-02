"""
PHASE 4 - Finish the pass model and test it on tournaments it has never seen.

Fitted on Euro 2020 only:  logit(p) = positions + pass type + pressure, for each pass height
Tested on:                 Euro 2024 and World Cup 2022

Every pass is judged by what the passer faced at the kick: the team-mate the pass was meant for,
the opponents, the type of pass and the nearest opponent. How the pass ended is never used.

Also answers four questions with data:
  Are measured values better than textbook values?
  Does Spearman's control rate (lambda) matter?
  Does each player's own velocity, from two photos, help?
  Do opponents on the way of the ball matter, on top of those near the receiver?

Results: outputs/04_pass_model/ and data/processed/pass_model.json
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.ensemble import HistGradientBoostingClassifier

import config as C
from src import model as M
from src.textbook_values import TEXTBOOK
from src.utils import (TAG_COLOR, Logger, correlation_outputs, label, load_table,
                       load_values, phase_dir, save_values, savefig, zone)

OUT = phase_dir("04_pass_model")


def without_opponents(d: dict) -> np.ndarray:
    """What is known about each pass if we do not look at the opponents' positions."""
    p = d["p"]
    return p[["x", "y", "receiver_x", "receiver_y", "to_receiver"]].assign(
        high=p.height.eq("High Pass"), low=p.height.eq("Low Pass"), tag=p.under_pressure).to_numpy(float)


def with_opponents(d: dict) -> np.ndarray:
    near = np.sort(d["geo"]["opp"], axis=1)[:, :2]
    return np.column_stack([without_opponents(d), d["p1"], M.space(d["p"]), np.where(np.isinf(near), np.nan, near), d["p"].n_rivals])


# ------------------------------------------------------------------ test on unseen tournaments
def compare_models(data: dict, v: dict, beta: np.ndarray, log) -> None:
    fit = data[C.FIT_TAG]
    only = lambda p1: np.column_stack([np.ones(len(p1)), M.logit(p1)])            # positions and nothing else
    learn = lambda f: HistGradientBoostingClassifier(random_state=C.SEED).fit(f(fit), fit["done"])
    blind, seeing = learn(without_opponents), learn(with_opponents)

    def formula(columns):                          # fitted on Euro 2020, used on the others
        b = M.fit_logistic(columns(fit), fit["done"])
        return lambda t: expit(columns(data[t]) @ b)

    models = {
        "average completion rate": lambda t: np.full(len(data[t]["done"]), fit["done"].mean()),
        "positions, textbook values": formula(lambda d: only(M.positions(d["geo"], TEXTBOOK))),
        "positions, measured values": formula(lambda d: only(d["p1"])),
        "+ pass type": formula(lambda d: M.inputs(d["p"], d["p1"])),
        "+ pressure (the model we use)": lambda t: expit(data[t]["X"] @ beta),
        "machine learning, no opponents": lambda t: blind.predict_proba(without_opponents(data[t]))[:, 1],
        "machine learning, everything": lambda t: seeing.predict_proba(with_opponents(data[t]))[:, 1]}
    rows = [{"model": name, "tournament": label(tag), "brier": M.brier(q, data[tag]["done"]),
             "log_loss": M.log_loss(q, data[tag]["done"]),
             "completed_minus_expected": 100 * (data[tag]["done"].mean() - q.mean())}
            for name, f in models.items() for tag in C.TEST_TAGS for q in [f(tag)]]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "model_comparison.csv", index=False, float_format="%.4f")
    log("\nTEST ON TOURNAMENTS THE MODEL HAS NEVER SEEN (Brier score: lower is better)")
    wide = t.pivot(index="model", columns="tournament", values="brier").reindex(models)
    log.table(wide.reset_index(), 4)
    log("   The formula is about as good as machine learning with the same information, and can be explained.\n"
        "   Opponents' positions help: without them even machine learning predicts worse.")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    y = np.arange(len(wide))[::-1]
    ax.axhline(1.5, color="#bdbdbd", lw=1)                 # formula above, machine learning below
    for tag in C.TEST_TAGS:
        ax.plot(wide[label(tag)], y, "o", ms=9, mec="white", mew=1.5, color=TAG_COLOR[tag], label=label(tag))
    ax.set_yticks(y, wide.index)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Brier score on unseen matches (lower is better)")
    ax.set_title("Each step makes the predictions better")
    ax.legend(loc="lower right")
    savefig(fig, OUT / "model_comparison.png")


def calibration(data: dict, v: dict, beta: np.ndarray, log) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 100], [0, 100], color="#bdbdbd", lw=1)
    rows, kinds = [], []
    for tag in C.TEST_TAGS:
        d = data[tag]
        q = expit(d["X"] @ beta)
        g = pd.DataFrame({"q": 100 * q, "k": 100 * d["done"]}).groupby(pd.cut(q, np.linspace(0, 1, 11)), observed=True)
        t = g.agg(passes=("k", "size"), expected_pct=("q", "mean"), completed_pct=("k", "mean")).reset_index(drop=True)
        rows.append(t.assign(tournament=label(tag)))
        ax.plot(t.expected_pct, t.completed_pct, marker="o", ms=7, mec="white", color=TAG_COLOR[tag], label=label(tag))
        place, press = zone(d["p"].receiver_x, d["p"].receiver_y), M.pressured(d["p"], v["pressure_distance"]) == 1
        to_goal = np.hypot(C.PITCH_LENGTH - d["p"].receiver_x, C.PITCH_WIDTH / 2 - d["p"].receiver_y)
        for name, m in (("all passes", np.ones(len(q), bool)), ("to the box", place == "box"), ("to a player within 11 m of the goal", to_goal < 11),
                        ("high", d["p"].height.eq("High Pass").to_numpy()),
                        ("low", d["p"].height.eq("Low Pass").to_numpy()),
                        ("on the ground", d["p"].height.eq("Ground Pass").to_numpy()),
                        ("under pressure", press), ("free", ~press)):
            kinds.append({"tournament": label(tag), "passes": name, "number": int(m.sum()),
                          "completed_pct": 100 * d["done"][m].mean(), "expected_pct": 100 * q[m].mean()})
    ax.grid()
    ax.set_xlabel("expected to be completed (%)")
    ax.set_ylabel("really completed (%)")
    ax.set_title("Expected and real completion on unseen matches", fontsize=11)
    ax.legend()
    savefig(fig, OUT / "calibration.png")
    pd.concat(rows).to_csv(OUT / "calibration.csv", index=False, float_format="%.1f")
    kinds = pd.DataFrame(kinds)
    kinds.to_csv(OUT / "by_pass_type.csv", index=False, float_format="%.1f")
    log("\nEXPECTED AND REAL COMPLETION BY TYPE OF PASS (%). Expected = by the model fitted on Euro 2020")
    log.table(kinds, 1)


# ------------------------------------------------------------------ four checks
def check_control_rate(race: dict, v: dict, log) -> None:
    """Spearman's model also has a control rate, lambda: how fast a player controls the ball
    once he is there. Our formula is the case where control is immediate. Is that right?"""
    some = np.random.default_rng(C.SEED).choice(len(race["done"]), 3000, replace=False)
    geo, done = {k: a[some] for k, a in race["geo"].items()}, race["done"][some]
    edges = np.r_[0, np.geomspace(0.01, 10, 60)]         # from the ball's arrival to 10 seconds later
    middle, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)

    def chance(rate, react_own, react_opp, spread):
        steep = np.pi / (np.sqrt(3) * spread)
        t = (geo["time"][:, None] + middle)[:, :, None]
        own = expit(steep * (t - react_own - geo["own"][:, None] / v["speed"])).sum(2)
        opp = expit(steep * (t - react_opp - geo["opp"][:, None] / v["speed"])).sum(2)
        total = np.maximum(own + opp, 1e-300)
        hazard = rate * total * width
        still_free = np.exp(-(np.cumsum(hazard, 1) - hazard))
        won = still_free * -np.expm1(-hazard)
        return np.clip((won * own / total).sum(1) / won.sum(1), 1e-9, 1 - 1e-9)

    start = [v["react_own"], v["react_opp"], np.log(v["spread"])]
    rows = []
    for rate in (0.5, 1, 2, 4, 8, 16, 32, 128):
        res = minimize(lambda x: M.log_loss(chance(rate, x[0], x[1], np.exp(x[2])), done), start,
                       method="Nelder-Mead", options={"xatol": 5e-3, "fatol": 1e-5, "maxiter": 90})
        rows.append({"control_rate_per_s": rate, "log_loss": res.fun})
    now = minimize(lambda x: M.log_loss(M.p_positions(geo, v["speed"], x[0], x[1], np.exp(x[2])), done), start,
                   method="Nelder-Mead", options={"xatol": 5e-3, "fatol": 1e-5, "maxiter": 90})
    rows.append({"control_rate_per_s": np.inf, "log_loss": now.fun})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "check_control_rate.csv", index=False, float_format="%.5f")
    log("\nCHECK 1. Does the control rate (lambda) matter? Who got the ball, 3,000 Euro 2020 passes, fitted again for each rate")
    log.table(t, 5)
    log("   The error only falls as the rate grows, so the ball is controlled at once and lambda is not needed.")


def check_own_velocity(race: dict, v: dict, log) -> None:
    """Distance / time between two photos gives every player a velocity. Does it help?"""
    def shifted(p: pd.DataFrame, weight, react_own, react_opp):
        """Move every player on for his reaction time, at `weight` times his measured velocity."""
        def move(players, moved, gaps, react):
            out = []
            for xy, d, gap in zip(players, moved, gaps):
                if isinstance(d, np.ndarray) and len(d):
                    u = np.nan_to_num(d / gap)
                    u[np.hypot(u[:, 0], u[:, 1]) > v["speed"]] = 0      # faster than possible: wrong partner
                    xy = xy + weight * react * u
                out.append(xy)
            return out
        return M.geometry(p.assign(mates=move(p.mates, p.mates_moved, p.photo_gap, react_own),
                                   rivals=move(p.rivals, p.rivals_moved, p.photo_gap, react_opp)))

    fit, rows = race[C.FIT_TAG], []
    for weight in (0, 0.1, 0.25, 0.5, 1):
        f = dict(v)
        for _ in range(2 if weight else 1):               # positions depend on the reaction times: go round twice
            geo = shifted(fit["p"], weight, f["react_own"], f["react_opp"])
            f.update(M.fit_reaction(geo, fit["done"], v["speed"], start=[f["react_own"], f["react_opp"], f["spread"]], tol=1e-3))
        row = {"trust_in_own_velocity": weight, "brier_Euro 2020": M.brier(M.positions(geo, f), fit["done"])}
        for tag in C.TEST_TAGS:
            d = race[tag]
            row[f"brier_{label(tag)}"] = M.brier(M.positions(shifted(d["p"], weight, f["react_own"], f["react_opp"]), f), d["done"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "check_own_velocity.csv", index=False, float_format="%.5f")
    gap = fit["p"].photo_gap
    log(f"\nCHECK 2. Does each player's own velocity help to say who gets the ball? (two photos, {gap.median():.1f} s apart, "
        f"found for {100 * gap.notna().mean():.0f}% of passes)")
    log.table(t, 4)
    log("   0 = ignore it, 1 = trust it fully. Trusting it makes the predictions worse, so one measured\n"
        "   running speed is used for everybody. Two photos are too far apart and not exact enough.")


def check_way(data: dict, v: dict, log) -> None:
    """Can an opponent reach the ball somewhere on its way? Ten places between passer and receiver."""
    steep = np.pi / (np.sqrt(3) * v["spread"])

    def risk(d: dict) -> np.ndarray:
        p, time, early = d["p"], d["geo"]["time"][:, None], None
        for share in np.linspace(0.1, 1, 10):
            far = M.distances(list(p.rivals), p.x + share * (p.receiver_x - p.x), p.y + share * (p.receiver_y - p.y))
            here = steep * (share * time - v["react_opp"] - far / v["speed"])
            early = here if early is None else np.maximum(early, here)       # every opponent goes to his best place
        nobody = log_expit(-np.where(np.isfinite(early), early, -700)).sum(1)
        return M.logit(1 - np.exp(nobody)) * ~p.height.eq("High Pass")          # a high ball flies over them

    X = {t: np.column_stack([d["X"], risk(d)]) for t, d in data.items()}
    b = M.fit_logistic(X[C.FIT_TAG], data[C.FIT_TAG]["done"])
    now = M.fit_logistic(data[C.FIT_TAG]["X"], data[C.FIT_TAG]["done"])
    t = pd.DataFrame([{"tournament": label(tag), "brier_without_the_way": M.brier(expit(data[tag]["X"] @ now), data[tag]["done"]),
                       "brier_with_the_way": M.brier(expit(X[tag] @ b), data[tag]["done"])} for tag in C.TEST_TAGS])
    t.to_csv(OUT / "check_way_of_the_ball.csv", index=False, float_format="%.5f")
    log("\nCHECK 3. Do opponents on the way of the ball matter, on top of those near the receiver?")
    log.table(t, 4)
    log("   The gain is very small, so the simpler model is used.")


def main():
    log = Logger(OUT / "pass_model_log.txt", "PHASE 4 - FINISH THE PASS MODEL AND TEST IT")
    v = load_values("measured_values")
    data, race = {}, {}            # data: passes to judge. race: who got the ball where it really arrived
    for tag in C.TOURNAMENTS:
        everything = load_table(f"passes_{tag}")
        p = everything[everything.kept].reset_index(drop=True)
        geo = M.situation(p, v["ball_time"])
        p1 = M.positions(geo, v)
        data[tag] = {"p": p, "geo": geo, "p1": p1, "done": p.completed.to_numpy(float), "X": M.inputs(p, p1, M.space(p))}
        q = everything[everything.measure].reset_index(drop=True)
        race[tag] = {"p": q, "geo": M.geometry(q), "done": q.completed.to_numpy(float)}
    fit = data[C.FIT_TAG]

    beta = M.fit_logistic(fit["X"], fit["done"])
    se = np.sqrt(np.diag(M.uncertainty(fit["X"], fit["done"], beta, fit["p"].match_id)))
    t = pd.DataFrame([{"passes": h, "part": part, "coefficient": beta[i], "low_95": beta[i] - 1.96 * se[i], "high_95": beta[i] + 1.96 * se[i]}
                      for i, (h, part) in enumerate((h, part) for h in M.HEIGHTS for part in M.PARTS)])
    t.to_csv(OUT / "coefficients.csv", index=False, float_format="%.3f")
    save_values({"fitted_on": C.FIT_TAG, "coefficients": {f"{r.passes}: {r.part}": r.coefficient for r in t.itertuples()}}, "pass_model")
    log(f"\nLOGISTIC REGRESSION FITTED ON {label(C.FIT_TAG).upper()} (negative = completed less often), 95% range in csv")
    log.table(t.pivot(index="part", columns="passes", values="coefficient").loc[M.PARTS, M.HEIGHTS].reset_index(), 2)
    log("   Positions = log-odds of step 1. Space: one more metre between the passer and the nearest opponent multiplies the odds of a\n"
        "   completed pass by " + ", ".join(f"{np.exp(b):.2f} ({h.lower()})" for h, b in zip(M.HEIGHTS, beta[len(M.PARTS) - 1::len(M.PARTS)])) + ".")

    compare_models(data, v, beta, log)
    calibration(data, v, beta, log)
    check_control_rate(race[C.FIT_TAG], v, log)
    check_own_velocity(race, v, log)
    check_way(data, v, log)

    d = data[C.MAIN_TAG]
    correlation_outputs(pd.DataFrame({
        "high_pass": d["p"].height.eq("High Pass"), "low_pass": d["p"].height.eq("Low Pass"),
        "closeness_to_goal": M.closeness(d["p"].receiver_x, d["p"].receiver_y), "space_for_passer_m": M.space(d["p"]), "p_positions": d["p1"],
        "expected": expit(d["X"] @ beta), "completed": d["done"]}),
        f"Inputs and output of the pass model, {label(C.MAIN_TAG)}", OUT, "pass_model")
    log.close()


if __name__ == "__main__":
    main()
