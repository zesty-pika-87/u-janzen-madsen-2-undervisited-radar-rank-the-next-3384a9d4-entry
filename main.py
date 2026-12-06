"""Undervisited Radar — rank the next Roblox breakout. 

Model: ridge regression on the breakout indicator (0/1), fitted on all 12
public practice snapshots (2,325 eligible games, 68 breakouts), L2 lam=1.0.
Features are per-game snapshot statistics + new-launch interactions.
Policy: platform drift (last7/first7 total daily visits) < 1.08 -> empty list
(dead week); otherwise list games with ridge score >= 0.12, top 10 by score.

Reads /input/<id>.in, writes /output/<id>.out. Deterministic, stdlib only.
"""
import json, math, os

# Fitted weights (ridge, lam=1.0, all 12 practice cases). Filled in after fit.
MU = {"accel": 0.07166, "exp14": 0.123526, "exp7": 0.179148, "exp7_x_steady": 0.053508, "exp7_x_zero": 0.12564, "exp_age": 0.243515, "exp_fav": 0.009451, "exp_sess": 0.12108, "exp_total": 10.297586, "fav": 0.052467, "fav_x_zero": 0.007777, "flat_total": 8.701341, "gap_ratio": 422.196197, "l3f3": 1.722783, "l7f7": 1.403486, "last3med": 76.032276, "last_med7": 53.177016, "last_need": -3.318269, "last_x_zero": 0.853909, "log_age": 3.572775, "log_last": 4.727516, "log_med7": 4.150645, "log_visits": 8.060291, "med_ratio": -3.895139, "mom": 0.434624, "need": 11.446993, "need_days": 7.393332, "new_launch": 0.095484, "proj_exp_total": 10.297586, "rate_ratio": -3.318269, "rec_x_zero": -0.179587, "recency": -3.332775, "sess": 13.89871, "sess_x_zero": 1.979515, "spike": 109.088452, "ts_rel": 1.308252, "zero_days": 0.147742, "zero_frac": 0.147742}
SD = {"accel": 0.792599, "exp14": 0.204319, "exp7": 0.414739, "exp7_x_steady": 0.161983, "exp7_x_zero": 0.307265, "exp_age": 0.722301, "exp_fav": 0.025303, "exp_sess": 0.327831, "exp_total": 2.897979, "fav": 0.029847, "fav_x_zero": 0.018299, "flat_total": 1.374587, "gap_ratio": 956.958931, "l3f3": 2.84783, "l7f7": 2.598044, "last3med": 267.39313, "last_med7": 236.200525, "last_need": 1.601201, "last_x_zero": 1.701913, "log_age": 1.581743, "log_last": 1.571009, "log_med7": 1.7927, "log_visits": 1.31499, "med_ratio": 1.831356, "mom": 0.189707, "need": 0.071476, "need_days": 1.991047, "new_launch": 0.293882, "proj_exp_total": 2.897979, "rate_ratio": 1.601201, "rec_x_zero": 0.356093, "recency": 1.524062, "sess": 7.748136, "sess_x_zero": 4.632889, "spike": 364.181606, "ts_rel": 9.824511, "zero_days": 0.287697, "zero_frac": 0.287697}
W = {"accel": -0.012176, "exp14": 0.004096, "exp7": 0.020332, "exp7_x_steady": 0.023144, "exp7_x_zero": 0.015243, "exp_age": -0.066562, "exp_fav": 0.035672, "exp_sess": -0.000814, "exp_total": 0.013401, "fav": 0.013595, "fav_x_zero": -0.030005, "flat_total": 0.17466, "gap_ratio": 0.150533, "l3f3": 0.039377, "l7f7": -0.021942, "last3med": -0.038048, "last_med7": 0.013675, "last_need": -0.011105, "last_x_zero": -0.055097, "log_age": -0.000533, "log_last": -0.010267, "log_med7": 0.001261, "log_visits": -0.060936, "med_ratio": 0.000332, "mom": 0.023346, "need": 0.023114, "need_days": 0.034259, "new_launch": -0.113231, "proj_exp_total": 0.013401, "rate_ratio": -0.011105, "rec_x_zero": 0.062449, "recency": 0.041993, "sess": 0.000463, "sess_x_zero": 0.020314, "spike": 0.016976, "ts_rel": 0.006337, "zero_days": 0.020342, "zero_frac": 0.020342}
THRESH = 0.12
DRIFT_GATE = 1.08


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def theil_sen(xs):
    slopes = []
    n = len(xs)
    for i in range(n):
        xi = xs[i]
        for j in range(i + 1, n):
            slopes.append((xs[j] - xi) / (j - i))
    return median(slopes)


def log_slope(d):
    n = len(d)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def feats(g):
    d = g["daily_visits"]
    v = g["visits"] or 1
    last7 = d[-7:]
    first7 = d[:7]
    med7 = median(last7) or 1.0
    med_all = median(d) or 1.0
    e7 = log_slope(last7)
    e7c = max(-0.2, min(0.35, e7))
    proj_exp = 0.0
    for t in range(1, 31):
        proj_exp += med7 * math.exp(e7c * t)
    proj_flat = med7 * 30
    need = max(1, 100000 - g["visits"])
    fav = g["favorites"] / v
    sess = g["avg_session_min"]
    log_age = math.log(g["days_since_release"])
    zero_frac = sum(1 for x in d if x == 0) / len(d)
    f = {}
    f["log_visits"] = math.log1p(g["visits"])
    f["log_last"] = math.log1p(d[-1])
    f["log_med7"] = math.log1p(med7)
    f["exp7"] = e7
    f["exp14"] = log_slope(d)
    f["ts_rel"] = theil_sen(d) / med_all
    f["l7f7"] = math.log((sum(last7) + 1) / (sum(first7) + 1))
    f["l3f3"] = math.log((sum(d[-3:]) + 1) / (sum(d[:3]) + 1))
    f["fav"] = fav
    f["sess"] = sess
    f["log_age"] = log_age
    f["spike"] = max(d) / med_all
    f["mom"] = sum(1 for i in range(1, len(last7)) if last7[i] > last7[i - 1]) / max(1, len(last7) - 1)
    f["last3med"] = (sum(d[-3:]) / 3) / med_all
    f["need"] = math.log1p(max(0, 100000 - g["visits"]))
    f["gap_ratio"] = (100000 - g["visits"]) / max(1.0, med7 * 30)
    f["flat_total"] = math.log1p(g["visits"] + proj_flat)
    f["exp_total"] = math.log1p(g["visits"] + proj_exp)
    f["rate_ratio"] = math.log((d[-1] + 1) / max(1.0, need / 30.0))
    f["med_ratio"] = math.log((med7 + 1) / max(1.0, need / 30.0))
    f["accel"] = log_slope(d[-3:]) - log_slope(d[:11]) if len(d) >= 11 else 0.0
    f["zero_days"] = zero_frac
    f["recency"] = math.log((d[-1] + 1) / (v + 1))
    f["new_launch"] = 1.0 if g["days_since_release"] <= 3 else 0.0
    f["zero_frac"] = zero_frac
    f["exp_fav"] = e7 * fav
    f["exp_sess"] = e7 * sess / 20.0
    f["exp_age"] = e7 * log_age
    f["last_med7"] = d[-1] / med7
    f["proj_exp_total"] = math.log1p(g["visits"] + proj_exp)
    f["need_days"] = math.log(need / max(1.0, med7))
    f["last_need"] = math.log((d[-1] + 1) / max(1.0, need / 30.0))
    f["exp7_x_zero"] = e7 * zero_frac
    f["exp7_x_steady"] = e7 * (1 - zero_frac)
    f["last_x_zero"] = f["log_last"] * zero_frac
    f["fav_x_zero"] = fav * zero_frac
    f["sess_x_zero"] = sess * zero_frac
    f["rec_x_zero"] = f["recency"] * zero_frac
    return f


def score_game(g):
    f = feats(g)
    s = 0.0
    for k, w in W.items():
        s += w * (f[k] - MU[k]) / SD[k]
    return s


def rank_snapshot(snap):
    games = snap["games"]
    # platform drift: second half vs first half of the daily series
    # (14 days -> 7v7; the 7-day example -> 3v4). 0-padding must not count.
    n = len(games[0]["daily_visits"]) if games else 14
    half = n // 2
    tot_first = 0
    tot_last = 0
    for g in games:
        dv = g["daily_visits"]
        tot_first += sum(dv[:half])
        tot_last += sum(dv[half:])
    drift = tot_last / tot_first if tot_first else 1.0
    if drift < DRIFT_GATE:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((score_game(g), g["id"]))
    scored.sort(key=lambda x: -x[0])
    return [gid for s, gid in scored if s >= THRESH][:10]


def main():
    # The grader mounts the case at /input and /output (docker) or passes
    # their stand-ins via MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (process).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_path = os.path.join(out_dir, fn[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
