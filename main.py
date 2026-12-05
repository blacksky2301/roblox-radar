#!/usr/bin/env python3
"""Undervisited Radar: rank small games likely to pass 100k visits in 30 days.

Approach (fitted on the 12 public practice snapshots, leave-one-snapshot-out
checked): an ensemble of five L2-regularized logistic models over
  - log-linear growth slope of daily_visits, centered on the platform drift
    (median slope of established games, which also identifies the week kind:
    viral / normal / quiet / nothing-breaks-out),
  - fitted current daily level, favorites share and session length
    (staying power), residual scatter (one-day spikes have huge residuals
    and never break out), launch age, and mechanistic 30-day forecasts that
    let growth persist for a duration set by staying power, then fade.
The list length is chosen to maximize expected points under the published
score (DCG ratio, bars 0.2/0.4/0.6, empty list for a nothing week), using a
posterior over week kinds from the drift and the models' probabilities.
"""
import json
import math
import os
import sys

# Ensemble weights, fitted on all 12 practice snapshots (lambda=1).
# Base features (17) then per-model extras; see features() / EXTRAS.
W = [
    [-3.1488, 0.8645, -0.5805, 1.3905, -0.7108, 1.1811, 0.7625, -1.5593,
     -2.5305, 0.4414, 0.6255, -0.5059, -0.5756, -0.0118, 1.8336, -0.327,
     -0.354, 0.5023, 0.3791, -0.3188, -0.1317],
    [-2.9253, 0.8434, -0.5598, 1.3271, -0.4844, 1.0685, 0.8059, -1.554,
     -2.5072, 0.4327, 0.9071, -0.6686, -0.5703, -0.0224, 1.7874, -0.4045,
     -0.4214, 0.6091, 0.2948, -0.669],
    [-4.0266, 0.9864, -0.439, 1.4947, -0.6857, 0.4809, 0.4278, -1.5377,
     -2.4987, 0.464, 0.6491, -0.4377, -0.63, 0.0902, 1.8229, -0.342,
     -0.3794, 0.6983, 1.014, -0.1372],
    [-3.1829, 0.8488, -0.5639, 1.4028, -0.707, 1.1862, 0.7763, -1.5474,
     -2.5043, 0.448, 0.638, -0.4925, -0.5499, 0.0076, 1.7592, -0.3192,
     -0.3719, 0.4893, 0.3549],
    [-2.8889, 0.8564, -0.5734, 1.3231, -0.4878, 1.0624, 0.7905, -1.5617,
     -2.5274, 0.4294, 0.899, -0.6841, -0.5974, -0.0427, 1.8658, -0.4114,
     -0.4053, 0.6276, 0.3156, -0.6717, -0.2864, -0.2088],
]
EXTRAS = [
    ["mech2a", "mech2b", "drift1", "drift2"],
    ["mech2a", "mech2b", "newlvl"],
    ["mech", "q2", "slopeq"],
    ["mech2a", "mech2b"],
    ["mech2a", "mech2b", "newlvl", "drift1", "drift2"],
]
# Week kinds: (drift center, drift sd, prior among hidden tests, breakout counts)
KINDS = [
    (-0.024, 0.004, 2 / 17, [0]),
    (-0.008, 0.005, 6 / 17, [2, 3, 4]),
    (0.001, 0.004, 3 / 17, [4, 5, 6, 7, 8]),
    (0.027, 0.004, 6 / 17, list(range(11, 19))),
]


def logreg(daily, lo=0, hi=None):
    """Slope/intercept/residual of log daily visits over nonzero days."""
    pts = [(i, math.log(max(1, x))) for i, x in enumerate(daily)
           if x > 0 and lo <= i < (hi if hi is not None else len(daily))]
    if len(pts) < 2:
        lvl = math.log(max(1, daily[-1])) if daily else 0.0
        return 0.0, lvl, 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    inter = my - slope * mx
    resid = math.sqrt(sum((p[1] - inter - slope * p[0]) ** 2 for p in pts) / n)
    return slope, inter, resid


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def staying_power(fav, sess):
    q1 = clamp((fav - 0.008) / 0.11, 0, 1)
    q2 = clamp((math.log(max(1.0, sess)) - 1.0) / 2.6, 0, 1)
    return 0.6 * q1 + 0.4 * q2


def mech_forecast(visits, level, slope, drift, nz, q, d0, d1):
    """Log of forecast total after 30 days: grow for D(q) days, then fade."""
    rel = min(nz, 8) / 8
    s = clamp((slope - drift) * (0.35 + 0.65 * rel) + drift, -0.05, 0.3)
    dur = d0 + d1 * q
    cur, tot = max(1.0, level), 0.0
    for t in range(30):
        cur *= math.exp(s if t < dur else drift - 0.01)
        tot += cur
    return math.log(max(100.0, visits + tot)) - 11.5


def features(g, drift):
    daily = [float(x) for x in (g.get("daily_visits") or [])]
    n = len(daily)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0) / max(1.0, visits)
    sess = float(g.get("avg_session_min") or 0)
    nz = sum(1 for x in daily if x > 0)
    slope, inter, resid = logreg(daily)
    half = n // 2
    slope7, _, _ = logreg(daily, half, n) if n >= 4 else (slope, 0, 0)
    last3 = sum(daily[-3:]) / max(1, min(3, n)) if n else 0.0
    first = sum(daily[:half]) / half if half else 0.0
    second = sum(daily[half:]) / (n - half) if n > half else 0.0
    ratio = second / max(1.0, first)
    level = math.exp(inter + slope * (n - 1)) if nz else 0.0
    rel = min(nz, 8) / 8
    sl = clamp(slope - drift, -0.1, 0.35)
    loglvl = math.log(max(10.0, level)) - 6
    loglast3 = math.log(max(10.0, last3)) - 6
    logsess = math.log(max(1.0, sess))
    q = staying_power(fav, sess)
    base = [1.0, sl * 10 * rel, sl * 10 * (1 - rel), loglvl, loglast3,
            fav * 10, logsess - 2.4, min(resid, 1.2),
            1.0 if resid > 0.35 else 0.0,
            1.0 if nz <= 2 else 0.0, 1.0 if 3 <= nz <= 4 else 0.0,
            visits / 25000, sl * 100 * fav, sl * logsess, drift * 20,
            clamp(slope7 - slope, -0.2, 0.4) * 5,
            math.log(clamp(ratio, 0.2, 5.0))]
    extra = {
        "mech": mech_forecast(visits, level, slope, drift, nz, q, 6, 26),
        "mech2a": mech_forecast(visits, level, slope, drift, nz, q, 2, 18),
        "mech2b": mech_forecast(visits, level, slope, drift, nz, q, 10, 30),
        "q2": q * 2,
        "slopeq": sl * 10 * q,
        "drift1": drift * 20 * sl * 10 * rel / 2,
        "drift2": drift * 20 * loglvl / 2,
        "newlvl": (1.0 if nz <= 4 else 0.0) * loglast3,
    }
    return base, extra


def prob(g, drift):
    base, extra = features(g, drift)
    total = 0.0
    for w, keys in zip(W, EXTRAS):
        x = base + [extra[k] for k in keys]
        z = sum(a * b for a, b in zip(w, x))
        total += 1.0 / (1.0 + math.exp(-clamp(z, -30, 30)))
    return total / len(W)


def platform_drift(games):
    slopes = []
    for g in games:
        if float(g.get("visits") or 0) >= 25000:
            daily = [float(x) for x in (g.get("daily_visits") or [])]
            if sum(1 for x in daily if x > 0) >= 2:
                slopes.append(logreg(daily)[0])
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes) // 2
    return slopes[m] if len(slopes) % 2 else (slopes[m - 1] + slopes[m]) / 2


def best_k(probs, drift):
    """List length maximizing expected points (bars 0.2/0.4/0.6, empty=5)."""
    post = []
    for mu, sd, prior, _ in KINDS:
        post.append(prior * math.exp(-0.5 * ((drift - mu) / sd) ** 2) / sd)
    tot = sum(post)
    post = [p / tot for p in post]
    ps = probs[:10]
    # Distribution of (hits, DCG) for each list length, from subset enumeration.
    dist = [dict() for _ in range(11)]
    for mask in range(1 << len(ps)):
        pr, dcg, hits = 1.0, 0.0, 0
        for i, p in enumerate(ps):
            if mask >> i & 1:
                pr *= p
                dcg += 1.0 / math.log2(i + 2)
                hits += 1
            else:
                pr *= 1.0 - p
            key = (hits, round(dcg, 6))
            # Each prefix pattern recurs once per completion of the rest.
            dist[i + 1][key] = dist[i + 1].get(key, 0.0) + pr / 2 ** (len(ps) - i - 1)
    dist[0][(0, 0.0)] = 1.0
    best, best_ep = 0, -1.0
    for k in range(min(10, len(ps)) + 1):
        ep = 0.0
        for (mu, sd, prior, counts), pw in zip(KINDS, post):
            if pw < 1e-9:
                continue
            if counts == [0]:
                ep += pw * (5.0 if k == 0 else 0.0)
                continue
            for t in counts:
                m = max(k, min(t, 10))
                den = sum(1.0 / math.log2(i + 2) for i in range(m))
                val = 0.0
                for (hits, dcg), pr in dist[k].items():
                    if hits > t:
                        continue
                    sc = dcg / den
                    val += pr * 6.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6)) / 3
                ep += pw * val / len(counts)
        if ep > best_ep:
            best, best_ep = k, ep
    return best


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    if inp is None:  # grader layout: /input/<id>.in -> /output/<id>.out
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
        inp = os.path.join(in_dir, names[0]) if names else os.path.join(in_dir, "input.in")
        base = os.path.basename(inp)
        stem = base[:-3] if base.endswith(".in") else base
        out = os.path.join(out_dir, stem + ".out")
    with open(inp, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    games = snap.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if float(g.get("visits") or 0) < 25000 and g.get("id") is not None:
            scored.append((prob(g, drift), str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = best_k([p for p, _ in scored], drift)
    ranked = [gid for _, gid in scored[:k]]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
