"""Roblox Radar: rank undervisited games most likely to break out.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) and
writes {"ranked": [game ids]}: at most 10 games under 25,000 visits
expected to pass 100,000 visits within 30 days, likeliest first.

Model: ensemble of 7 logistic regressions (5 L2 strengths on all
practice data, 1 fit on new launches only, 1 on established eligible
games only), coefficients fitted offline on the 12 public practice
snapshots and embedded below. Features: platform drift (median
log-daily slope of established games, identifies the kind of week),
drift-adjusted growth slope (weighted log-linear fit), current daily
level, fit residual (one-day spikes have large residuals and never
break out), favorites share and session length (staying power),
mechanistic 30-day projections under three growth-duration variants,
age and launch recency.

List length k (0..10) maximizes expected score under the contest
formula: week-kind posterior from platform drift (quiet / normal /
viral / empty, hidden-set priors 6/3/6/2), breakout-count distribution
per kind, per-pick probabilities from the ensemble. An empty week is
answered with an empty list.

IO: with two arguments, reads argv[1] and writes argv[2]; otherwise
reads every *.in in $MAKEFUN_INPUT_DIR (or /input) and writes the
matching *.out in $MAKEFUN_OUTPUT_DIR (or /output); otherwise
stdin -> stdout. Pure stdlib, offline, deterministic.
"""

import json
import math
import os
import statistics
import sys


# ---------------------------------------------------------------- features

def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _fit_log(daily):
    """Weighted OLS of log(daily) on day index over nonzero days,
    weights = daily count (Poisson noise). Returns
    (slope, intercept, resid_rms_unweighted, nz) or None if all zero."""
    pts = [(i, math.log(d), float(d)) for i, d in enumerate(daily) if d > 0]
    if not pts:
        return None
    if len(pts) == 1:
        return 0.0, pts[0][1], 0.0, 1
    sw = sum(p[2] for p in pts)
    mx = sum(p[2] * p[0] for p in pts) / sw
    my = sum(p[2] * p[1] for p in pts) / sw
    sxx = sum(p[2] * (p[0] - mx) ** 2 for p in pts)
    slope = (sum(p[2] * (p[0] - mx) * (p[1] - my) for p in pts) / sxx
             if sxx else 0.0)
    inter = my - slope * mx
    resid = math.sqrt(sum((p[1] - inter - slope * p[0]) ** 2
                          for p in pts) / len(pts))
    return slope, inter, resid, len(pts)


def _num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _daily(game):
    daily = game.get('daily_visits')
    if not isinstance(daily, list):
        return []
    return [max(_num(d), 0.0) for d in daily]


def platform_drift(games):
    """Median log-daily slope of established games (>=25k visits)."""
    slopes = []
    for g in games:
        if _num(g.get('visits')) >= 25000:
            f = _fit_log(_daily(g))
            if f and f[3] >= 5:
                slopes.append(f[0])
    if not slopes:
        return 0.0, 0
    return statistics.median(slopes), len(slopes)


def _project(visits, level, g, days_grow, decay=0.04):
    """Projected total visits after 30 days: daily grows at rate g for
    days_grow days (daily capped at 9000), then decays.
    Returns log(total / 100000)."""
    total = float(visits)
    daily = level
    for t in range(1, 31):
        if t <= days_grow:
            daily = min(daily * math.exp(g), 9000.0)
        else:
            daily = daily * math.exp(-decay)
        total += daily
    return _clamp(math.log(max(total, 1.0) / 100000.0), -4.0, 3.0)


def game_features(game, drift):
    """Feature vector for one eligible game, fixed order:
    bias, slope_adj, log_level, resid, resid_hinge, fav_rate,
    log_session, log_age, nz_le2, nz_3_5, spike, proj_short, proj_mid,
    proj_long, drift, visits_frac, slope_recent, slope_x_q,
    slope_hinge, level_hinge."""
    daily = _daily(game)
    n_days = len(daily)
    visits = _num(game.get('visits'))
    fav_rate = _num(game.get('favorites')) / max(visits, 1.0)
    session = _num(game.get('avg_session_min'))
    age = _num(game.get('days_since_release'), 14.0) or 14.0

    f = _fit_log(daily)
    if f is None:
        slope_raw, level, resid, nz = drift, 0.0, 0.0, 0
    else:
        slope_raw, inter, resid, nz = f
        level = math.exp(_clamp(inter + slope_raw * max(n_days - 1, 0), -5, 12))
        if nz <= 2:
            level *= 0.75  # one or two days: shrink toward typical launch

    # shrink slope toward platform drift when few nonzero days
    w = min(1.0, max(nz - 1, 0) / 6.0)
    g_rate = drift + (slope_raw - drift) * w
    slope_adj = (slope_raw - drift) * w

    # staying power q in (0,1) from favorites share and session length
    q = 1.0 / (1.0 + math.exp(-(28.0 * (min(fav_rate, 0.12) - 0.05)
                                + 0.16 * (min(session, 30.0) - 13.0))))
    g_cap = _clamp(g_rate, -0.08, 0.30)

    last = daily[-1] if daily else 0.0
    spike = _clamp(math.log((last + 1.0) / (level + 1.0)), -1.5, 2.0)

    # recent-window slope (last 7 days): fading growers drop here
    fr = _fit_log(daily[-7:]) if n_days >= 7 else None
    if fr and fr[3] >= 3:
        wr = min(1.0, max(fr[3] - 1, 0) / 4.0)
        slope_recent = (fr[0] - drift) * wr
    else:
        slope_recent = slope_adj

    log_level = _clamp(math.log(max(level, 1.0)) - 5.5, -4, 3)
    return [
        1.0,                                            # bias
        slope_adj * 5.0,                                # growth vs platform
        log_level,                                      # current daily level
        min(resid, 1.0) * 2.0,                          # noise / spike-ness
        max(0.0, resid - 0.25) * 4.0,                   # resid cliff hinge
        _clamp(fav_rate, 0, 0.12) * 12.0,               # favorites share
        _clamp(math.log(max(session, 0.5)) - 2.55, -2, 1.1),  # session length
        _clamp(math.log(max(age, 1.0)) - 3.4, -3, 2.5),       # age
        1.0 if nz <= 2 else 0.0,                        # brand-new launch
        1.0 if 3 <= nz <= 5 else 0.0,                   # very new launch
        spike,                                          # last day vs fitted
        _project(visits, level, g_cap, 3.0 + 11.0 * q),   # projection, short
        _project(visits, level, g_cap, 5.0 + 20.0 * q),   # projection, mid
        _project(visits, level, g_cap, 8.0 + 34.0 * q),   # projection, long
        drift * 25.0,                                   # week-kind signal
        _clamp(visits / 25000.0, 0, 1),                 # head start to 100k
        slope_recent * 5.0,                             # recent growth
        slope_adj * (q - 0.5) * 5.0,                   # growth x staying power
        max(0.0, slope_adj - 0.22) * 5.0,              # extreme-slope hinge
        max(0.0, log_level - 1.9),                      # very-high-level hinge
    ]


# Logistic-regression ensemble fitted on the 12 practice snapshots
# (2,325 eligible games, 68 breakouts): five L2 strengths on all data,
# then one model fit on new launches (<=5 nonzero days) only and one on
# the rest. Probabilities are averaged.
MODELS = [
    [-5.1253, 3.3710, 1.2089, 0.3055, -3.1614, 0.9921, 0.8354, 0.1081, 1.5759, 0.6366, -0.3738, 0.7166, 0.4946, -0.9797, 2.3466, 0.0465, -0.3237, 0.1098, -0.4298, -2.0237],
    [-3.8913, 2.1142, 0.8933, -0.2413, -2.3339, 0.8696, 0.7133, 0.0228, 1.1008, 0.3252, -0.2402, 0.7744, 0.4475, -0.5789, 2.0869, -0.2306, 0.0461, -0.0456, -0.2792, -1.0415],
    [-3.1230, 1.3708, 0.6670, -0.4484, -1.8407, 0.7506, 0.6188, -0.0538, 0.7901, 0.1416, -0.0770, 0.7426, 0.4547, -0.2681, 1.8554, -0.3173, 0.1505, -0.0674, -0.1913, -0.6116],
    [-2.5268, 0.8352, 0.4687, -0.5122, -1.4578, 0.6146, 0.5285, -0.1303, 0.5478, 0.0169, 0.0564, 0.6636, 0.4890, 0.0119, 1.5874, -0.3098, 0.1484, -0.0428, -0.1319, -0.3582],
    [-2.1034, 0.4867, 0.3138, -0.4919, -1.1663, 0.4750, 0.4442, -0.1942, 0.3701, -0.0484, 0.1281, 0.5680, 0.5236, 0.2317, 1.2858, -0.2545, 0.1102, -0.0079, -0.0959, -0.2137],
    [-3.7801, 0.0564, 0.0381, -0.2296, -0.0644, 0.8738, 0.7285, -0.7841, 0.0876, -0.0876, -0.1961, 0.2797, 0.1314, 0.6650, 1.6751, -0.3768, 0.2282, -0.2954, 0.0000, -0.3443],
    [-2.4558, 1.1935, 0.7229, -0.2110, -1.9801, 0.4004, 0.4482, 0.2020, 0.0000, 0.0000, 0.0774, 0.7908, 0.7397, -0.2833, 1.5224, -0.4278, -0.0709, 0.1568, -0.1097, -0.1984],
]


def breakout_prob(features):
    total = 0.0
    for weights in MODELS:
        z = sum(w * x for w, x in zip(weights, features))
        total += 1.0 / (1.0 + math.exp(-_clamp(z, -30.0, 30.0)))
    return total / len(MODELS)


# ------------------------------------------------------------- list length

# Week kinds: (name, typical platform drift, hidden-set prior count,
# breakout-count distribution). Drift separates the kinds sharply in
# the practice snapshots: viral ~+0.026, normal ~0, quiet ~-0.009,
# empty ~-0.024.
KINDS = [
    ('quiet', -0.0087, 6, (2, 3, 4)),
    ('normal', 0.0004, 3, (4, 5, 6, 7, 8)),
    ('viral', 0.0259, 6, (11, 12, 13, 14, 15, 16, 17, 18)),
    ('empty', -0.0236, 2, (0,)),
]
DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]  # rank weights
DENOM = [sum(DISCOUNT[:m]) for m in range(11)]


def week_posterior(drift, n_established):
    sd = 0.0045 * math.sqrt(105.0 / max(n_established, 8))
    scored = []
    for name, mu, prior, bdist in KINDS:
        log_post = -0.5 * ((drift - mu) / sd) ** 2 + math.log(prior)
        scored.append((name, log_post, bdist))
    top = max(s[1] for s in scored)
    weights = [(name, math.exp(lp - top), bdist)
               for name, lp, bdist in scored]
    total = sum(w for _, w, _ in weights)
    return [(name, w / total, bdist) for name, w, bdist in weights]


def choose_k(probs, drift, n_established):
    """probs sorted descending. Pick k maximizing expected score."""
    posterior = week_posterior(drift, n_established)
    best_k, best_value = 0, -1.0
    for k in range(min(10, len(probs)) + 1):
        numerator = sum(probs[i] * DISCOUNT[i] for i in range(k))
        value = 0.0
        for name, p_kind, bdist in posterior:
            if name == 'empty':
                value += p_kind * (1.0 if k == 0 else 0.0)
            elif k > 0:
                value += p_kind * sum(
                    numerator / DENOM[max(k, min(b, 10))]
                    for b in bdist) / len(bdist)
        if value > best_value:
            best_k, best_value = k, value
    return best_k


# -------------------------------------------------------------------- main

def rank_snapshot(snapshot):
    games = snapshot.get('games') if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    games = [g for g in games if isinstance(g, dict)]
    drift, n_established = platform_drift(games)
    scored = []
    seen = set()
    for game in games:
        gid = game.get('id')
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if _num(game.get('visits')) >= 25000:
            continue  # only games under 25,000 visits may be named
        try:
            prob = breakout_prob(game_features(game, drift))
        except Exception:
            prob = 0.0
        scored.append((gid, prob))
    scored.sort(key=lambda item: (-item[1], item[0]))
    probs = [p for _, p in scored]
    k = choose_k(probs, drift, n_established)
    return [gid for gid, _ in scored[:k]]


def solve_text(text):
    try:
        snapshot = json.loads(text)
    except Exception:
        return '{"ranked": []}\n'
    try:
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    return json.dumps({'ranked': ranked}) + '\n'


def _solve_dir(input_dir, output_dir):
    names = sorted(n for n in os.listdir(input_dir) if n.endswith('.in'))
    if not names:
        return False
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(input_dir, name), 'r',
                  encoding='utf-8-sig') as fh:
            answer = solve_text(fh.read())
        with open(os.path.join(output_dir, name[:-3] + '.out'), 'w',
                  encoding='utf-8') as fh:
            fh.write(answer)
    return True


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], 'r', encoding='utf-8-sig') as fh:
            answer = solve_text(fh.read())
        with open(argv[2], 'w', encoding='utf-8') as fh:
            fh.write(answer)
        return 0
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR')
    if input_dir and output_dir and os.path.isdir(input_dir):
        if _solve_dir(input_dir, output_dir):
            return 0
    if os.path.isdir('/input'):
        if _solve_dir('/input', '/output'):
            return 0
    sys.stdout.write(solve_text(sys.stdin.read()))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
