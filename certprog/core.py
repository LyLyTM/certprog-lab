"""Exact toy models of certifiable benchmark progress under selection.

Lab-defined model (not a reproduction of any paper): a benchmark has
``n`` environments.  A configuration produces a gain ``x_i`` in each
environment (points, say), with a per-environment loss bound
``x_i >= -c``.  Development selects among ``K = 2**b`` configurations
on the same benchmark, so a reported gain is a gain *after selection*;
selection is charged ``b`` bits.

Certifiers compared:

* product e-value ``E = prod (x_i + c) / c`` -- under any null with
  ``E[x_i] <= 0`` per environment, ``E[E] <= 1``, so Markov gives
  ``P(E >= 2**b / delta) <= delta / 2**b`` per configuration and
  ``<= delta`` after selecting the best of ``2**b``.  When every
  environment shows the same gain ``g``, certification needs exactly
  ``((g + c) / c)**n >= 2**b / delta``.
* sign test: count positive environments, exact binomial tail at
  ``p = 1/2``, charged the same ``b`` bits (or not).
* fixed mean threshold ``mean(x) >= tau`` with no selection charge --
  the naive leaderboard rule.

Also: winner's curse of the selected configuration, spreading a fixed
task budget over more/fewer environments, one catastrophic
environment, correlated configurations (shared environment shock),
adjacent-record gaps, and how many selection bits an observed gain
can pay for.

Every probability and expectation is a Fraction.  Standard library
only.  (One helper returns a float for the closed-form threshold,
labelled as such; every check of it is exact.)
"""

from fractions import Fraction
from itertools import product
from math import comb, log2

F = Fraction
ZERO = F(0)
ONE = F(1)


# ---------------------------------------------------------------- basics

def binom_pmf(n, p, k):
    """P(K = k) for K ~ Binomial(n, p), exact."""
    if k < 0 or k > n:
        return ZERO
    return F(comb(n, k)) * p ** k * (ONE - p) ** (n - k)


def sign_tail(k, n):
    """P(Binomial(n, 1/2) >= k), exact."""
    return sum((binom_pmf(n, F(1, 2), j) for j in range(k, n + 1)), ZERO)


def mean(xs):
    return sum(xs, ZERO) / len(xs)


def e_value(xs, c):
    """Product e-value prod (x_i + c) / c.  Requires x_i >= -c."""
    out = ONE
    for x in xs:
        if x < -c:
            raise ValueError("gain below -c")
        out *= (x + c) / c
    return out


def certify_evalue(xs, c, b, delta):
    """E >= 2**b / delta, exact comparison."""
    return e_value(xs, c) * delta >= F(2) ** b


def certify_sign(xs, b, delta):
    """Sign test charged b bits: tail <= delta / 2**b."""
    pos = sum(1 for x in xs if x > 0)
    neg = sum(1 for x in xs if x < 0)
    if pos + neg == 0:
        return False
    return sign_tail(pos, pos + neg) * F(2) ** b <= delta


def certify_mean(xs, tau):
    return mean(xs) >= tau


def min_uniform_gain_float(n, b, c, delta):
    """Closed form c * (2**((b + log2(1/delta)) / n) - 1), as float.

    Reference only; ``uniform_gain_certifies`` checks any candidate
    gain exactly.
    """
    return float(c) * (2.0 ** ((b + log2(1.0 / float(delta))) / n) - 1.0)


def uniform_gain_certifies(g, n, b, c, delta):
    """Exact: gain g in every one of n environments certifies."""
    return certify_evalue([g] * n, c, b, delta)


def min_uniform_gain_grid(n, b, c, delta, step):
    """Smallest multiple of ``step`` that certifies, exact binary
    search over the multiplier."""
    if uniform_gain_certifies(ZERO, n, b, c, delta):
        return ZERO
    lo, hi = 0, 1
    while not uniform_gain_certifies(step * hi, n, b, c, delta):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if uniform_gain_certifies(step * mid, n, b, c, delta):
            hi = mid
        else:
            lo = mid
    return step * hi


def bits_payable(xs, c, delta):
    """Largest integer b >= 0 with E >= 2**b / delta; -1 if even b=0
    fails.  Exact integer comparison."""
    e = e_value(xs, c) * delta
    if e < 1:
        return -1
    b = 0
    while F(2) ** (b + 1) <= e:
        b += 1
    return b


# ------------------------------------------------- one-config distributions
# A per-environment gain distribution is a tuple of (value, prob).
# Distributions of summary statistics are built by exact DP
# convolution over environments, merging equal values.

def _convolve(dist, n, step):
    """DP: start {0: 1}; each environment maps state -> step(state, v)
    with prob q for each (v, q) in dist."""
    cur = {ZERO: ONE}
    for _ in range(n):
        nxt = {}
        for state, p in cur.items():
            for v, q in dist:
                key = step(state, v)
                nxt[key] = nxt.get(key, ZERO) + p * q
        cur = nxt
    return cur


def mean_dist(dist, n):
    """Distribution of the mean gain of one configuration."""
    sums = _convolve(dist, n, lambda s, v: s + v)
    return {s / n: p for s, p in sums.items()}


def evalue_dist(dist, n, c):
    """Distribution of the product e-value, exact DP."""
    cur = {ONE: ONE}
    for _ in range(n):
        nxt = {}
        for e, p in cur.items():
            for v, q in dist:
                key = e * (v + c) / c
                nxt[key] = nxt.get(key, ZERO) + p * q
        cur = nxt
    return cur


def sign_count_dist(dist, n):
    """Distribution of (n_pos, n_neg) for one configuration."""
    cur = {(0, 0): ONE}
    for _ in range(n):
        nxt = {}
        for (pos, neg), p in cur.items():
            for v, q in dist:
                key = (pos + (v > 0), neg + (v < 0))
                nxt[key] = nxt.get(key, ZERO) + p * q
        cur = nxt
    return cur


def prob_certify_evalue(dist, n, c, b, delta):
    thresh = F(2) ** b / delta
    d = evalue_dist(dist, n, c)
    return sum((p for e, p in d.items() if e >= thresh), ZERO)


def prob_certify_sign(dist, n, b, delta):
    total = ZERO
    for (pos, neg), p in sign_count_dist(dist, n).items():
        if pos + neg and sign_tail(pos, pos + neg) * F(2) ** b <= delta:
            total += p
    return total


def prob_certify_mean(dist, n, tau):
    return sum((p for m, p in mean_dist(dist, n).items() if m >= tau), ZERO)


def prob_certify_selected(p_one, k_configs):
    """P(best of K iid configurations certifies) = 1 - (1-p)^K."""
    return ONE - (ONE - p_one) ** k_configs


def expected_max_mean(dist, n, k_configs):
    """E[max over K iid configs of mean gain], exact via CDF^K."""
    d = mean_dist(dist, n)
    cdf = ZERO
    prev_cdf_k = ZERO
    total = ZERO
    for v in sorted(d):
        cdf += d[v]
        cdf_k = cdf ** k_configs
        total += v * (cdf_k - prev_cdf_k)
        prev_cdf_k = cdf_k
    return total


def expected_top_gap(dist, n, k_configs):
    """E[top1 mean - top2 mean] for K iid configs (K >= 2), exact.

    Joint CDF on the support grid: for v <= u,
    P(top1 <= u, top2 <= v) = F(v)^K + K (F(u)-F(v)) F(v)^(K-1)
    (at most one config above v, and that one at most u); for v > u
    it is F(u)^K.  Cell probabilities by inclusion-exclusion.
    """
    d = mean_dist(dist, n)
    vals = sorted(d)
    cdf = {}
    acc = ZERO
    for v in vals:
        acc += d[v]
        cdf[v] = acc

    def joint_cdf(u, v):
        if v > u:
            return cdf[u] ** k_configs
        fv, fu = cdf[v], cdf[u]
        return fv ** k_configs + k_configs * (fu - fv) * fv ** (k_configs - 1)

    total = ZERO
    for i, u in enumerate(vals):
        for j, v in enumerate(vals):
            if v > u:
                continue
            p = joint_cdf(u, v)
            if i > 0:
                p -= joint_cdf(vals[i - 1], v)
            if j > 0:
                p -= joint_cdf(u, vals[j - 1])
            if i > 0 and j > 0:
                p += joint_cdf(vals[i - 1], vals[j - 1])
            total += (u - v) * p
    return total


def _poly_mul(a, b):
    out = [ZERO] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def selection_outcome(mean_dists, true_means):
    """Configs with different observed-mean distributions.

    Returns (P(select each), E[reported mean of selected],
    E[true mean of selected]) selecting argmax observed mean, ties
    broken uniformly.  Tie share for config i at value v is
    integral_0^1 prod_{j != i} (F_j(v-) + t p_j(v)) dt, evaluated
    exactly as a polynomial in t.
    """
    k = len(mean_dists)
    supports = [sorted(d) for d in mean_dists]
    cdf_below = []
    for d, vals in zip(mean_dists, supports):
        below = {}
        acc = ZERO
        for v in vals:
            below[v] = acc
            acc += d[v]
        cdf_below.append(below)

    prefix = []
    for d, vals in zip(mean_dists, supports):
        pref = [ZERO]
        for v in vals:
            pref.append(pref[-1] + d[v])
        prefix.append(pref)

    def below(j, v):
        # F_j(v-) for arbitrary v, via bisect on the support
        from bisect import bisect_left
        return prefix[j][bisect_left(supports[j], v)]

    p_select = [ZERO] * k
    for i in range(k):
        for v, p_i in mean_dists[i].items():
            poly = [ONE]
            for j in range(k):
                if j == i:
                    continue
                poly = _poly_mul(poly, [below(j, v), mean_dists[j].get(v, ZERO)])
            share = sum((coef / (t + 1) for t, coef in enumerate(poly)), ZERO)
            p_select[i] += p_i * share

    all_vals = sorted(set().union(*[set(s) for s in supports]))
    e_reported = ZERO
    prev = ZERO
    for v in all_vals:
        cdf_prod = ONE
        for j in range(k):
            cdf_prod *= below(j, v) + mean_dists[j].get(v, ZERO)
        e_reported += v * (cdf_prod - prev)
        prev = cdf_prod
    e_true = sum((mu * p for mu, p in zip(true_means, p_select)), ZERO)
    return p_select, e_reported, e_true


# ------------------------------------------------------- spreading tasks

def task_env_gain_dist(m, p_up, step=F(1, 2)):
    """Environment gain = mean of m task gains in {-step, +step},
    each +step with prob p_up.  Returns per-env gain dist."""
    out = []
    for j in range(m + 1):
        gain = step * F(2 * j - m, m)
        out.append((gain, binom_pmf(m, p_up, j)))
    return tuple(out)


def _evalue_tail_by_counts(types, n, thresh):
    """P(prod f_i >= thresh) where each of n environments draws a
    factor f with prob q from ``types`` = [(factor, q), ...].
    Enumerates count vectors of types (compositions), exact."""
    total = ZERO

    def rec(idx, remaining, e_val, prob):
        nonlocal total
        if idx == len(types) - 1:
            f, q = types[idx]
            if e_val * f ** remaining >= thresh:
                total += prob * q ** remaining
            return
        f, q = types[idx]
        for k in range(remaining + 1):
            rec(idx + 1, remaining - k, e_val * f ** k,
                prob * comb(remaining, k) * q ** k)

    rec(0, n, ONE, ONE)
    return total


def prob_certify_spread(total_tasks, n_env, p_up, c, b, delta,
                        k_configs=1):
    """Fixed task budget spread over n_env environments (must divide
    the budget); P(selected of K configs certifies by e-value)."""
    assert total_tasks % n_env == 0
    m = total_tasks // n_env
    dist = task_env_gain_dist(m, p_up)
    types = [((v + c) / c, q) for v, q in dist if q]
    thresh = F(2) ** b / delta
    p_one = _evalue_tail_by_counts(types, n_env, thresh)
    return prob_certify_selected(p_one, k_configs)


# ------------------------------------------------- correlated configs

def prob_certify_correlated(n, k_configs, a, c, b, delta, share):
    """Configs share an environment shock: x_ki = s_i + e_ki with
    s_i in {-s, +s}, e_ki in {-e, +e}, s = a*share, e = a*(1-share).
    Null: all signs fair.  Only the number of + shocks matters;
    conditional on it configs are iid, so
    P(some config certifies | n_plus) = 1 - (1 - p1)^K with p1 from
    the two-group factor count census.  Exact.
    """
    s_amp = a * share
    e_amp = a * (ONE - share)
    thresh = F(2) ** b / delta
    total = ZERO
    for n_plus in range(n + 1):
        w_shock = binom_pmf(n, F(1, 2), n_plus)
        # one config: n_plus envs with shock +s, n-n_plus with -s;
        # in each group the noise sign is fair.
        p_one = ZERO
        for k_plus in range(n_plus + 1):
            f_plus = ((s_amp + e_amp + c) / c) ** k_plus * \
                     ((s_amp - e_amp + c) / c) ** (n_plus - k_plus)
            w_plus = binom_pmf(n_plus, F(1, 2), k_plus)
            for k_minus in range(n - n_plus + 1):
                e_val = f_plus * ((-s_amp + e_amp + c) / c) ** k_minus * \
                        ((-s_amp - e_amp + c) / c) ** (n - n_plus - k_minus)
                if e_val >= thresh:
                    p_one += w_plus * binom_pmf(n - n_plus, F(1, 2), k_minus)
        total += w_shock * (ONE - (ONE - p_one) ** k_configs)
    return total
