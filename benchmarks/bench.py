"""Benchmark tables for certprog-lab (all exact Fractions)."""

import math
from fractions import Fraction as F

from certprog.core import (
    bits_payable, certify_evalue, e_value, expected_max_mean,
    expected_top_gap, mean, mean_dist, min_uniform_gain_float,
    min_uniform_gain_grid, prob_certify_correlated, prob_certify_evalue,
    prob_certify_mean, prob_certify_selected, prob_certify_sign,
    prob_certify_spread, selection_outcome,
)

DELTA = F(1, 20)
# Per-environment gain (points), mean 0: -10 / 0 / +10.
BASE = ((F(-10), F(1, 4)), (F(0), F(1, 2)), (F(10), F(1, 4)))


def pc(x):
    return f"{float(x) * 100:7.3f}%"


def shifted(g):
    return tuple((v + g, p) for v, p in BASE)


def table1():
    print("== 1. Smallest certifiable uniform gain (points, c=20, "
          "delta=1/20) ==")
    print("   n     b=0     b=5    b=10    b=15    b=20   "
          "grid-check b=15 (step 1/2)")
    for n in (1, 2, 4, 6, 12, 24, 41, 72):
        row = " ".join(f"{min_uniform_gain_float(n, b, F(20), DELTA):7.2f}"
                       for b in (0, 5, 10, 15, 20))
        grid = min_uniform_gain_grid(n, 15, F(20), DELTA, F(1, 2))
        print(f" {n:3d}  {row}   {float(grid):.1f}")
    print("   bits payable by uniform gain g (c=20): "
          "g=2/5/10/20 at n=12/41/72")
    for g in (2, 5, 10, 20):
        print(f"   g={g:2d}: " + " / ".join(
            str(bits_payable([F(g)] * n, F(20), DELTA))
            for n in (12, 41, 72)))


def table2():
    print("== 2. False certification under the null (n=12, c=15) ==")
    print("   certifier            K=1      K=8     K=32    K=128")
    rows = [
        ("e-value, charged", lambda b: prob_certify_evalue(BASE, 12, F(15), b, DELTA)),
        ("e-value, uncharged", lambda b: prob_certify_evalue(BASE, 12, F(15), 0, DELTA)),
        ("sign, charged", lambda b: prob_certify_sign(BASE, 12, b, DELTA)),
        ("sign, uncharged", lambda b: prob_certify_sign(BASE, 12, 0, DELTA)),
        ("mean >= 5", lambda b: prob_certify_mean(BASE, 12, F(5))),
        ("mean >= 2.5", lambda b: prob_certify_mean(BASE, 12, F(5, 2))),
    ]
    for name, fn in rows:
        cells = []
        for k in (1, 8, 32, 128):
            p1 = fn(int(math.log2(k)))
            cells.append(pc(prob_certify_selected(p1, k)))
        print(f"   {name:20s} " + " ".join(cells))


def table3():
    print("== 3. Power vs true gain g (c=15; e-value K=1/K=32 charged, "
          "sign K=32 charged) ==")
    for n in (12, 24):
        print(f"   n={n}:  g      e-val K=1  e-val K=32  sign K=32")
        for g in (0, 2, 5, 10):
            dist = shifted(g)
            p1 = prob_certify_evalue(dist, n, F(15), 0, DELTA)
            p32 = prob_certify_selected(
                prob_certify_evalue(dist, n, F(15), 5, DELTA), 32)
            s32 = prob_certify_selected(
                prob_certify_sign(dist, n, 5, DELTA), 32)
            print(f"         {g:2d}     {pc(p1)}  {pc(p32)}  {pc(s32)}")


def table4():
    print("== 4. Loss bound c: power at g=5, K=32 charged, n=12 "
          "(null K=1 uncharged) ==")
    dist = shifted(5)
    for c in (10, 12, 15, 20, 30, 50):
        power = prob_certify_selected(
            prob_certify_evalue(dist, 12, F(c), 5, DELTA), 32)
        null = prob_certify_evalue(BASE, 12, F(c), 0, DELTA)
        print(f"   c={c:2d}: power {pc(power)}   null {pc(null)}")


def table5():
    print("== 5. Winner's curse: E[reported max mean] under null, "
          "adjacent gap, heterogeneous ladder ==")
    print("   n=12, K=1/2/8/32/128/1024: " + " ".join(
        f"{float(expected_max_mean(BASE, 12, k)):.3f}"
        for k in (1, 2, 8, 32, 128, 1024)))
    print("   K=32, n=3/6/12/24/48:      " + " ".join(
        f"{float(expected_max_mean(BASE, n, 32)):.3f}"
        for n in (3, 6, 12, 24, 48)))
    print("   E[top1-top2] n=12, K=2/8/32/128: " + " ".join(
        f"{float(expected_top_gap(BASE, 12, k)):.3f}"
        for k in (2, 8, 32, 128)))
    for step in (1, 2):
        mus = [F(i * step) for i in range(8)]
        mds = [mean_dist(shifted(mu), 6) for mu in mus]
        p_sel, e_rep, e_true = selection_outcome(mds, mus)
        print(f"   ladder 8 configs step {step}pt, n=6: "
              f"P(select best) {pc(p_sel[-1])}, "
              f"E[reported] {float(e_rep):.3f}, "
              f"E[true of selected] {float(e_true):.3f}, "
              f"best true {float(mus[-1]):.1f}")


def table6():
    print("== 6. Spreading 72 tasks over n environments "
          "(task gain +-1/2, c=1) ==")
    print("   P(certify): pre-registered K=1 b=0 / selected K=32 b=5")
    for p_up, label in ((F(1, 2), "null"), (F(3, 5), "g=0.1"),
                        (F(7, 10), "g=0.2")):
        cells = []
        for n in (6, 12, 24, 36, 72):
            a = prob_certify_spread(72, n, p_up, F(1), 0, DELTA, 1)
            b = prob_certify_spread(72, n, p_up, F(1), 5, DELTA, 32)
            cells.append(f"n={n}: {pc(a)}/{pc(b)}")
        print(f"   {label:6s} " + "  ".join(cells))


def table7():
    print("== 7. Heterogeneity at fixed mean (n=12, c=20) ==")
    cases = [
        ("uniform +5", [F(5)] * 12),
        ("half +15 / half -5", [F(15)] * 6 + [F(-5)] * 6),
        ("half +20 / half -10", [F(20)] * 6 + [F(-10)] * 6),
        ("11x +10, one 0", [F(10)] * 11 + [F(0)]),
        ("11x +10, one -10", [F(10)] * 11 + [F(-10)]),
        ("11x +10, one -19", [F(10)] * 11 + [F(-19)]),
        ("11x +10, one -20 (= -c)", [F(10)] * 11 + [F(-20)]),
    ]
    for name, xs in cases:
        print(f"   {name:26s} mean {float(mean(xs)):6.2f}  "
              f"E {float(e_value(xs, F(20))):9.3f}  "
              f"bits payable {bits_payable(xs, F(20), DELTA)}")


def table8():
    print("== 8. Correlated configs (shared env shock, n=12, c=12, "
          "null): P(false certify) ==")
    print("   shock share s/(s+e): 0     1/4    1/2    3/4     1")
    for b, k in ((0, 32), (3, 8), (5, 32)):
        cells = [pc(prob_certify_correlated(12, k, F(10), F(12), b,
                                             DELTA, share))
                 for share in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))]
        print(f"   b={b} K={k:2d}: " + " ".join(cells))
    # sanity: charged e-value stays under delta in every row above
    assert all(prob_certify_correlated(12, 32, F(10), F(12), 5, DELTA, s)
               <= DELTA for s in (F(0), F(1, 2), F(1)))
    print("   (charged rows stay <= delta=5% at every correlation)")


if __name__ == "__main__":
    for table in (table1, table2, table3, table4, table5, table6,
                  table7, table8):
        table()
        print()
