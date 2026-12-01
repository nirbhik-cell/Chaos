from fractions import Fraction

import sympy as sp


def _count_period_points(P: int) -> int:
    """Points x in [0, 1) with 2^P x = x (mod 1), counted exactly with rationals."""
    n = 2**P - 1
    pts = [Fraction(k, n) for k in range(n)]
    return sum(1 for x in pts if (2**P * x) % 1 == x)


def test_number_of_period_P_points_is_2P_minus_1():
    for P in range(1, 7):
        assert _count_period_points(P) == 2**P - 1


def test_no_other_solutions_than_k_over_2P_minus_1():
    # 2^P x - k = x with integer k and x in [0, 1) forces x = k / (2^P - 1).
    for P in range(1, 7):
        for k in range(2**P):
            x = Fraction(k, 2**P - 1)
            assert ((2**P * x) % 1 == x) == (x < 1)


def test_distinct_orbits_of_prime_period():
    # Prime P: (2^P - 2) / P distinct orbits of exact period P.
    for P in (2, 3, 5):
        n = 2**P - 1
        exact = [Fraction(k, n) for k in range(1, n)]  # drop the fixed point 0
        seen, orbits = set(), 0
        for x in exact:
            if x in seen:
                continue
            orbits += 1
            y = x
            for _ in range(P):
                seen.add(y)
                y = (2 * y) % 1
        assert orbits == (2**P - 2) // P


def test_period_two_quotient_factorisation():
    x, r = sp.symbols("x r")
    F = r * x * (1 - x)
    lhs = sp.expand(F.subs(x, F) - x)
    rhs = sp.expand(-x * (r * x - r + 1) * (r**2 * x**2 - r * (r + 1) * x + (r + 1)))
    assert sp.simplify(lhs - rhs) == 0
    disc = (r * (r + 1)) ** 2 - 4 * r**2 * (r + 1)
    assert sp.simplify(disc - r**2 * (r - 3) * (r + 1)) == 0


def test_period3_saddle_node_is_one_plus_sqrt8():
    # Period-3 points are the roots of a degree-6 polynomial in x; two of them collide
    # (zero discriminant) at r = 1 + sqrt(8), the only positive real root of r^2 - 2r - 7.
    x, r = sp.symbols("x r")

    def F(v):
        return r * v * (1 - v)

    P = sp.Poly(sp.expand(F(F(F(x))) - x), x)
    Q, rem = sp.div(P, sp.Poly(sp.expand(x * (r * x - r + 1)), x))
    assert rem.is_zero and Q.degree() == 6
    disc = sp.factor(sp.discriminant(Q.as_expr(), x))
    assert sp.simplify(disc - r**30 * (r**2 - 5 * r + 7) ** 2 * (r**2 - 2 * r - 7) ** 3
                       * (r**2 + r + 1) ** 2) == 0
    assert sp.solve(r**2 - 2 * r - 7, r) == [1 - 2 * sp.sqrt(2), 1 + 2 * sp.sqrt(2)]


def test_accumulation_point_from_superstable_sequence():
    from chaos.stability import superstable_sequence

    R = superstable_sequence(9)
    d1, d2 = R[8] - R[7], R[9] - R[8]
    r_inf = R[9] - d2**2 / (d2 - d1)  # Aitken extrapolation
    assert abs(r_inf - 3.5699457) < 1e-6
