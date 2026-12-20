#!/usr/bin/env python3
"""Finite checks for Diffusion sampling with marginal score error.

Python 3.8 or later, standard library only. The first scalar certificates
are regressions for an older, more conservative schedule. They do not
certify the growing-order estimates in the paper. Separate tests check the
new exponents and signed stencil. Numerical pilots have reduced parameters.
All conditions remain active when Python optimization is enabled.
"""

from fractions import Fraction as F
from math import (
    sqrt,
    sin,
    cos,
    acos,
    pi,
    exp,
    expm1,
    log,
    log2,
    ceil,
    floor,
    factorial,
    fsum,
    comb,
    erf,
    erfc,
    isfinite,
)
from functools import lru_cache
from random import Random

_checked = 0


def require(condition, detail=None):
    """Fail at the call site even with optimized bytecode."""
    global _checked
    if not condition:
        raise AssertionError(detail if detail is not None else "failed finite check")
    _checked += 1


def close(a, b, tol=2e-11):
    require(
        isfinite(a) and isfinite(b) and abs(a - b) <= tol * (1 + abs(b)), (a, b, tol)
    )


def all_order_majorants():
    """Uniform certificates using q=log2(m), m>=256 and q<=m/32.
    Aside from q<=m/32 (equality at 256 and decreasing log(m)/m), the
    tests are exact arithmetic. Each power comparison uses its worst end
    or the sign of the difference of the exponents. They corroborate the
    scalar estimates; they make no assumptions about a tensor rank sample.
    """

    def power_le(c, a, d, b):
        # c*m^a <= d*m^b on the whole half-line
        require(a <= b and c * 256**a <= d * 256**b)

    q = F(1, 32)
    u = F(1, 256)
    require(8 * u == q and 6 * u + q <= F(1, 16))
    require(26 * (6 * u + q) <= 2)  # log2(K) <= 2m
    # p<=4m^5, n=4m, D_*=512n(p+1) <= 2^14 m^6.
    power_le(512 * 4 * 5, 6, 2**14, 6)
    # l=1 bound for 2 L_l(1+32pm D_*^l), then every next ratio.
    power_le(512 * 256**2 * 2**14, 14, 64**16, 16)
    power_le(256 * 2**14, 7, 64**16, 16)
    power_le(4 * 9 * 64**16, 18, 64**20, 20)
    # Leaf and total cost for w<=3m, per unit weight squared.
    power_le(4 * 12 * 9**2 * 24**2, 5, 64**6, 6)
    power_le(4 * 12 * 9**2 * 4 * 64**40, 43, 64**52, 52)
    # d+12m+2 <= 2^(m+1); 6m and 64m have log2 <=m/16.
    require(4 * u + q <= 1 and 3 * (F(1, 16) + 1 + 1 + F(20, 16)) < 256)
    # Holder on the rare set costs at most 2^(-m^3).
    require(8 * u + u**3 < 1 and 10 * u * u < 1)
    # Hermite remainder and H excess each <= 2^(-7m).
    require(4 * u + q + F(1, 2) + 2 - 10 <= -7)
    require(4 * u - 10 <= -7 and 2 * u + F(1, 2) + 2 - 12 <= -7)
    # Absorbing the likelihood mark and all dyadic truncation errors.
    require(52 * u + 14 * q <= 16 and 7 * u + 1 - 6 < 0)
    # grid perturbation and the Neumann/continuation absolute bounds
    require(24 * 16 < 4096 * (1 - F(1, 256**2)))
    require(F(22, 14) + F(4, 256**2) < 2)
    print("PASS regression power majorants for all m>=256")


def variance_transport():
    """Conditional variance telescoping on a nonstationary Gaussian
    walk with three noncommuting rational drifts and anisotropic noise."""

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def matvec(A, x):
        return [dot(r, x) for r in A]

    def mul(A, B):
        return [[dot(r, c) for c in zip(*B)] for r in A]

    def energy(C, x):
        return dot(x, matvec(C, x))

    A = [
        ((F(1, 2), 1), (0, F(3, 4))),
        ((1, 0), (F(-2, 5), F(1, 2))),
        ((0, F(-1, 3)), (F(4, 3), 0)),
    ]
    require(mul(A[0], A[1]) != mul(A[1], A[0]))
    Q = [
        ((1, F(1, 4)), (F(1, 4), 1)),
        ((F(3, 5), 0), (0, F(1, 6))),
        ((F(2, 9), 0), (0, 1)),
    ]
    cov = [((F(7, 2), 0), (0, F(3, 2)))]
    for a, q in zip(A, Q):
        b = mul(mul(a, cov[-1]), list(zip(*a)))
        cov.append([[x + y for x, y in zip(r, s)] for r, s in zip(b, q)])
    v = [F(4, 3), F(-2, 7)]
    E = energy(cov[-1], v)
    charge = 0
    for j in reversed(range(3)):
        before = energy(cov[j + 1], v)
        loss = energy(Q[j], v)
        v = matvec(list(zip(*A[j])), v)
        require(before == energy(cov[j], v) + loss and loss > 0)
        charge += loss
    require(E == energy(cov[0], v) + charge)
    print(
        "PASS nonstationary Gaussian variance telescoping (exact rational arithmetic)"
    )


def powers(m, nu):
    """Regression arithmetic for the older schedule, using d,k,BJ/delta <= 2^m.

    Powers of 2 and the actual step arithmetic use integers and Fractions.
    log upper bounds in the large-rank tail are rounded up, never down.
    """
    require(m >= 256 and nu in (3, 26))
    K = (64 * m) ** nu
    P = (64 * m) ** 20
    R = F(1, 1024 * K)
    h = F(1, 2**48 * K * K * m**9)
    b2 = R**2 / (256 * m**5)
    tau = F(1, 2 ** (6 * m))
    require(h / b2 == F(1, 2**20 * m**4))
    require(1 / h == h.denominator and h < F(1, 16))
    require(K <= 2 ** (2 * m))
    n, p = 4 * m, 4 * m**5
    ratio = 512 * n * (p + 1)
    require(ratio - n * (p + 1) > 32 * n)
    # Earlier scalar envelopes. After l=1 both terms of the LHS
    # grow by a factor at most (64*n)*ratio per additional order.
    require(2 * (64 * n) ** 2 * (1 + 32 * p * m * ratio) <= (64 * m) ** 16)
    require((64 * n) * ratio <= (64 * m) ** 16)
    require(8 * (3 * m) <= (64 * m) ** 20 // 2)
    require(4 * (3 * m) ** 2 * (64 * m) ** 16 <= P)
    require(4 * m * m**4 <= p)
    # Bound the log2 of the crude list L4 moment by integers.
    require(12 * m + 2 <= 2**m)
    listbits = 3 * m * ((6 * m).bit_length() + m + 2 + (m + 1) // 2 + P.bit_length())
    require(listbits <= m**3 and 3 * m <= 2**m)
    require(4 * (listbits + m**3) + m <= m**4)
    require(3 * m <= 2**m)  # bound the sum of exceptional leaf charges
    require(m**3 >= 10 * m)
    # w<=3m, b<=w/2, g+b0<=w. Square to avoid fractional exponents.
    leaf = 24 * m if nu == 3 else 2 * P
    require(4 * (12 * m) * (9 * m) ** 2 * leaf**2 <= K**2)
    # RMS estimates; use 2^ceil(m/2) for sqrt(d).
    sd = 2 ** ((m + 1) // 2)
    require(8 * (m + 1) * sd * K * (K * R) ** m + 16 * F(1, 2 ** (10 * m)) <= tau)
    require(3 * sd * K * F(1, 2**12) ** m <= tau)
    require(2 * h * K**2 <= F(1, 2**12))
    require(sd * F(1, 2 ** (8 * m)) <= tau)
    require(8 * sqrt(3) < 16)
    require(16 * K * K * 64 * 2 * h + 33 <= 64)
    require((1 - F(1, 512 * m)) ** 2 * 128 >= 32)
    require(16 * m**4 * (128 * h) ** 2 / b2 == h / 4)
    require(16 * m**5 * F(1, 2 ** (32 * m)) <= h * tau**2)
    require((128 * h) ** 2 / (4 * h) == 4096 * h)
    require(68 * 2**m * tau < 1)
    # log(1+1/m^2)>=1/(m^2+1), log 2 < 1.
    require(2 + 8 * m * (m * m + 1) <= 16 * m**3)
    require(16 * m**5 / h == 2**52 * K**2 * m**14)
    # Rounding and the uniform inverse envelope.
    require(24 * F(1, 4096) * F(m * m, m**5) / (1 - F(1, m * m)) <= F(1, 16 * m**3))
    require(4 / (1 - F(1, 8)) <= 8)
    require(pi / 2 + 4 / m**2 < 2)
    return log2(2**52 * K * K * m**14)


def scalar_checks():
    # At the base and beyond it. The increasing logarithmic powers in
    # the displayed bounds are dominated by exponentials for m>=256.
    for nu in (3, 26):
        logs = [powers(m, nu) for m in (256, 257, 320, 512, 1024)]
        require(logs == sorted(logs))
    # Fourth moment of a standardized log-concave marginal and width.
    # Use 3^{-x/4} <= exp(-x/4).
    fourth = 16 + 2 * sum(
        comb(3, j) * 2 ** (3 - j) * factorial(j) * 4 ** (j + 1) for j in range(4)
    )
    require(fourth < 100000 and 16 * 100000 * 4 * exp(-32) < 1)
    require((65 * 2 / 130) ** 2 <= 1)
    # Earlier tail integral of 2u min(1,exp(A-u/4)) du.
    # A <= 2pm+log(2)/2 <= (5/2)pm for p>=2, m>=256.
    A = F(5, 2)
    require(16 * (A**2 + 2 * A + 2) <= 16**2)
    # Earlier Wasserstein propagation budget (regression only).
    for d, eps in [(1, F(1, 4)), (2**80, F(1, 2**32)), (3071, F(1, 10**200))]:
        D = (64 * d * eps.denominator - 1).bit_length()
        J = 8 * D
        m = 256 + (4 * d * J * eps.denominator - 1).bit_length()
        K = (64 * m) ** 3
        a = F(1, 4096 * K * K)
        require(8 * a * J <= F(1, 2))
        require((2 * a) ** (8 * m) * 2 ** ((m + 1) // 2) <= F(1, 2 ** (6 * m)))
        require(12 * J * 2 ** (2 * D) * F(1, 2 ** (6 * m)) <= eps / 4)
        require(F(16 * d + 2 * d, 2 ** (4 * D)) <= (eps / 4) ** 2)
    print(
        "PASS regression scalar budgets, tail exponents, window, extension and W2 bounds"
    )


# Formal power series in x,t about the origin, truncated in parabolic
# degree. q solves q_t=q_xx exactly. This tests nonlinear score terms.
DEG = 14
one = {(0, 0): F(1)}


def plus(*terms):
    out = {}
    for term in terms:
        for key, c in term.items():
            out[key] = out.get(key, F(0)) + c
    return {k: v for k, v in out.items() if v}


def times(a, b):
    out = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if i + k + 2 * (j + l) <= DEG:
                key = (i + k, j + l)
                out[key] = out.get(key, F(0)) + x * y
    return {k: v for k, v in out.items() if v}


def scale(a, c):
    return {k: v * c for k, v in a.items() if v * c}


def derivative(a, t=False):
    return {
        (i - int(not t), j - int(t)): v * (j if t else i)
        for (i, j), v in a.items()
        if (j if t else i)
    }


def restrict(a, degree):
    return {k: v for k, v in a.items() if k[0] + 2 * k[1] <= degree and v}


def exact_jets():
    q = {}
    for n, b in [(0, 1), (1, 2), (2, -3), (3, 2), (4, 1), (6, -1), (7, 3)]:
        for j in range(n // 2 + 1):
            q[n - 2 * j, j] = F(b * factorial(n), factorial(n - 2 * j) * factorial(j))
    dx = derivative
    dt = lambda x: derivative(x, True)
    require(dt(q) == dx(dx(q)))
    g = plus(one, scale(q, -1))
    inv = one
    for _ in range(DEG):
        inv = plus(one, times(g, inv))
    require(times(q, inv) == one)
    score = times(dx(q), inv)
    H = dx(score)
    D = lambda x: plus(dt(x), scale(times(score, dx(x)), -1))
    div = lambda x: plus(dx(x), times(score, x))
    C = lambda x: plus(dt(x), dx(dx(x)))
    T = plus(H, dx(H), times(H, H))
    for a, b in [
        (D(score), div(H)),
        (C(score), scale(div(H), 2)),
        (D(H), plus(div(dx(H)), scale(times(H, H), 2))),
        (D(dx(T)), plus(dx(D(T)), times(H, dx(T)))),
        (D(div(T)), div(plus(D(T), times(T, H)))),
    ]:
        require(restrict(a, 8) == restrict(b, 8))
    require(restrict(D(H), 8) != restrict(div(dx(H)), 8))
    # Substitute x=rho*z, t=rho^2/2 into the score series. Independently
    # assemble all Hermite-chaos coefficients from the C derivatives.
    direct = {
        (i + 2 * j, i): v / F(2**j) for (i, j), v in score.items() if i + 2 * j <= 10
    }
    herm = [[F(1)], [F(0), F(1)]]
    for n in range(1, 10):
        poly = [F(0)] + herm[n]
        for i, x in enumerate(herm[n - 1]):
            poly[i] -= n * x
        herm.append(poly)
    predicted = {}
    work = score
    for l in range(11):
        a = work
        for j in range((10 - l) // 2 + 1):
            c = a.get((0, 0), 0) / F(2**j * factorial(j) * factorial(l))
            for i, x in enumerate(herm[l]):
                k = (l + 2 * j, i)
                predicted[k] = predicted.get(k, 0) + x * c
            a = C(a)
        work = dx(work)
    require({k: v for k, v in predicted.items() if v} == direct)
    # Purely rational mixed split and commutation tests in three dimensions.
    # A non-diagonal Hessian tests the cross terms.
    H = [
        [F(-3, 5), F(1, 9), F(1, 8)],
        [F(1, 9), F(-1, 3), F(-1, 7)],
        [F(1, 8), F(-1, 7), F(-2, 5)],
    ]
    rows = [
        [F(2, -7), F(1, 2), F(7, 3)],
        [F(-1, 6), F(5, 9), F(3, -8)],
        [F(3, 4), F(7, 11), F(1, 2)],
    ]
    # Cross terms in the weighted divergence estimate.
    for row in rows:
        require(
            sum(-H[i][j] * row[i] * row[j] for i in range(3) for j in range(3))
            <= sum(z * z for z in row)
        )
    require(
        sum(rows[i][j] * rows[j][i] for i in range(3) for j in range(3))
        < sum(x * x for row in rows for x in row)
    )
    print(
        "PASS exact heat jets and commutators through parabolic degree 8, Hermite terms through 10"
    )


def gaussian_moment(n, mean, var):
    return sum(
        F(factorial(n), factorial(n - 2 * j) * factorial(j) * 2**j)
        * mean ** (n - 2 * j)
        * var**j
        for j in range(n // 2 + 1)
    )


def semigroup_checks():
    # A non-centered, unequal-variance law. The Brownian noise scale,
    # generator signs, and Gaussian reverse-step variance all matter.
    h, s = F(1, 32), F(13, 8)
    pieces = [(F(2, 7), F(-5, 2), F(1, 20)), (F(5, 7), F(3, 4), F(4, 3))]
    for n in range(2, 13):
        true = split = wrong = flux = derivative = F(0)
        for w, mean, v in pieces:
            r = v + 2 * s
            M = lambda k: gaussian_moment(k, mean, r)
            true += w * gaussian_moment(n, mean, r - 2 * h)
            split += w * gaussian_moment(n, mean, r - 4 * h + 2 * h)
            wrong += w * gaussian_moment(n, mean, r - 4 * h + h)
            # Integration of the mixture score against its own density.
            flux += w * (2 * n * (mean * M(n - 1) - M(n)) / r + n * (n - 1) * M(n - 2))
            derivative -= w * n * (n - 1) * M(n - 2)
            rev_var = 2 * h * (r - 2 * h) / r
            require(r * ((r - 2 * h) / r) ** 2 + rev_var == r - 2 * h)
            require(rev_var != 2 * h)
        require(true == split and flux == derivative)
        if n % 2 == 0:
            require(wrong != true)
    # Gaussian conditional variance and Hermite tail charge.
    for order in (3, 7, 12):
        c = [F((-2) ** i, factorial(i)) for i in range(order + 1)]
        mass = [v * v * factorial(i) for i, v in enumerate(c)]
        for m in (1, 2, order):
            derivative_energy = sum(
                mass[i] * F(factorial(i), factorial(i - m)) for i in range(m, order + 1)
            )
            require(sum(mass[m:]) * factorial(m) <= derivative_energy)
            require(sum(mass[:m]) + sum(mass[m:]) == sum(mass))
    # Shifted Gaussian density ratio, a one-dimensional exact normal CDF
    # formula. At the cutoff the retained integral is dominated by e.
    for p in (0.04, 0.125, 0.375):
        cut = (1 - p * p / 2) / p
        for x in (-4, -1, 0, 1, 3, 8):
            P = max(0, (erf(cut / sqrt(2)) - erf((x - p) / sqrt(2))) / 2)
            require(P <= exp(1) * erfc(x / sqrt(2)) / 2 + 1e-15)
    print(
        "PASS reverse SDE flux, marginal split moments 2..12, rejected wrong kick and path identification"
    )


def cheb(x, n):
    v = [1.0, x]
    for _ in range(2, n + 1):
        v.append(2 * x * v[-1] - v[-2])
    return v


def extrema(m):
    return [cos(i * pi / (m - 1)) for i in range(m)]


def base_matrix(m):
    n = m - 1
    return [
        [
            (1 if j in (0, n) else 2)
            * (0.5 if k in (0, n) else 1.0)
            * cos(pi * j * k / n)
            / n
            for j in range(m)
        ]
        for k in range(m)
    ]


def interpolate(m, x):
    A = base_matrix(m)
    t = cheb(x, m)
    return [fsum(t[k] * A[k][j] for k in range(m)) for j in range(m)]


def integral_row(m, u):
    """Integrate cardinal functions on [0,1] from 0 to u, including u>1."""
    x = 2 * u - 1
    ts = cheb(x, m)
    ints = [x + 1, (x * x - 1) / 2]
    for k in range(2, m):
        sign = (-1) ** (k + 1)
        ints.append(
            (ts[k + 1] - sign) / (2 * (k + 1)) - (ts[k - 1] - sign) / (2 * (k - 1))
        )
    A = base_matrix(m)
    return [fsum(ints[k] * A[k][j] for k in range(m)) / 2 for j in range(m)]


def apply(row, x):
    return fsum(a * b for a, b in zip(row, x))


def at_zero(nodes):
    out = []
    for i, x in enumerate(nodes):
        z = 1.0
        for j, y in enumerate(nodes):
            if i != j:
                z *= y / (y - x)
        out.append(z)
    return out


def noise_nodes(m, R):
    return [R * ((1 + x) + (1 - x) / (m * m)) / 2 for x in extrema(m)]


def grid_checks():
    peak = 0
    for m in (4, 9, 18, 33):
        R = 0.25
        orig = noise_nodes(m, R)
        c0 = at_zero(orig)
        env = [abs(b) + sum(map(abs, c0)) / (7 * m) for b in c0]
        require(sum(env) < 8 and sum(map(abs, c0)) < 4)
        # Log-time grid, inward rounding, and independent cardinal reconstruction.
        delta = R**2 / (4096 * 2 * m**5)
        s = 1.34375
        adjusted = []
        for x in orig:
            exact = s + x * x / 2
            index = (floor if x > R * (1 + m**-2) / 2 else ceil)(log(exact) / delta)
            y = sqrt(2 * (exp(index * delta) - s))
            adjusted.append(y)
            normalized = 2 * (y / R - 1 / m**2) / (1 - 1 / m**2) - 1
            row = interpolate(m, normalized)
            peak = max(
                peak,
                max(abs(a - float(i == len(adjusted) - 1)) for i, a in enumerate(row)),
            )
            require(
                max(abs(a - float(i == len(adjusted) - 1)) for i, a in enumerate(row))
                <= 1 / (8 * m)
            )
        w = at_zero(adjusted)
        require(all(abs(a) <= b + 1e-11 for a, b in zip(w, env)))
        for k in range(m):
            close(apply(w, [(x / R) ** k for x in adjusted]), float(k == 0), 1e-10)
        # Keeping nominal coefficients after rounding is a deliberate fault.
        if m == 4:
            require(abs(apply(c0, adjusted)) > 1e-10)
        tnodes = [(1 + x) / 2 for x in extrema(m)]
        for u in tnodes + [1.0 + 1 / m**2]:
            r = integral_row(m, u)
            require(sum(map(abs, r)) < 2)
            if u == 1:
                require(min(r) > 0)
            for k in range(m):
                close(apply(r, [v**k for v in tnodes]), u ** (k + 1) / (k + 1), 2e-11)
        # Conditional linear noise: shared direction cancels, independent does not.
        good = apply(w, adjusted) ** 2
        bad = sum((x * y) ** 2 for x, y in zip(w, adjusted))
        require(good < 1e-25 and bad > 1e-10)
    # A gridded query r(u)=exp(u)*constant has exact uniform log pullback.
    width = log(2)
    mesh = 0.0037
    for shift in (-0.317, 0.01, 1.932):
        lengths = [
            max(0, min(shift + width, (j + 1) * mesh) - max(shift, j * mesh))
            for j in range(floor(shift / mesh) - 1, ceil((shift + width) / mesh) + 1)
        ]
        close(sum(lengths), width)
        require(max(lengths) <= mesh + 1e-14)
    print(
        "PASS perturbed cosine inverse, quadrature, log clock, shared-noise test; max matrix entry drift %.3g"
        % peak
    )


def overlap_checks():
    # Two Gaussians in d dimensions with unrelated scales. Against
    # sqrt(p_i p_j), the squared norm of the score difference is a scaled
    # chi-square and the log Hessian difference is a scalar times I.
    peak = 0.0
    for d in (1, 19, 1024, 10**6):
        for v, w in ((1.0, 4.0), (3.0, 3.0 + 1 / sqrt(d)), (1.0, 1e6)):
            log_aff = d * 0.5 * log(2 * sqrt(v * w) / (v + w))
            scale = abs(1 / v - 1 / w)
            hnorm = scale * sqrt(d)
            sigma = sqrt(2 * v * w / (v + w))
            for p in (2, 12, 32):
                moment = fsum(log(d + 2 * i) for i in range(p // 2))
                grad = scale * sigma * exp((moment + log_aff) / p)
                hess = hnorm * exp(log_aff / p)
                require(max(grad, hess) <= 10 * p)
                peak = max(peak, grad, hess)
                if d == 10**6 and w == 4.0:
                    require(hnorm > 500 and hess < 1e-18)
    # Observe the cancellation of probability against large midpoint curvature.
    for a in (5, 20, 100, 10**4):
        require(2 * log(a) * 8 - a * a / 2 < 20)
    # Direct check of the interpolation inequality for a nonconstant weight.
    # f=log(phi_1/phi_3), w=(1+|grad f|/4)^4.
    coeff = 1.0 - 1 / 3
    z0 = z1 = z2 = z3 = 0.0
    for i in range(4001):
        x = (i - 2000) / 100
        f = 0.5 * log(3) - 0.5 * coeff * x * x
        q = exp(-x * x / 3) * (1 + abs(coeff * x) / 4) ** 4
        z0 += q
        z1 += q * f * f
        z2 += q * (coeff * x) ** 2
        z3 += q * coeff**2
    a, b, c = (sqrt(x / z0) for x in (z1, z2, z3))
    require(b * b <= a * (c + 5 * b) and c * c <= b * (5 * c))
    print(
        "PASS overlap moments and weighted interpolation; largest Gaussian pair norm %.5f"
        % peak
    )


class Mixture:
    def __init__(self, parts):
        self.parts = parts
        close(sum(p[0] for p in parts), 1.0)
        self.calls = 0

    def cdf(self, t, x):
        return fsum(
            w * 0.5 * erfc((mu - x) / sqrt(2 * (v + 2 * t))) for w, mu, v in self.parts
        )

    def inverse(self, t, p):
        lo, hi = -100.0, 100.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if self.cdf(t, mid) < p:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def oracle(self, t, x, eps=0.0):
        self.calls += 1
        weights = []
        for w, mu, v in self.parts:
            var = v + 2 * t
            weights.append(
                (log(w) - 0.5 * log(var) - 0.5 * (x - mu) ** 2 / var, (mu - x) / var)
            )
        peak = max(w for w, _ in weights)
        score = fsum(exp(w - peak) * f for w, f in weights) / fsum(
            exp(w - peak) for w, f in weights
        )
        # Discontinuous error concentrated on a rare half-line.
        if eps and x > 5:
            mass = fsum(
                0.5 * w * erfc((5 - mu) / sqrt(2 * (v + 2 * t)))
                for w, mu, v in self.parts
            )
            score += eps / sqrt(2 * t * mass)
        return score


class ShortStep:
    """Implements the entire continuation and noise-line stencil at pilot scale."""

    def __init__(self, m, radius, stages):
        self.m = m
        self.radii = noise_nodes(m, radius)
        self.coeff = at_zero(self.radii)
        self.nodes = [(1 + x) / 2 for x in extrema(m)]
        self.ratio = 1 + m**-2
        self.stages = stages
        self.rows = [integral_row(m, u * self.ratio) for u in self.nodes]
        self.end = integral_row(m, 1.0)

    def mean(self, x, s, h, oracle, rng, independent=False):
        guess = [x] * self.m
        for l in range(self.stages):
            width = 2 * h * self.ratio ** (l + 1 - self.stages)
            velocity = []
            for u, y in zip(self.nodes, guess):
                z = rng.gauss(0, 1)
                Fq = []
                for r in self.radii:
                    jitter = rng.gauss(0, 1) if independent else z
                    Fq.append(oracle(s - width * u + r * r / 2, y + r * jitter))
                velocity.append(apply(self.coeff, Fq))
            if l + 1 == self.stages:
                return x + width * apply(self.end, velocity)
            guess = [x + width * apply(row, velocity) for row in self.rows]

    def exact_flow_picard(self, x, s, h, oracle):
        y = [x] * self.m
        rows = [integral_row(self.m, u) for u in self.nodes]
        for _ in range(8 * self.m):
            f = [oracle(s - u * h, v) for u, v in zip(self.nodes, y)]
            y = [x + h * apply(row, f) for row in rows]
        return y[0]


def nonlinear_checks():
    rng = Random(690323)
    step = ShortStep(6, 0.20, 36)
    mix = Mixture([(0.2, -4.0, 0.125), (0.45, 0.5, 0.25), (0.35, 2.8, 0.0625)])
    s, h = 1.75, 0.09375
    errors, wrong, bumped = [], [], []
    # In one dimension the exact ODE transports quantiles. This gives an
    # independent answer without numerical differentiation of an SDE.
    for p in (0.0001, 0.025, 0.13, 0.25, 0.41, 0.61, 0.81, 0.90, 0.975, 0.999, 0.9999):
        x = mix.inverse(s, p)
        target = mix.inverse(s - 2 * h, p)
        close(mix.cdf(s - 2 * h, target), p)
        for _ in range(3):
            a = step.mean(x, s, h, mix.oracle, rng)
            b = step.mean(x, s, h, mix.oracle, rng, True)
            c = step.mean(x, s, h, lambda v, y: mix.oracle(v, y, 1e-4), rng)
            errors.append(a - target)
            wrong.append(b - target)
            bumped.append(c - target)
            # Identical Brownian kick couples the two split endpoints.
            kick = sqrt(2 * h) * rng.gauss(0, 1)
            close((a + kick) - (target + kick), a - target)
    rms = lambda xs: sqrt(fsum(x * x for x in xs) / len(xs))
    require(mix.calls == 3 * len(errors) * step.m**2 * step.stages)
    require(rms(errors) < 1e-5)
    require(100 * rms(errors) < rms(wrong))
    require(rms(bumped) < 0.001 and rms(bumped) > 2 * rms(errors))
    # Conditional Gaussian KL after a common list of probes.
    kl = fsum(x * x / (4 * h) for x in errors) / len(errors)
    close(kl, rms(errors) ** 2 / (4 * h), 1e-20)
    print(
        "PASS nonlinear split (%d score calls), RMS shared=%.6g independent=%.6g discontinuous=%.6g pilot mean KL=%.6g"
        % (mix.calls, rms(errors), rms(wrong), rms(bumped), kl)
    )
    # Exact-score Picard sweeps on a nontrivial Gaussian and a mixture step.
    g = Mixture([(1.0, 1.25, 0.03125)])
    w2 = 0.0
    for x in (-3.0, 0.125, 2.9):
        ans = step.exact_flow_picard(x, s, h, g.oracle)
        exact = 1.25 + (x - 1.25) * sqrt((0.03125 + 2 * (s - h)) / (0.03125 + 2 * s))
        w2 = max(w2, abs(ans - exact))
        z = step.exact_flow_picard(x, s, h, mix.oracle)
        close(z, mix.inverse(s - h, mix.cdf(s, x)), 1e-9)
    require(w2 < 1e-10)
    print("PASS deterministic collocation, max Gaussian endpoint error %.3g" % w2)


def lower_bound_checks():
    # Exact zero-mode count and numerical Gaussian covariance checks.
    # sin(a)sin(b)=(cos(a-b)-cos(a+b))/2.
    freq = [5**j for j in range(11)]
    for l in (1, 4, 11):
        second = fsum(
            0.5 * (exp(-0.5 * (a - b) ** 2) - exp(-0.5 * (a + b) ** 2))
            for a in freq[:l]
            for b in freq[:l]
        )
        require(l / 3 <= second <= 4 * l)
        # Integrate the fourth moment via a sparse convolution of S^2.
        coeff = {}
        for a in freq[:l]:
            for b in freq[:l]:
                coeff[abs(a - b)] = coeff.get(abs(a - b), 0) + 1
                coeff[a + b] = coeff.get(a + b, 0) - 1
        fourth = F(coeff[0] ** 2, 4) + sum(F(v * v, 8) for j, v in coeff.items() if j)
        require(fourth <= 3 * l * l)
    require(1 / sqrt(1620) - 8 / 4096 > 1 / 50)
    for n, eps in ((1, 0.25), (376, 0.005), (10**10, 1e-10), (3, 1e-60)):
        l = 1 + floor((0.25 * log(n) - 0.5 * log(eps)) / log(5))
        b = min(eps / sqrt(n), 1 / sqrt(n * l)) / 4096
        W = 5 ** (l - 1)
        require(b * l < 0.25 and b * W * W <= 1 / 4096 + 1e-15)
        require(b * 25 * W * W / 18 + (5 * b * W / 3) ** 2 < 0.5)
        for j in (0, l // 2, l - 1):
            z = 5.0 ** (-j)
            value = fsum(z * 5**r * exp(-0.5 * (5**r * z) ** 2) for r in range(l))
            require(value < 4 and b * sqrt(n) * value / (1 - b * l) < eps)
    print("PASS gapless product lower bound, lacunary moments and common-oracle budget")


def path_check():
    """A complete small physical-time path including random clock, rounding,
    three dyadic changes of units, and the final independent Gaussian kick.
    Only the score interface is exposed to the numerical trajectory.
    """
    rng = Random(88031)
    m, R, B, h, J = 5, 0.28, 2, 0.125, 3
    tminus = 0.25
    tplus = tminus * 2**J
    delta_max = R**2 / (4096 * B * m**5)
    mesh = log(8 * tplus / tminus) / ceil(log(8 * tplus / tminus) / delta_max)
    origin = tminus / 2
    mix = Mixture([(0.2, -4.0, 0.125), (0.45, 0.5, 0.25), (0.35, 2.8, 0.0625)])
    st = ShortStep(m, R, 14)
    shifts, paths = [], []
    # The gridded nodes depend on time but never on a response.
    for path in range(4):
        U = 2.0 ** rng.random()
        x = ref = sqrt(2 * U * tplus) * rng.gauss(0, 1)
        for j in reversed(range(J)):
            lam = U * (2**j) * tminus / B
            scale = sqrt(lam)
            x /= scale
            for idx in range(int(B / h)):
                s = 2 * B - h * idx
                y = [x] * m
                for l in range(st.stages):
                    width = 2 * h * st.ratio ** (l + 1 - st.stages)
                    vals = []
                    for u, pred in zip(st.nodes, y):
                        r0 = s - width * u
                        z = rng.gauss(0, 1)
                        rr, ff = [], []
                        for r in st.radii:
                            ph = lam * (r0 + r * r / 2)
                            rnd = ceil if r < R * (1 + 1 / m**2) / 2 else floor
                            gr = origin * exp(mesh * rnd(log(ph / origin) / mesh))
                            rn = sqrt(2 * (gr / lam - r0))
                            require(abs(rn - r) <= (R - R / m**2) / (32 * m**3))
                            require(origin <= gr <= 4 * tplus)
                            rr.append(rn)
                            ff.append(scale * mix.oracle(gr, scale * (pred + rn * z)))
                        weights = at_zero(rr)
                        require(sum(map(abs, weights)) < 8)
                        vals.append(apply(weights, ff))
                    if l + 1 < st.stages:
                        y = [x + width * apply(row, vals) for row in st.rows]
                end = x + 2 * h * apply(st.end, vals)
                t1, t2 = lam * s, lam * (s - 2 * h)
                ideal = mix.inverse(t2, mix.cdf(t1, x * scale)) / scale
                shifts.append(end - ideal)
                kick = sqrt(2 * h) * rng.gauss(0, 1)
                ref = mix.inverse(t2, mix.cdf(t1, ref)) + scale * kick
                x = end + kick
            x *= scale
        paths.append(abs(x - ref))
    require(mix.calls == len(paths) * J * int(B / h) * st.stages * m * m)
    require(max(paths) < 0.002 and max(map(abs, shifts)) < 0.001)
    print(
        "PASS reduced-order short paths (%d queries), max step shift %.6g, max terminal coupling error %.6g"
        % (mix.calls, max(map(abs, shifts)), max(paths))
    )


def stopping_charge():
    """Analytic two-step check with rare bad seed and history-dependent switch.

    On the first step a bad seed forces an arbitrary endpoint mean. The
    second good endpoint shifts by a constant on a half-space. Compute
    switch probability and modified-reference KL by 1-D Gaussian CDFs.
    """
    phi = lambda x: 0.5 * erfc(-x / sqrt(2))
    h = 0.03125
    tiny = 0.0002
    for cutoff in (-2.0, 0.0, 3.0):
        p = phi(cutoff)
        first_prob = 0.007
        conditional_bad = 0.031
        bad = first_prob + (1 - first_prob) * p * conditional_bad
        mark_union = first_prob + p * conditional_bad
        kl_switch = (
            (1 - first_prob)
            * (tiny**2 + (1 - conditional_bad) * p * (3 * tiny) ** 2)
            / (4 * h)
        )
        kl_charge = (tiny**2 + p * (3 * tiny) ** 2) / (4 * h)
        require(bad <= mark_union and kl_switch <= kl_charge)
        # Actual probability of positive final endpoint for an adversarial
        # numerical kernel. Huge mean on either failure, no moment bound needed.
        sd = sqrt(2 * h)
        q = phi(cutoff - tiny / sd)
        qpos = (1 - first_prob) * (
            q * (conditional_bad + (1 - conditional_bad) * phi(3 * tiny / sd))
            + (1 - q) * 0.5
        )
        # First bad branch has an arbitrary final endpoint.
        qpos += first_prob
        require(abs(qpos - 0.5) <= mark_union + sqrt(kl_charge / 2))
    print("PASS stopped-path probability and entropy charges with adversarial branch")


# Checks for the signed row, prefix quadrature, and lower-bound constructions.
def solve_linear(A, rhs):
    n = len(rhs)
    rows = [list(a) + [b] for a, b in zip(A, rhs)]
    for j in range(n):
        p = max(range(j, n), key=lambda r: abs(rows[r][j]))
        rows[j], rows[p] = rows[p], rows[j]
        pivot = rows[j][j]
        require(pivot)
        rows[j] = [v / pivot for v in rows[j]]
        for i in range(n):
            if i != j:
                t = rows[i][j]
                rows[i] = [v - t * w for v, w in zip(rows[i], rows[j])]
    return [r[-1] for r in rows]


def prefix_row(grid, n):
    # Lebesgue measure on the first cell with repeated value at zero,
    # then atoms at left endpoints. Solve for the integral's representer.
    unit = grid[-1] ** 0
    t = [v / grid[-1] for v in grid]
    weights = [t[j + 1] - t[j] for j in range(len(t) - 1)]
    moments = [
        t[1] ** (k + 1) / (k + 1) + sum(w * x**k for w, x in zip(weights[1:], t[1:]))
        for k in range(2 * n - 1)
    ]
    coef = solve_linear(
        [moments[j : j + n] for j in range(n)], [unit / (j + 1) for j in range(n)]
    )
    row = [sum(c * t[1] ** (j + 1) / (j + 1) for j, c in enumerate(coef))]
    for x, w in zip(t[1:], weights[1:]):
        row.append(w * sum(c * x**j for j, c in enumerate(coef)))
    return row, weights, coef


def prefix_checks():
    for n in (1, 2, 4, 6):
        g = [
            F(0),
            F(1, 32),
            F(1, 20),
            F(1, 9),
            F(1, 5),
            F(1, 3),
            F(3, 5),
            F(3, 4),
            F(7, 8),
            F(1),
        ]
        row, w, coef = prefix_row(g, n)
        # A repeated datum differs from evaluating the polynomial in
        # the initial cell. Restore that part before testing moments.
        for j in range(n):
            initial = sum(
                c * g[1] ** (k + j + 1) / (k + j + 1) for k, c in enumerate(coef)
            )
            require(
                initial + sum(c * x**j for c, x in zip(row[1:], g[1:])) == F(1, j + 1)
            )
        require(sum(row) == 1)
        require(
            sum(c * c / v for c, v in zip(row, w))
            <= sum(c / (i + 1) for i, c in enumerate(coef))
        )
    # Omitting signs breaks this squared-radius stencil.
    rad2 = [F(1, 49), F(1, 9), F(1, 4), F(4, 9), F(1)]
    c = [F(1)] * len(rad2)
    for i, a in enumerate(rad2):
        for j, b in enumerate(rad2):
            if i != j:
                c[i] *= b / (b - a)
    rad = [F(1, 7), F(1, 3), F(1, 2), F(2, 3), F(1)]
    for l in range(10):
        require(sum(w * (x**l + (-x) ** l) / 2 for x, w in zip(rad, c)) == (l == 0))
    require(sum(w * x for x, w in zip(rad, c)) != 0)
    # Hermite factorial bound and time-degree recurrence.
    for m in (6, 23, 64, 257, 511):
        for l in range(m):
            j = (m - l + 1) // 2
            N = l + 2 * j
            require(factorial(l) * 4**j * factorial(j) ** 2 * 2**N >= factorial(N))
        for zeta in (0.0, 0.02, 1.0, 3.0, 11.0, m * 0.5, m * 1.0):
            D = 20
            n = ceil(m / (1 + zeta))
            require(n * (D + D * zeta - log(1 + zeta)) >= D * m / 2)
            for diff in (0.05, 0.5, 1.0, 5.0, 15.0, 50.0):
                nn = ceil(m / (1 + zeta + diff / D))
                ratio = exp(-diff) * (1 + log(nn)) / (1 + log(n)) * (n / nn) ** 2
                require(ratio <= 4)
        for shift in (0.01, 0.1, 0.3, 1.0):
            require(
                -128 * (1 + log(m)) / (8 * shift**2) <= -12 * log(m) + 2 * log(shift)
            )
    print(
        "PASS exact first-cell moments and signed interpolation, numerical lag and tail checks"
    )


def local_pilot():
    rng = Random(844801)
    m, D, mesh = 6, 2.4, 1.7
    t, n = 1.0, []
    while True:
        z = -log(t)
        order = ceil(m / (1 + z / D))
        n.append((t, order))
        if z >= D * m:
            break
        t *= 1 - mesh * log(exp(1) * order) / (4 * order**2)
    n.reverse()
    g = [0.0] + [p[0] for p in n]
    rows, max_norm = [], 0.0
    for j, (_, order) in enumerate(n, 1):
        row, w, _ = prefix_row(g[: j + 1], order)
        close(sum(row), 1, 2e-9)
        size = sqrt(fsum(a * a / v for a, v in zip(row, w)))
        max_norm = max(max_norm, size)
        rows.append(row)
    require(max_norm < 2.5)
    rr = noise_nodes(m, 0.27**2)
    coef = at_zero(rr)
    require(sum(map(abs, coef)) < 4)
    mix = Mixture([(0.012, -6.0, 0.015), (0.578, 0.5, 0.11), (0.41, 3.0, 2.1)])
    s, H = 1.61, 0.13
    errs = [[], [], []]
    for p in (0.001, 0.009, 0.03, 0.15, 0.26, 0.53, 0.83, 0.91, 0.99, 0.998):
        x = mix.inverse(s, p)
        goal = mix.inverse(s - H, p)
        for variant in range(3):
            pos = x
            history = []
            for i, row in enumerate(rows):
                z = rng.gauss(0, 1)
                line = []
                for v in rr:
                    vals = []
                    for sign in (-1, 1):
                        r = sign * sqrt(v)
                        y = pos + r * (rng.gauss(0, 1) if variant == 1 else z)
                        vals.append(
                            mix.oracle(
                                s - H * g[i] + v / 2, y, 1e-4 if variant == 2 else 0.0
                            )
                        )
                    line.append(fsum(vals) / 2)
                history.append(apply(coef, line))
                pos = x + H * g[i + 1] * apply(row, history)
            errs[variant].append(pos - goal)
    rms = [sqrt(fsum(e * e for e in v) / len(v)) for v in errs]
    require(mix.calls == len(rows) * len(errs[0]) * 3 * 2 * m)
    print(
        "PASS prefix pilot: %d rows, %d calls, max dual norm %.7g, RMS %.8g / %.8g / %.8g"
        % (len(rows), mix.calls, max_norm, *rms)
    )
    require(
        rms[0] < 1e-6
        and rms[1] > 50 * rms[0]
        and rms[2] < 0.001
        and rms[2] > 3 * rms[0]
    )


def ladder_checks():
    # A rare third label, large variance contrast and an asymmetric tilt.
    pi0 = [1.0e-11, 0.019, 1 - 0.019 - 1.0e-11]
    mu = [-4.0, 1.5, 2.1]
    var = [1.0, 3.2, 41.0]

    def moments(x):
        w = [
            p * exp(-0.5 * (x - a) ** 2 / v) / sqrt(v) for p, a, v in zip(pi0, mu, var)
        ]
        w = [u / sum(w) for u in w]
        f = [(a - x) / v for a, v in zip(mu, var)]
        coeff = [
            (w[i] * w[j], 1 + abs(f[i] - f[j]) + abs(1 / var[i] - 1 / var[j]))
            for i in range(3)
            for j in range(3)
        ]
        return [fsum(w * b**l for w, b in coeff) for l in range(50)]

    for x in [-16.0, -5.0, -0.25, 1.0, 1.56, 5.0, 8.0]:
        a = moments(x)
        left, right = moments(x - 1e-5), moments(x + 1e-5)
        for s in range(1, 16):
            deriv = (sqrt(right[2 * s]) - sqrt(left[2 * s])) / 2e-5
            require(abs(deriv) < (s + 2) * sqrt(a[2 * s + 2]) + 1e-7)
            for l in (1, 3, 5):
                require(sqrt(a[2 * s]) * a[l] <= sqrt(a[2 * s + 2 * l]) * (1 + 1e-12))
    # A multi-input/output product and a weighted divergence in two dimensions.
    # Q=N(0,I); T_0=(x^2+y,xy), T_1=(xy-1,x+y^2), sum over the row.
    # Exact monomial Gaussian integration, independent of the one-dimensional jets.
    one = {(0, 0): F(1)}
    X = {(1, 0): F(1)}
    Y = {(0, 1): F(1)}
    V = [X, Y]

    def times(a, b):
        return plus(
            *(
                {(i + k, j + l): s * t}
                for (i, j), s in a.items()
                for (k, l), t in b.items()
            )
        )

    def grad(p, j):
        return {
            (a - (j == 0), b - (j == 1)): k * (a, b)[j]
            for (a, b), k in p.items()
            if (a, b)[j]
        }

    def mean(p):
        return sum(
            c * gaussian_moment(i, 0, 1) * gaussian_moment(j, 0, 1)
            for (i, j), c in p.items()
        )

    def div(T):
        return plus(
            *(plus(grad(a, j), scale(times(a, V[j]), -1)) for j, a in enumerate(T))
        )

    M = [
        [plus(times(X, X), Y), times(X, Y)],
        [plus(times(X, Y), scale(one, -1)), plus(X, times(Y, Y))],
    ]
    wt = plus(one, times(X, X), times(X, Y), times(Y, Y))
    for col in zip(*M):
        T = [times(wt, u) for u in col]
        rhs = plus(
            times(wt, div(col)), *(times(grad(wt, i), u) for i, u in enumerate(col))
        )
        require(div(T) == rhs)
        cost = mean(times(rhs, rhs))
        cross = sum(
            mean(times(grad(T[j], i), grad(T[i], j)))
            for i in range(2)
            for j in range(2)
        )
        base = sum(mean(times(u, u)) for u in T)
        gradcost = sum(mean(times(grad(u, j), grad(u, j))) for u in T for j in range(2))
        require(cost == cross + base and cost <= gradcost + base)
    print(
        "PASS posterior pair ladder and exact two-dimensional weighted divergence with free output"
    )


def precision_checks():
    # Test the symbolic gap estimates near both asymptotic ends, without
    # constructing exp(L) coordinates or rounding the exponentially small errors.

    for L in (2.0**12, 2.0**18, 2.0**24):
        for s in (8 * log(L), sqrt(L) * 3, 0.1 * L, L, 6 * L):
            steps = ceil(256 * L * log(2) / s)
            step = log(2) / steps
            require(step <= s / (256 * L) + 1e-14 and step <= log(2))
            require(4 * L * (-expm1(-2 * step)) <= s / 32 * (1 + 1e-13))
            require((L / 6 + 2 * s) * exp(-64 * s / L) <= L / 6 - 8 * log(L))
            require(log(2 * (L / 6 + 2 * s)) / 2 - 2 * s < -s)
            require(log(L * L) + s / 16 - 2 * s < -s)
            require(L / 3 - 8 * L * exp(-2 * step) <= -5 * L / 3 + 1e-8)
    # Verify the scaling of the physical score and the Gaussian attenuation
    # by direct convolution, independent of the closed-form decoder.
    for sigma, w, a, y in [
        (0.04, 18.0, -0.064, 0.32),
        (0.6, 6.0, 0.1, -0.47),
        (0.3, 8.0, -0.07, 1.15),
    ]:
        c = 1 / sqrt(1 + sigma * sigma)
        u = sigma * c
        x = y / c
        b = a * exp(-0.5 * (u * w) ** 2)
        answer = -u * y + u * c * w * b * cos(c * w * y) / (1 + b * sin(c * w * y))
        m0, m1 = [], []
        for i in range(-2100, 2101):
            t = i / 300
            density = exp(-t * t / 2 - ((t - x) / sigma) ** 2 / 2) * (
                1 + a * sin(w * t)
            )
            m0.append(density)
            m1.append(density * (t - x) / sigma)
        close(fsum(m1) / fsum(m0), answer, 2e-12)
    # Dense frequency packing loses the gate margin if a level is skipped
    # while still returning later blocks at the first level's precision.
    L, s = 2000.0, 120.0
    expo = L / 6 + 2 * s
    require(L / 6 - expo * exp(-64 * s / L) > 8 * log(L))
    require(L / 6 - expo * exp(-s / (128 * L)) < 0)
    print("PASS precision packing and physical normalized-score convolution")


def amplitude_pilot():
    # Numerical wrapped Gaussian medians use truncated tails. Evenness means
    # there is no dependence of the median on the unknown odd tilt.

    rng = Random(840761)

    def cdf(z):
        return erfc(-z / sqrt(2)) / 2

    @lru_cache(None)
    def median(t):
        def prob(q):
            angle = acos(q)
            n = ceil(9 * t / pi) + 1
            return fsum(
                cdf((j * pi + angle) / t) - cdf((j * pi - angle) / t)
                for j in range(-n, n + 1)
            )

        lo, hi = 0.0, 1.0
        for _ in range(48):
            b = (lo + hi) / 2
            if prob(b) > 0.5:
                lo = b
            else:
                hi = b
        require(lo > 0.25)
        close(prob(lo), 0.5, 1e-11)
        return lo

    def draw(t, b, upper, med):
        while True:
            x = rng.gauss(0, 1)
            if (abs(cos(t * x)) >= med) == upper and rng.random() * (
                1 + abs(b)
            ) <= 1 + b * sin(t * x):
                return x

    freqs = [5.0, 7.0, 11.0, 17.0, 25.0, 33.0]
    lam = freqs * 8
    n = len(lam)
    a = [rng.uniform(-0.075, 0.075) for _ in range(n)]

    def run(eps):
        hats = [0.0] * n
        frozen = [False] * n
        count = 0
        total_cost = 0.0
        for step in range(65):
            u = 0.5 * 2 ** (-step / 6)
            c = sqrt(1 - u * u)
            med = {w: median(c * w) for w in freqs}
            q1, q2 = [], []
            for i, w in enumerate(lam):
                high = bool(rng.getrandbits(1))
                b = hats[i] * exp(-0.5 * (w * u) ** 2)
                q1.append(draw(c * w, b, high, med[w]))
                q2.append(draw(c * w, b, not high, med[w]))

            def oracle(x):
                # Arbitrarily discontinuous perturbation of norm eps.
                out = []
                for i, w in enumerate(lam):
                    t = c * w * x[i]
                    b = a[i] * exp(-0.5 * (u * w) ** 2)
                    out.append(-u * x[i] + u * c * w * b * cos(t) / (1 + b * sin(t)))
                sign = 1 if x[0] * x[-1] > 0 else -1
                return [v + (-1) ** i * sign * eps / sqrt(n) for i, v in enumerate(out)]

            r1, r2 = oracle(q1), oracle(q2)
            count += 2
            cost = 0.0
            freeze_cost = 0.0
            for i, w in enumerate(lam):
                if frozen[i]:
                    continue
                require(w * u >= 1.0 - 1e-12)
                if (w * u) ** 2 > 8 * log(n):
                    hats[i] = 0.0
                    continue
                x, r = max(
                    [(q1[i], r1[i]), (q2[i], r2[i])],
                    key=lambda z: abs(cos(c * w * z[0])),
                )
                t = c * w * x
                div = u * c * w * cos(t)
                require(abs(cos(t)) > 0.25)
                att = exp(-0.5 * (w * u) ** 2)
                z = (r + u * x) / div
                bd = 0.075 * att
                z = max(-bd / (1 - bd * sin(t)), min(bd / (1 + bd * sin(t)), z))
                hats[i] = z / (1 - z * sin(t)) / att
                require(abs(hats[i]) <= 0.0750000001)
                cost += ((w * u) * att * (a[i] - hats[i])) ** 2
                if step % 6 == 0 and w * u < 2:
                    freeze_cost += (a[i] - hats[i]) ** 2
                    frozen[i] = True
            require(cost <= 100 * eps**2 + 1e-25)
            require(freeze_cost <= 1500 * eps**2 + 1e-25)
            total_cost += freeze_cost
            if all(frozen):
                break
        require(all(frozen))
        err = fsum((x - y) ** 2 for x, y in zip(hats, a))
        close(err, total_cost)
        require(err <= 1e-24 + 5000 * eps**2)
        return count, sqrt(err)

    n0, e0 = run(0.0)
    n1, e1 = run(1.0e-5)
    require(e1 > 1.0e-7)
    print(
        "PASS paired amplitude recovery, %d calls total, L2 parameter errors %.7g / %.7g"
        % (n0 + n1, e0, e1)
    )


def risk_transfer():
    # Exact conditional variances on a rare branch. The discrete noise here
    # tests the projection / TV argument, not a discrete Gaussian identity.
    def risk(rows, f):
        return sum(m * (z - f(y)) ** 2 for y, z, m in rows)

    def optimal(rows):
        den, num = {}, {}
        for y, z, m in rows:
            den[y] = den.get(y, 0) + m
            num[y] = num.get(y, 0) + m * z
        mean = {y: num[y] / den[y] for y in den}
        return lambda y: mean.get(y, 0)

    for k in (3, 6, 10, 18):
        a = F(1, 2 ** (4 * k))
        H = 2**k
        P = [(0, 1, (1 - a) / 2), (1, -1, (1 - a) / 2), (0, H, a)]
        Q = [(0, 1, (1 - a) / 2), (1, -1, (1 - a) / 2), (1, H, a)]
        f = lambda y: F(1, 4) if not y else -F(1, 8)
        for rows in (P, Q):
            opt = optimal(rows)
            require(
                risk(rows, f) - risk(rows, opt)
                == sum(m * (opt(y) - f(y)) ** 2 for y, z, m in rows)
            )
            require(sum(m * z**4 for y, z, m in rows) <= 2)
        require(abs(risk(P, optimal(P)) - risk(Q, optimal(Q))) <= F(12, 2 ** (2 * k)))
        require(abs(risk(P, f) - risk(Q, f)) <= F(12, 2 ** (2 * k)))
    # Failure of a TV-only comparison for an uncontrolled predictor.
    for n in (100, 10000):
        require(F(1, n) * (n - 1) ** 2 > n // 2)
    print(
        "PASS exact rare-branch conditional projection, risk transfer and uncontrolled-predictor control"
    )


def splice_checks():
    # Analytic derivatives of the transition use a logistic representation
    # of the flat cutoff. Scale a non-collinear point with sqrt(p).
    a, b = 1 / 64, 1 / 16
    gamma = 1 / 32

    def chi(t):
        if t <= a:
            return 1.0, 0.0, 0.0
        if t >= b:
            return 0.0, 0.0, 0.0
        z = 1 / (t - a) - 1 / (b - t)
        v = 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))
        dz = -1 / (t - a) ** 2 - 1 / (b - t) ** 2
        dd = 2 / (t - a) ** 3 - 2 / (b - t) ** 3
        return v, v * (1 - v) * dz, v * (1 - v) * (dd + (1 - 2 * v) * dz**2)

    def value(p, x, y):
        # In a plane spanned by the centre and a transverse unit vector.
        r = sqrt(p)
        z = [x - r, y]
        t = (z[0] ** 2 + z[1] ** 2) / p
        q, g, gg = chi(t)
        delta = (-3.5 * p - x * r) / gamma**2
        slope = [-r / gamma**2, 0]
        V = (4 * p + 0.5 * (x * x + y * y)) / gamma**2 + q * delta
        H = [
            [
                (
                    int(i == j) / gamma**2
                    + 2 * g / p * (slope[i] * z[j] + slope[j] * z[i])
                    + delta * (4 * gg * z[i] * z[j] / (p * p) + 2 * g * int(i == j) / p)
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
        return V, H

    peak = 0.0
    for t in (0.003, 0.031, 0.0389, 0.0390625, 0.03928, 0.054, 0.12):
        p0 = 16
        x = 1 + 0.6 * sqrt(t)
        y = 0.8 * sqrt(t)
        V, H = value(p0, x * sqrt(p0), y * sqrt(p0))
        for p in (64, 1024, 2**20):
            v, h = value(p, x * sqrt(p), y * sqrt(p))
            close(v / p, V / p0, 2e-11)
            for i in range(2):
                for j in range(2):
                    close(h[i][j], H[i][j], 5e-9)
        peak = max(peak, max(abs(v) for row in H for v in row))
        if a < t < b and abs(t - 0.0390625) < 0.001:
            step = 2e-6

            def obj(i, j):
                return value(p0, x * sqrt(p0) + step * i, y * sqrt(p0) + step * j)[0]

            mixed = (obj(1, 1) - obj(-1, 1) - obj(1, -1) + obj(-1, -1)) / (4 * step**2)
            require(abs(mixed - H[0][1]) <= 2e-5 * max(map(abs, H[0])) + 3)
        if t < a:
            close(V / p0, t / (2 * gamma**2))
        if t > b:
            close(V / p0, (4 + 0.5 * (x * x + y * y)) / gamma**2)
    require(0.04 < 1 / 8 and (16 - 1 - log(16)) / 2 > 5)
    # Truncation must not lose the bias of the retained terms.
    # Exact two-point alphabet, finite nonuniform channel, one draw.
    for p in (F(3, 4), F(99, 100)):
        ratio = [2 * p, 2 * (1 - p)]
        center = 2 * p - 1
        U = [l * (y - center) for l, y in zip(ratio, (1, -1))]
        require(sum(U) == 0)
        truncated = [x if l <= 1 else 0 for l, x in zip(ratio, U)]
        require(sum(truncated) != 0)
        require(abs(sum(truncated)) <= sum(abs(x) for x, y in zip(U, ratio) if y > 1))
    print(
        "PASS cutoff Hessian scale invariance, mixed finite difference, core tail and truncation bias; peak entry %.6g"
        % peak
    )


def interaction_checks():
    # Evaluate a mixed jet in a product posterior with a non-product tilt,
    # two ways: divide the bivariate series or center each block separately.
    # The block support and the tilt are deliberately asymmetric.
    X = [(-2, F(1, 3)), (1, F(2, 3))]
    Y = [(-1, F(1, 4)), (0, F(1, 4)), (2, F(1, 2))]

    def tilt(x, y):
        return F(13 + 2 * x - y + x * y, 17)

    def jets(block):
        M = [sum(p * x**i for x, p in block) for i in range(6)]
        out = {}
        for x, p in block:
            vals = []
            for i in range(6):
                vals.append(
                    x**i - sum(comb(i, j) * M[i - j] * vals[j] for j in range(i))
                )
            out[x] = vals
        for j in range(1, 6):
            require(sum(p * out[x][j] for x, p in block) == 0)
        return out, M

    U, mx = jets(X)
    V, my = jets(Y)
    ratio = {}
    for i in range(6):
        for j in range(6 - i):
            source = sum(
                px * py * tilt(x, y) * x**i * y**j for x, px in X for y, py in Y
            )
            lower = sum(
                comb(i, a) * comb(j, b) * mx[i - a] * my[j - b] * ratio[a, b]
                for a in range(i + 1)
                for b in range(j + 1)
                if (a, b) != (i, j)
            )
            ratio[i, j] = source - lower
            via_product = sum(
                px * py * tilt(x, y) * U[x][i] * V[y][j] for x, px in X for y, py in Y
            )
            require(ratio[i, j] == via_product)
    require(ratio[1, 1] != 0)
    # A repeated-name pattern with four factors and a name shared by three.
    # Test the Frobenius estimate without constructing any high-order tensor.
    rng = Random(841199)
    mats = [
        [[F(rng.randrange(1, 12), 19) for _ in range(5)] for _ in range(5)]
        for j in range(4)
    ]
    A, B, C, D = mats
    value = sum(
        A[i][j] * B[i][k] * C[i][k] * D[j][k]
        for i in range(5)
        for j in range(5)
        for k in range(5)
    )
    prod = F(1)
    for M in mats:
        prod *= sum(x * x for row in M for x in row)
    require(value**2 <= prod)
    for m in (2, 16, 257):
        p = 64 * m
        require(3 * m * p + 16 * m <= (40 * m) ** 2 // 4 and 4 * 8 * m <= p)
    print(
        "PASS exact interacting block posterior jets, repeated-index contraction and moment budget"
    )


def radial_checks():
    # Use a difference of two flat smooth steps. Their supports in the
    # derivative are disjoint. The normalized radial variable is |w|^2/k.
    def up(x):
        if x <= 0:
            return 0.0, 0.0
        if x >= 1:
            return 1.0, 0.0
        a = exp(-1 / x)
        b = exp(-1 / (1 - x))
        return a / (a + b), a * b * (1 / x**2 + 1 / (1 - x) ** 2) / (a + b) ** 2

    def switch(t):
        x, dx = up((t - 0.25) * 4)
        y, dy = up((t - 2) / 2)
        return x - y, 4 * dx - 0.5 * dy

    C9 = 10**9
    # The flat step slope is <=8*exp(2) by the denominator lower bound
    # and u^(-2) exp(-1/u) <= 4 exp(-2); use a conservative bound of 64.
    C10 = C9 * (1 + 2 * 4 * (4 * 64))
    D = 8 * C10 + 1
    for n in (11, 1024, 79501):
        k = D * n
        require(F(k, 8) > C10 * n)
        for t in (0.1, 0.275, 0.32, 0.396, 0.47, 0.7, 1.0, 1.9, 2.08, 2.9, 3.68, 4.5):
            w, g = switch(t)
            require(0 <= w <= 1 and abs(g) <= 4 * 64)
            if 0.5 <= t <= 2:
                require(w == 1)
            if t < 0.25 or t > 4:
                require(w == g == 0)
            h = 1.0e-6
            close(
                (switch(t * (1 + h) ** 2)[0] - switch(t * (1 - h) ** 2)[0]) / (2 * h),
                2 * t * g,
                2e-7,
            )
            radial_lower = k * t - (w + 2 * t * abs(g)) * C9 * n
            require(radial_lower >= k * t / 2)
    require(exp(pi / 5) < 2)
    # At a standardized barrier and well, test fixed-width intervals too.
    for x in (0.99, 1.0, 1.01):
        require(x * x * (2 + cos(10 * log(x))) > 2.7)
        y = x * exp(pi / 10)
        require(y * y * (2 + cos(10 * log(y))) < 2.2)
    print(
        "PASS dimension-independent radial inequality, shell derivative and zero-gap barrier"
    )


def gaussian_benchmark():
    # n-point Gauss-Legendre with symmetric roots from Newton's method.
    def nodes(n):
        pairs = []
        for j in range(n):
            x = cos(pi * (j + 0.75) / (n + 0.5))
            for _ in range(16):
                a, b = 1.0, x
                for k in range(2, n + 1):
                    a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
                slope = n * (a - x * b) / (1 - x * x)
                delta = b / slope
                x -= delta
                if abs(delta) < 2e-16:
                    break
            w = 1 / ((1 - x * x) * slope * slope)
            require(w > 0 and 0 < (1 + x) / 2 < 1)
            pairs.append(((1 + x) / 2, w))
        close(fsum(w for _, w in pairs), 1.0, 1.0e-12)
        return pairs

    worst = 0.0
    for eta, kappa in [(0.01, 2.0), (0.001, 500.0), (1.0e-5, 1.0e15)]:
        n = ceil(log(10 / eta) / log(9 / 7))
        pts = nodes(n)
        T = 1.0
        mesh = pts[:]
        while T < min(sqrt(kappa), 4 / eta):
            mesh.extend((T * (1 + x), T * w) for x, w in pts)
            T *= 2
        if T < 4 / eta:
            mesh.extend((T / x, T * w / (x * x)) for x, w in pts)
        for lam in (1.0, 1.9, sqrt(kappa), kappa):

            def via_score(t):
                reply = -lam * t * t / (lam + t * t)
                return (1 + reply / (t * t)) / (t * t)

            out = (2 / pi) * fsum(w * via_score(t) for t, w in mesh)
            error = abs(out - 1 / sqrt(lam))
            require(error < eta)
            worst = max(worst, error / eta)
    print(
        "PASS Gaussian span quadrature, largest absolute error / allowance %.6g" % worst
    )


def retained_law_checks():
    # Q=N(0,1), P=N(0,b). P dominates Q/sqrt(b). r is heat time.
    # Exact derivative of half*(x-1-log x), x=(1+2r)/(b+2r).
    for b in (F(101, 100), F(9, 4), F(4)):
        rho = 1 / sqrt(b)
        initial = 0.5 * (1 / float(b) - 1 + log(b))
        require(initial <= -log(rho))
        for r in (F(1, 79), F(1, 3), F(7, 4), F(45)):
            x = (1 + 2 * r) / (b + 2 * r)
            dx = 2 * (b - 1) / (b + 2 * r) ** 2
            J = (1 + 2 * r) * (1 / (1 + 2 * r) - 1 / (b + 2 * r)) ** 2
            require((x - 1) * dx / (2 * x) == -J)

        def energy(v):
            t = 2 * exp(v)
            return t * (b - 1) ** 2 / ((1 + t) * (float(b) + t) ** 2)

        integral = fsum(energy(-34 + (i + 0.5) / 16) for i in range(68 * 16)) / 16
        close(integral, 2 * initial, 5e-12)
    print(
        "PASS exact heat entropy derivative, finite log-clock integration and retained-law budget"
    )


def rare_mixture_checks():
    # Rational comparison of full rare-mixture posteriors before and
    # after substituting a dense component. No failed gate is simulated here.
    a = F(1, 500)
    g = [F(1, 2), F(1, 3), F(1, 6)]
    h = [F(1, 11), F(1, 11), F(9, 11)]
    delta = F(1, 10**6)
    hh = [h[0] + delta, h[1] - delta, h[2]]
    d1 = F(0)
    weighted = F(0)
    for i, (x, y, z) in enumerate(zip(g, h, hh)):
        p = (1 - a) * x + a * y
        pp = (1 - a) * x + a * z
        w = a * y / p
        ww = a * z / pp
        require(p * w * w <= a * y)
        require(p * abs(w - ww) == a * abs(y - z) * (1 - a) * x / pp)
        d1 += abs(y - z)
        weighted += p * (w - ww) ** 2
        base = F(2 * i - 1, 3)
        emp = F(4 - i, 5)
        approx = emp + delta
        require(
            (base + w * (emp - base)) - (base + ww * (approx - base))
            == w * (emp - approx) + (w - ww) * (approx - base)
        )
    require(0 < weighted <= a * d1)
    print("PASS shared rare component, exact posterior substitution and weighted error")


def schedule_and_clock():
    # Powers in m. A^2 = m^a, J = O(m), ell = log(e*m).
    # Pairs are exponents of m and ell. The path counts include J.
    def add(*xs):
        return tuple(sum(i) for i in zip(*xs))

    for a, expected in ((0, (8, 6)), (1, (9, 7)), (4, (12, 10))):
        k2 = (3 + a, 0)
        rows = (2, -1)
        step_cost = add(rows, (1, 0))
        first = add(k2, (1, 1))
        second = add(k2, (-1, 0))
        require(add(first, step_cost, (1, 0)) == (expected[0], 0))
        require(add(second, step_cost, (1, 0)) == (expected[1], -1))
        require(add(first, (-second[0], 0)) == (2, 1))
    require(add((1, 0), (2, 0), (2, 0)) == (5, 0))
    # The signed rule rounds the squared radii. Use artificially large
    # radii so the perturbed grid has enough floating-point resolution.
    for m in (3, 7, 11, 17):
        radius_sq = 0.5
        low = radius_sq / m**2
        b = 2
        mesh = radius_sq / (2**12 * b * m**3)
        old = [low + (1 + v) * (radius_sq - low) / 2 for v in extrema(m)]
        ideal = at_zero(old)
        for shift in (0.0, 0.12, 0.47, 0.99):
            rounded = []
            for x in old:
                t = b + x / 2
                rho = log(t) / mesh + shift
                index = (ceil if 2 * x <= low + radius_sq else floor)(rho)
                y = 2 * (exp((index - shift) * mesh) - b)
                require(low - 1e-13 <= y <= radius_sq + 1e-13)
                require(2 * abs(y - x) / (radius_sq - low) <= 1 / (16 * m**3))
                rounded.append(y)
            rule = at_zero(rounded)
            norm = fsum(map(abs, ideal))
            require(norm < 4 and fsum(map(abs, rule)) <= 8)
            for w, u in zip(rule, ideal):
                require(abs(w) <= abs(u) + norm / (7 * m))
            for j in range(m):
                close(
                    fsum(w * (x / radius_sq) ** j for x, w in zip(rounded, rule)),
                    float(j == 0),
                    2e-10,
                )
    print("PASS structured power counts and signed squared-radius grid pilot")


def prefix_identity():
    # Evaluate the indexed weighted divergence identity exactly at a
    # rational point, including independent gradients of weight and prefix.
    for d in (2, 3, 5):
        for k in range(d):
            lhs = direct = prefix = weight = F(0)
            for i in range(d):
                for j in range(d):
                    l, dl = F(7, 3), F(1 + j, 5)
                    w, dw = F(1 + 2 * i, 3), F(2 + i - j, 7)
                    t, dt = F(2 + i + j + k, 11), F(3 * i + 2 * j - k, 13)
                    score = F(1 - j, 2)
                    lhs += l * w * (dt + score * t)
                    direct += dl * w * t + l * dw * t + l * w * dt + score * l * w * t
                    prefix += l * dw * t
                    weight += dl * w * t
            require(lhs == direct - prefix - weight)
            require(prefix != 0 and weight != 0)
    # A common transition contributes zero. A different start is visible
    # in the joint law even in the limit of identical transition means.
    p, q = (F(1, 4), F(3, 4)), (F(1, 2), F(1, 2))
    kernel = ((F(1, 7), F(6, 7)), (F(5, 9), F(4, 9)))
    initial = fsum(x * log(x / y) for x, y in zip(p, q))
    joint = fsum(
        x * k * log((x * k) / (y * k)) for x, y, row in zip(p, q, kernel) for k in row
    )
    require(initial > 0)
    close(joint, initial)
    close(erf(1 / 4), 0.2763263901682369)
    print("PASS exact prefix and weight slots, distinct-start entropy control")


def posterior_tilt():
    """Check the centered likelihood expansion in a nonsymmetric posterior."""
    atoms = [(F(-2), F(1, 3)), (F(1, 4), F(-3)), (F(2), F(5, 3))]
    prob = [F(2, 11), F(4, 11), F(5, 11)]

    def dot(v, w):
        return sum(a * b for a, b in zip(v, w))

    def sub(v, w):
        return tuple(a - b for a, b in zip(v, w))

    mean = tuple(dot(column, prob) for column in zip(*atoms))
    centered = [sub(y, mean) for y in atoms]
    trace = dot(prob, [dot(u, u) for u in centered])
    for x in [(F(1), F(-1, 5)), (F(-1, 7), F(2))]:
        r = sub(x, mean)
        for alpha in (F(1, 20), F(1, 300)):
            b = 1 + alpha
            for shift in [(F(0), F(0)), (F(1, 37), F(-1, 43))]:
                # Compare the original Gaussian log likelihoods before
                # and after scaling Y by b and moving x by alpha*m + shift.
                z = tuple(t + alpha * m + a for t, m, a in zip(x, mean, shift))
                changes = []
                for y in atoms:
                    g = sub(x, y)
                    gp = sub(z, tuple(b * t for t in y))
                    changes.append((dot(g, g) - dot(gp, gp)) / 2)
                average = dot(prob, changes)
                for u, y, change in zip(centered, atoms, changes):
                    q = dot(u, u) - trace
                    s = dot(sub(x, y), u) + trace
                    require(dot(r, u) == s + q)
                    psi = alpha * dot(r, u) + b * dot(shift, u) - (b * b - 1) * q / 2
                    require(change - average == psi)
                    require(psi == alpha * s + b * dot(shift, u) - alpha**2 * q / 2)
    print("PASS exact two-dimensional centered posterior tilt and trace terms")


def weak_observations():
    # Floating-point finite-prior reweighting in standardized log-signal time.
    # In the weak observation, b*x' is computed without taking sqrt(1+a).
    atoms = [-1.4, -0.2, 1.1, 2.0]
    mass = [0.15, 0.25, 0.4, 0.2]

    def normalize(weights):
        z = fsum(weights)
        return [t / z for t in weights]

    for x in (-3.0, 0.01, 1.0, 7.0):
        posterior = normalize(
            [p * exp(-((y - x) ** 2) / 2) for p, y in zip(mass, atoms)]
        )
        m = fsum(p * y for p, y in zip(posterior, atoms))
        var = fsum(p * (y - m) ** 2 for p, y in zip(posterior, atoms))
        for a in (1e-8, 0.003, 0.1):
            b = sqrt(1 + a)
            for w in (0.0, sqrt(a) / 9):
                for g in (-2.0, 0.0, 1.75):
                    xp = (x + a * m + w + sqrt(a) * g) / b
                    direct = normalize(
                        [p * exp(-((xp - b * y) ** 2) / 2) for p, y in zip(mass, atoms)]
                    )
                    relative = normalize(
                        [
                            p * exp((sqrt(a) * g + w) * (y - m) - a * (y - m) ** 2 / 2)
                            for p, y in zip(posterior, atoms)
                        ]
                    )
                    for px, py in zip(direct, relative):
                        close(px, py)
                    displacements = [sqrt(a) * (y - m) - w / sqrt(a) for y in atoms]
                    ratio = fsum(
                        p * exp(g * z - z * z / 2)
                        for p, z in zip(posterior, displacements)
                    )
                    lower = -g * w / sqrt(a) - (a * var + w * w / a) / 2
                    require(log(ratio) >= lower - 2e-14)
                    if w == 0 and a < 1e-6:
                        diff = fsum(p * y for p, y in zip(direct, atoms)) - m
                        require(abs(diff - sqrt(a) * var * g) <= 12 * a)
    # One-dimensional Gaussian posterior with prior signal variance t.
    # d/du[t/(1+t)] = 2A-2A^2 since dt/du=2t.
    for t in (F(1, 5), F(2), F(103, 7)):
        a = t / (1 + t)
        require(2 * t / (1 + t) ** 2 == 2 * a - 2 * a * a)
    print("PASS weak-observation likelihood and posterior, Gaussian covariance budget")


def correction_checks():
    # Brownian-time constant-drift Duhamel series on ordinary monomials.
    # The j-th term is (g*h)^j/j! times the j-th derivative
    # of the unshifted Gaussian expectation. All comparisons are rational.
    for h in (F(1, 7), F(1, 64)):
        g, v, m = F(2, 11), F(3, 4), F(-1, 3)
        for n in range(12):
            exact = gaussian_moment(n, m + g * h, 2 * v * h)
            series = sum(
                comb(n, j) * (g * h) ** j * gaussian_moment(n - j, m, 2 * v * h)
                for j in range(n + 1)
            )
            require(exact == series)
    # The OU kernel multiplies each conditional noise by the same derivative
    # factor. Check the square-root time density cancellation numerically.
    for xi in (0.02, 0.5, 0.99):
        for t in (0.0001, 0.03, 0.6):
            for y in (0.02, 0.4, 0.9):
                dt = y * y * t
                variance = -expm1(-2 * xi * dt)
                inverse_density = 2 * sqrt(t * dt)
                close(inverse_density, 2 * t * y)
                sd = inverse_density * exp(-xi * dt) / sqrt(variance)
                require(sd <= sqrt(2 * t / xi) * (1 + 1e-13))
    # Finite translated dyadic tree: the grid average at every level is
    # bounded by the full nonnegative time sum divided by the node length.
    for h in (1, 2, 4, 8, 16):
        costs = [F((i + 1) ** 2 % 19, 20) for i in range(96)]
        total = sum(costs[j + i] for j in range(16) for i in range(0, 80, h))
        require(total / 16 <= sum(costs) / h)
    print("PASS constant-drift moments, OU correction factors and translated grid")


if __name__ == "__main__":
    all_order_majorants()
    scalar_checks()
    variance_transport()
    exact_jets()
    semigroup_checks()
    grid_checks()
    overlap_checks()
    nonlinear_checks()
    path_check()
    stopping_charge()
    lower_bound_checks()
    prefix_checks()
    ladder_checks()
    local_pilot()
    precision_checks()
    amplitude_pilot()
    risk_transfer()
    splice_checks()
    interaction_checks()
    radial_checks()
    gaussian_benchmark()
    retained_law_checks()
    rare_mixture_checks()
    schedule_and_clock()
    prefix_identity()
    posterior_tilt()
    weak_observations()
    correction_checks()
    print("All finite checks passed (%d conditions)." % _checked)
