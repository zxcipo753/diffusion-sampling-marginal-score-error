#!/usr/bin/env python3
"""Finite checks for Diffusion sampling with marginal score error.

Python 3.8+, standard library only. All checks use explicit failure conditions.
No tests are run at import time. The paper proves the general inequalities.
"""

import cmath
import math
import random
from array import array
from bisect import bisect_left
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import (
    acos, ceil, comb, cos, erf, erfc, exp, expm1, factorial, floor, fsum,
    isfinite, log, log2, pi, sin, sqrt,
)
from random import Random

Q = F
fac = factorial
SPECTRAL_SEED = 174202612
HEAT_SEED = 186202612
_checked = 0


def require(condition, *detail):
    """These checks are active even with the interpreter's -O flag."""
    global _checked
    if not condition:
        raise AssertionError(detail or "failed finite check")
    _checked += 1


def near(a, b, tol=1e-11):
    require(isfinite(a) and isfinite(b) and
            abs(a - b) <= tol * max(1.0, abs(a), abs(b)), "difference", a, b, tol)


def heat_near(a, b, tol=2e-10):
    near(a, b, tol)


def tr(a):
    return list(zip(*a))


def mul(a, b):
    return [[fsum(x*y for x, y in zip(row, col)) for col in tr(b)] for row in a]


def sv_sq(a):
    """Squared singular values by symmetric Jacobi diagonalization."""
    if len(a) > len(a[0]):
        a = tr(a)
    c = mul(a, tr(a))
    n = len(c)
    size = sum(c[j][j] for j in range(n))
    if n > 1:
        for _ in range(60*n*n):
            v, i, j = max((abs(c[i][j]), i, j)
                          for i in range(n) for j in range(i))
            if v <= 1e-14*max(size, 1e-14):
                break
            angle = .5*math.atan2(2*c[i][j], c[j][j]-c[i][i])
            s, t = math.sin(angle), math.cos(angle)
            left, right, cross = c[i][i], c[j][j], c[i][j]
            for h in range(n):
                if h in (i, j):
                    continue
                x, y = c[i][h], c[j][h]
                c[i][h] = c[h][i] = t*x-s*y
                c[j][h] = c[h][j] = s*x+t*y
            c[i][i] = t*t*left+s*s*right-2*s*t*cross
            c[j][j] = s*s*left+t*t*right+2*s*t*cross
            c[i][j] = c[j][i] = 0.
        else:
            raise ArithmeticError("Jacobi iteration limit")
    require(min(c[i][i] for i in range(n)) >= -1e-10*size, "PSD")
    out = sorted((max(c[i][i], 0.) for i in range(n)), reverse=True)
    heat_near(sum(out), size)
    return out


def sn(eig, p):
    return sum(x**(p/2) for x in eig)**(1/p)


def flatten(a, dims, r):
    i, j = [s for s in range(3) if s != r]
    return [[a[tuple(dict([(r, u), (i, x), (j, y)])[v] for v in range(3))]
             for x in range(dims[i]) for y in range(dims[j])]
            for u in range(dims[r])]


def contractions():
    gen = random.Random(HEAT_SEED)
    for ds in [(2, 3, 3, 2, 4), (4, 2, 2, 4, 3), (2, 2, 2, 2, 7)]:
        i, o, j, b, e = ds
        for case in range(9):
            def sample(dims):
                a = {}
                for k in product(*map(range, dims)):
                    if case == 0:
                        v = int(k[0] == k[1] == k[2])
                    elif case == 1:
                        v = int(k[0] == 0 and k[1] == k[2])
                    else:
                        v = gen.gauss(0, 1) * (1+sum(k))**(-case/3)
                    a[k] = v
                return a, [sv_sq(flatten(a, dims, t)) for t in range(3)]

            a, sa = sample((i, o, e))
            d, sd = sample((j, b, e))
            mat = [[sum(a[x, y, z]*d[u, v, z] for z in range(e))
                    for x in range(i) for u in range(j)]
                   for y in range(o) for v in range(b)]
            prod = sv_sq(mat)
            def mx(lists, k):
                return max((s[k] if k < len(s) else 0.) for s in lists)
            rhs = 0
            for k in range(len(prod)):
                rhs += mx(sa, k)*mx(sd, k)
                require(sum(prod[:k+1]) <= 64*rhs+1e-10, "prefix", k)
            for p1, p2 in [(4, 4), (3, 6), (7.5, 5), (6, 18)]:
                p = 1/(1/p1+1/p2)
                require(sn(prod, p) <= 24*max(sn(s, p1) for s in sa)
                        * max(sn(s, p2) for s in sd) + 1e-10, "Schatten product")

            # Real p Gaussian moments in two dimensions. Use uniform angles
            # on the unit circle and the exact chi_2 radial moment.
            if i == 2 and case in (2, 5):
                f = [sv_sq(flatten(a, (i, o, e), t)) for t in (1, 2)]
                samples = []
                for h in range(96):
                    theta = 2*math.pi*h/96
                    mat = [[math.cos(theta)*a[0, x, z]+math.sin(theta)*a[1, x, z]
                            for z in range(e)] for x in range(o)]
                    samples.append(sv_sq(mat))
                for p in [2, 2.5, 4, 7]:
                    mp = 2**(p/2)*math.gamma(1+p/2)
                    lhs = (mp*fsum(sn(s, p)**p for s in samples)/96)**(1/p)
                    rhs = sqrt(2*(p-1))*max(sn(s, p) for s in f)
                    if p == 2:
                        heat_near(lhs, rhs/sqrt(2))
                    require(lhs <= rhs+1e-9, "normal matrix moment")
    # A four-slot tensor with a balanced flattening of rank d^2.
    # The rank-d bound would fail here. Compare all three two-by-two
    # splits and every one-by-three split on the same tensor.
    for d in (2, 3, 4):
        keys = list(product(range(d), repeat=4))
        data = {w: int(w[0] == w[2] and w[1] == w[3]) for w in keys}
        specs = {}
        for axes in [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3)]:
            order = axes + tuple(i for i in range(4) if i not in axes)
            matrix = [[data[tuple(w[order.index(i)] for i in range(4))]
                       for col in product(range(d), repeat=4-len(axes))
                       for w in [row+col]]
                      for row in product(range(d), repeat=len(axes))]
            specs[axes] = sv_sq(matrix)
        require(sum(v > 1e-10 for v in specs[0, 1]) == d*d, "balanced rank")
        require(sum(v > 1e-10 for v in specs[0, 2]) == 1, "opposite split")
        for eig in specs.values():
            heat_near(sum(eig), d*d)
            for p in (2., 2.5, 4., 7.25):
                require(sn(eig, p) <= max(eig)**(.5-1/p)*d**(2/p)+1e-10,
                        "split interpolation", p)


def gaussian_propagation():
    # Conditional moments at Y=y when X~N(0,v), Y=X+sqrt(2h)Z.
    # Compute the LHS by differentiating the Gaussian density at X.
    # Also integrate the mild heat formula on a polynomial test.
    for v in (Q(1), Q(7, 3)):
        for h in (Q(1, 17), Q(2, 3)):
            for y in (Q(-4, 3), Q(0), Q(7, 2)):
                m = y*v/(v+2*h)
                c = 2*h*v/(v+2*h)
                moments = [1, m]
                for j in range(1, 11):
                    moments.append(m*moments[-1]+j*c*moments[-2])
                for j in range(10):
                    lhs = j*moments[j-1]-moments[j+1]/v
                    rhs = (moments[j+1]-y*moments[j])/(2*h)
                    require(lhs == rhs, "conditional divergence", v, h, y, j)
                # U(x)=x^2; propagated source -2 + 4*x^2/w,
                # w varying from v to v+2h. Its conditional mean is linear.
                w1 = v+2*h
                def source(w):
                    return -2+4*(y*y*w/w1**2 + (w1-w)/w1)
                require(moments[2]+h*(source(v)+source(w1))/2 == y*y,
                        "mild heat identity")


def jet_equations():
    # Independent exact jets from a two-dimensional formal heat solution.
    # Store derivatives (not Taylor coefficients) on a parabolic truncation.
    size = 10
    gen = random.Random(HEAT_SEED+1)
    indices = [(a, b, c) for a in range(size//2+1)
               for b in range(size+1-2*a) for c in range(size+1-2*a-b)]
    indices.sort(key=lambda k: (sum(k), k))
    zero = (0, 0, 0)
    weights = {k: 2*k[0]+k[1]+k[2] for k in indices}
    pairs = {}
    for k in indices:
        pairs[k] = [(r, tuple(u-v for u, v in zip(k, r)),
                     math.prod(comb(u, v) for u, v in zip(k, r)))
                    for r in product(*(range(y+1) for y in k))]
    init = {(j, k): gen.randrange(-3, 4) for j in range(size+1)
            for k in range(size+1-j)}
    init[0, 0] = 1
    den = {(a, b, c): sum(comb(a, j)*init[b+2*j, c+2*(a-j)]
                          for j in range(a+1)) for a, b, c in indices}
    inv = {zero: 1}
    for k in indices[1:]:
        inv[k] = -sum(v*den[r]*inv[t] for r, t, v in pairs[k] if r != zero)

    def d(u, i):
        return {k: u.get(tuple(y+int(a == i) for a, y in enumerate(k)), 0)
                for k in indices}

    def add(*us):
        return {k: sum(u[k] for u in us) for k in indices}

    def scale(c, u):
        return {k: c*x for k, x in u.items()}

    def times(u, v):
        return {k: sum(c*u[r]*v[t] for r, t, c in pairs[k]) for k in indices}

    axes = (1, 2)
    f = {i: times(d(den, i), inv) for i in axes}

    def D(u):
        return add(d(u, 0), *(times(scale(-1, f[i]), d(u, i)) for i in axes))

    @lru_cache(None)
    def T(idx):
        if len(idx) == 1:
            return f[idx[0]]
        return d(T(idx[:-1]), idx[-1])

    def div(vec):
        return add(*(add(d(vec[i], i), times(f[i], vec[i])) for i in axes))

    def step(vec, sign):
        return {i: add(D(vec[i]), *(scale(sign, times(T((i,j)), vec[j]))
                                    for j in axes)) for i in axes}

    def same(u, v, bound):
        for t in indices:
            if weights[t] <= bound:
                require(u[t] == v[t], "heat jet", bound, t, u[t], v[t])

    h, dh = [[T((i,j))[zero] for j in axes] for i in axes], [
        [D(T((i,j)))[zero] for j in axes] for i in axes]
    require(mul(h, dh) != mul(dh, h), "noncommuting example")
    for idx in [(1,), (1, 2), (1, 1, 2), (1, 2, 1, 2)]:
        m = len(idx)
        z = T(idx)
        v = scale(0, z)
        for mask in range(1, 2**m-1):
            a = tuple(x for j,x in enumerate(idx) if mask & (1 << j))
            b = tuple(x for j,x in enumerate(idx) if not mask & (1 << j))
            v = add(v, *(times(T(a+(j,)), T(b+(j,))) for j in axes))
        plus = minus = {i: T((i,)+idx) for i in axes}
        for k in range(1, (size-m)//2):
            z = D(z)
            same(z, add(div(plus), v), size-m-2*k)
            v = D(v)
            plus, minus = step(plus, 1), step(minus, -1)
            grad = {i: d(z, i) for i in axes}
            for i in axes:
                same(minus[i], grad[i], size-m-2*k-1)
            lhs = add(D(z), scale(-1, div(grad)))
            rhs = add(div(plus), scale(-1, div(minus)), v)
            same(lhs, rhs, size-m-2*k-2)


def counting():
    def w(n):
        return Q(fac(n), (n+1)**3)
    for n in range(91):
        lhs = sum(comb(n, i)*w(i)*w(n-i) for i in range(n+1))
        rhs = sum(comb(n+2, i+1)*w(i)*w(n-i) for i in range(n+1))
        require(lhs <= 24*w(n) and rhs <= 64*(n+1)*w(n), "factorial sums", n)
        if n == 0:
            continue
        for b in range(n):
            require(comb(n-1, b)*w(n-b)*fac(b) <= w(n)*(b+1)**3,
                    "earlier divergence")
            require(comb(n, b+1)*w(n-b)*fac(b+1) <= w(n)*n*(b+1)**3,
                    "integrated divergence")

    # Noncommuting words ordered from the leftmost inserted matrix.
    # A tuple ends in the order on the base tensor.
    words = {(0,): 1}
    for l in range(1, 12):
        after = {}
        for old, count in words.items():
            nxt = (0,)+old
            after[nxt] = after.get(nxt, 0)+count
            for j in range(len(old)):
                nxt = old[:j]+(old[j]+1,)+old[j+1:]
                after[nxt] = after.get(nxt, 0)+count
        for w0, c in after.items():
            b = len(w0)-1
            require(sum(w0)+b == l and c*fac(b)*math.prod(map(fac,w0)) <= fac(l),
                    "ordered multiplicities", w0)
        words = after

    for N in (2, 4, 13, 50, 200):
        for r in range(1, N+1):
            for p in (2., 2*N/r):
                for tau in (1e-7, 0.4, .78):
                    h = tau/(128*r)
                    base = sqrt(N/tau)
                    require(sqrt(p/h)/base <= 16.0000001
                            and r*sqrt(p*h)/base < .13
                            and (r+1)*h < .016
                            and (tau/(tau-h/3))**(r/2) <= 1.01, "scales")


def mixture_coefficient():
    # Differential operator in u=1/w, b, z and g=logistic(z).
    # D u=-2u^2, D z=-(z+b)u-(g-1/2)u^2 and D g=g(1-g)D z.
    dz = {(1,0,1,0): -1, (1,1,0,0): -1, (2,0,0,1): -1, (2,0,0,0): Q(1,2)}
    score = {(0,1,0,0): -1, (0,0,1,0): -1, (1,0,0,1): 1, (1,0,0,0): Q(-1,2)}

    def evolve(poly):
        out = {}
        def push(key, v):
            out[key] = out.get(key, 0)+v
        for (u,b,z,g), a in poly.items():
            if u:
                push((u+1,b,z,g), -2*u*a)
            for (i,j,k,m), t in dz.items():
                if z:
                    push((u+i,b+j,z-1+k,g+m), z*a*t)
                if g:
                    push((u+i,b+j,z+k,g+m), g*a*t)
                    push((u+i,b+j,z+k,g+1+m), -g*a*t)
        return {k:v for k,v in out.items() if v}

    # Independent Taylor division for 1/(1+exp(-x)).
    deriv = [Q(1,2)]
    stirling = [1]
    for n in range(1, 14):
        stirling = [0] + [stirling[j-1]+j*(stirling[j] if j < n else 0)
                          for j in range(1, n+1)]
        deriv.append(-sum(comb(n,j)*(-1)**j*deriv[n-j] for j in range(1,n+1))/2)
        score = evolve(score)
        if n < 2:
            continue
        require(max(b for u,b,z,g in score) == n, "mixture degree")
        # Independently check the entire leading polynomial, before
        # specializing w and g. Use expansion of the logistic translate
        # in powers of exp(t)-1 and Stirling numbers of the second kind.
        expected = {}
        for j in range(1, n+1):
            val = (-1)**(n+j-1)*fac(j)*stirling[j]
            for power, coeff in ((j, val), (j+1, -val)):
                key = (n+1, n, 0, power)
                expected[key] = expected.get(key, 0)+coeff
        require({k:v for k,v in score.items() if k[1] == n} == expected,
                "full leading polynomial", n)
        lead = sum(c*Q(1,3)**u*Q(1,2)**g for (u,b,z,g), c in score.items()
                   if b == n and not z)
        require(lead == (-1)**n*deriv[n]/3**(n+1), "logistic derivative", n)
        if n % 2:
            require(abs(deriv[n]) >= fac(n)/math.pi**(n+1), "poles", n)
        leg = [(-1)**(n-j)*comb(n,j)*comb(n+j,j) for j in range(n+1)]
        for k in range(n):
            require(sum(Q(v,j+k+1) for j,v in enumerate(leg)) == 0,
                    "Legendre orthogonality")
        require(sum(Q(u*v,i+j+1) for i,u in enumerate(leg) for j,v in enumerate(leg))
                == Q(1,2*n+1), "Legendre norm")


def stencil_and_marks():
    for k in range(1, 14):
        c = [(-1)**(i-1)*comb(k,i) for i in range(1,k+1)]
        for j in range(k):
            require(sum(a*i**j for i,a in enumerate(c,1)) == int(j == 0),
                    "stencil", k, j)
        require(sum(abs(a) for a in c) == 2**k-1, "norm")
    # Different directions at each radius fail even on the linear-in-r term.
    for k in (2,3,6,9):
        v = [(-1)**(i-1)*comb(k,i)*i for i in range(1,k+1)]
        shared, independent = sum(v)**2, sum(a*a for a in v)
        require(shared == 0 and independent >= 2*k*k,"jitter control")
    for ratio in (.001, .1, .2, .4, 1, 2, 4):
        cut = (1-ratio**2/2)/ratio
        prob = .5*math.erfc(cut/sqrt(2))
        require(prob <= 8*ratio**2, "mark tail")
        for z in (-2., 0., cut-.1, cut+.1):
            ell = ((z+ratio)**2-z*z)/2
            require((ell > 1) == (z > cut), "likelihood boundary")
    # Conditional row probabilities on a finite tree with multiple hits.
    # A large charge after the first mark cannot be billed to a stopped norm.
    first = [Q(0) for _ in range(5)]
    union = Q(0)
    naive = Q(0)
    for tape in product(range(4), repeat=5):
        alive = True
        for j, value in enumerate(tape):
            count = 1 + sum(tape[:j]) % 3
            if alive:
                first[j] += Q(count, 4**6)
            if value < count:
                naive += Q(1, 4**5)
                alive = False
        if not alive:
            union += Q(1, 4**5)
    require(sum(first) == union < naive and 0 < union < 1,
            "conditional first hits", first, union, naive)


def make_grid(m, H, c):
    z, out = 0., []
    while z < 3*m:
        k = math.ceil(m/(1+z/3))
        lag = c*math.log(math.e*k)/(4*k*k)
        out.append((H*math.exp(-z), k))
        require(k*(3+z+.5*math.log(m/k)) >= 3*m-1e-9, "Taylor exponent")
        z -= math.log1p(-lag)
    return [(0.,1), (H*math.exp(-z),1)]+out[::-1]


def measured_prefix(g, index, mesh):
    """Integrate on a subset of an actual prefix including its virtual nodes."""
    t, n = g[index]
    first = g[1][0] / t
    tol = mesh * log(math.e * n) / n**2
    pieces = max(1, ceil(2 * first / tol))
    virtual = [first * (j / pieces) for j in range(pieces)]
    # Choose a subset close to the cosine extrema. This is a feasible rule
    # on these finite grids. The proof uses the optimum over all nodes.
    def nearest(v):
        j = bisect_left(g, (t * v, 0), 1, index)
        k = bisect_left(virtual, v)
        candidates = [g[i][0] / t for i in (j-1, j) if 0 < i < index]
        candidates += [virtual[i] for i in (k-1, k) if 0 <= i < pieces]
        return min(candidates, key=lambda a: abs(a-v))

    x = [0.] if n == 1 else [
        nearest(.5 * (1 - cos(pi*j/(n-1)))) for j in range(n)]
    require(len(set(x)) == n and max(x) < 1, "observations strictly earlier")
    # Solve the shifted Legendre moment system by pivoted elimination.
    basis = [[1.] * n]
    z = [2*u - 1 for u in x]
    if n > 1:
        basis.append(z)
    for j in range(2, n):
        basis.append([((2*j-1)*a*b-(j-1)*c)/j
                      for a, b, c in zip(z, basis[-1], basis[-2])])
    mat = [row + [float(j == 0)] for j, row in enumerate(basis)]
    for j in range(n):
        i = max(range(j, n), key=lambda i: abs(mat[i][j]))
        mat[j], mat[i] = mat[i], mat[j]
        p = mat[j][j]
        require(abs(p) > 1e-10, "singular prefix")
        for i in range(j+1, n):
            r = mat[i][j]/p
            for k in range(j+1, n+1):
                mat[i][k] -= r * mat[j][k]
    w = [0.] * n
    for j in reversed(range(n)):
        w[j] = (mat[j][-1] - fsum(mat[j][i]*w[i]
                for i in range(j+1, n))) / mat[j][j]
    # Test in a different basis. Check both ends of the interval.
    for power in range(n):
        for samples in (x, [1-u for u in x]):
            near(fsum(a*u**power for a, u in zip(w, samples)),
                 1/(1+power), 2e-11)
    require(fsum(map(abs, w)) < 3, "prefix variation")
    return fsum(map(abs, w))



def grid_check():
    # All lengths are normalized by the *current* prefix length. The
    # virtual subintervals are explicitly included even at the first prefix.
    top = 0.
    for m in (1, 3, 5, 10, 32, 64, 128):
        H = 2/math.ceil(7*sqrt(m))
        c = .28
        g = make_grid(m, H, c)
        least = g[1][0]
        max_gap = 0.
        for idx, (t, k) in enumerate(g[1:], 1):
            delta = c*(1+log(k))/(k*k)
            count = max(1, ceil(2*(least/t)/delta))
            virtual = [(j/count)*(least/t) for j in range(count+1)]
            first_gap = max(y-x for x, y in zip(virtual, virtual[1:]))
            require(virtual[-2] < least/t and first_gap/delta <= .5+1e-12,
                    "virtual subinterval", m, idx)
            if idx > 1:
                max_gap = max(max_gap, t-g[idx-1][0])
            ratio = max(first_gap, max_gap/t)/delta
            require(ratio <= 1+1e-12, "relative lag", m, idx, ratio)
            top = max(top, ratio)
        require(least <= H*exp(-3*m) and len(g) < 150*m*m/log(math.e*m),
                "grid count")
        # Count the computed, cached real rows, excluding the terminal mean.
        calls = (len(g)-1)*4*ceil(7*sqrt(m))*m
        require(calls <= 4800*m**3.5/log(math.e*m), "computed call count")
    sizes = []
    for m in (5, 12, 28, 56):
        g = make_grid(m, 1., .3)
        picks = {1, 2} | {1+round(j*(len(g)-2)/48) for j in range(49)}
        for index in sorted(picks):
            sizes.append(measured_prefix(g, index, .3))
    print("sampled %d graded prefixes, maximum variation %.7g" % (len(sizes), max(sizes)))
    print("maximum relative gap including virtual cells %.6g" % top)


def finite_rule(x, k):
    # An explicit feasible interpolatory rule at low degrees.
    # The asymptotic existence proof uses an l1 minimizer instead.
    ids = [0] if k == 1 else [
        min(range(len(x)), key=lambda j: abs(x[j]-i/(k-1))) for i in range(k)]
    require(len(set(ids)) == k, "degree")
    weights = []
    for j in ids:
        p = [1.]
        for r in ids:
            if r != j:
                p = [(a-x[r]*b)/(x[j]-x[r]) for a,b in zip([0.]+p,p+[0.])]
        weights.append(fsum(v/(i+1) for i,v in enumerate(p)))
    for a in range(k):
        heat_near(fsum(w*x[j]**a for j,w in zip(ids,weights)), 1/(a+1), 1e-11)
    require(sum(map(abs,weights)) < 3., "finite rule variation")
    return list(zip(ids,weights))


def flow_step():
    gen = random.Random(HEAT_SEED+2)
    h, m = .075, 5
    H = 2*h
    g = make_grid(m, H, .4)
    rules = [[]]
    for j,(t,k) in enumerate(g[1:],1):
        # Put virtual nodes strictly below the first actual positive row.
        delta = .4*math.log(math.e*k)/k**2
        pieces = max(1, math.ceil(2*g[1][0]/(t*delta)))
        virt = [g[1][0]*i/pieces for i in range(pieces)]
        xs = [s/t for s in virt]+[s/t for s,_ in g[1:j]]
        require(max(xs) < 1 and max(b-a for a,b in zip(xs,xs[1:]+[1.])) <= delta+1e-12,
                "strict prefix")
        w = finite_rule(xs,k)
        rules.append([(max(0,i-pieces+1), t*weight) for i,weight in w])
    for b in (0., .9, 2.):
        q = 1/(1+math.exp(b))
        def cdf(t, y):
            return .5*((1-q)*math.erfc(-y/sqrt(2+4*t))
                       +q*math.erfc((1-y)/sqrt(2+4*t)))
        for x in (-1.2, 0., 1., 3., .5+4*b):
            direction = [gen.gauss(0,1) for _ in g]
            def run(eps):
                data = []
                for j,(u,_) in enumerate(g):
                    y = x+fsum(weight*data[i] for i,weight in rules[j])
                    if j == len(g)-1:
                        return y
                    vals = []
                    for i,w in enumerate((4,-6,4,-1), 1):
                        r = i*.001
                        t = 1.5-u+r*r/2
                        v = 1+2*t
                        p = y+r*direction[j]
                        sig = 1/(1+math.exp(b-(p-.5)/v))
                        err = math.copysign(eps,math.sin(1e5*p))/sqrt(2*t)
                        vals.append(w*((sig-p)/v+err))
                    data.append(fsum(vals))
                raise ArithmeticError("no endpoint")
            y = run(0.)
            heat_near(cdf(1.5-H,y), cdf(1.5,x), 2e-8)
            require(abs(run(1e-7)-y) < 40*H*1e-7, "Borel example")
        if b == .9:
            # Freeze a row tape and integrate the *last* independent normal.
            # This checks output CDFs at selected thresholds, not TV.
            direction = [gen.gauss(0, 1) for _ in g]
            thresholds = (-3., -1., 0., .5, 2., 4.)
            for panels in (400, 800):
                width = 41./panels
                for eps in (0., 1e-7):
                    totals = [0.]*len(thresholds)
                    for idx in range(panels+1):
                        x = -20.+idx*width
                        mean = run(eps)
                        p = ((1-q)*exp(-x*x/8)+q*exp(-(x-1)**2/8))/sqrt(8*pi)
                        w = 1 if idx in (0, panels) else (4 if idx % 2 else 2)
                        for j, t in enumerate(thresholds):
                            totals[j] += w*p*.5*erfc((mean-t)/sqrt(4*h))
                    gap = max(abs(y*width/3-cdf(1.5-h,t))
                              for t,y in zip(thresholds, totals))
                    require(gap < (1e-7 if eps else 1e-9),
                            "integrated last kick", eps, panels, gap)
                    print("fixed-tape last kick, panels %d, error %.0e, CDF gap %.3g"
                          % (panels, eps, gap))


def reflection():
    # An adaptive scalar example with a common denominator.
    eig = [Q(i,4) for i in range(4,16)]
    starts = [[Q((-1)**(i+j)*(i+j+1),i+1) for i in range(len(eig))] for j in range(5)]
    vals = [Q(0)]*len(eig)
    poles, coeff = [], []
    for j in range(4):
        v = 1+abs(vals[j])
        poles.append(v)
        vals = [-(y+x)/(v+t) for y,x,t in zip(vals,starts[j],eig)]
        coeff = [-p for p in coeff]+[-1]
    for i,x in enumerate(eig):
        def q(t):
            return math.prod(t+v for v in poles)
        def numer(t):
            return [c*math.prod(t+v for v in poles[:j]) for j,c in enumerate(coeff)]
        def U(t):
            return sum(v*v for v in numer(t))-t*q(t)**2
        require(vals[i]*q(x) == sum(z*g[i] for z,g in zip(numer(x),starts)),
                "adaptive denominator")
        require(U(-x) >= x*q(-x)**2, "reflection inequality")
    for h in (1., .2, .03125):
        for z in (1., 1.0000001, math.exp(.5*h), 2.5+1.e-6j, -.9j, -2.):
            grid = [j*h for j in range(-100,101)]
            del grid[min(range(len(grid)), key=lambda j: abs(grid[j]-math.log(abs(z))))]
            total = 0.
            for s in grid:
                x = math.exp(s)
                gap = abs(s-math.log(abs(z)))
                u = math.exp(-gap)
                cost = abs(math.log(abs((x+z)/(x-z))))
                require(gap >= h/2-1e-12 and cost <= math.log((1+u)/(1-u))+1e-10,
                        "deleted root")
                total += h*cost
            require(total < 16, "root budget")


def scalar_path():
    def f(x):
        return .5*math.tanh(x*.5)
    def solve(l, b, zeta, r, n=128):
        u = l
        h = r/n
        for j in range(n):
            s = j*h
            k1 = zeta*f(s*u-b)
            k2 = zeta*f((s+h/2)*(u+h*k1/2)-b)
            k3 = zeta*f((s+h/2)*(u+h*k2/2)-b)
            k4 = zeta*f((s+h)*(u+h*k3)-b)
            u += h*(k1+2*k2+2*k3+k4)/6
        return u, -u+zeta*r*f(r*u-b)

    # Verify the mixture CDF, physical score normalization and derivative
    # extraction independently at moderate parameters.
    for l,b in ((-1.,.3),(.0,-.8),(.7,1.),(2.,.1)):
        for s,t in [(1.,.2),(4.,3.),(64.,.01)]:
            a = .8
            r = 1/sqrt(1+2*t/s)
            u,v = solve(l,b,a*a,r)
            pos = sqrt(s)*(u/r-a*a*f(-b))/a
            prior = .5+f(-b)
            cdf, density, deriv = 0., 0., 0.
            for p,sgn in ((prior,1),(1-prior,-1)):
                mu = sqrt(s)*a*(sgn/2-f(-b))
                dev = pos-mu
                rho = p*math.exp(-dev**2/(2*(s+2*t)))
                cdf += p*.5*math.erfc(-dev/sqrt(2*(s+2*t)))
                density += rho
                deriv -= rho*dev/(s+2*t)
            heat_near(cdf,.5*math.erfc(-l/a/sqrt(2)),1e-9)
            heat_near(sqrt(2*t)*deriv/density,sqrt(1-r*r)*v/a,1e-9)
            # An antiderivative of f(l*s-b) in s.
            avg = ((math.log(math.cosh((l*r-b)/2))-math.log(math.cosh(b/2)))/l
                   if l else r*f(-b))
            step = 1e-4
            up,vp = solve(l,b,step,r)
            um,vm = solve(l,b,-step,r)
            heat_near((up-um)/(2*step),avg,1e-8)
            heat_near((vp-vm)/(2*step),r*f(l*r-b)-avg,1e-8)

    # Differentiate at zero using only observations at zeta in [rho,2*rho].
    for m in range(1,11):
        nodes = [Q(m+j,100*m) for j in range(m+1)]
        coefs = []
        for j,x in enumerate(nodes):
            base = math.prod(-y/(x-y) for k,y in enumerate(nodes) if j != k)
            coefs.append(-base*sum(1/y for k,y in enumerate(nodes) if j != k))
        for order in range(m+1):
            require(sum(c*y**order for c,y in zip(coefs,nodes)) == int(order == 1),
                    "extrapolated derivative polynomial")
        require(sum(map(abs,coefs)) <= 100*(6*math.e)**m, "extrapolation cost")


def contour_test():
    import cmath
    # The strip identity. Use a Gaussian times the tanh product for an
    # independent check of the strip width, sign and Fourier multiplier.
    lam = 6.
    width = math.pi/lam
    points = [.03, .198, .57, .57, .94]
    def psi(z):
        return cmath.exp(-13*(z-.5)**2)*math.prod(
            cmath.tanh(lam*(z-r)/8)**2 for r in points)
    n = 1400
    a,b = -4.,5.
    dt = (b-a)/n
    pairs = []
    for j in range(n):
        t = a+(j+.5)*dt
        side = psi(t+width*1j)
        pairs.append((t, dt*lam*side.imag/math.pi))
        for r in points:
            require(abs(cmath.tanh(lam*(t+width*1j-r)/8)) <= 1+1e-13, "strip")
    for s in points+[0.,.1,.35,.77,1.]:
        val = fsum(v/(1+math.exp(lam*(t-s))) for t,v in pairs)
        heat_near(val,psi(s).real,2e-13)
    require(psi(.77).real > 1e-9, "nonzero reconstructed value")

    # Compute H and the integral of h_0 by nested quadrature, including
    # at a repeated node and with signed weights. Rescale for visibility.
    def simp(fun, start, end, count):
        h = (end-start)/count
        return h/3*(fun(start)+fun(end)+fsum(
            (4 if j % 2 else 2)*fun(start+j*h) for j in range(1,count)))
    scale = 1e6
    def H(x):
        return simp(lambda y: scale*psi(y).real,0,x,96)
    def h0(x):
        return H(x)+scale*x*psi(x).real
    require(H(1.) > .001, "nonempty test")
    total = simp(h0,0.,1.,128)-h0(0.)
    for x,weight in zip(points,[-2.,.7,11.,-9.,-.3]):
        z = x*h0(x)-simp(h0,0.,x,128)
        heat_near(z,0.,2e-6)
        total -= weight*z
    heat_near(total,H(1.),3e-6)
    # Each fixed positive level is local at boundedly many scales.
    for j in range(-150,401):
        t = 2**(j/7)
        active = [S for S in (2**k for k in range(70))
                  if .25 <= 1/sqrt(1+2*t/S) <= .75]
        require(len(active) <= 6, "locality", j, active)


def carried_slots():
    # One factor has all exterior slots on its input side. B also has a
    # free input. The actual flattening has an identity on the carried slot.
    rng = random.Random(HEAT_SEED+4)
    for i, j, k, n in [(2,3,4,5),(3,4,2,6),(6,2,3,4)]:
        a = [[rng.gauss(0.,1.) for x in range(i)] for s in range(k)]
        b = {(y,z,s):rng.gauss(0.,1.) for y in range(j)
             for z in range(n) for s in range(k)}
        c = [[sum(a[s][x]*b[y,z,s] for s in range(k))
              for x in range(i) for y in range(j)] for z in range(n)]
        lifted = [[a[s][x]*int(y == u) for x in range(i) for y in range(j)]
                  for s in range(k) for u in range(j)]
        t = [[b[u,z,s] for s in range(k) for u in range(j)] for z in range(n)]
        for row,ref in zip(mul(t,lifted),c):
            for x,y in zip(row,ref):
                heat_near(x,y)
        vals = sv_sq(a)
        lifted_vals = sv_sq(lifted)
        heat_near(vals[0], lifted_vals[0])
        heat_near(sum(lifted_vals),j*sum(vals))
        require(sum(lifted_vals) > sum(vals), "no finite-p isometry")
        parts = [sv_sq(flatten(b,(j,n,k),r)) for r in range(3)]
        sv = sv_sq(c)
        rhs = 0.
        for r in range(len(sv)):
            if r < len(vals):
                rhs += vals[r]*max([s[r] if r < len(s) else 0. for s in parts])
            require(sum(sv[:r+1]) <= 64*rhs+1e-10, "mixed split")


def eliminated_rows():
    # Recompute the retained-row recursion in two ways, on signed scalar combinations. The
    # fallback is a Gaussian score with zero residual and full propagation.
    t = [6.,2.,1.25,.3,0.]
    p = [1.2,-.1,.3,-.2,.65]
    coeff = [[],[-.9],[.5,.12],[-.4,-.6,.8],[1.,-1.1,.3,.7]]
    def f(arg):
        return .5*math.tanh(.5*arg)
    for S in (1.,2.,16.,128.):
        w = [sqrt(S+2*u) for u in t]
        r = [sqrt(S)/y for y in w]
        v = [sqrt(2*u*S)/(S+2*u) for u in t]
        for keep in ([0,1,2,3],[0,2,3],[1,2],[0,3],[]):
            rows = list(range(5))
            A,B = {},{}
            for j in rows:
                A[j] = p[j]/w[j]
                B[j] = [0.]*5
                for i in rows:
                    if i >= j:
                        break
                    mult = coeff[j][i]/w[j]
                    fact = -mult*sqrt(2*t[i])/w[i]
                    A[j] += fact*A[i]
                    B[j][i] += mult
                    for s in range(i):
                        B[j][s] += fact*B[i][s]
            for a,b,z in [(1.1,1.4,3.),(.15,-2.,-1.),(.5,0.,0.)]:
                replies, hh = {}, {}
                for j in rows:
                    x = p[j]*z+sum(coeff[j][i]*value for i,value in replies.items())
                    # Compute the physical mixture score by Bayes' rule.
                    num = den = 0.
                    for prob,pm in ((.5+f(-b),1),(.5-f(-b),-1)):
                        mu = sqrt(S)*a*(pm/2-f(-b))
                        wt = prob*math.exp(-.5*((x-mu)/w[j])**2)
                        num += wt*(mu-x)/w[j]**2
                        den += wt
                    actual = sqrt(2*t[j])*num/den
                    fallback = -sqrt(2*t[j])*x/w[j]**2
                    require(abs(actual-fallback) <= .5*a+1e-12, "fallback bound")
                    replies[j] = actual if j in keep else fallback
                    h = A[j]*z+sum(B[j][i]*a*v[i]*(
                        f(a*r[i]*hi+a*a*r[i]**2*f(-b)-b)-f(-b))
                        for i,hi in hh.items() if i in keep)
                    heat_near(x/w[j],h)
                    hh[j] = h
    # Fixed level over a much longer list of dyadic scales.
    for t0 in (1.e-18, .5, 1., 33., 2.e18):
        wsum = sum(sqrt(2*t0/S)/(1+2*t0/S) for S in
                   (2.**j for j in range(-120,120)))
        require(wsum < 2/(1-1/sqrt(2)), "dyadic summation")
    # Directly propagate a unit impulse in the scalar step example.
    schedule = [2.**j for j in range(8,-5,-1)]+[0.]
    for S in (1.,2.,16.,128.):
        for i,t0 in enumerate(schedule[:-1]):
            step = t0-schedule[i+1]
            current = 2*step/sqrt(2*t0)
            for j in range(i+1,len(schedule)):
                t1 = schedule[j]
                expected = 2*step/sqrt(2*t0)*sqrt(S+2*t1)/(S+2*schedule[i+1])
                heat_near(current/sqrt(S+2*t1),expected)
                require(abs(expected) <= 2*step/t0, "bounded sum example")
                if j+1 < len(schedule):
                    current -= 2*(t1-schedule[j+1])*current/(S+2*t1)
    # Both orientations, the zero, and the signed local counts in the signed evaluation formula.
    lam = 8.
    nodes = [.42,-.3,.19,.19,-.94,.77]
    for sign in (-1,1):
        def fun(x):
            return math.exp(-15*(x-sign/2)**2)*math.tanh(lam*x/8)**2*math.prod(
                math.tanh(lam*(x-u)/8)**2 for u in nodes)
        for x in nodes+[0.]:
            heat_near(fun(x),0.)
        require(fsum(fun(sign*i/512) for i in range(513)) > 1e-10, "signed test")


def root_tests():
    # For a root at log-radius a, log |(-x-z)/(x-z)| <= log coth(|log x-a|/2).
    rng = random.Random(SPECTRAL_SEED)
    peak = 0
    for step in [1 / 300, 1 / 30, 0.125, 1, 3, 12]:
        n = 1 + int(32 / step)
        for a in [
            -20,
            -step,
            0,
            step / 2,
            step * (1 - 1e-12),
            13 * step,
            17.5,
            32,
            35,
        ] + [rng.uniform(-1, 33) for _ in range(14)]:
            for angle in [0, 1e-13, 0.5, math.pi, 2.81]:
                omit = min(range(n), key=lambda i: abs(i * step - a))
                v = 0
                for i in range(n):
                    if i == omit:
                        continue
                    u = abs(i * step - a)
                    require(u >= 0.499999 * step, "excluded point")
                    r = cmath.rect(math.exp(-u), angle)
                    b = math.log1p(2 / math.expm1(u))
                    c = math.log(abs((1 + r) / (1 - r)))
                    require(-b - 1e-9 <= c <= b + 1e-9, "triangle bound")
                    v += max(0, c) * step
                require(v < 16, "discrete root cost", v)
                peak = max(peak, v)
    print(
        "log grid, near-poles, endpoints and complex roots: max cost %.9f < 16" % peak
    )


def poly_eval(p, x):
    y = 0
    for c in p[::-1]:
        y = y * x + c
    return y


def rational_tests():
    # Rational polynomial P = sum R_i^2 - x Q^2, including Q(-x)=0.
    rng = random.Random(SPECTRAL_SEED + 1)
    for deg in range(9):
        for rep in range(26):
            poles = [F(rng.randrange(1, 6), rng.randrange(1, 6)) for _ in range(deg)]
            R = [
                [rng.randrange(-10, 11) for _ in range(deg + 1)] for _ in range(deg + 1)
            ]

            def N(x):
                return sum(poly_eval(r, x) ** 2 for r in R)

            def Q(x):
                return math.prod(x + a for a in poles)

            for x in [F(1), F(1, 64), F(17, 13), F(7), *poles]:
                h, k = N(x) - x * Q(x) ** 2, N(-x) + x * Q(-x) ** 2
                require(k >= 0 and Q(x) ** 2 >= Q(-x) ** 2, "positivity")
                # Cross multiplication instead of division through a root.
                require(
                    abs(h) * Q(-x) ** 2
                    <= abs(N(x) / (x * Q(x) ** 2) - 1) * k * Q(x) ** 2,
                    "root comparison",
                )
    print("rational sum of squares and reflected denominator: exact fractions passed")


def graded_tests():
    # For T_k = d^k log q, weight k!/(k+1)^3.
    # D T_k = div T_(k+1) + sum_{a=1}^{k-1} choose(k,a) T_(a+1) * T_(k-a+1).
    peak = F(0)
    for k in list(range(1, 141)) + [500, 2000]:
        r = sum(
            (
                F((k + 1) ** 3 * (a + 1) * (k - a + 1), (a + 2) ** 3 * (k - a + 2) ** 3)
                for a in range(1, k)
            ),
            F(0),
        )
        peak = max(peak, r / k)
        for i in range(1, k // 2 + 1):
            require(
                (k + 1) ** 3 * (i + 1) * (k - i + 1)
                <= 8 * k * (i + 2) * (k - i + 2) ** 3,
                "half sum bound",
            )
        require(r <= 16 * k, "split charge", k, r)
        require(F((k + 1) ** 4, (k + 2) ** 3) <= k + 1, "growth")
    print("graded heat tensor split cost per slot: max %.6f < 16" % peak)


def rotations():
    # t=1, a=3/5, b=4/5. Check a rational four-probe orbit including means.
    rng = random.Random(SPECTRAL_SEED + 2)
    a, b = F(3, 5), F(4, 5)
    for v in [F(1), F(5, 4), F(3), F(10**12)]:
        c = (v - 1) / (v + 1)
        for m in [F(-7), F(0), F(12, 5)]:
            x0 = F(rng.randrange(-8, 9), 5)
            g0 = F(rng.randrange(-12, 15), 7)
            states = [(x0, g0), (x0, -g0)]
            tprev, tn = 1, c
            for j in range(1, 23):
                ys = []
                for x, g in states:
                    z = rng.randrange(-50, 50)
                    # S = -(x-m)/(v+1) and D = -g/(v+1)
                    s = [
                        (i, -(x + i * a * g + h * b * z - m) / (v + 1))
                        for i, h in product((-1, 1), repeat=2)
                    ]
                    S = sum(u for _, u in s) / 4
                    D = sum(i * u for i, u in s) / (4 * a)
                    y = x + 2 * (g + S + D)
                    h = g + 2 * (S + D)
                    require(
                        (y - m) ** 2 + v * h * h == (x - m) ** 2 + v * g * g,
                        "weighted isometry",
                    )
                    ys.append((y, h))
                states = ys
                require((ys[0][0] + ys[1][0]) / 2 == m + tn * (x0 - m), "cosine orbit")
                tprev, tn = tn, 2 * c * tn - tprev
    for k in [0, 1, 2, 5, 13, 97, 2000]:
        for i in range(301):
            v = 10 ** (i / 10)
            th = 2 * math.atan(1 / math.sqrt(v))
            require(
                abs(math.sqrt(v) * math.sin(k * th)) <= 2 * k + 1e-9,
                "unscaled propagation",
            )
    print(
        "Gaussian score probes, all signs, affine rotation, unscaled propagation passed"
    )


def approx_data(m):
    # P(y) = sum_{k=0}^m B_{m,k}(y) b_k. f = sqrt(1-h*y/(1-y)).
    h = 0.375
    # f(y)=1-sum_{j>=1} a_j y^j. Use (1-f)^2= -h*y/(1-y) + 2(1-f).
    a = [0.0]
    for j in range(1, m // 16 + 1):
        a.append(0.5 * (h + math.fsum(a[i] * a[j - i] for i in range(1, j))))

    def cut(y):
        # regularized beta(6,6) tail
        u = min(1.0, max(0.0, (y - 0.6) / 0.1))
        return sum(math.comb(11, i) * u**i * (1 - u) ** (11 - i) for i in range(6))

    b = []
    for k in range(m + 1):
        if k / m >= 0.7:
            b.append(0.0)
            continue
        v, z = 1.0, 1.0
        for j in range(1, min(k, len(a) - 1) + 1):
            z *= (k - j + 1) / (m - j + 1)
            v -= a[j] * z
        b.append(cut(k / m) * v)
    return b


def bern(b, y):
    m = len(b) - 1
    if y == 0:
        return b[0]
    if y == 1:
        return b[m]
    terms = []
    for k, v in enumerate(b):
        if v:
            t = math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
            terms.append(v * math.exp(t + k * math.log(y) + (m - k) * math.log1p(-y)))
    return math.fsum(terms)


def filter_tests():
    # A Bernstein polynomial is bounded by the extreme control values.
    # For each derivative test all controls, including both transition ends.
    ceilings = (20., 750., 7.0e4, 6.0e6, 7.0e8)
    profiles = []
    for m in [1, 2, 9, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        b = approx_data(m)
        require(b[0] == 1 and all(-1e-13 <= u <= 1 + 1e-13 for u in b), "Bernstein range")
        b1 = b[:]
        peaks = []
        for j, bound in enumerate(ceilings):
            b1 = [(m-j)*(v-u) for u, v in zip(b1, b1[1:])]
            peak = max(map(abs, b1), default=0.)
            require(peak <= bound, "derivative control", j+1, peak, m)
            peaks.append(peak)
        if m >= 256:
            profiles.append(peaks)
        err = 0
        for y in [0.0, 0.000001, 0.2, 0.45, 0.4999, 0.5]:
            f = math.sqrt(1 - 0.375 * y / (1 - y))
            residual = abs(bern(b, y) - f)
            err = max(err, residual)
            if y:
                envelope = 0.7**(m//16+1) + 2*exp(-2*m*(.1-1/32)**2)
                require(residual <= sqrt(22*y*envelope) + 3e-11,
                        "weighted filter error", m, y, residual)
        # y<=1/2, j<=m/16. Conditional binomial cutoff >=0.6m.
        require(
            err
            <= 0.7 ** (m // 16 + 1)
            + 2 * math.exp(-2 * m * (0.6 - 0.5 - 1 / 32) ** 2)
            + 3e-11,
            "filter",
            m,
            err,
        )
        if m in (64, 256, 1024, 2048):
            print("filter m=%4d max sampled error %.4g" % (m, err))
        if m <= 256:
            vals = [bern(b, math.sin(math.pi * k / (2 * m)) ** 2) for k in range(m + 1)]
            coeff = [
                (1 if j in (0, m) else 2)
                * math.fsum(
                    (0.5 if k in (0, m) else 1) * v * math.cos(math.pi * j * k / m)
                    for k, v in enumerate(vals)
                )
                / m
                for j in range(m + 1)
            ]
            near(sum(coeff), 1, 1e-10)
            for th in [0.001, 0.23, 1.0, math.pi / 2, 2.2, math.pi]:
                near(
                    sum(c * math.cos(j * th) for j, c in enumerate(coeff)),
                    bern(b, math.sin(th / 2) ** 2),
                    1e-10,
                )
            require(
                sum(abs(c) * (1 + j) ** 2 for j, c in enumerate(coeff)) < 1e4,
                "weighted coeff",
            )
    require(len(profiles) == 4, "missing derivative grid")
    for j, seq in enumerate(zip(*profiles), 1):
        require(min(seq) > 0 and max(seq)/min(seq) < 1.25,
                "large-degree derivative variation", j, seq)
    print("Bernstein derivative envelopes, weighted errors and cosine filter passed")


def capped(z, u, L):
    return [min(z / 2**j, u) for j in range(1, L + 1)]


def books():
    rng = random.Random(SPECTRAL_SEED + 3)
    for L in [1, 3, 9, 24, 80]:
        for j in [-20, 1, 2, 8, 24, 80, 105]:
            for r in [F(1), F(1001, 1000), F(999, 1000), F(7, 4)]:
                u = F(7, 11)
                z = u * F(2) ** j * r
                w = capped(z, u, L)
                cost = sum(2**k * c * c / z for k, c in enumerate(w, 1))
                freq = sum(F(2**k, z) for k in range(1, L + 1) if z > 2**k * u)
                require(
                    cost <= 4 * u and freq <= 2 / u, "geometric cap", L, j, cost, freq
                )
                # piecewise derivative in log likelihood
                der = sum(
                    min(F(1), u * 2**k / z) for k in range(1, L + 1) if u * 2**k <= z
                )
                require(der <= 2, "bias slope")
    # Finite product of two tiny books at a fixed observation. Test the
    # change of measure exactly, including cross terms in the truncated mean.
    for p in [F(1, 7), F(1, 2), F(5, 6)]:
        for u in [F(1, 5), F(1), F(4)]:
            z = [2 * (1 - p), 2 * p]
            b = [-2 * p, 2 * (1 - p)]
            mu = var = F(0)
            for j in [1, 2]:
                n = 2**j
                terms = [min(x / n, u) * s for x, s in zip(z, b)]
                mu += n * sum(terms) / 2
                var += n * ((terms[1] - terms[0]) / 2) ** 2
            total = freq = F(0)
            for w in product([0, 1], repeat=6):
                ns = [2, 2, 4, 4, 4, 4]
                r = [z[i] / n for i, n in zip(w, ns)]
                h = F(1, 2) + sum(min(x, u) for x in r) / 4
                v = sum(min(x, u) * b[i] for x, i in zip(r, w))
                total += v * v / 64
                freq += int(max(r) > u) * F(1, 64)
                require(abs(v / 4) <= 2 * h, "bounded capped ratio")
            require(total == var + mu**2 and freq <= 2 / u, "planted experiment")
            require(
                var <= 4 * u * sum(s * s * x / 2 for s, x in zip(b, z)),
                "planted variance",
            )
            near(
                float(mu),
                float(
                    sum(
                        x * s / 2 * sum(min(1, u * 2**j / x) for j in [1, 2])
                        for x, s in zip(z, b)
                    )
                ),
            )
    for _ in range(3000):
        r, q, w = [10 ** rng.uniform(-8, 8) for _ in range(3)]
        a, b, c = [rng.uniform(-1, 1) for _ in range(3)]
        base = (r * a + q * b) ** 2 / (r + q)
        add = (r * a + q * b + w * c) ** 2 / (r + q + w)
        require(abs(add - base) <= 3 * w + 1e-7, "integral sensitivity")
    print(
        "planted books: dyadic caps, exact tiny enumeration, tilt, variance, replacement passed"
    )


def cube():
    rng = random.Random(SPECTRAL_SEED + 4)
    # Full cube convolution bounds from the interval of length min(tau,1) at x.
    for tau in [1e-4, 0.02, 0.2, 1.0, 4.0, 100.0]:
        for x in [-1.0, -0.7, 0.0, 0.75, 1.0]:
            for z in [-4.0, -1.2, 0.0, 0.75, 4.0]:
                y = x + tau * z
                p = (
                    math.erf((1 - y) / tau / math.sqrt(2))
                    - math.erf((-1 - y) / tau / math.sqrt(2))
                ) / 4.0
                ratio = math.exp(-z * z / 2) / (tau * math.sqrt(2 * math.pi) * p)
                l = math.log(ratio) - max(0, -math.log(tau))
                require(
                    -z * z / 2 - 0.5 * math.log(math.pi / 2) - 1e-7
                    <= l
                    <= math.log(2) + abs(z) + 0.5 + 1e-7,
                    "scalar information",
                    l,
                    z,
                )
    # conditional variance bound for standard normal truncated to an interval,
    # including boundary and tail windows; positive quadrature to avoid cancellation.
    for _ in range(100):
        a = rng.uniform(-14, 14)
        b = a + 10 ** rng.uniform(-3, 1)
        xs = [a + (b - a) * (k + 0.5) / 2000 for k in range(2000)]
        ws = [math.exp(-x * x / 2) for x in xs]
        mu = sum(x * w for x, w in zip(xs, ws)) / sum(ws)
        require(
            sum(w * (x - mu) ** 2 for x, w in zip(xs, ws)) <= (1 + 1e-7) * sum(ws),
            "truncated variance",
        )
    print("continuous cube noise, information envelope and posterior variance passed")


def splice_and_risk():
    # N_j=2^(m+j); m=floor(d*(1+log(1/(64*gamma)))/100).
    for d in [1000, 4096, 100000, 10**7]:
        for g in [1 / 64, 1 / d]:
            m = int(d * math.log(1 / (64 * g) * math.e) / 100)
            logn = (2 * m + 1) * math.log(2)
            require(
                logn + d * math.log(4 * math.sqrt(2 * math.pi * math.e) * g / 2)
                < -0.5 * d,
                "blind clean event",
            )
            require(
                2 * logn + d * math.log(8 * math.sqrt(2 * math.pi * math.e) * g / 2)
                < -0.5 * d,
                "separated words",
            )
            require(
                2 * logn + d * math.log(16 * math.sqrt(2 * math.pi * math.e) * g / 2)
                < -0.5 * d,
                "disjoint support radius",
            )
            require(
                logn + d * math.log(8 * math.sqrt(2 * math.pi * math.e) * g / 2)
                < -0.5 * d,
                "background loss",
            )
            require(d * (0.5 * math.log(2) - 4) < -3 * d, "chi-square core")

    # Exact choice of smooth cutoff as a function of t=r^2/(gamma^2 d).
    # Evaluate the analytic derivatives stably, including nearly flat ends.
    def jet(t):
        if t <= 16:
            return 1.0, 0.0, 0.0
        if t >= 64:
            return 0.0, 0.0, 0.0
        l, r = 1 / (t - 16), 1 / (64 - t)
        a = r - l
        u = math.exp(-abs(a))
        c = (u if a > 0 else 1) / (1 + u)
        b = u / (1 + u) ** 2
        return (
            c,
            -b * (l * l + r * r),
            b * ((1 - 2 * c) * (l * l + r * r) ** 2 - 2 * (r**3 - l**3)),
        )

    require(jet(16) == (1.0, 0.0, 0.0) and jet(64) == (0.0, 0.0, 0.0), "smooth endpoints")
    for t in (
        [16 + 48 * i / 8000 for i in range(8001)]
        + [16 + 2 ** (-k) for k in range(1, 40)]
        + [64 - 2 ** (-k) for k in range(1, 40)]
    ):
        u, v, w = jet(t)
        require(0 <= u <= 1 and -1 <= v <= 0 and abs(w) < 5, "flat cutoff", t, u, v, w)
        if 16.02 < t < 63.98:
            h = 1e-5
            fwd, bwd = jet(t + h), jet(t - h)
            near(v, (fwd[0] - bwd[0]) / (2 * h), 1e-7)
            near(w, (fwd[1] - bwd[1]) / (2 * h), 1e-6)
        for d in [1, 16, 2**20]:
            g = 1 / 64
            R = math.sqrt(d * t) * g
            grad = v * 2 * R / (g * g * d)
            hes = w * (2 * R / (g * g * d)) ** 2 + v * 2 / (g * g * d)
            near(grad * math.sqrt(d) * g, 2 * math.sqrt(t) * v)
            near(hes * d * g**2, 4 * t * w + 2 * v)
    # Upper majorant, and radial drift away from changed balls.
    for a in [1e-24, 1e-3, 1.0, 1e24]:
        for b in [1e-24, 1.0, 1e24]:
            for w in [0.0, 0.2, 0.7, 1.0]:
                require(a**w * b ** (1 - w) <= (a + b) * (1 + 1e-13), "density majorant")
    for k in range(101):
        x = F(k, 10)
        require(x * x - x >= (x * x - 1) / 2, "radial bound")
    # Binary observation channels with different priors. Exact orthogonality
    # and stability checks. The Gaussian transfer is proved analytically.
    for p in [F(1, 2), F(1, 2000), F(999, 1000)]:
        q = p + F(1, 10000)

        def risk(r):
            base = opt = ex = 0
            for y in [0, 1]:
                a, b = (1 - r) * [F(4, 5), F(1, 5)][y], r * [F(1, 5), F(4, 5)][y]
                h = b / (a + b)
                f = F(2 * y + 1, 4)
                base += a * f**2 + b * (1 - f) ** 2
                opt += a * h**2 + b * (1 - h) ** 2
                ex += (a + b) * (h - f) ** 2
            require(base - opt == ex, "conditional projection")
            return ex

        require(abs(risk(p) - risk(q)) <= 2 * abs(p - q), "transfer")
    print("packing, splice mass, cutoff scales and conditional-risk checks passed")


def derivative_tests():
    # Bivariate truncated Taylor jets in time and space. The initial heat
    # density has arbitrary rational derivatives, time from q_t=q_xx.
    size = 18

    def make(f):
        return {
            (a, b): f(a, b)
            for a in range(size // 2 + 1)
            for b in range(size - 2 * a + 1)
        }

    def plus(p, q, c=1):
        return {k: v + c * q.get(k, 0) for k, v in p.items()}

    def times(p, q):
        return make(
            lambda a, b: sum(
                p[i, j] * q[a - i, b - j] for i in range(a + 1) for j in range(b + 1)
            )
        )

    def dx(p):
        return make(lambda a, b: p.get((a, b + 1), 0) * (b + 1))

    def dt(p):
        return make(lambda a, b: p.get((a + 1, b), 0) * (a + 1))

    def inv(p):
        q = {}
        for a, b in p:
            q[a, b] = (
                int(a + b == 0)
                - sum(
                    p[i, j] * q[a - i, b - j]
                    for i in range(a + 1)
                    for j in range(b + 1)
                    if i + j
                )
            ) / p[0, 0]
        return q

    rng = random.Random(SPECTRAL_SEED + 5)
    for trial in range(3):
        # Gaussian, asymmetric two-point Gaussian mixture tilted at an observation,
        # and a general formal positive-at-origin jet.
        g = [F(1), F(0)]
        for k in range(2, size + 1):
            g.append(-(k - 1) * g[k - 2])
        if trial == 1:
            g = [
                sum(
                    math.comb(k, j) * g[k - j] * (F(2, 5) * 2**j + F(3, 5) * (-1) ** j)
                    for j in range(k + 1)
                )
                for k in range(size + 1)
            ]
        if trial == 2:
            g = [F(1)] + [F(rng.randint(-6, 6), 3) for _ in range(size)]
        p = make(lambda a, b: g[b + 2 * a] / (math.factorial(a) * math.factorial(b)))
        f = times(dx(p), inv(p))

        def D(h):
            return plus(dt(h), times(f, dx(h)), -1)

        def div(h):
            return plus(dx(h), times(f, h))

        T = [None, f]
        for _ in range(10):
            T.append(dx(T[-1]))

        def same(h, k, n):
            for i, j in h:
                if 2 * i + j <= n:
                    require(h[i, j] == k[i, j], "jet", trial, i, j, h[i, j], k[i, j])

        for k in range(1, 9):
            rhs = div(T[k + 1])
            for a in range(1, k):
                rhs = plus(rhs, times(T[a + 1], T[k + 1 - a]), math.comb(k, a))
            same(D(T[k]), rhs, size - k - 2)
        H = T[2]
        h = times(T[3], H)
        same(D(div(h)), div(plus(D(h), times(H, h))), size - 6)
        same(dx(div(h)), plus(div(dx(h)), times(H, h)), size - 5)
        # Gaussian Hermite coefficient heat shift identity d_b P_b f_(v+b)
        # at b=0. Compare mixed Taylor coefficients to (d_v+d_xx)^k.
        h = f
        for k in range(6):
            exact = sum(
                F(math.factorial(2 * j), math.factorial(j)) * f[k - j, 2 * j]
                for j in range(k + 1)
            )
            require(h[0, 0] == math.factorial(k) * exact, "heat Taylor")
            h = plus(dt(h), dx(dx(h)))
    print(
        "exact space-time jets, material derivatives, divergence commutators and heat shift passed"
    )


def hidden_subspaces():
    # Independent starts, adaptive poles and arbitrary linear combinations.
    rng = random.Random(SPECTRAL_SEED + 6)
    lam = [F(1), F(3, 2), F(7), F(31)]
    dim = 8

    def add(p, q):
        return [a + b for a, b in zip(p, q)]

    def mul(p, a):
        return [a * x for x in p]

    def factor(p, a):
        return add(mul(p, a), [0] + p[:-1])

    def frame_value(row, x):
        return [poly_eval(p, x) for p in row]

    Q = [1] + [0] * (dim - 1)
    vectors = []
    records = []
    for j in range(dim):
        row = [[F(0)] * dim for _ in range(dim)]
        row[j] = Q[:]
        val = [[F(i == j) for i in range(dim)] for _ in lam]
        for k, r in enumerate(records):
            b = F(rng.randrange(-4, 5), 7)
            row = [add(p, mul(q, b)) for p, q in zip(row, r)]
            val = [add(p, mul(q, b)) for p, q in zip(val, vectors[k])]
        records.append(row)
        vectors.append(val)
        if j < dim - 1:
            pole = F(1 + int(abs(val[-1][0]) * 100) % 10, 4)
            Q = factor(Q, pole)
            records = [[factor(p, pole) for p in polys] for polys in records]
            records.append([mul(p, -1) for p in row])
            vectors.append([mul(z, -1 / (x + pole)) for z, x in zip(val, lam)])
        for r, v in zip(records, vectors):
            for x, w in zip(lam, v):
                require(
                    frame_value(r, x) == mul(w, poly_eval(Q, x)),
                    "adaptive common denominator",
                )
    for q in [3, 6, 9]:
        n = 2200
        cols = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(q)]
        gram = [[sum(x * y for x, y in zip(a, b)) / n for a in cols] for b in cols]
        r = max(
            sum(abs(x - int(i == j)) for j, x in enumerate(a))
            for i, a in enumerate(gram)
        )
        require(r < 0.4, "gram event example")
        for _ in range(70):
            z = [rng.gauss(0, 1) for i in range(q)]
            v = sum(z[i] * z[j] * gram[i][j] for i in range(q) for j in range(q))
            require(abs(v / sum(x * x for x in z) - 1) <= r + 1e-10, "quadratic form")
    for i in range(-50, 230):
        t = 2 ** (i / 5)
        require(
            math.fsum(t * 2**k / (t + 2**k) ** 2 for k in range(40)) <= 4, "mean floor"
        )
    for j in range(1, 14):
        v = F(1, 2**j)
        for t in [v * v, v, F(1), 1 / v]:
            require(
                t * (v + t) * (1 / t - 1 / (v + t)) ** 2 == v * v / (t * (v + t)),
                "hidden scale",
            )
    print(
        "adaptive rational transcript, Gram bounds, Gaussian mean floor and hidden scale passed"
    )


def prefixes():
    # Backward mesh. Use c=.18 for a finite stress test, not the existence constant.
    def grid(m, c=0.18, D=3):
        h = lambda n: c * math.log(math.e * n) / (n * n)
        rows = array("d")
        z = 0.0
        while z < D * m:
            n = math.ceil(m / (1 + z / D))
            dz = -math.log1p(-h(n) / 4)
            rows.append(z)
            z += dz
        return rows, z

    for m in [1, 2, 4, 9, 16, 32, 64, 128, 256, 512]:
        rows, stop = grid(m)
        mx = 0
        for z in reversed(rows):
            n = ceil(m / (1 + z / 3))
            limit = 0.18 * math.log(math.e * n) / (n * n)
            dz = -math.log1p(-limit / 4)
            old = mx
            mx = max(-math.expm1(-dz), old * math.exp(-dz))
            require(
                mx / limit <= 1 + 1e-12, "prefix lag", n, m, z
            )
            require(n * (3 + z - math.log1p(z / 3)) >= 1.5 * m, "Taylor degree")
        require(
            3 * m <= stop <= 3 * m + 1
            and len(rows) < 300 * m * m / math.log(math.e * m),
            "mesh count",
        )
        if m in [16, 128, 512]:
            print(
                "backward grid m=%d scaled count %.3f"
                % (m, len(rows) * math.log(math.e * m) / m**2)
            )
        del rows
    # Equispaced-left discrete orthonormal polynomials. Direct integral
    # weights in the Legendre basis; check exactness on a range of degrees.
    for n in [1, 2, 3, 5, 8, 12, 17, 31, 44]:
        N = math.ceil(2 * n * n / math.log(math.e * n))
        t = [2 * i / N - 1 for i in range(N)]
        cs = [[1.0] * N]
        if n > 1:
            cs.append(t)
        for j in range(2, n):
            cs.append(
                [
                    ((2 * j - 1) * x * b - (j - 1) * c) / j
                    for x, b, c in zip(t, cs[-1], cs[-2])
                ]
            )
        rhs = [1.0] + [0.0] * (n - 1)
        w = [0.0] * N
        for j, col in enumerate(cs):
            s = math.fsum(x * x for x in col)
            require(s > 0, "full rank")
            w = [u + x * rhs[j] / s for u, x in zip(w, col)]
            for k in range(j + 1, n):
                fact = math.fsum(x * y for x, y in zip(col, cs[k])) / s
                cs[k] = [y - x * fact for x, y in zip(col, cs[k])]
                rhs[k] -= rhs[j] * fact
        for j in range(n):
            near(
                math.fsum(a * ((x + 1) * 0.5) ** j for x, a in zip(t, w)),
                1 / (1 + j),
                1e-10,
            )
        require(math.fsum(abs(a) for a in w) < 3, "prefix norm")
    print(
        "prefix grid lag, graded orders, call scaling and polynomial integration passed"
    )


def signed_probes():
    for k in [1, 2, 5, 9, 17, 33]:
        xs = [F(i, k) for i in range(1, k + 1)]
        c = [math.prod(-y / (x - y) for y in xs if y != x) for x in xs]
        require(sum(c) == 1 and sum(map(abs, c)) == 2**k - 1, "probe weights")
        for p in range(k):
            require(
                sum(a * x**p for a, x in zip(c, xs)) == int(p == 0), "shared probe", p
            )
    # Adversarial test on a Gaussian: high-dimensional bias multiplies sqrt(d).
    for k in (2, 4, 6):
        c = [(-1) ** (i - 1) * math.comb(k, i) for i in range(1, k + 1)]
        for r in (0.02, 0.04, 0.08):
            for z in (-5, 0, 2):
                val = sum(
                    -a * (1 + z * r * i / k) / (1 + (r * i / k) ** 2)
                    for i, a in enumerate(c, 1)
                )
                require(abs(1 + val) < 6 * (2**k) * r**k, "shared radius residual")
    # Compare a shared direction with independent Rademacher signs of
    # the same variance. The first-order cancellation must disappear.
    for r in (F(1, 2), F(3, 17), F(1, 128)):
        def extrapolate(z1, z2):
            return 2*(1+r*z1)-(1+2*r*z2)
        common = [extrapolate(z, z) for z in (-1, 1)]
        fresh = [extrapolate(u, v) for u, v in product((-1, 1), repeat=2)]
        require(common == [1, 1] and sum((x-1)**2 for x in fresh)/4 == 8*r*r,
                "shared versus independent jitter")
    print("signed stencil exact moments and Gaussian residues passed")


def likelihood_and_kernels():
    # Single-probe Gaussian shift tails, indicators, high-frequency and spiky losses
    for i in range(1, 401):
        h = i / 200
        z = (1 - h * h / 2) / h
        prob = 0.5 * math.erfc(z / math.sqrt(2))
        require(prob <= 8 * h * h + 1e-15, "mark probability")
        for x in (-15, -8, -3, 0, 0.1, 3, 8, 15):
            if h * x + 0.5 * h * h <= 1:
                require(
                    math.exp(-x * x / 2)
                    <= math.exp(1 - (x + h) ** 2 / 2) * (1 + 1e-12),
                    "Gaussian domination",
                )
    # Exact discrete martingale change of law, stopped KL with a switch
    # and a poisoned endpoint after a rare event. The actual proof uses
    # Gaussian kernels. No continuous-time martingale appears.
    for depth in [1, 3, 7]:
        rows = [(F(1), F(1), F(1), False)]
        accum = 0.0
        first = F(0)
        for j in range(depth):
            new = []
            for i, (p, q, s, mark) in enumerate(rows):
                a = F(1 + (i % 5), 7)
                b = F(1, 10**4) if mark else F(3 + ((i + 1) % 4), 10)
                hit = (j >= 1 and i % 7 == 0)
                if hit and not mark:
                    first += p
                mark = mark or hit
                c = b if mark else a
                accum += float(s) * (
                    float(c) * math.log(float(c / b))
                    + float(1 - c) * math.log(float((1 - c) / (1 - b)))
                )
                new.extend(
                    [
                        (p * a, q * b, s * c, mark),
                        (p * (1 - a), q * (1 - b), s * (1 - c), mark),
                    ]
                )
            rows = new
            require(
                all(sum(t[i] for t in rows) == 1 for i in range(3)), "likelihood mass"
            )
        kl = sum(float(s) * math.log(float(s / q)) for p, q, s, _ in rows)
        near(kl, accum)
        bad = sum(p for p, q, s, h in rows if h)
        require(bad == first, "first-mark disjoint masses", depth)
        require(
            float(sum(abs(p - q) for p, q, s, h in rows) / 2)
            <= float(bad) + math.sqrt(kl / 2) + 1e-14,
            "switched TV",
        )
    for v in [1, 2, 3, 10**5]:
        for h in [F(1, 16), F(1, 8), F(1, 5)]:
            require((v - 4 * h) + 2 * h == v - 2 * h, "heat split")
            require(2 * h * (v - 2 * h) / v != 2 * h, "reverse SDE negative control")
        require(v - F(3, 8) + F(1, 8) == v - F(1, 4), "Gaussian filter kick")
    for h in [0.25, 0.0625, 0.01, 0.0001]:
        for x in [-3.0, -1.0, 0.4, 2.0]:
            for z in [-2, 0, 1]:
                near(
                    -0.5 * z * z + 0.5 * (z + x / math.sqrt(2 * h)) ** 2,
                    z * x / math.sqrt(2 * h) + x * x / (4 * h),
                )
    print(
        "shift tails, likelihood, switched TV, kernel entropy and variance splits passed"
    )


def extreme_levels():
    # Hessian and Dirichlet estimates on the optional independent coordinate.
    for j in range(-20, 21):
        t = 2.0**j
        v = 1 + 2 * t
        b = 2 * t * v
        for x in [0, 0.1, math.sqrt(b), math.sqrt(3 * b), 2 * math.sqrt(b), 100.0]:
            near_or = abs(t * (-1 / v + 2 * (b - x * x) / (x * x + b) ** 2))
            require(near_or <= t / v + 1 / v + 1e-14, "zero-gap coordinate")
        a = 2 ** (-abs(j))
        require(2 * a**3 / (3 * math.sqrt(2 * math.pi) * a * a) < a, "ramp energy")
    # Explicit information density centered moment envelope for the cube.
    # E exp(|l-El|/8) <= exp(6/8) E exp(Z^2/8).
    require(math.exp(0.75) / math.sqrt(0.75) < 3, "cube exponential moment")
    for j in range(1, 1000):
        t = F(j, 16000)
        require(3 * (8 * t) ** 2 / (1 - 8 * t) <= 384 * t * t, "centered mgf")
    # Boundary of the logarithmic error regime for the Gaussian filter.
    for L in [3.0, 8.0, 15.0, 100.0, 1e5]:
        require(
            math.sqrt(L) * L**5 * L ** (-8) <= L ** (-2),
            "Gaussian switch at logarithmic precision",
        )
    # Endpoint KL and accumulation in the presence of common score bias.
    for k in [1, 3, 20, 65]:
        for e in [0.00001, 0.1, 0.7, 1.0]:
            a = e * math.sqrt(k) / 2
            require(
                math.erf(a / math.sqrt(2)) >= 0.3 * min(1, 2 * a),
                "TV from whitened means",
            )
    for k in [1, 5, 15, 35]:
        v = 2.0**k
        y = 1 / (v + 1)
        f = math.sqrt(1 - 0.375 * y / (1 - y))
        near(f * f * v + 0.125, v - 0.25)
        require(v * y <= 1, "weighted filter error")
    print(
        "gapless appendage, exponential moments, endpoint and score-risk tests passed"
    )


def exact_scale():
    # Distinct Gaussian kernels and derivatives on a common rational grid.
    # Choose widths with exp(-step^2/(2v)) a dyadic fraction and strip off
    # the known derivative and density prefactors.
    def solve(matrix, rhs):
        n = len(rhs)
        A = [list(map(F, row)) + [r] for row, r in zip(matrix, rhs)]
        det = 1
        for i in range(n):
            k = next((j for j in range(i, n) if A[j][i] != 0), None)
            if k is None:
                return 0, None
            if i != k:
                A[i], A[k] = A[k], A[i]
                det = -det
            p = A[i][i]
            det *= p
            A[i] = [x / p for x in A[i]]
            for r in range(n):
                if r != i:
                    b = A[r][i]
                    A[r] = [x - b * y for x, y in zip(A[r], A[i])]
        return det, [r[-1] for r in A]

    def rows(qs, xs):
        A = [[F(1)] * len(xs)]
        for loc, scale in qs:
            y = [F(1, 2) ** (scale * (x - loc) ** 2) for x in xs]
            A.extend([y, [v * (x - loc) for v, x in zip(y, xs)]])
        return A

    # Include an intentionally rank-deficient case. The proof requires
    # almost-everywhere rank, not a uniform lower singular value.
    cases = [
        ([], [1]),
        ([(0, 1)], [-1, 0, 1]),
        ([(0, 1), (0, 2)], [-2, -1, 0, 1, 2]),
        ([(0, 1), (1, 1), (-1, 2)], [-3, -2, -1, 0, 1, 2, 3]),
        ([(0, 1), (1, 2), (2, 1), (0, 3)], list(range(-4, 5))),
    ]
    for qs, xs in cases:
        n = len(xs)
        weights = [F(2 * (i + 1), n * (n + 1)) for i in range(n)]
        A = rows(qs, xs)
        u = [sum(x * w for x, w in zip(r, weights)) for r in A]
        det, sol = solve(A, u)
        require(det and sol == weights, "exact observation matrix", qs)
        if len(qs) > 1:
            singular = rows([qs[0]] * len(qs), xs)
            require(solve(singular, u)[0] == 0, "repeats require padding")
        if len(qs) == 2:
            for shift in [F(1, 2**i) for i in (10, 20, 40)]:
                A1 = [
                    [v + shift * (i + j * j) if i else v for j, v in enumerate(row)]
                    for i, row in enumerate(A)
                ]
                det1, w1 = solve(A1, u)
                require(
                    all(x > 0 for x in w1) and abs(det1 / det - 1) < 100 * shift,
                    "interior stability",
                )
    # Uniform triangle of density 2. Integrate the event v>1/2 directly
    # in the original triangle, then by clipping its two affine images.
    # The Jacobian changes at the first observed coordinate u=1/3.
    def observe(x, y):
        return (x, x+y/2) if x < F(1, 3) else (x, -x+3*y)

    def area_above(poly):
        clipped = []
        for (x, y), (u, v) in zip(poly, poly[1:]+poly[:1]):
            if y > F(1, 2):
                clipped.append((x, y))
            if (y > F(1, 2)) != (v > F(1, 2)):
                t = (F(1, 2)-y)/(v-y)
                clipped.append((x+t*(u-x), F(1, 2)))
        return abs(sum(x*v-y*u for (x, y), (u, v) in
                       zip(clipped, clipped[1:]+clipped[:1])))/2

    split = F(1, 3)
    left = [(x, x+F(y, 2)) for x, y in [(F(0), F(0)), (split, 0),
                                     (split, 1-split), (F(0), F(1))]]
    right = [(x, -x+3*y) for x, y in [(split, 0), (F(1), 0), (split, 1-split)]]
    p, q = area_above(left), area_above(right)
    image = 2*(2*p+q/3)
    omitted = 2*(p+q)
    require(image == F(97, 432) and omitted == F(19, 48), "slice factors")
    # Enumerate equal-area small triangles and use their centroids.
    n, hits = 144, 0
    for i in range(n):
        for j in range(n-i):
            for shift in ([1, 2] if i+j < n-1 else [1]):
                x = F(3*i+shift, 3*n)
                y = F(3*j+shift, 3*n)
                hits += observe(x, y)[1] > F(1, 2)
    require(abs(F(hits, n*n)-image) < F(1, n) < abs(image-omitted),
            "discontinuous pushforward", hits, image)
    print(
        "exact-oracle small-scale matrices, duplicate queries and adaptive densities passed"
    )


def tradeoff():
    for k in [2, 3, 7, 11, 26, 63, 128, 256]:
        xs = [
            k ** (-2) + (1 - k ** (-2)) * math.sin(math.pi * j / (2 * k - 2)) ** 2
            for j in range(k)
        ]
        w = [
            math.prod(-y / (x - y) for i, y in enumerate(xs) if i != j)
            for j, x in enumerate(xs)
        ]
        near(sum(map(abs, w)), math.cosh((k - 1) * math.log((k + 1) / (k - 1))), 3e-10)
        require(sum(map(abs, w)) < math.cosh(2) + 1e-8, "Chebyshev extrapolation")
        for l in range(k):
            near(math.fsum(a * x**l for a, x in zip(w, xs)), int(l == 0), 1e-10)
    for n in range(1, 130):
        for j in range(1 + n // 2):
            l = n - 2 * j
            require(
                math.factorial(l) * (2**j * math.factorial(j)) ** 2 * 2**n
                >= math.factorial(n),
                "mixed Taylor denominator",
            )
    for L in [20, 100, 10000, 10**8, 10**16]:
        for tau in [8 * math.log(L), 12 * math.log(L), 2 * L, 5 * L]:
            k = max(2, math.ceil(100 * L / tau))
            require(
                2 * math.log(L) + 3 * math.log(k) - 0.75 * tau < 10, "tradeoff switch"
            )
            require(k * tau >= 100 * L - 1, "stencil order")
            if L >= 10**8:
                require(0.5 * math.log(2 * k) - tau / 8 <= -tau / 32, "radius and order")
    print("precision-dependent stencil, factorial prices and switching margin passed")


def causal_mean():
    # A reduced causal schedule with the first cell collapsed, tested on a
    # non-Gaussian quantile flow. These modest finite parameters are examples.
    rng = random.Random(SPECTRAL_SEED + 7)
    m = 5
    H = 0.12
    z = 0.0
    rows = []
    while z < 3 * m:
        n = math.ceil(m / (1 + z / 3))
        rows.append((H * math.exp(-z), n))
        z -= math.log1p(-0.42 * math.log(math.e * n) / (4 * n * n))
    rows.append((H * math.exp(-z), 1))
    grid = [(0.0, 1)] + rows[::-1]
    # Build a rule on earlier rows. For low degrees, interpolating at
    # a subset of nodes near equally spaced points suffices.
    import bisect

    ts = [t for t, _ in grid]
    rules = []
    for r, (T, n) in enumerate(grid[1:], 1):
        if n == 1:
            rules.append([(r - 1, T)])
            continue
        indices = []
        for i in range(n):
            x = T * i / (n - 1)
            j = bisect.bisect_left(ts, x, 0, r)
            inds = [h for h in [j, j - 1] if 0 <= h < r]
            indices.append(min(inds, key=lambda h: abs(ts[h] - x)))
        require(len(set(indices)) == n and max(indices) < r, "causal integration")
        nodes = [ts[j] / T for j in indices]
        weights = []
        for j, x in enumerate(nodes):
            p = [1.0]
            for k, y in enumerate(nodes):
                if k == j:
                    continue
                p = [(-y * c + b) / (x - y) for c, b in zip(p + [0.0], [0.0] + p)]
            weights.append(math.fsum(c / (i + 1) for i, c in enumerate(p)))
        require(sum(map(abs, weights)) < 3, "stable example")
        for k in range(n):
            near(sum(w * x**k for w, x in zip(weights, nodes)), 1 / (1 + k), 2e-12)
        rules.append([(i, T * w) for i, w in zip(indices, weights)])
    # P is the equal mixture of N(-b,1) and N(b,1). Time is heat time.
    for b in [0.0, 1.2, 2.1]:

        def score(t, x):
            r = 1 + 2 * t
            return (b * math.tanh(x * b / r) - x) / r

        def cdf(t, x):
            return 0.25 * (
                math.erfc((b - x) / math.sqrt(2 + 4 * t))
                + math.erfc((-b - x) / math.sqrt(2 + 4 * t))
            )

        for x in [-2.0, -0.15, 0.0, 1.37, 3.8]:
            dirs = [rng.gauss(0, 1) for _ in grid]

            def run(eps):
                data = []
                y = x
                for j, (u, n) in enumerate(grid):
                    if j:
                        y = x + math.fsum(w * data[i] for i, w in rules[j - 1])
                    if u == H:
                        return y
                    val = 0.0
                    for i, w in enumerate([4, -6, 4, -1], 1):
                        a = i * 0.001
                        t = 1.75 - u + a * a / 2
                        p = y + a * dirs[j]
                        err = (
                            eps
                            * math.copysign(1.0, math.sin(1e5 * p))
                            / math.sqrt(2 * t)
                        )
                        val += w * (score(t, p) + err)
                    data.append(val)
                raise ArithmeticError("missing endpoint")

            true = run(0.0)
            near(cdf(1.75 - H, true), cdf(1.75, x), 1e-8)
            if b == 0:
                near(true, x * math.sqrt(1 - 2 * H / 4.5), 1e-8)
            eps = 1e-7
            require(abs(true - run(eps)) < 40 * H * eps, "pre-noise oracle perturbation")
    print("causal mean prediction on Gaussian and bimodal quantile flows passed")


def gaussian_mean():
    # Two-orbit mean at separate levels, with a rotated covariance,
    # nonzero mean, fresh jitter and a bounded discontinuous vector error.
    rng = random.Random(SPECTRAL_SEED + 8)
    m = 128
    b = approx_data(m)
    vals = [bern(b, math.sin(math.pi * k / (2 * m)) ** 2) for k in range(m + 1)]
    a = [
        (1 if j in (0, m) else 2)
        * math.fsum(
            (0.5 if k in (0, m) else 1) * v * math.cos(math.pi * j * k / m)
            for k, v in enumerate(vals)
        )
        / m
        for j in range(m + 1)
    ]

    def O(x):
        return [0.6 * x[0] + 0.8 * x[1], 0.8 * x[0] - 0.6 * x[1]]

    lam = [1.0, 143.0]
    mu = [-0.8, 0.37]

    def step(t, x, eps, noise):
        # noise[0] is V_0, following noise pairs are fresh Z on each orbit.
        X = [x[:], x[:]]
        V = [noise[0], [-v for v in noise[0]]]
        mean = [a[0] * v for v in x]
        for j in range(1, m + 1):
            for b0 in [0, 1]:
                W = [0.0, 0.0]
                for i, l in product([-1, 1], repeat=2):
                    query = [
                        u + math.sqrt(t) * (0.6 * i * v + 0.8 * l * z)
                        for u, v, z in zip(X[b0], V[b0], noise[2 * j - 1 + b0])
                    ]
                    e = O([q - z for q, z in zip(query, mu)])
                    s = O([-u / (lam[k] + 2 * t) for k, u in enumerate(e)])
                    s[0] += math.copysign(
                        eps / math.sqrt(2 * t), math.sin(1e6 * query[1])
                    )
                    for h in range(2):
                        W[h] += 0.25 * (1 + i / 0.6) * s[h]
                for h in range(2):
                    X[b0][h] += 2 * math.sqrt(t) * (V[b0][h] + math.sqrt(t) * W[h])
                    V[b0][h] += 2 * math.sqrt(t) * W[h]
                    mean[h] += 0.5 * a[j] * X[b0][h]
        return mean

    for t in [0.0003, 1.0, 100.0, 3e5]:
        z = [rng.gauss(0, 1) for _ in lam]
        r = O([math.sqrt(t + x) * y for x, y in zip(lam, z)])
        x = [u + v for u, v in zip(mu, r)]
        noise = [[rng.gauss(0, 1) for _ in lam] for _ in range(2 * m + 1)]
        y = step(t, x, 0.0, noise)
        expected = O(
            [bern(b, t / (u + 2 * t)) * z0 * math.sqrt(u + t) for u, z0 in zip(lam, z)]
        )
        for s, v, w in zip(y, mu, expected):
            near(s, v + w, 1e-9)
        eps = 1e-8
        yp = step(t, x, eps, noise)
        require(math.dist(y, yp) <= 200 * math.sqrt(t) * eps, "orbit noise budget")
        for u in lam:
            z0 = bern(b, t / (u + 2 * t))
            near((u + t) * z0 * z0 + t / 8, u + 0.75 * t, 0.005)
    print("rotated Gaussian pre-noise mean with discontinuous score errors passed")


def slots_and_matrices():
    # Last-product ordering for every split of external slots on two factors.
    for a, b in product(range(1, 15), repeat=2):
        for left, right in product(range(a + 1), range(b + 1)):
            if left + right == a + b:
                continue
            first = (left > 0 or left + right == 0) and right < b
            second = (right > 0 or left + right == 0) and left < a
            require(first or second, "product ordering", a, b, left, right)
    # A 2D non-product analytic heat jet with noncommuting slice matrices.
    # g(x,y)=exp(-|x|^2/2)*sum p_i exp(m_i.x); t derivative by heat equation.
    from functools import lru_cache

    pts = [(2, -1, 2), (1, 1, 5), (-1, 0, 4), (-2, -1, 3)]

    def H(x, k):
        a, b = 1, x
        for j in range(k):
            a, b = b, x * b - (j + 1) * a
        return a

    @lru_cache(None)
    def den(i, j):
        return sum(F(w, 14) * H(x, i) * H(y, j) for x, y, w in pts)

    def choices(k):
        for j in range(k + 1):
            yield j, math.comb(k, j)

    @lru_cache(None)
    def logder(i, j):
        if i == 0:
            require(j > 0, "positive rank")
            return den(0, j) - sum(
                c * logder(0, k + 1) * den(0, j - 1 - k)
                for k, c in choices(j - 1)
                if k < j - 1
            )
        return den(i, j) - sum(
            c * d * logder(p + 1, q) * den(i - 1 - p, j - q)
            for p, c in choices(i - 1)
            for q, d in choices(j)
            if (p, q) != (i - 1, j)
        )

    @lru_cache(None)
    def time(i, j):
        return (
            den(i + 2, j)
            + den(i, j + 2)
            - sum(
                c * d * time(p, q) * den(i - p, j - q)
                for p, c in choices(i)
                for q, d in choices(j)
                if (p, q) != (i, j)
            )
        )

    require(
        logder(2, 0) * logder(2, 1) + logder(1, 1) * logder(1, 2)
        != logder(3, 0) * logder(1, 1) + logder(2, 1) * logder(0, 2),
        "noncommutation witness",
    )
    for k in range(1, 10):
        for i in range(k + 1):
            j = k - i
            advection = logder(1, 0) * logder(i + 1, j) + logder(0, 1) * logder(
                i, j + 1
            )
            rhs = den(0, 0) * (logder(i + 2, j) + logder(i, j + 2)) + advection
            for p, c in choices(i):
                for q, d in choices(j):
                    if p + q in [0, k]:
                        continue
                    rhs += (
                        c
                        * d
                        * (
                            logder(p + 1, q) * logder(i - p + 1, j - q)
                            + logder(p, q + 1) * logder(i - p, j - q + 1)
                        )
                    )
            require(time(i, j) - advection == rhs, "mixed tensor identity", i, j)
    print("external-slot orderings and noncommuting bivariate heat jets passed")


def resolvent_panels():
    # Integral for sqrt(lambda). Gauss quadrature in pure Python, checked
    # against exact moments and against extreme condition numbers.
    n = 18

    def leg(z):
        p, q = 1.0, z
        for j in range(2, n + 1):
            p, q = q, ((2 * j - 1) * z * q - (j - 1) * p) / j
        return q, n * (z * q - p) / (z * z - 1)

    rule = []
    for k in range(1, n + 1):
        z = math.cos(math.pi * (k - 0.25) / (n + 0.5))
        for _ in range(12):
            q, d = leg(z)
            z -= q / d
        rule.append((z, 2 / ((1 - z * z) * leg(z)[1] ** 2)))
    for j in range(2 * n):
        near(math.fsum(w * z**j for z, w in rule), (1 + (-1) ** j) / (j + 1), 1e-12)
    for K in [2, 4, 5, 1e4, 1e12]:
        T = 2.0 ** math.ceil(math.log2(math.sqrt(K)))
        for lam in [1.0, math.sqrt(K), K]:

            def panel(l, r):
                c = (l + r) / 2
                p = (r - l) / 2
                require(
                    max(abs(v * v - c * c) / (lam + c * c) for v in [l, r])
                    <= 7 / 9 + 1e-13,
                    "panel ratio",
                )
                return math.fsum(
                    w * p * lam / (lam + (c + p * z) ** 2) for z, w in rule
                )

            x = panel(0.0, 1.0)
            t = 1.0
            while t < T:
                x += panel(t, 2 * t)
                t *= 2
            x += math.fsum(
                0.5 * w * lam / T / (1 + lam * ((1 + z) / 2) ** 2 / T**2)
                for z, w in rule
            )
            near(x * 2 / math.pi, math.sqrt(lam), 1e-11)
    print(
        "exact-score panel benchmark: moments, tails and relative square-root errors passed"
    )


def gaussian_risk_grid():
    """Compare forward KL and score increments for noncommuting covariances."""
    def covariance(a, b, v, theta):
        c, s = cos(theta), sin(theta)
        return [[a*c*c+b*s*s+v, (a-b)*s*c],
                [(a-b)*s*c, a*s*s+b*c*c+v]]

    def det(a):
        return a[0][0]*a[1][1]-a[0][1]**2

    def inv(a):
        t = det(a)
        return [[a[1][1]/t, -a[0][1]/t], [-a[1][0]/t, a[0][0]/t]]

    def trace(a):
        return a[0][0]+a[1][1]

    mu = [[.3], [-.7]]
    for theta in (.17, 1.0, 1.43):
        def data(v):
            a = covariance(1., 2., v, 0.)
            b = covariance(1.25, 2.75, v, theta)
            ai, bi = inv(a), inv(b)
            diff = [[ai[i][j]-bi[i][j] for j in range(2)] for i in range(2)]
            mean = mul(bi, mu)
            kl = .5*(trace(mul(bi, a))+mul(tr(mu), mean)[0][0]-2+log(det(b)/det(a)))
            score = v*(trace(mul(mul(diff, a), diff))+mul(tr(mean), mean)[0][0])
            return kl, score

        for u in (1., 2., 4., 8., 16.):
            kl, J = data(u)
            h = u*1e-5
            near(J, (data(u-h)[0]-data(u+h)[0])*u/h, 2e-9)
            # Integrate the relative Fisher information on a log-variance grid.
            pieces = 96
            step = log(2.)/pieces
            values = [data(u*exp(-step*j))[1] for j in range(pieces+1)]
            require(max(values) <= 8*J and min(values) > 0, "octave comparison")
            inc = (values[0]+values[-1]+fsum((2+2*(i%2))*values[i]
                   for i in range(1, pieces)))*step/6
            near(inc, data(u/2)[0]-kl, 2e-10)
        for v in (2.**j for j in range(1, 13)):
            require(data(1/v)[1] <= 8*data(1)[1]/v, "clean tail")
            require(data(16*v)[1] <= 8*data(16)[1]/v, "high tail")


def close(a, b, tol=2e-11):
    require(
        isfinite(a) and isfinite(b) and abs(a - b) <= tol * (1 + abs(b)), (a, b, tol)
    )


def all_order_majorants():
    """Scalar estimates using q=log2(m), m>=256 and q<=m/32.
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
    """Regression arithmetic for a conservative schedule, using d,k,BJ/delta <= 2^m.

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
    # Conservative scalar envelopes. After l=1 both terms of the LHS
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
    # Conservative tail integral of 2u min(1,exp(A-u/4)) du.
    # A <= 2pm+log(2)/2 <= (5/2)pm for p>=2, m>=256.
    A = F(5, 2)
    require(16 * (A**2 + 2 * A + 2) <= 16**2)
    # Conservative Wasserstein propagation budget (regression only).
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
        "PASS exact nonlinear heat jets, material commutators and Hermite terms through order 10"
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
    # Exact zero-mode and covariance checks for the lacunary construction.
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
    curvature_bound = C9 * (1 + 2 * 4 * (4 * 64))
    D = 8 * curvature_bound + 1
    for n in (11, 1024, 79501):
        k = D * n
        require(F(k, 8) > curvature_bound * n)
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
    # Exact finite-prior reweighting in standardized log-signal time.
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


def core_checks():
    tests = (
        # Material derivatives, causal prediction and constrained sampling.
        contractions, gaussian_propagation, jet_equations,
        counting, mixture_coefficient, stencil_and_marks,
        grid_check, flow_step, reflection,
        scalar_path, contour_test, carried_slots,
        eliminated_rows,
        # Gaussian transcripts, rotations and unrestricted obstructions.
        root_tests, rational_tests, graded_tests,
        rotations, filter_tests, books,
        cube, splice_and_risk, derivative_tests,
        hidden_subspaces, prefixes, signed_probes,
        likelihood_and_kernels, extreme_levels, exact_scale,
        tradeoff, causal_mean, gaussian_mean,
        slots_and_matrices, resolvent_panels,
        gaussian_risk_grid,
        # Structured classes, endpoints and smooth-law comparisons.
        all_order_majorants, scalar_checks, variance_transport,
        exact_jets, semigroup_checks, grid_checks,
        overlap_checks, nonlinear_checks, path_check,
        stopping_charge, lower_bound_checks, prefix_checks,
        ladder_checks, local_pilot, precision_checks,
        amplitude_pilot, risk_transfer, splice_checks,
        interaction_checks, radial_checks, gaussian_benchmark,
        retained_law_checks, rare_mixture_checks, schedule_and_clock,
        prefix_identity, posterior_tilt, weak_observations,
        correction_checks,
    )
    for test in tests:
        before = _checked
        test()
        if _checked <= before:
            raise AssertionError(("no checks executed", test.__name__))
        print("ok  %s (%d conditions)" % (test.__name__, _checked-before))
    return len(tests)


def correction_checks_suite():
    """Short products, polynomial correction and moving endpoints. Local names keep the fixtures independent."""
    import cmath
    import math
    from decimal import Decimal as D, localcontext
    from math import log, exp, ceil, pi
    import random
    from functools import lru_cache
    from fractions import Fraction as Q
    from itertools import product
    from math import comb, factorial as fac, fsum, sqrt

    SEED = 373202612


    def require(test, *info):
        global _checked
        if not test:
            raise ArithmeticError(info)
        _checked += 1


    def near(a, b, tol=2e-10):
        require(abs(a - b) <= tol * max(1.0, abs(a), abs(b)), "difference", a, b)


    def tr(a):
        return list(zip(*a))


    def mul(a, b):
        return [[fsum(x*y for x, y in zip(row, col)) for col in tr(b)] for row in a]


    def sv_sq(a):
        """Squared singular values by symmetric Jacobi diagonalization."""
        if len(a) > len(a[0]):
            a = tr(a)
        c = mul(a, tr(a))
        n = len(c)
        size = sum(c[j][j] for j in range(n))
        if n > 1:
            for _ in range(60*n*n):
                v, i, j = max((abs(c[i][j]), i, j)
                              for i in range(n) for j in range(i))
                if v <= 1e-14*max(size, 1e-14):
                    break
                angle = .5*math.atan2(2*c[i][j], c[j][j]-c[i][i])
                s, t = math.sin(angle), math.cos(angle)
                left, right, cross = c[i][i], c[j][j], c[i][j]
                for h in range(n):
                    if h in (i, j):
                        continue
                    x, y = c[i][h], c[j][h]
                    c[i][h] = c[h][i] = t*x-s*y
                    c[j][h] = c[h][j] = s*x+t*y
                c[i][i] = t*t*left+s*s*right-2*s*t*cross
                c[j][j] = s*s*left+t*t*right+2*s*t*cross
                c[i][j] = c[j][i] = 0.
            else:
                raise ArithmeticError("Jacobi iteration limit")
        require(min(c[i][i] for i in range(n)) >= -1e-10*size, "PSD")
        out = sorted((max(c[i][i], 0.) for i in range(n)), reverse=True)
        near(sum(out), size)
        return out


    def sn(eig, p):
        return sum(x**(p/2) for x in eig)**(1/p)


    def flatten(a, dims, r):
        i, j = [s for s in range(3) if s != r]
        return [[a[tuple(dict([(r, u), (i, x), (j, y)])[v] for v in range(3))]
                 for x in range(dims[i]) for y in range(dims[j])]
                for u in range(dims[r])]


    def contractions():
        gen = random.Random(SEED)
        for ds in [(2, 3, 3, 2, 4), (4, 2, 2, 4, 3), (2, 2, 2, 2, 7)]:
            i, o, j, b, e = ds
            for case in range(9):
                def sample(dims):
                    a = {}
                    for k in product(*map(range, dims)):
                        if case == 0:
                            v = int(k[0] == k[1] == k[2])
                        elif case == 1:
                            v = int(k[0] == 0 and k[1] == k[2])
                        else:
                            v = gen.gauss(0, 1) * (1+sum(k))**(-case/3)
                        a[k] = v
                    return a, [sv_sq(flatten(a, dims, t)) for t in range(3)]

                a, sa = sample((i, o, e))
                d, sd = sample((j, b, e))
                mat = [[sum(a[x, y, z]*d[u, v, z] for z in range(e))
                        for x in range(i) for u in range(j)]
                       for y in range(o) for v in range(b)]
                prod = sv_sq(mat)
                def mx(lists, k):
                    return max((s[k] if k < len(s) else 0.) for s in lists)
                rhs = 0
                for k in range(len(prod)):
                    rhs += mx(sa, k)*mx(sd, k)
                    require(sum(prod[:k+1]) <= 64*rhs+1e-10, "prefix", k)
                for p1, p2 in [(4, 4), (3, 6), (7.5, 5), (6, 18)]:
                    p = 1/(1/p1+1/p2)
                    require(sn(prod, p) <= 24*max(sn(s, p1) for s in sa)
                            * max(sn(s, p2) for s in sd) + 1e-10, "Schatten product")

                # Real p Gaussian moments in two dimensions. Use uniform angles
                # on the unit circle and the exact chi_2 radial moment.
                if i == 2 and case in (2, 5):
                    f = [sv_sq(flatten(a, (i, o, e), t)) for t in (1, 2)]
                    samples = []
                    for h in range(96):
                        theta = 2*math.pi*h/96
                        mat = [[math.cos(theta)*a[0, x, z]+math.sin(theta)*a[1, x, z]
                                for z in range(e)] for x in range(o)]
                        samples.append(sv_sq(mat))
                    for p in [2, 2.5, 4, 7]:
                        mp = 2**(p/2)*math.gamma(1+p/2)
                        lhs = (mp*fsum(sn(s, p)**p for s in samples)/96)**(1/p)
                        rhs = sqrt(2*(p-1))*max(sn(s, p) for s in f)
                        if p == 2:
                            near(lhs, rhs/sqrt(2))
                        require(lhs <= rhs+1e-9, "normal matrix moment")
        # The matrix operator norm and Frobenius norm differ already at rank six.
        z = [[int(a == b) for a in range(6)] for b in range(6)]
        near(sn(sv_sq(z), 2), sqrt(6))
        require(sn(sv_sq(z), 2) > max(sv_sq(z)), "matrix norm distinction")


    def gaussian_propagation():
        # Conditional moments at Y=y when X~N(0,v), Y=X+sqrt(2h)Z.
        # Compute the LHS by differentiating the Gaussian density at X.
        # Also integrate the mild heat formula on a polynomial test.
        for v in (Q(1), Q(7, 3)):
            for h in (Q(1, 17), Q(2, 3)):
                for y in (Q(-4, 3), Q(0), Q(7, 2)):
                    m = y*v/(v+2*h)
                    c = 2*h*v/(v+2*h)
                    moments = [1, m]
                    for j in range(1, 11):
                        moments.append(m*moments[-1]+j*c*moments[-2])
                    for j in range(10):
                        lhs = j*moments[j-1]-moments[j+1]/v
                        rhs = (moments[j+1]-y*moments[j])/(2*h)
                        require(lhs == rhs, "conditional divergence", v, h, y, j)
                    # U(x)=x^2; propagated source -2 + 4*x^2/w,
                    # w varying from v to v+2h. Its conditional mean is linear.
                    w1 = v+2*h
                    def source(w):
                        return -2+4*(y*y*w/w1**2 + (w1-w)/w1)
                    require(moments[2]+h*(source(v)+source(w1))/2 == y*y,
                            "mild heat identity")


    def jet_equations():
        # Independent exact jets from a two-dimensional formal heat solution.
        # Store derivatives (not Taylor coefficients) on a parabolic truncation.
        size = 10
        gen = random.Random(SEED+1)
        indices = [(a, b, c) for a in range(size//2+1)
                   for b in range(size+1-2*a) for c in range(size+1-2*a-b)]
        indices.sort(key=lambda k: (sum(k), k))
        zero = (0, 0, 0)
        weights = {k: 2*k[0]+k[1]+k[2] for k in indices}
        pairs = {}
        for k in indices:
            pairs[k] = [(r, tuple(u-v for u, v in zip(k, r)),
                         math.prod(comb(u, v) for u, v in zip(k, r)))
                        for r in product(*(range(y+1) for y in k))]
        init = {(j, k): gen.randrange(-3, 4) for j in range(size+1)
                for k in range(size+1-j)}
        init[0, 0] = 1
        den = {(a, b, c): sum(comb(a, j)*init[b+2*j, c+2*(a-j)]
                              for j in range(a+1)) for a, b, c in indices}
        inv = {zero: 1}
        for k in indices[1:]:
            inv[k] = -sum(v*den[r]*inv[t] for r, t, v in pairs[k] if r != zero)

        def d(u, i):
            return {k: u.get(tuple(y+int(a == i) for a, y in enumerate(k)), 0)
                    for k in indices}

        def add(*us):
            return {k: sum(u[k] for u in us) for k in indices}

        def scale(c, u):
            return {k: c*x for k, x in u.items()}

        def times(u, v):
            return {k: sum(c*u[r]*v[t] for r, t, c in pairs[k]) for k in indices}

        axes = (1, 2)
        f = {i: times(d(den, i), inv) for i in axes}

        def D(u):
            return add(d(u, 0), *(times(scale(-1, f[i]), d(u, i)) for i in axes))

        @lru_cache(None)
        def T(idx):
            if len(idx) == 1:
                return f[idx[0]]
            return d(T(idx[:-1]), idx[-1])

        def div(vec):
            return add(*(add(d(vec[i], i), times(f[i], vec[i])) for i in axes))

        def step(vec, sign):
            return {i: add(D(vec[i]), *(scale(sign, times(T((i,j)), vec[j]))
                                        for j in axes)) for i in axes}

        def same(u, v, bound):
            for t in indices:
                if weights[t] <= bound:
                    require(u[t] == v[t], "heat jet", bound, t, u[t], v[t])

        h, dh = [[T((i,j))[zero] for j in axes] for i in axes], [
            [D(T((i,j)))[zero] for j in axes] for i in axes]
        require(mul(h, dh) != mul(dh, h), "noncommuting example")
        for idx in [(1,), (1, 2), (1, 1, 2), (1, 2, 1, 2)]:
            m = len(idx)
            z = T(idx)
            v = scale(0, z)
            for mask in range(1, 2**m-1):
                a = tuple(x for j,x in enumerate(idx) if mask & (1 << j))
                b = tuple(x for j,x in enumerate(idx) if not mask & (1 << j))
                v = add(v, *(times(T(a+(j,)), T(b+(j,))) for j in axes))
            plus = minus = {i: T((i,)+idx) for i in axes}
            for k in range(1, (size-m)//2):
                z = D(z)
                same(z, add(div(plus), v), size-m-2*k)
                v = D(v)
                plus, minus = step(plus, 1), step(minus, -1)
                grad = {i: d(z, i) for i in axes}
                for i in axes:
                    same(minus[i], grad[i], size-m-2*k-1)
                lhs = add(D(z), scale(-1, div(grad)))
                rhs = add(div(plus), scale(-1, div(minus)), v)
                same(lhs, rhs, size-m-2*k-2)

    def counting():
        def w(n):
            return Q(fac(n), (n+1)**3)
        for n in range(91):
            lhs = sum(comb(n, i)*w(i)*w(n-i) for i in range(n+1))
            rhs = sum(comb(n+2, i+1)*w(i)*w(n-i) for i in range(n+1))
            require(lhs <= 24*w(n) and rhs <= 64*(n+1)*w(n), "factorial sums", n)
            if n == 0:
                continue
            for b in range(n):
                require(comb(n-1, b)*w(n-b)*fac(b) <= w(n)*(b+1)**3,
                        "earlier divergence")
                require(comb(n, b+1)*w(n-b)*fac(b+1) <= w(n)*n*(b+1)**3,
                        "integrated divergence")

        # Noncommuting words ordered from the leftmost inserted matrix.
        # A tuple ends in the order on the base tensor.
        words = {(0,): 1}
        for l in range(1, 12):
            after = {}
            for old, count in words.items():
                nxt = (0,)+old
                after[nxt] = after.get(nxt, 0)+count
                for j in range(len(old)):
                    nxt = old[:j]+(old[j]+1,)+old[j+1:]
                    after[nxt] = after.get(nxt, 0)+count
            for w0, c in after.items():
                b = len(w0)-1
                require(sum(w0)+b == l and c*fac(b)*math.prod(map(fac,w0)) <= fac(l),
                        "ordered multiplicities", w0)
            words = after

        for N in (2, 4, 13, 50, 200):
            for r in range(1, N+1):
                for p in (2., 2*N/r):
                    for tau in (1e-7, 0.4, .78):
                        h = tau/(128*r)
                        base = sqrt(N/tau)
                        require(sqrt(p/h)/base <= 16.0000001
                                and r*sqrt(p*h)/base < .13
                                and (r+1)*h < .016
                                and (tau/(tau-h/3))**(r/2) <= 1.01, "scales")


    def mixture_coefficient():
        # Differential operator in u=1/w, b, z and g=logistic(z).
        # D u=-2u^2, D z=-(z+b)u-(g-1/2)u^2 and D g=g(1-g)D z.
        dz = {(1,0,1,0): -1, (1,1,0,0): -1, (2,0,0,1): -1, (2,0,0,0): Q(1,2)}
        score = {(0,1,0,0): -1, (0,0,1,0): -1, (1,0,0,1): 1, (1,0,0,0): Q(-1,2)}

        def evolve(poly):
            out = {}
            def push(key, v):
                out[key] = out.get(key, 0)+v
            for (u,b,z,g), a in poly.items():
                if u:
                    push((u+1,b,z,g), -2*u*a)
                for (i,j,k,m), t in dz.items():
                    if z:
                        push((u+i,b+j,z-1+k,g+m), z*a*t)
                    if g:
                        push((u+i,b+j,z+k,g+m), g*a*t)
                        push((u+i,b+j,z+k,g+1+m), -g*a*t)
            return {k:v for k,v in out.items() if v}

        # Independent Taylor division for 1/(1+exp(-x)).
        deriv = [Q(1,2)]
        for n in range(1, 14):
            deriv.append(-sum(comb(n,j)*(-1)**j*deriv[n-j] for j in range(1,n+1))/2)
            score = evolve(score)
            if n < 2:
                continue
            require(max(b for u,b,z,g in score) == n, "mixture degree")
            lead = sum(c*Q(1,3)**u*Q(1,2)**g for (u,b,z,g), c in score.items()
                       if b == n and not z)
            require(lead == (-1)**n*deriv[n]/3**(n+1), "logistic derivative", n)
            if n % 2:
                require(abs(deriv[n]) >= fac(n)/math.pi**(n+1), "poles", n)
            leg = [(-1)**(n-j)*comb(n,j)*comb(n+j,j) for j in range(n+1)]
            for k in range(n):
                require(sum(Q(v,j+k+1) for j,v in enumerate(leg)) == 0,
                        "Legendre orthogonality")
            require(sum(Q(u*v,i+j+1) for i,u in enumerate(leg) for j,v in enumerate(leg))
                    == Q(1,2*n+1), "Legendre norm")


    def stencil_and_marks():
        for k in range(1, 14):
            c = [(-1)**(i-1)*comb(k,i) for i in range(1,k+1)]
            for j in range(k):
                require(sum(a*i**j for i,a in enumerate(c,1)) == int(j == 0),
                        "stencil", k, j)
            require(sum(abs(a) for a in c) == 2**k-1, "norm")
        # Different directions at each radius fail even on the linear-in-r term.
        for k in (2,3,6,9):
            v = [(-1)**(i-1)*comb(k,i)*i for i in range(1,k+1)]
            shared, independent = sum(v)**2, sum(a*a for a in v)
            require(shared == 0 and independent >= 2*k*k,"jitter control")
        for ratio in (.001, .1, .2, .4, 1, 2, 4):
            cut = (1-ratio**2/2)/ratio
            prob = .5*math.erfc(cut/sqrt(2))
            require(prob <= 8*ratio**2, "mark tail")
            for z in (-2., 0., cut-.1, cut+.1):
                ell = ((z+ratio)**2-z*z)/2
                require((ell > 1) == (z > cut), "likelihood boundary")


    def reflection():
        # An adaptive scalar example with a common denominator.
        eig = [Q(i,4) for i in range(4,16)]
        starts = [[Q((-1)**(i+j)*(i+j+1),i+1) for i in range(len(eig))] for j in range(5)]
        vals = [Q(0)]*len(eig)
        poles, coeff = [], []
        for j in range(4):
            v = 1+abs(vals[j])
            poles.append(v)
            vals = [-(y+x)/(v+t) for y,x,t in zip(vals,starts[j],eig)]
            coeff = [-p for p in coeff]+[-1]
        for i,x in enumerate(eig):
            def q(t):
                return math.prod(t+v for v in poles)
            def numer(t):
                return [c*math.prod(t+v for v in poles[:j]) for j,c in enumerate(coeff)]
            def U(t):
                return sum(v*v for v in numer(t))-t*q(t)**2
            require(vals[i]*q(x) == sum(z*g[i] for z,g in zip(numer(x),starts)),
                    "adaptive denominator")
            require(U(-x) >= x*q(-x)**2, "reflection inequality")
        for h in (1., .2, .03125):
            for z in (1., 1.0000001, math.exp(.5*h), 2.5+1.e-6j, -.9j, -2.):
                grid = [j*h for j in range(-100,101)]
                del grid[min(range(len(grid)), key=lambda j: abs(grid[j]-math.log(abs(z))))]
                total = 0.
                for s in grid:
                    x = math.exp(s)
                    gap = abs(s-math.log(abs(z)))
                    u = math.exp(-gap)
                    cost = abs(math.log(abs((x+z)/(x-z))))
                    require(gap >= h/2-1e-12 and cost <= math.log((1+u)/(1-u))+1e-10,
                            "deleted root")
                    total += h*cost
                require(total < 16, "root budget")


    def scalar_path():
        def f(x):
            return .5*math.tanh(x*.5)
        def solve(l, b, zeta, r, n=128):
            u = l
            h = r/n
            for j in range(n):
                s = j*h
                k1 = zeta*f(s*u-b)
                k2 = zeta*f((s+h/2)*(u+h*k1/2)-b)
                k3 = zeta*f((s+h/2)*(u+h*k2/2)-b)
                k4 = zeta*f((s+h)*(u+h*k3)-b)
                u += h*(k1+2*k2+2*k3+k4)/6
            return u, -u+zeta*r*f(r*u-b)

        # Verify the mixture CDF, physical score normalization and derivative
        # extraction independently at moderate parameters.
        for l,b in ((-1.,.3),(.0,-.8),(.7,1.),(2.,.1)):
            for s,t in [(1.,.2),(4.,3.),(64.,.01)]:
                a = .8
                r = 1/sqrt(1+2*t/s)
                u,v = solve(l,b,a*a,r)
                pos = sqrt(s)*(u/r-a*a*f(-b))/a
                prior = .5+f(-b)
                cdf, density, deriv = 0., 0., 0.
                for p,sgn in ((prior,1),(1-prior,-1)):
                    mu = sqrt(s)*a*(sgn/2-f(-b))
                    dev = pos-mu
                    rho = p*math.exp(-dev**2/(2*(s+2*t)))
                    cdf += p*.5*math.erfc(-dev/sqrt(2*(s+2*t)))
                    density += rho
                    deriv -= rho*dev/(s+2*t)
                near(cdf,.5*math.erfc(-l/a/sqrt(2)),1e-9)
                near(sqrt(2*t)*deriv/density,sqrt(1-r*r)*v/a,1e-9)
                # An antiderivative of f(l*s-b) in s.
                avg = ((math.log(math.cosh((l*r-b)/2))-math.log(math.cosh(b/2)))/l
                       if l else r*f(-b))
                step = 1e-4
                up,vp = solve(l,b,step,r)
                um,vm = solve(l,b,-step,r)
                near((up-um)/(2*step),avg,1e-8)
                near((vp-vm)/(2*step),r*f(l*r-b)-avg,1e-8)

        # Differentiate at zero using only observations at zeta in [rho,2*rho].
        for m in range(1,11):
            nodes = [Q(m+j,100*m) for j in range(m+1)]
            coefs = []
            for j,x in enumerate(nodes):
                base = math.prod(-y/(x-y) for k,y in enumerate(nodes) if j != k)
                coefs.append(-base*sum(1/y for k,y in enumerate(nodes) if j != k))
            for order in range(m+1):
                require(sum(c*y**order for c,y in zip(coefs,nodes)) == int(order == 1),
                        "extrapolated derivative polynomial")
            require(sum(map(abs,coefs)) <= 100*(6*math.e)**m, "extrapolation cost")


    def carried_slots():
        # One factor has all exterior slots on its input side. B also has a
        # free input. The actual flattening has an identity on the carried slot.
        rng = random.Random(SEED+4)
        for i, j, k, n in [(2,3,4,5),(3,4,2,6),(6,2,3,4)]:
            a = [[rng.gauss(0.,1.) for x in range(i)] for s in range(k)]
            b = {(y,z,s):rng.gauss(0.,1.) for y in range(j)
                 for z in range(n) for s in range(k)}
            c = [[sum(a[s][x]*b[y,z,s] for s in range(k))
                  for x in range(i) for y in range(j)] for z in range(n)]
            lifted = [[a[s][x]*int(y == u) for x in range(i) for y in range(j)]
                      for s in range(k) for u in range(j)]
            t = [[b[u,z,s] for s in range(k) for u in range(j)] for z in range(n)]
            for row,ref in zip(mul(t,lifted),c):
                for x,y in zip(row,ref):
                    near(x,y)
            vals = sv_sq(a)
            lifted_vals = sv_sq(lifted)
            near(vals[0], lifted_vals[0])
            near(sum(lifted_vals),j*sum(vals))
            require(sum(lifted_vals) > sum(vals), "no finite-p isometry")
            parts = [sv_sq(flatten(b,(j,n,k),r)) for r in range(3)]
            sv = sv_sq(c)
            rhs = 0.
            for r in range(len(sv)):
                if r < len(vals):
                    rhs += vals[r]*max([s[r] if r < len(s) else 0. for s in parts])
                require(sum(sv[:r+1]) <= 64*rhs+1e-10, "mixed split")


    def eliminated_rows():
        # Recompute (39) in two ways, on signed scalar combinations. The
        # fallback is a Gaussian score with zero residual and full propagation.
        t = [6.,2.,1.25,.3,0.]
        p = [1.2,-.1,.3,-.2,.65]
        coeff = [[],[-.9],[.5,.12],[-.4,-.6,.8],[1.,-1.1,.3,.7]]
        def f(arg):
            return .5*math.tanh(.5*arg)
        for S in (1.,2.,16.,128.):
            w = [sqrt(S+2*u) for u in t]
            r = [sqrt(S)/y for y in w]
            v = [sqrt(2*u*S)/(S+2*u) for u in t]
            for keep in ([0,1,2,3],[0,2,3],[1,2],[0,3],[]):
                rows = list(range(5))
                A,B = {},{}
                for j in rows:
                    A[j] = p[j]/w[j]
                    B[j] = [0.]*5
                    for i in rows:
                        if i >= j:
                            break
                        mult = coeff[j][i]/w[j]
                        fact = -mult*sqrt(2*t[i])/w[i]
                        A[j] += fact*A[i]
                        B[j][i] += mult
                        for s in range(i):
                            B[j][s] += fact*B[i][s]
                for a,b,z in [(1.1,1.4,3.),(.15,-2.,-1.),(.5,0.,0.)]:
                    replies, hh = {}, {}
                    for j in rows:
                        x = p[j]*z+sum(coeff[j][i]*value for i,value in replies.items())
                        # Compute the physical mixture score by Bayes' rule.
                        num = den = 0.
                        for prob,pm in ((.5+f(-b),1),(.5-f(-b),-1)):
                            mu = sqrt(S)*a*(pm/2-f(-b))
                            wt = prob*math.exp(-.5*((x-mu)/w[j])**2)
                            num += wt*(mu-x)/w[j]**2
                            den += wt
                        actual = sqrt(2*t[j])*num/den
                        fallback = -sqrt(2*t[j])*x/w[j]**2
                        require(abs(actual-fallback) <= .5*a+1e-12, "fallback bound")
                        replies[j] = actual if j in keep else fallback
                        h = A[j]*z+sum(B[j][i]*a*v[i]*(
                            f(a*r[i]*hi+a*a*r[i]**2*f(-b)-b)-f(-b))
                            for i,hi in hh.items() if i in keep)
                        near(x/w[j],h)
                        hh[j] = h
        # Fixed level over a much longer list of dyadic scales.
        for t0 in (1.e-18, .5, 1., 33., 2.e18):
            wsum = sum(sqrt(2*t0/S)/(1+2*t0/S) for S in
                       (2.**j for j in range(-120,120)))
            require(wsum < 2/(1-1/sqrt(2)), "dyadic summation")


    def schedule_and_error_budget():
        # Log units avoid evaluating d, K0 or any exponentially small time.
        for A, C in [(1., .015625), (2., 1.), (8., 9.)]:
            beta = min(1., C)/1000
            ds = A+C+10
            mass = 40*ds
            R = 100001*mass/beta
            theta = beta/(100*mass)
            require(40*beta < C and 20*beta < C and 12*beta < 6*ds, "marks")
            order = int((12*ds+2)/(2*beta))+1
            require(2*beta*order > 12*ds+2, "stencil")
            count = 2+ceil(ds/beta)
            require(2*beta*count > ds and 10*ds-1 > 4*ds, "restarts")
            for L in (1e14, 1e17, 1e21):
                jmax = ceil(log(mass*L/R)/math.log1p(theta))
                require(R*exp((jmax-1)*math.log1p(theta)) < mass*L
                        <= R*exp(jmax*math.log1p(theta)), "geometric endpoint")
                # Sum before ceiling and the corresponding schedule integral.
                cont = mass*L/R * (-math.expm1(-(jmax+1)*math.log1p(theta)))
                near(cont, mass*L*(1/R-1/(R*exp((jmax+1)*math.log1p(theta)))))
                bound = mass*L/R*(1+theta)/theta
                require(cont*(1+theta)/theta <= bound*(1+1e-14), "prefix budget")
                for j in [0, 1, jmax//2, jmax-1, jmax]:
                    W = R*exp(j*math.log1p(theta))
                    n = ceil(mass*L/W)
                    m = 1 << (8*n-1).bit_length()
                    require(1 <= n <= ceil(L) and 8*n <= m < 16*n, "orders")
                    require(W*n >= mass*L*(1-1e-14)
                            and (m-2*n-1)*W/2 >= (6*ds+beta/10)*L, "tail")
                    require(log(n)+.5*L-W*n < -10*ds*L, "integral remainder")
                    require(200*n*log(4*math.e) <= beta*L/10, "interpolation")
                    if j < jmax:
                        require(n*(theta*W+log(4*math.e)) <= beta*L/5, "extension")
                    for k in [2, m//2, m]:
                        lr = -beta*L/k
                        loss = 8*k*log(4*math.e)-(k-1)*lr
                        require(loss <= 1.1*beta*L and loss-6*beta*L <= -4*beta*L
                                and loss+(8*k+1)*lr <= -4*beta*L, "short radius")
                        # Omitting the index shift can charge a whole high power.
                        if k == 2 and m >= 32:
                            require(-(m-2)*lr > 6*beta*L, "unshifted loss")
                J = ceil(A*L)
                n0 = ceil(13*sqrt(L))
                h = 1/n0
                near(J*n0*h, J)
                near(J*n0*(2*h)**2/(4*h), J)
                require(log(J*n0*L*log(L))+(40*beta-C)*L < 0, "mark absorption")
                lo = -(2*A+2)*L-log(2.)
                goal = log(2)+(1+2*A)*L
                it = ceil((goal-lo)/log(2))
                require(it <= (4*A+4)*L/log(2)+5, "endpoints")
                require(.5*(log(2)+L-log(8)-goal) <= -A*L+1, "initial translation")
                require(L+.5*(lo-log(2)) <= -A*L+1, "final translation")
        # Explicit geometric list at reduced constants. Directly compare its sum.
        for M, R, theta in [(43., 5., .25), (925., 7., .03), (173., 6., .11)]:
            ws = [R]
            while ws[-1] < M:
                ws.append(ws[-1]*(1+theta))
            ns = [ceil(M/u) for u in ws]
            require(ns[-1] == 1 and all(x >= y for x,y in zip(ns,ns[1:])),
                    "nested degrees")
            require(sum(ns) <= len(ns)+(M/R)*(1+theta)/theta, "sum of ceilings")
            for w, v, n in zip(ws,ws[1:],ns):
                require(n*(v-w) <= 2*theta*M+1e-9, "logarithmic jump")


    def ev(coef, x):
        y = 0
        for v in reversed(coef):
            y = y*x+v
        return y


    def interp(xs, vals, keep=None):
        """Newton divided differences, then convert the needed low powers."""
        vals = list(vals)
        n = len(xs)
        if keep is None:
            keep = n
        for j in range(1,n):
            for i in range(n-1,j-1,-1):
                vals[i] = (vals[i]-vals[i-1])/(xs[i]-xs[i-j])
        out = [vals[-1]]
        for i in range(n-2,-1,-1):
            out = [vals[i]-xs[i]*out[0]] + [
                out[k-1] - (out[k]*xs[i] if k < len(out) else 0)
                for k in range(1,min(keep,len(out)+1))]
        return out


    def conv(a,b):
        out = [0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                out[i+j] += x*y
        return out


    def short_product():
        for degree in range(1,12):
            for left in [0,Q(1,2)]:
                xs = [left+(1-left)*Q(i,degree) for i in range(degree+1)]
                cards = [interp(xs,[int(j == i) for j in range(len(xs))])
                         for i in range(len(xs))]
                require(sum(abs(v) for a in cards for v in a)
                        <= (4*math.e/(1-left))**degree, "cardinal norm")
                for k in range(degree+1):
                    require(interp(xs,[x**k for x in xs]) == [
                        int(k == j) for j in range(degree+1)], "moment interpolation")
        for k in [1,2,3,5,7]:
            # d^(-beta) is eps. Exact root so r is rational.
            r = Q(1,10000)
            eps = r**k
            xs = [r*Q(i,8*k) for i in range(8*k+1)]
            a = [Q((-1)**j, 2**j) for j in range(9*k+3)]
            u = [Q(2-3*j,j+3) for j in range(k)]
            truth = conv(a,u)
            norm = sum(map(abs,u))
            vals = [ev(u,x)*ev(a,x)+norm*eps**6*(-1)**i
                    for i,x in enumerate(xs)]
            data = interp(xs,vals,k)
            diff = sum(abs(c-v) for c,v in zip(data,truth))
            tail = sum(map(abs,truth[8*k+1:]))*r**(8*k+1)
            multiplier = Q(11**(8*k),1)*r**(1-k)
            require(diff <= multiplier*(norm*eps**6+tail), "contaminated product")
            require(diff <= norm*eps**4 and diff > 0, "relative error")
            clean = interp(xs,[ev(truth[:8*k+1],x) for x in xs],k)
            require(clean == truth[:k], "low coefficient identity")
        # Same absolute additive error after each rescaling would not be relative.
        eps = Q(1,1000)
        require(eps**6 > eps**4 * eps**3, "normalization needed")


    def block_solve(work, prod, add, scale, time):
        """Generic implementation of (24). The product callback sees only the left half."""
        m = len(work)
        require(m > 0 and m & (m-1) == 0, "binary grid")
        def walk(l,k):
            if k == 1:
                return
            mid = l+k//2
            walk(l,k//2)
            est = prod(work[l:mid], k, l)
            for j in range(mid,l+k):
                work[j] = add(work[j],scale(est[j-1-l],time/j))
            walk(mid,k//2)
        walk(0,m)
        return work


    def recurrence():
        # Noncommuting exact matrix polynomial, with a worst-sign block perturbation.
        def add(x,y):
            return tuple(a+b for a,b in zip(x,y))
        def scale(x,t):
            return tuple(a*t for a in x)
        def nrm(x):
            return sum(map(abs,x))
        zero = (Q(0),Q(0))
        def apply(j,u):
            x,y = u
            v = (x+2*y,y) if j%2 else (-x,2*x-y)
            return scale(v,Q(1,2**(j+1)))
        require(apply(1,apply(0,(0,1))) != apply(0,apply(1,(0,1))), "noncommutation")
        T = Q(1,16)
        for m in (8,16,32,64):
            b = [(Q(2*j-1,3**j),Q((-1)**j,4**j)) if j <= m//4+1 else zero
                 for j in range(m)]
            def step(data,j):
                z = zero
                for i in range(j):
                    z = add(z,apply(j-i-1,data[i]))
                return add(b[j],scale(z,T/j)) if j else b[j]
            ref = []
            for j in range(m):
                ref.append(step(ref,j))
            for tol in [Q(0),Q(1,10**6)]:
                visited = []
                sizes = []
                def prod(left,k,l):
                    out = [zero]*k
                    for i,u in enumerate(left):
                        for j in range(k-i):
                            out[j+i] = add(out[j+i],apply(j,u))
                    out[k-2] = add(out[k-2], (tol*sum(map(nrm,left)),0))
                    sizes.append(k)
                    visited.extend((i,j) for i in range(l,l+k//2)
                                   for j in range(l+k//2,l+k))
                    return out
                got = block_solve(list(b),prod,add,scale,T)
                require(sorted(visited) == [(i,j) for i in range(m) for j in range(i+1,m)],
                        "triangular partition")
                require(sum(sizes) == m*(m.bit_length()-1) and len(sizes)==m-1,
                        "query count")
                residual = sum(nrm(add(step(got,j),scale(u,-1))) for j,u in enumerate(got))
                diff = sum(nrm(add(x,scale(y,-1))) for x,y in zip(ref,got))
                require(residual <= T*tol*(m.bit_length()-1)*sum(map(nrm,got)),
                        "residual sum")
                require(3*diff <= 4*residual and (diff>0) == bool(tol),
                        "nonamplifying recurrence")



    def gauss01(n):
        """Gauss-Legendre quadrature, Decimal at the current precision."""
        def leg(x):
            p,q = D(1),x
            for j in range(2,n+1):
                p,q = q,((2*j-1)*x*q-(j-1)*p)/j
            return q,n*(x*q-p)/(x*x-1)
        grid = []
        for i in range(1,n+1):
            x = D(str(math.cos(pi*(i-.25)/(n+.5))))
            for _ in range(10):
                v,der = leg(x)
                x -= v/der
            v,der = leg(x)
            require(abs(v) < D("1e-60"), "Legendre root")
            grid.append(((1+x)/2, 1/((1-x*x)*der*der)))
        return list(zip(*sorted(grid)))


    def gauss_integrated():
        with localcontext() as ctx:
            ctx.prec = 95
            for n in (2,3,5,9,17):
                xs,ws = gauss01(n)
                require(min(ws)>0, "positive")
                for j in range(2*n):
                    require(abs(sum(w*x**j for x,w in zip(xs,ws))-D(1)/(j+1))
                            < D("1e-75"), "Gauss moment",n,j)
                data = [D(((-1)**i)*(i+2)) for i in range(n)]
                a = interp(xs,data)
                t2 = sum(v/(j+1) for j,v in enumerate(conv(a,a)))
                bound = sum(w*y*y for w,y in zip(ws,data))
                require(abs(t2-bound) < D('1e-60'), "integrated norm")
                integral = [D(0)]+[v/(j+1) for j,v in enumerate(a)]
                for i in range(65):
                    require(ev(integral,D(i)/64)**2 <= bound, "sup primitive")


    def numerical_panel():
        # Reduced orders and radii. Real evaluations only, no true Jacobian used.
        # An independent draw for each stencil, fixed across radii in the stencil.
        with localcontext() as ctx:
            ctx.prec = 138
            s = D("1.5")
            H = D(".01")
            a0 = D("1e-12")
            sigma = D("1e-26")
            c0 = (4,-6,4,-1)
            grids = {n:gauss01(2*n+1)[0] for n in (1,2)}
            def run(x0, mixture, eps, seed, check_ratios=False):
                rng = random.Random(seed)
                x = D(str(x0))
                P = [x]
                prev = H/4
                calls = 0
                errors = []
                # Two increasing prefixes then one final uncompressed correction.
                for T,n,last in [(H/4,1,False),(H,2,False),(H,2,True)]:
                    P = [c*(T/prev)**j for j,c in enumerate(P)]
                    prev = T
                    def score(t,y):
                        nonlocal calls
                        z = D(str(rng.gauss(0,1)))
                        ans = D(0)
                        if check_ratios:
                            # Exact scalar Gaussian reverse flow at this request.
                            ref = x*((1+2*(s-T*t))/(1+2*s)).sqrt()
                        for i,c in enumerate(c0,1):
                            r = sigma*i/len(c0)
                            if check_ratios:
                                shift = (y-ref)/r
                                require(z*shift+shift*shift/2 <= 1, "probe likelihood")
                            v = s-T*t+r*r/2
                            w = 1+2*v
                            u = y+r*z
                            post = (1/(1+(D(".8")-(u-D(".5"))/w).exp())
                                    if mixture else 0)
                            er = 0
                            if eps:
                                er = eps*(1 if int(u*100003)%2 else -1)/(2*v).sqrt()
                            ans += c*((post-u)/w+er)
                            calls += 1
                        return ans
                    ts = grids[n]
                    z = [score(t,ev(P,t)) for t in ts]
                    b = [x]+[T*c/(j+1) for j,c in enumerate(interp(ts,z))]
                    for j,c in enumerate(P):
                        b[j] -= c
                    def prod(left,k,l):
                        norm = sum(map(abs,left))
                        v = [c/norm if norm else D(0) for c in left]
                        r = D("0.12")**(D(1)/k)
                        pts = [r*i/(8*k) for i in range(8*k+1)]
                        values = []
                        for t in pts:
                            p = ev(P,t)
                            values.append((score(t,p+a0*ev(v,t))-score(t,p))/a0)
                        return [norm*c for c in interp(pts,values,k)]
                    m = 1 << (8*n-1).bit_length()
                    U = block_solve(b+[D(0)]*(m-len(b)),prod,
                                    lambda a,b:a+b,lambda a,b:a*b,T)
                    for i,val in enumerate(P):
                        U[i] += val
                    if last:
                        P = U
                    else:
                        xs = [D(i)/n for i in range(n+1)]
                        P = interp(xs,[ev(U,t) for t in xs])
                    y = float(sum(P))
                    def cdf(v,x):
                        p = 1/(1+exp(.8)) if mixture else 0
                        return sum(w*.5*math.erfc((mu-x)/sqrt(2+4*v))
                                   for mu,w in [(0,1-p),(1,p)])
                    errors.append(abs(cdf(float(s-T),y)-cdf(float(s),x0)))
                count = 0
                for n in (1,2,2):
                    m = 1 << (8*n-1).bit_length()
                    count += len(c0)*(2*n+1+2*(8*m*(m.bit_length()-1)+m-1))
                require(calls==count,"real probe count",calls,count)
                return sum(P),errors
            # For exact Gaussian scores the same schedule is linear in x, and
            # cancels the shared odd jitter part exactly. Check the added kick.
            y0,_ = run(0.,False,D(0),1)
            y1,_ = run(1.,False,D(0),2)
            y2,_ = run(-2.,False,D(0),3)
            y0,y1,y2 = map(float,(y0,y1,y2))
            near(y2-y0,-2*(y1-y0),1e-12)
            near(y0,0.,1e-12)
            near((y1-y0)**2*float(1+2*s)+float(H),float(1+2*s-H),1e-11)
            for x in (-1.25, .5, 3.):
                y,errs = run(x,True,D(0),43)
                altered,errs2 = run(x,True,D("1e-98"),43)
                require(max(errs)<1e-7 and errs[-1]<2e-11, "mixture CDF",x,errs)
                require(0 < abs(altered-y)<D("1e-9") and errs2[-1]<2e-10, "Borel field",x,errs2)


            # One run with a nontrivial jitter radius well above all shifts.
            # This checks the likelihood condition at every real probe.
            H = D('1e-8')
            sigma = D('1e-5')
            c0 = [(-1)**(i-1)*comb(21,i) for i in range(1,22)]
            val,_ = run(1.25,False,D('1e-98'),561,True)
            ref = D('1.25')*((1+2*(s-H))/(1+2*s)).sqrt()
            require(abs(val-ref) < D('1e-27'), "marked Gaussian finite trajectory",val-ref)


    def tilt_moments():
        # Verify the centered perturbation using conditional heat convolution,
        # and compute the real and imaginary first variations independently.
        def integral_gauss(fun, n=320):
            h = 20/n
            return sum(h*exp(-z*z/2)/sqrt(2*pi)*fun(z)
                       for z in (-10+(i+.5)*h for i in range(n)))
        for w in (.9,2.7,4.6):
            def f(r,x):
                return exp(-(1-r*r)*w*w/2)*cmath.exp(1j*r*w*x)-exp(-w*w/2)
            def fp(r,x):
                return 1j*w*r*(f(r,x)+exp(-w*w/2))
            for r in (0.,.15,.73,1.):
                near(integral_gauss(lambda z:f(r,z)),0.)
                for x in (-2.,.1,1.5):
                    near(integral_gauss(lambda z:f(1,r*x+sqrt(1-r*r)*z)),f(r,x))
                    delta = .00015
                    # Normalized score at correlated noisy observation from Bayes.
                    for part in (lambda y:y.real, lambda y:y.imag):
                        def bayes(z):
                            return 1+delta*part(f(1,r*x+sqrt(1-r*r)*z))
                        num = integral_gauss(lambda z:z*bayes(z))
                        den = integral_gauss(bayes)
                        truth = delta*sqrt(1-r*r)*part(fp(r,x))/(1+delta*part(f(r,x)))
                        near(r*num/den,truth)
                for u in (.5*w,.87*w,w):
                    lhs = integral_gauss(lambda z:cmath.exp(-1j*u*z)*f(r,z))
                    near(lhs,exp(-.5*(w*w+u*u))*math.expm1(w*u*r))
                    for rho in (-1.,-.61,0.,.29,1.):
                        # Average over the perpendicular Gaussian analytically.
                        val = integral_gauss(lambda z:cmath.exp(-1j*u*rho*z)*fp(r,z))
                        val *= -1j*u*sqrt(1-r*r)*exp(-.5*u*u*(1-rho*rho))
                        near(val,u*w*r*sqrt(1-r*r)*exp(-.5*(w*w+u*u)+w*u*r*rho))
            # Finite perturbation, with the orthogonal direction integrated analytically.
            r,u,rho = .6,.75*w,-.4
            def finite(delta):
                def fn(z):
                    def tilted(part):
                        d = delta*sqrt(1-r*r)*part(fp(r,z))/(1+delta*part(f(r,z)))
                        return cmath.exp(-1j*u*d)
                    return cmath.exp(-1j*u*rho*z)*(
                        tilted(lambda y:y.real)+1j*tilted(lambda y:y.imag))
                return exp(-u*u*(1-rho*rho)/2)*integral_gauss(fn)
            dt = 1.e-5
            deriv = (finite(dt)-finite(-dt))/(2*dt)
            near(deriv,u*w*r*sqrt(1-r*r)*exp(-.5*(w*w+u*u)+w*u*r*rho),2.e-9)
        # Uniform Hessian promise, Gaussian control and exponential losses.
        for L in (1.e3,5.e4,1.e6):
            mu = .0001
            m = ceil(100*mu*L)
            for k in range(int(mu*L)+1):
                require(math.lgamma(1+k)-k*log(mu*L)<=1e-9,"coefficient rescaling")
            require((-.05+.002+mu)<-.04, "first variation")
            require(-.04*L+m*log(8*math.e)<-.003*L, "measured error")
            require(.001*L+mu*L+(m+1)*log(math.e/100)+m*log(8*math.e)<-.003*L,
                    "exponential tail")
            require(-.003+mu*log(9)<0, "Chebyshev loss")
            for S in (2.,4.,128.,65536.):
                for u in (1.,.02,.0001):
                    var = 1+(S-1)*u
                    r2 = S*u/var
                    require(4*exp(-.05*L)*mu*L*r2 <= (S-1)*u, "OU perturbation")
        # Exact recovery of a truncated exponential moment difference on [1/2,1].
        for m in (3,6,10,17):
            rj = Q(7,9)
            loc = [Q(-1,3),Q(4,9),0,Q(2,5)]
            wt = [Q(-2,11),Q(1,2),Q(3,7),Q(-3,10)]
            a = Q(m,3)
            def taylor(x):
                return sum(x**k/fac(k) for k in range(m+1))
            xs = [Q(m+i,2*m) for i in range(m+1)]
            data = [sum(rj*(a*x*rj)**k/fac(k+1) for k in range(m+1))
                    -sum(c*taylor(a*x*y) for c,y in zip(wt,loc)) for x in xs]
            co = interp(xs,data)
            for j in range(m+1):
                require(co[j]*fac(j)/a**j == rj**(j+1)/(j+1)
                        -sum(c*y**j for c,y in zip(wt,loc)), "tilted moments")


    def record_tests():
        def cheb(x,k):
            a,b = 1,x
            for _ in range(k):
                a,b = b,2*x*b-a
            return a
        for R in (Q(1,4),Q(1,2),Q(2,3)):
            prev,cur = [1],[0,1/R]
            for k in range(1,14):
                poly = conv(cur,cur)
                require(sum(map(abs,poly))<=9**(2*k),"record polynomial")
                for j in range(-20,21):
                    x = R*j/20
                    require(0<=ev(poly,x)<=1 and ev(poly,x)==cheb(x/R,k)**2,
                            "signed projected nodes")
                for new in [R+Q(1,5000),R+Q(1,10),Q(1)]:
                    delta = float(new-R)
                    area = sum(v*new**(i+1)/(i+1) for i,v in enumerate(poly))
                    require(float(area) >= delta/8*exp(k*sqrt(delta)), "record integral")
                prev,cur = cur,[x-y for x,y in zip([0]+[2*z/R for z in cur],prev+[0,0])]
        # Crossing and dyadic counting with nonmonotone and repeated levels.
        rng = random.Random(SEED+12)
        ts = [2**rng.uniform(-10,75) for _ in range(750)]+[.1,29.,29.,6.,1.e-6]
        scales = [2**i for i in range(70)]
        count = 0
        for S in scales:
            vals = [1/sqrt(1+2*t/S) for t in ts]
            local = sum(.25<=r<=.75 for r in vals)
            count += local
            R, jumps = .25,[]
            for r in vals+[1.]:
                if r>R:
                    jumps.append(r-R)
                    R = r
                    if R>=.75:
                        break
            require(local+1>=len(jumps) and sum(jumps) >= .5-1e-12,"crossing")
        require(count <= 6*len(ts),"overlap")
        for t in ts:
            hits = [S for S in scales if .25<=1/sqrt(1+2*t/S)<=.75]
            require(len(hits)<=6 and all(7/18<=t/S<=15/2 for S in hits),"band")
        # Extension from a zero interval costs exponentially growing weight.
        for k in range(2,20):
            x = 1+1/k
            near(cheb(x,k),math.cosh(k*math.acosh(x)))
        # A literal counterexample to scalar monotonicity from CDF tests with
        # two starts. The derivative in the first seed vanishes everywhere.
        for t in (-2.,-.3,.4,1.8):
            near(exp(-t*t/2),exp(-.5*((0*t)**2+(1*t)**2)))


    def logistic_endpoint():
        def tc(x,k):
            a,b = 1,x
            for _ in range(k):
                a,b = b,2*x*b-a
            return a
        # Test the contour reconstruction for the new moving Chebyshev endpoint.
        for lam,L,R,r,k in [(8.,18.,.33,.65,2),(13.,50.,.53,.71,4),
                            (16.,65.,.29,.32,3)]:
            w = pi/lam
            def fun(z):
                y = cmath.tanh(lam*(z-R)/8)
                require(abs(y)<=1+1e-12,"strip modulus")
                return cmath.exp(-L*(z-r)**2)*tc(1+2*y,k)**2
            n = 2400
            dt = 6/n
            grid = []
            for j in range(n):
                x = -3+(j+.5)*dt
                v = fun(x+1j*w)
                near(v.conjugate(),fun(x-1j*w))
                require(abs(v)<=7**(2*k)*exp(L*w*w-L*(x-r)**2)+1e-120,
                        "contour growth")
                grid.append((x,lam/pi*v.imag*dt))
            for s in [-.3,0.,R*.8,R,r,1.]:
                value = fsum(y/(1+exp(lam*(x-s))) for x,y in grid)
                near(value,fun(s).real,1e-8)
                if s<=R:
                    require(abs(fun(s))<=1+1e-14,"old nodes")
            area = fsum(fun((j+.5)*r/n).real for j in range(n))*r/n
            low = min((r-R)/2,1/sqrt(L))/(4*math.e)
            require(area>low*exp(.2*k*sqrt(min(1,lam*(r-R)))), "mixture area")
            for sign in (-1,1):
                for b in (-2.,0.,1.7):
                    def g(x):
                        return .5+.5*math.tanh(x/2)
                    for s in (0.,R,r,-r):
                        near(g(sign*lam*s-b)-g(-b),sign*(g(lam*s-sign*b)-g(-sign*b)))
                    p = fsum(g(sign*lam*r*(j+.5)/n-b) for j in range(n))*r/n
                    exact = (math.log1p(exp(sign*lam*r-b))-math.log1p(exp(-b)))/(sign*lam)
                    near(p,exact,1e-7)
        # Asymptotic exponent margins in the real extrapolation and strip bound.
        require(-.08+.001*log(6*math.e)<-.06 and
                .001*log(1200*math.e)-.1<-.06 and
                .002*log(7)<.004 and -.05<-.04,"mixture budget")
        for gamma in (0.,.25,.5,.95):
            for L in (100.,1.e6,1.e16):
                tau = 4*L**gamma
                rho = exp(-100)/(1+tau)
                require(2*rho*tau<=2*exp(-100), "monotone recursion")
                lam = .01*sqrt(rho*L)
                near(pi*pi*L/(lam*lam),1e4*pi*pi*(1+tau)*exp(100))



    def many_nearby_rows():
        # The polynomial in Y in (35), including repeated and endpoint zeros.
        def tc(x,b):
            a,y = 1,x
            for _ in range(b):
                a,y=y,2*x*y-a
            return a
        def xlog(x):
            return 0. if x==0. else x*(log(abs(x))-1)
        for a in [1.,1.9,2.,2.5,2.99999,3.,4.,6.,7.,1000.]:
            # Analytic integral of log((1+a)/|y-a|), y in [2,3].
            price = log(1+a)-xlog(3-a)+xlog(2-a)
            require(price < 4 and (a<=6 or price<=log(7/3)), "cost of a root")
        require(log(7)+2<4 and 2*log(2)-8/16 > .8,"Jensen constants")
        for L in (1.e12,1.e15,1.e18):
            for logT in (0., log(L), 1.e-10*L):
                log1T = logT+math.log1p(exp(-logT))
                k = ceil(12*(log(L)+log1T))
                M = int(.0001*L)
                b = M//(4*k)
                require(b>=100 and b>=M/(8*k) and 2*b*(k+k//16)<=M,
                        "root and degree budget")
                require(.8*k-log(6)-2*log(b)-.5*log(L)>log(3)+log1T,"growth")
        for slope in [1.,2.,9.]:
            for b in (100,121,260):
                r = .612
                gap = 64/(slope*b*b)
                R = r-gap
                def x(s):
                    return (1+(s-R)/2 if slope==1 else
                            1+2*math.tanh(slope*(s-R)/8))
                def y(s):
                    return tc(x(s),b)
                require(y(r)>3 and x(r)>=1+8/(b*b)-1.e-14,"endpoint growth")
                for j in range(80):
                    u = -1+(R+1)*j/79
                    require(abs(y(u))<=1+1e-10,"old strip")
                def inv(v):
                    du = math.cosh(math.acosh(v)/b)-1
                    return R+(2*du if slope==1 else 8*math.atanh(du/2)/slope)
                for v in (2.,2.4,3.):
                    pt = inv(v)
                    near(y(pt),v,1e-9)
                    h = gap/100000
                    require((y(pt+h)-y(pt-h))/(2*h) <= 3*slope*b*b, "derivative")
                roots = [2.,2.16,2.16,2.75,3.,4.]
                k = 16*len(roots)
                def P(v):
                    return v**(2*k)*math.prod(((v-a)/(1+a))**2 for a in roots)
                require(all(P(a)==0. for a in roots),"annihilation")
                require(all(0<=P(j/20)<=1 for j in range(-20,21)), "normalization")
                lo,hi = inv(2),inv(3)
                area = (hi-lo)/500*fsum(P(y(lo+(i+.5)*(hi-lo)/500)) for i in range(500))
                require(area>exp(2*k*log(2)-8*len(roots))/(3*slope*b*b),
                        "endpoint integral")
                # Thresholds below the output and counting disjoint bands.
                intervals = [(v-gap,v) for v in
                             (.4+2*gap*j for j in range(int(.3/(2*gap))+1))]
                require(intervals[0][0]>=.25 and intervals[-1][1] <=.75 and
                        len(intervals)*gap >=.15-1e-13 and all(x1<x2 for
                        (_,x1),(x2,_) in zip(intervals,intervals[1:])), "disjoint bands")
        # Reconstruct an analytic test with both a repeated near node and a far node.
        # A small degree keeps cancellation in contour integration moderate.
        lam,L,R,r,b = 10.,28.,.48,.55,2
        h = pi/lam
        def Y(z):
            return tc(1+2*cmath.tanh(lam*(z-R)/8),b)
        ys = [Y(s).real for s in (.512,.512,.543)]
        def H(z):
            v = Y(z)
            return cmath.exp(-L*(z-r)**2)*v**2*math.prod(((v-y)/(1+y))**2 for y in ys)
        n = 2600
        grid = [(-3+(j+.5)*6/n) for j in range(n)]
        vals = [H(v+1j*h).imag * lam/pi*6/n for v in grid]
        for s in [-.8,.18,R,.512,.543,r,.68]:
            recon = fsum(a/(1+exp(lam*(v-s))) for a,v in zip(vals,grid))
            near(recon,H(s).real,1.e-7)
            if s in (.512,.543):
                near(H(s),0.)
        # A high-degree equispaced interpolant need not work at modest precision.
        # The first coefficient of the j-th internal cardinal on the m-grid.
        for m in range(2,13):
            xs = [Q(i,m) for i in range(m+1)]
            for j in range(1,m+1):
                co = interp(xs,[Q(i==j) for i in range(m+1)])
                require(co[1]==(-1)**(j+1)*Q(m,j)*comb(m,j), "cardinal instability")
        require(2*comb(256,128)>10**75, "large coefficient")


    def prefix_rule():
        # Feasible finite low-order prefix rules on a mesh of order log(n)/n^2.
        # The existence argument uses only the minimal l1 norm, not these choices.
        for n in range(2,10):
            cells = ceil(8*n*n/log(math.e*n))
            for j in sorted({(cells+1)//2, 2*cells//3, cells-1, cells}):
                u = Q(j,cells)
                require(Q(1,j)<=log(math.e*n)/(4*n*n), "relative mesh")
                # Approximate Lobatto nodes on this prefix, excluding the endpoint.
                ids = [min(j-1, round(j*(1-math.cos(pi*i/(n-1)))/2))
                       for i in range(n)]
                require(max(ids)<j and len(set(ids))==n,"strict prefix")
                xs = [Q(i,cells) for i in ids]
                wt = []
                for i in range(n):
                    co = interp(xs,[int(t==i) for t in range(n)])
                    wt.append(sum(c*u**(v+1)/(v+1) for v,c in enumerate(co)))
                require(sum(map(abs,wt))<2*u,"bounded example")
                for v in range(n):
                    require(sum(w*x**v for w,x in zip(wt,xs))==u**(v+1)/(v+1),
                            "prefix integral")
        # Cost is tied to having earlier positions available. Repeating identical
        # oracle replies with large opposite coefficients has no effect on values.
        for A in [10**5,10**70]:
            e = Q(17,31)
            v = Q(2,5)
            require(A*e-A*e==0 and 2*v*A>A//2,"large formal responses")
        # Absolute constants in the moment and probe comparisons.
        for i in range(-100,101):
            z = i/1000
            require(-z-.5*math.log1p(-2*z) <= 4*z*z+1.e-16,"normal mgf")
        # Evaluate the stopped likelihood bound for a positive integrand using
        # its Gaussian Laplace transform restricted to the likelihood half-line.
        for a in [.05,.4,.9,1.4,-.3]:
            for b in [-1.2,.2,1.]:
                lim = (1-a*a/2)/a
                prob = .5*math.erfc(-math.copysign(1,a)*(lim-b)/sqrt(2))
                require(exp(a*b+.5*b*b)*prob <= math.e*exp(.5*b*b),
                        "likelihood on nonnegative data")

    tests = (contractions, carried_slots, gaussian_propagation, jet_equations,
             counting, mixture_coefficient, stencil_and_marks, schedule_and_error_budget,
             short_product, recurrence, gauss_integrated, numerical_panel, reflection,
             tilt_moments, record_tests, scalar_path, eliminated_rows, logistic_endpoint,
             many_nearby_rows, prefix_rule)
    for test in tests:
        before = _checked
        test()
        if _checked <= before:
            raise AssertionError(("empty test", test.__name__))
        print("ok  %s (%d conditions)" % (test.__name__, _checked-before))
    return len(tests)


def curvature_checks_suite():
    """Precision, curvature and auxiliary approximation tests. Local names keep the fixtures independent."""
    from decimal import Decimal as D, localcontext
    from fractions import Fraction as Q
    from math import (log, exp, ceil, sqrt, log1p, factorial, comb, pi, sin, cos,
                      fsum, prod, floor)
    import random
    import cmath

    SEED = 3802201


    def check(ok, *where):
        global _checked
        if not ok:
            raise ArithmeticError(where)
        _checked += 1


    def close(x, y, tol=1e-10):
        check(abs(x-y) <= tol*max(1, abs(x), abs(y)), 'close', x, y)


    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))


    def matvec(a, b):
        return tuple(dot(row, b) for row in a)


    def add(x, y):
        return tuple(t+s for t, s in zip(x, y))


    def scale(a, x):
        return tuple(a*t for t in x)


    def norm1(x):
        return sum(map(abs, x))


    def mm(a, b):
        return tuple(tuple(dot(x, y) for y in zip(*b)) for x in a)


    def eye(n):
        return tuple(tuple(Q(i == j) for j in range(n)) for i in range(n))


    def shift(a, r):
        return tuple(add(row, scale(r, e)) for row, e in zip(a, eye(len(a))))


    def inv(a):
        n = len(a)
        w = [list(row)+list(e) for row, e in zip(a, eye(n))]
        for j in range(n):
            u = next(i for i in range(j, n) if w[i][j])
            w[u], w[j] = w[j], w[u]
            w[j] = [x/w[j][j] for x in w[j]]
            for i in range(n):
                if i != j:
                    w[i] = [x-y*w[i][j] for x, y in zip(w[i], w[j])]
        ans = tuple(tuple(row[n:]) for row in w)
        check(mm(a, ans) == eye(n), 'inverse')
        return ans


    def ev(a, t):
        value = 0
        for x in reversed(a):
            value = value*t+x
        return value


    def polyprod(a, b):
        v = [0]*(len(a)+len(b)-1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                v[i+j] += x*y
        return v


    def interp(x, y):
        """Newton interpolation, matching the rational or Decimal input."""
        c = list(y)
        for k in range(1, len(c)):
            for i in reversed(range(k, len(c))):
                c[i] = (c[i]-c[i-1])/(x[i]-x[i-k])
        v = [c[-1]]
        for i in reversed(range(len(x)-1)):
            v = polyprod(v, [-x[i], 1])
            v[0] += c[i]
        return v


    def cache_and_masks():
        # An adaptive list with exact and very close pairs. Every dyadic grid
        # through depth 40 collides, the sufficiently fine one couples exactly.
        pts = [(Q(1), Q(1)), (Q(1), Q(1)+Q(1, 2**57)), (Q(1), Q(1))]
        def simulate(depth):
            records, cache, cells = [], {}, {}
            for i in range(10):
                p = pts[i] if i < len(pts) else (Q(1+i), Q(records[-1], i+3))
                if p not in cache:
                    key = p if depth is None else tuple(floor(v*2**depth) for v in p)
                    cache[p] = cells.setdefault(key, len(cells)+1)
                records.append(cache[p])
            return records
        fine = simulate(None)
        check(fine[0] == fine[2] != fine[1] and simulate(57) == fine, 'cache')
        check(simulate(40) != fine, 'coarse partition must be able to fail')

        # Physical rows with arbitrary start coefficients, signed updates,
        # failed rows and coordinate masks. Compare elimination at each scale.
        rng = random.Random(SEED)
        p, n = 5, 12
        eta = Q(1, 733)
        times = [Q(1+i % 4) for i in range(n-1)]+[Q(0)]   # sqrt of added variance
        for S in [1, 4, 32]:
            z = [tuple(Q(rng.randint(-7, 7), 9) for _ in range(p)) for l in range(n)]
            A, B, responses = [], [], []
            passed = [j % 4 != 1 for j in range(n-1)]+[True]
            for j, t in enumerate(times):
                c = tuple(Q(rng.randint(-6, 6), 16) for _ in range(p))
                h = [Q(rng.randint(-4, 4), 5) for _ in range(j)]
                x = tuple(dot(c, w) for w in z)
                ai, bi = c, (Q(0),)*n
                for i in range(j):
                    x = add(x, scale(h[i], responses[i]))
                    fac = -h[i]*times[i]/(S+times[i]**2)
                    ai = add(ai, scale(fac, A[i]))
                    bi = add(bi, scale(fac, B[i]))
                    if passed[i]:
                        bi = add(bi, scale(h[i], eye(n)[i]))
                A.append(ai)
                B.append(bi)
                for i in range(n):
                    check(x[i]-dot(ai, z[i]) == bi[i]*eta, 'marker extraction', i, j)
                    check(abs(bi[i])*eta <= abs(x[i])+norm1(ai), 'marker bound')
                    if not passed[i]:
                        check(bi[i] == 0, 'discarded row')
                score = scale(-t/(S+t*t), x)
                responses.append(add(score, scale(eta*int(passed[j]), eye(n)[j])))
        # Reusing a tag permits exact cancellation.
        check(10**50*eta-10**50*eta == 0 and 10**50*eta > 10**40, 'collision')


    def lower_parameters():
        for L in (1.e16, 1.e20, 1.e32):
            logL = log(L)
            for loss in (0, 9*logL, sqrt(L), 1.e-12*L):
                if loss > 1.e-12*L:
                    continue
                J = floor(L/(4*log(2)))
                q = L**4
                bound = log(q)+log(L+2*L*sqrt(q+1))+log(2*sqrt(J))
                check(bound < 9*logL and 9*logL+loss < 1.e-10*L, 'effective precision')
                check(log(2*J)+12*logL-L*L/2+L+2*loss < -10, 'mask rejection')
                check(12*logL < .49*L and 2*log(q)-12*logL < log(.0001), 'colors')
                k = ceil(12*(logL+9*logL+loss+log(2)))
                b = floor(.0001*L/(4*k))
                check(b >= 100 and 64/b**2 < .1, 'record test budget')
                check(-.05*L+log(2e-4*L) < -.04*L, 'sine curvature')
            for alpha in (.125, .5, .875):
                close(3*logL-log(L**alpha), (3-alpha)*logL)
        for x in (1e-30, .005, .25, 1, 17, 1e15):
            hits = [s for s in range(-200, 201) if .25 <= (1+2*x/2**s)**(-.5) <= .75]
            check(0 < len(hits) <= 6, 'overlap')


    def resolvent_covariance():
        # The two perturbing matrices do not commute. Inverses are exact.
        a = ((Q(2), Q(1, 3)), (Q(1, 3), Q(3)))
        for eps in (Q(1, 7), Q(1, 99991)):
            b = ((Q(3), Q(1, 3)+eps), (Q(1, 3)+eps, Q(4)))
            check(mm(a, b) != mm(b, a), 'noncommutation')
            u = v = eye(2)
            for k in range(1, 13):
                u = mm(u, inv(shift(a, k)))
                v = mm(v, inv(shift(b, k-1)))
                err = sum((x-y)**2 for r, s in zip(u, v) for x, y in zip(r, s))
                check(0 < err <= (eps*k*2**k/factorial(k))**2, 'telescoping', k)


    def coeff_exp_derivatives(mom):
        # Taylor derivatives of log M from M' = M (log M)'.
        out = [Q(0)]
        for n in range(1, len(mom)):
            out.append(mom[n]-sum(comb(n-1, j-1)*out[j]*mom[n-j] for j in range(1, n)))
        return out


    def appell_cumulants():
        # Exact non-Gaussian mgf exp(z^2/2)(1+a cos(z))/(1+a).
        # This is a cosine tilt of the standard normal by a*exp(1/2).
        N = 14
        for m in (1, 2, 5):
            a = Q(1, 10**(80*m))
            zeta = 4*a
            gaussian = [Q(1)]
            for j in range(1, 2*N+1):
                gaussian.append(0 if j % 2 else (j-1)*gaussian[j-2])
            tilt = [1]+[Q(0) if j % 2 else a*(-1)**(j//2)/(1+a) for j in range(1, 2*N+1)]
            moment = [sum(comb(j, i)*gaussian[i]*tilt[j-i] for i in range(j+1))
                      for j in range(2*N+1)]
            app = [[Q(1)]]
            for j in range(1, N+1):
                row = [Q(0)]*j+[Q(1)]
                for k in range(j):
                    for i, x in enumerate(app[k]):
                        row[i] -= comb(j, k)*moment[j-k]*x
                check(dot(row, moment) == 0, 'Appell centering')
                check([h*row[h] for h in range(1, j+1)] ==
                      [j*v for v in app[j-1]], 'Appell derivative')
                app.append(row)
            gram = [[dot(polyprod(u, v), moment) for v in app] for u in app]
            for i in range(1, N+1):
                for j in range(1, N+1):
                    error = gram[i][j]-(factorial(i) if i == j else 0)
                    B = sum(k*2**k*factorial(k)*comb(i, k)*comb(j, k) *
                            max(gram[i-k][i-k], gram[j-k][j-k])
                            for k in range(1, min(i, j)+1))
                    check(abs(error) <= zeta*B, 'covariance recursion')
                    reconstructed = sum(comb(i, l)*comb(j, k)*moment[i-l]*moment[j-k]*gram[l][k]
                                        for l in range(i+1) for k in range(j+1))
                    check(reconstructed == moment[i+j], 'mixed generating function')
            c1 = coeff_exp_derivatives(moment)
            c2 = coeff_exp_derivatives(tilt)
            check(c1[2] == c2[2]+1 and c1[3:] == c2[3:], 'log factorization')
            check(c1[4] != 0, 'genuine perturbation')
            for l in range(3, 2*N+1):
                M2 = prod(min(j, m) for j in range(1, l+1))
                # 10^(-44m) is smaller than exp(-100m).
                check(c1[l]**2*M2 < (Q(factorial(l), 10**(44*m)))**2, 'cumulant')
            # Tensoring with an independent Gaussian leaves rank-one higher
            # cumulants. Orthogonal mixing by a 3-4-5 rotation preserves the norm.
            v = (Q(3, 5), Q(4, 5))
            check(dot(v, v)**12*c1[12]**2 == c1[12]**2, 'split scaling')


    def weights_and_products():
        for m in [1, 2, 3, 9, 40, 120]:
            M2 = [1]
            for j in range(1, 141):
                M2.append(M2[-1]*min(j, m))
            for j in range(141):
                check(log(m)*j-log(M2[j]) <= m+1e-10, 'saturation')
                for h in range(j+1):
                    check(M2[j] <= M2[j-h]*m**h, 'index ratio')
                    check(M2[j] <= M2[j-h]*M2[h]*exp(m), 'binomial convolution')
                    check(comb(j+2, h+1) <= (j+2)*comb(j, h), 'source')
                    if h < j:
                        check(comb(j-1, h)*factorial(h)*factorial(j-h) <= factorial(j),
                              'insertion')
            check(log(8*m)+2*m-150*m <= -140*m, 'Appell induction')
            check(-139*m+m < -100*m, 'log products')
        for m, n in [(3, 1), (7, 18), (60, 121)]:
            for k in range(n+1):
                for b in range(k+1):
                    left = sum(comb(m+2, i+1)*comb(k, b-i)
                               for i in range(min(m, b)+1) if 0 <= b-i <= k)
                    check(left <= comb(m+k+2, b+1), 'Vandermonde')
        # The uncapped sqrt-factorial weights cannot absorb this coefficient.
        check(log(comb(3000, 1500))/2 > 600, 'binomial growth')


    def schedules():
        for L in [1.e18, 1.e23, 1.e28]:
            for alpha, c, C in [(.4, 3., .15), (.8, .1, .4), (1., .04, 1.2)]:
                N = ceil(L)
                m = max(1, floor(min(N, c*L**alpha/201)))
                if m < 2*log(N):
                    continue
                A = 14+C
                ds = A+C+10
                mass = 40*ds
                beta = min(1, C, c if alpha == 1 else 1)/1000
                R = 100001*mass/beta
                theta = beta/(100*mass)
                check(m*200 <= c*L**alpha and log(N+1)-59.5*m < -3, 'm0')
                logK0 = R+5*ds+20
                logH = log(2)-logK0+.5*log(m/N)
                close(.5*log(N/m), .5*((1-alpha)*log(L)+log(201/c)), .0002)
                steps = ceil(log(mass*L/R)/log1p(theta))
                for j in (0, 1, steps//2, steps-1, steps):
                    W = R*exp(j*log1p(theta))
                    n = ceil(mass*L/W)
                    logT = logH-(W-R)
                    check(n <= N and n*W >= mass*L*(1-1e-13), 'n')
                    check(logT+W/2 < -log(16), 'weighted contraction')
                    check(logT+5*ds+10+.5*log(N/m) <= -W, 'geometric decay')
                    check(log(n)+.5*(L+log(m)+m)-W*n <= -10*ds*L, 'RMS')
                    check(200*n*log(4*exp(1)) <= beta*L/10, 'interpolation')
                    check((6*n-1)*W/2 >= (6*ds+beta)*L, 'recurrence tail')
                    if j != steps:
                        check(n*(log(4*exp(1))+theta*W) < .2*beta*L, 'regrowth')
                    if alpha == 1:
                        check(min(14*beta, 6*beta, c) > 5*beta, 'finite difference')
                check(40*beta < C and 2*beta*(2+ceil(ds/beta)) > ds, 'marks')
        for n in (8, 20, 42, 100):
            for m in (1, n//2, n):
                M = [sqrt(prod(min(i, m) for i in range(1, j+1))) for j in range(n+1)]
                check(sum(exp(-60*m)*(sqrt(m)/2)**j/M[j] for j in range(n+1)) <= 1,
                      'weighted coefficients')



    def linear_recurrence():
        # A dense, non-diagonal rational covariance in local units. Compare
        # the single-product solver with full triangular convolution.
        a = ((Q(4), Q(1)), (Q(1), Q(6)))
        d0 = inv(a)
        T = Q(1, 16)
        for n in [8, 24, 56]:
            b = [(Q(j%4-2, 2**j), Q((-1)**j, 3**j)) if j < n//3 else (Q(0), Q(0))
                 for j in range(n)]
            coeff = [d0]
            for k in range(n):
                coeff.append(tuple(scale(2*T, row) for row in mm(d0, coeff[-1])))
            truth = [b[0]]
            for j in range(1, n):
                s = b[j]
                for i in range(j):
                    s = add(s, scale(-T/j, matvec(coeff[j-1-i], truth[i])))
                truth.append(s)
            for err in [Q(0), Q(1, 10**10)]:
                u = [b[0]]
                for j in range(1, n):
                    v = add(scale(2*j-3, u[-1]), scale(-2*(j-1), b[j-1]))
                    # Adversarial, memory-dependent error of allowable relative size.
                    z = add(matvec(d0, v), (err*norm1(v)*(-1)**j, Q(0)))
                    u.append(add(b[j], scale(T/j, z)))
                diff = sum(norm1(add(x, scale(-1, y))) for x, y in zip(u, truth))
                check((diff > 0) == bool(err) and diff <= 10*T*err*sum(map(norm1, b)),
                      'one-product recurrence')
            # Multiplication by an affine inverse must not be silently used for
            # an arbitrary analytic matrix.
            wrong = add(truth[2], scale(T/2, matvec(((Q(0), Q(1)), (Q(1), Q(0))), b[0])))
            check(wrong != truth[2], 'generic Jacobian counterexample')


    def gauss(n):
        # Legendre roots by Decimal Newton steps, independently checked by moments.
        grid = []
        for j in range(1, n+1):
            x = D(str(cos(pi*(j-.25)/(n+.5))))
            for _ in range(11):
                a, b = D(1), x
                for k in range(2, n+1):
                    a, b = b, ((2*k-1)*x*b-(k-1)*a)/k
                derivative = n*(x*b-a)/(x*x-1)
                x -= b/derivative
            grid.append(((x+1)/2, 1/((1-x*x)*derivative**2)))
        for k in range(2*n):
            check(abs(sum(w*x**k for x, w in grid)-D(1)/(k+1)) < D('1e-55'),
                  'quadrature', k)
        return [x for x, w in grid]


    def trig(x):
        # Arguments in the panel test are small.
        check(abs(x) < 4, 'local trigonometric range')
        a, b = x, D(1)
        s, c = x, b
        for j in range(1, 48):
            b *= -x*x/((2*j-1)*(2*j))
            a *= -x*x/((2*j)*(2*j+1))
            s += a
            c += b
        return s, c


    def numerical_sampler():
        # A full reduced panel for 1+delta*sin(omega*x) against N(0,1).
        # The algorithm receives only the scalar probe replies. The map from
        # the CDF and an independent integration are used solely for tests.
        with localcontext() as ctx:
            ctx.prec = 86
            s = D('1.7')
            H = D('.18')
            omega = D('2.1')
            radius = D('.02')
            alpha = D('1e-11')
            k0 = 13
            stages = [(H/10000, 2), (H/100, 4), (H/10, 6), (H, 9), (H, 9), (H, 9)]
            grids = {n: gauss(2*n+1) for n in sorted(set(n for _, n in stages))}

            def run(x, delta, eps, seed):
                calls, marks = 0, 0
                rng = random.Random(seed)
                def probe(v, p, ref=None):
                    nonlocal calls, marks
                    z = D(str(rng.gauss(0, 1)))
                    val = 0
                    for i in range(1, k0+1):
                        r = radius*i/k0
                        y = p+r*z
                        tau = v+r*r/2
                        V = 1+2*tau
                        F = -y/V
                        if delta:
                            sn, cs = trig(omega*y/V)
                            amp = delta*(-omega*omega*tau/V).exp()
                            F += amp*omega/V*cs/(1+amp*sn)
                        # One fixed Borel field. Every actual error is bounded
                        # pointwise in the normalized norm.
                        F += (eps if int(y*100003) % 2 else -eps)/(2*tau).sqrt()
                        val += (-1)**(i-1)*comb(k0, i)*F
                        calls += 1
                        if ref is not None:
                            shift = (p-ref)/r
                            marks += int(z*shift+shift*shift/2 > 1)
                    return val
                old, polynomial = stages[0][0], [x]
                for stage, (T, n) in enumerate(stages):
                    poly = [u*(T/old)**i for i, u in enumerate(polynomial)]
                    old = T
                    data = []
                    for t in grids[n]:
                        v = s-T*t
                        ref = x*((1+2*v)/(1+2*s)).sqrt() if not delta else None
                        data.append(probe(v, ev(poly, t), ref))
                    b = [x]+[T*c/(i+1) for i, c in enumerate(interp(grids[n], data))]
                    for i, c in enumerate(poly):
                        b[i] -= c
                    b += [D(0)]*(8*n-len(b))
                    u = [b[0]]
                    for j in range(1, 8*n):
                        arg = (2*j-3)*u[-1]-2*(j-1)*b[j-1]
                        sign = int(arg > 0)-int(arg < 0)
                        dhat = -abs(arg)*(probe(s, x+alpha*sign, x)-probe(s, x, x))/alpha
                        u.append(b[j]+T*dhat/j)
                    for i, c in enumerate(poly):
                        u[i] += c
                    if stage+1 == len(stages):
                        polynomial = u
                    else:
                        xs = [D(i)/n for i in range(n+1)]
                        polynomial = interp(xs, [ev(u, t) for t in xs])
                check(calls == k0*sum(2*n+1+2*(8*n-1) for T, n in stages), 'query cap')
                check(marks == 0, 'likelihood at checked centers', marks)
                return sum(polynomial)
            def cdf(v, y, delta):
                sd = sqrt(1+2*v)
                # Simpson integration of the independent marginal density
                # obtained by conditional Gaussian convolution.
                h = (y/sd+11)/5000
                amp = delta*exp(-float(omega)**2*v/(sd*sd))
                def at(i):
                    z = -11+i*h
                    return exp(-z*z/2)*(1+amp*sin(float(omega)*z/sd))/sqrt(2*pi)
                return h/3*fsum(at(i)*(1 if i in (0, 5000) else 2 if i % 2 == 0 else 4)
                               for i in range(5001))
            for x in (D('-1.1'), D('0'), D('1.4')):
                y0 = run(x, D(0), D('1e-43'), SEED)
                exact = x*((1+2*(s-H))/(1+2*s)).sqrt()
                check(abs(y0-exact) < D('2e-15'), 'Gaussian endpoint', y0-exact)
                if x:
                    close(float((y0/x)**2*(1+2*s)+H), float(1+2*s-H), 1e-13)
                delta = D('.015')
                y = run(x, delta, D(0), SEED+1)
                ybad = run(x, delta, D('1e-39'), SEED+1)
                check(0 < abs(y-ybad) < D('1e-21'), 'discontinuous field')
                check(abs(y-exact) > D('1e-6'), 'nontrivial signal')
                for value in (y, ybad):
                    close(cdf(float(s-H), float(value), float(delta)),
                          cdf(float(s), float(x), float(delta)), 2e-12)


    def initial_curvature():
        # Direct posterior eigenvalue calculation and the failing mixture example.
        for r in (Q(1, 10000), Q(1, 5), Q(2, 5)):
            for t in (Q(1, 900), Q(1, 3), Q(1), Q(200)):
                for s in [Q(1), Q(14), Q(10000)]:
                    for h in (-r, r):
                        postvar = 1/((1+h)/s+1/(2*t))
                        score_h = -1/(2*t)+postvar/(4*t*t)
                        check(score_h == -1/(s/(1+h)+2*t), 'posterior Hessian')
                        check(t*abs(score_h+1/(s+2*t)) <= r, 'resolvent distance')
        def h(x):
            z = 1/(1+exp((.5-x)/3))
            return -1/3+z*(1-z)/9
        close(h(.5)-h(180), 1/36)
        check(max(abs(h(x)-(h(.5)+h(180))/2) for x in (.5, 180)) > .0138,
              'uniform obstruction')
        # A small change in curvature need not be a small TV perturbation of a
        # reference Gaussian in a product. Hellinger affinity tensorizes.
        for d in [10**6, 10**10]:
            delta = d**(-.1)
            affinity = sqrt(2*sqrt(1+delta)/(2+delta))
            check(d*log(affinity) < -100, 'product affinity')



    def online_upper():
        # Exact rational implementation of the online interpolation algorithm
        # on a small noncommuting input. Use radii of powers of two.
        for n in (4, 8):
            T = Q(1, 16)
            b = [(Q((-1)**i, 3), Q(2-i, 12)) for i in range(n)]
            A = [((Q(1), Q(2)), (Q(2), Q(-1))),
                 ((Q(0), Q(-1)), (Q(-1), Q(2)))]
            check(mm(A[0], A[1]) != mm(A[1], A[0]), 'noncommuting')
            def apply(j, x):
                return scale(Q(1, 16*4**j), matvec(A[j % 2], x))
            m = 3*n+3
            work = [(Q(0), Q(0))]*n
            order, sizes = [], []
            noise = Q(1, 2**(35*n))
            def solve(l, r):
                if r-l == 1:
                    check(len(order) == l, 'deadline')
                    order.append(l)
                    work[l] = add(work[l], b[l])
                    return
                k = r-l
                mid = (r+l)//2
                solve(l, mid)
                sizes.append(k)
                # Equivalent to the normalized product with errors scaled
                # back by the norm. No future inputs are accessed.
                left = work[l:mid]
                N = sum(map(norm1, left))
                rad = Q(1, 2**(12*n//k))
                ts = [rad*i/(3*k) for i in range(3*k+1)]
                ys = []
                for i, t in enumerate(ts):
                    x = tuple(ev(col, t) for col in zip(*left))
                    check(norm1(x) <= N, 'unit direction')
                    v = (Q(0), Q(0))
                    for j in reversed(range(m)):
                        v = add(apply(j, x), scale(t, v))
                    ys.append(add(v, (N*noise*(-1)**i, Q(0))))
                co = list(zip(*(interp(ts, list(y)) for y in zip(*ys))))
                for j in range(mid, r):
                    work[j] = add(work[j], scale(T/j, co[j-1-l]))
                solve(mid, r)
            solve(0, n)
            exact = []
            for j in range(n):
                z = b[j]
                for i in range(j):
                    z = add(z, scale(T/j, apply(j-1-i, exact[i])))
                exact.append(z)
            err = sum(norm1(add(x, scale(-1, y))) for x, y in zip(work, exact))
            check(0 < err < Q(1, 2**(6*n)), 'online error')
            check(sum(3*k+1 for k in sizes) == 3*n*(n.bit_length()-1)+n-1,
                  'online count')
        for n in (17, 400, 999):
            for k in (2, n//2, n):
                loss = 3*k*log(4*exp(1))+8*n*(k-1)/k
                check(loss <= 16*n and loss-24*n <= -8*n, 'interpolation loss')


    def dyadic_adversary():
        # An actual repeated root, two separate roots and a very small point.
        n, k = 128, 8
        i = 15
        j = i+k-1
        roots = [Q(1, 2), Q(1, 2), Q(1, 4), Q(3, 4)]
        check(sum(log(3/float(t)) for t in roots) < n/4, 'sparse case')
        poly = [0]*(k-2)+[Q(1)]
        for t in roots:
            poly = polyprod(poly, [1, -1/t])
        check(all(ev(poly, t) == 0 for t in roots), 'root')
        check(all(ev(poly, t) == 0 for t in roots+[Q(0)]), 'endpoint')
        check(sum(abs(x)*2**h for h, x in enumerate(poly)) < exp(n), 'array norm')
        t = Q(1, 2**4000)
        check(abs(ev(poly, t)) <= t**(k-2) and 4000*log(2)*(k-2) > 100*n,
              'small time')
        # Both components of an earlier symmetric query are projected out.
        w = (Q(3, 5), Q(4, 5), Q(0))
        z = (Q(0), Q(4, 5), Q(-3, 5))
        basis1 = (Q(4, 5), Q(-3, 5), Q(0))
        basis2 = (Q(0), Q(3, 5), Q(4, 5))
        g = tuple(scale(x, w) for x in z)
        gt = tuple(zip(*g))
        check(not any(matvec(g, basis1)) and not any(matvec(gt, basis2)),
              'two projections')
        check(any(matvec(g, w)) and any(matvec(gt, z)), 'one-sided failure')
        starts = [basis1]*i+[w]+[w]*(k-1)
        change = sum((poly[j-1-l] if j-1-l < len(poly) else 0) *
                     dot(z, matvec(g, u)) for l, u in enumerate(starts[:j]))
        check(change == 1, 'unique lag')
        # Weighted charging. Include zero, boundaries and neighboring times.
        for n in [32, 61, 255, 2048, 2**30]:
            ks = [2**i for i in range(2, n.bit_length())]
            for s in [0, 1, .5, 1e15, float('inf')]+[
                    100*n/(k-2)*m for k in ks for m in (1, 1.000001, .999999)]:
                total = sum(k/n*(s+log(3)) for k in ks if s <= 100*n/(k-2))
                check(total < 850, 'charge', total)
            N = 2**(n.bit_length()-1)
            check(sum(N//k*k for k in ks) == N*len(ks), 'cover')


    def posterior_variance():
        # Exact small Gaussian information update, with later rows and the
        # tested direction chosen as functions of the previous observations.
        a = eye(4)
        p = eye(4)
        mean = (Q(0),)*4
        v = Q(1, 49)
        truth = (Q(1, 2), Q(-2, 5), Q(1, 17), Q(0))
        for i in range(6):
            r = (Q(1), mean[1]/(1+abs(mean[1])), Q(i, 9), Q(-1, i+1))
            y = dot(truth, r)+Q((-1)**i, 25)
            u = matvec(a, r)
            k = scale(1/(v+dot(u, r)), u)
            mean = add(mean, scale(y-dot(r, mean), k))
            a = tuple(add(row, scale(-h, u)) for row, h in zip(a, k))
            p = tuple(add(row, scale(h/v, r)) for row, h in zip(p, r))
            check(inv(p) == a, 'Gaussian information update')
            d = (Q(0), mean[0], Q(-2, 3), Q(1))
            f = (mean[2], Q(0), Q(1), Q(-1))
            check(dot(f, matvec(a, f))*dot(d, matvec(p, d)) >= dot(f, d)**2,
                  'posterior variance')
        for n in (200, 1000, 25000):
            check(2*log(n)+(64-4-200)*n < -n, 'small signals')
            check(log(n)-3*(1.9*n+log(16))+log(2) < -5*n, 'cubic remainder')
            check(log(n)+log(4*sqrt(2)*32*n)-n < -100, 'small ball sum')
            check(n**2 < n**5//2 and 2*n*(n*n+n)/(n**5//2) < .001,
                  'fresh directions')



    def cosine_flow():
        def F(x, h):
            return -h*sin(x)/(1+h*cos(x))
        def solve(l, theta, a, zeta, r, steps=160):
            def rhs(t, u):
                return zeta*F(t*u+theta, a*exp((t*t-1)*zeta/2))
            dt = r/steps
            u = l
            for j in range(steps):
                t = dt*j
                d1 = rhs(t, u)
                d2 = rhs(t+dt/2, u+dt*d1/2)
                d3 = rhs(t+dt/2, u+dt*d2/2)
                d4 = rhs(t+dt, u+dt*d3)
                u += dt*(d1+2*d2+2*d3+d4)/6
            return u, -u+r*rhs(r, u)

        def simpson(f, a, b, n=1600):
            h = (b-a)/n
            return h/3*fsum(f(a+h*i)*(1 if i in (0, n) else 2 if i % 2 == 0 else 4)
                             for i in range(n+1))

        for l, theta, a, zeta in [(1.2, -.7, .1, 2.), (-.8, 1.2, .35, 1.3),
                                  (0., 2.3, .07, .7)]:
            omega = sqrt(zeta)
            norm = 1+a*exp(-zeta/2)*cos(theta)
            def density(x, r):
                return (exp(-x*x/2)/sqrt(2*pi)*
                        (1+a*exp((r*r-1)*zeta/2)*cos(omega*r*x+theta))/norm)
            mu = omega*F(theta, a*exp(-zeta/2))
            close(simpson(lambda y: y*density(y, 1), -11, 11), mu, 1e-9)
            for r in (.14, .81, 1.):
                u, v = solve(l, theta, a, zeta, r)
                y = u/omega
                close(simpson(lambda x: density(x, r), -11, y),
                      simpson(lambda x: density(x, 0), -11, l/omega), 1e-9)
                dt = .00001
                score = (log(density(y+dt, r))-log(density(y-dt, r)))/(2*dt)
                close(v/omega, score, 2e-9)
                centered = y-r*mu
                residual = sqrt(1-r*r)*(score+centered)
                close(residual, omega*r*sqrt(1-r*r)*(
                    F(r*(omega*centered+r*omega*mu)+theta, a*exp((r*r-1)*zeta/2))
                    - F(theta, a*exp(-zeta/2))), 2e-9)
                up, vp = solve(l, theta, a, dt, r)
                um, vm = solve(l, theta, a, -dt, r)
                val = simpson(lambda x: F(x*l+theta, a), 0, r)
                close((up-um)/(2*dt), val, 2e-8)
                close((vp-vm)/(2*dt), -val+r*F(r*l+theta, a), 2e-8)


    def phase_aliases():
        for a in (.1, .35, .81):
            b = a/(1+sqrt(1-a*a))
            for k in (1, 3, 6):
                for M in (15, 31, 75):
                    for x in (-.9, 0, 2.2):
                        coeff = 0j
                        for j in range(M):
                            theta = 2*pi*j/M
                            f = -a*sin(x+theta)/(1+a*cos(x+theta))
                            coeff += f*cmath.exp(-1j*k*theta)/M
                        main = 1j*(-1)**(k+1)*b**k*cmath.exp(1j*k*x)
                        check(abs(coeff-main) <= 2*b**(M-k)/(1-b**M)+2e-14, 'aliasing')
        for K in (3, 15, 100):
            for L in (1.e12, 1.e22):
                m = ceil(.01*L)
                for lam in (1., L**.4, L**.6):
                    k = floor(.0001*L/lam)
                    if k == 0:
                        continue
                    lr = log(lam)-1000*(K+3)
                    check(m*log(6*exp(1))-lr-.14*L < -.1*L, 'measured derivative')
                    check(K*L+(m+1)*(log(2)-1000*(K+3))+m*log(6*exp(1))-lr < -.1*L,
                          'tail derivative')
                    check(-k*(20*lam+log(2)) >= -.0021*L, 'harmonic size')
                    check(-20*lam*(2*(K+3)*L-k)+K*L < -L, 'alias budget')
                    check(log(16*lam)-20*lam+lam < -log(4), 'monotonicity')
                check(K-100*(K+3)*.02 < -.09, 'real derivative')
        for p in (2, 4, 9):
            xs = [Q(i, 10000) for i in range(p+1)]
            weights = [interp(xs, [Q(j == i) for j in range(p+1)])[1] for i in range(p+1)]
            for a in range(p+1):
                check(dot(weights, [x**a for x in xs]) == int(a == 1),
                      'derivative of a frequency')


    def fourier_witness():
        # Orthogonal projection in finite Fourier space with repeated roots.
        def ip(x, y):
            return sum(a.conjugate()*b for a, b in zip(x, y))
        def insert(x, base):
            for _ in range(2):
                for v in base:
                    x = add(x, scale(-ip(v, x), v))
            r = sqrt(abs(ip(x, x)))
            if r < 1e-10:
                return False
            base.append(scale(1/r, x))
            return True
        for N in (16, 24):
            nodes = [.41, .5, .5, .613]
            base = []
            ids = range(N+1)
            for t in nodes:
                insert(tuple(cmath.exp(-2j*pi*t*i) for i in ids), base)
            rank = len(base)
            check(rank == 3, 'duplicates')
            for i in ids:
                insert(tuple(complex(i == j) for j in ids), base)
            check(len(base) == N+1, 'basis size')
            gamma = .24
            def mass(v):
                def kernel(d):
                    return 2*gamma if d == 0 else (-1)**d*sin(2*pi*d*gamma)/(pi*d)
                return sum((v[i].conjugate()*v[j]).real*kernel(i-j) for i in ids for j in ids)
            close(sum(map(mass, base)), 2*gamma*(N+1))
            P = max(base[rank:], key=mass)
            check(mass(P) >= gamma, 'localized mass')
            for t in nodes:
                check(abs(ev(P, cmath.exp(2j*pi*t))) < 1e-10, 'annihilation')
            coeff = polyprod(P, [v.conjugate() for v in reversed(P)])
            m = 6
            for _ in range(m):
                coeff = polyprod(coeff, [-.25, .5, -.25])
            check(norm1(coeff) < N+1.00001, 'spectral l1')
            def psi(s):
                return sin(pi*s)**(2*m)*abs(ev(P, cmath.exp(2j*pi*s)))**2
            def H(s):
                return sum(c*(s if i == 0 else (cmath.exp(2j*pi*i*s)-1)/(2j*pi*i))
                           for i, c in enumerate(coeff, -N-m)).real
            check(H(1) >= mass(P)*cos(pi*gamma)**(2*m)-1e-10, 'lower integral')
            for t in [0., .09, .4, .65, 1.]+nodes:
                val = sum(c*cmath.exp(2j*pi*i*t) for i, c in enumerate(coeff, -N-m))
                close(val, psi(t))
                dt = 1.e-6
                close(((t+dt)*H(t+dt)-(t-dt)*H(t-dt))/(2*dt), H(t)+t*psi(t), 2e-8)
                if t in nodes:
                    close(t*(H(t)+t*psi(t))-t*H(t), 0.)


    def bandlimited_records():
        def X(x):
            return 1+sin(x)**2/x if x else 1
        def cheb(b, x):
            a, y = 1, x
            for _ in range(b):
                a, y = y, 2*y*x-a
            return a
        for x in [-30., -1., -.5, -.0001, 0., .001, .1, 1.]:
            if x <= 0:
                check(0 <= X(x) <= 1, 'one-sided control')
            # Integrating the representing measure independently.
            n = 6000
            integral = 1+fsum(sin(2*(i+.5)*x/n) for i in range(n))/n
            close(X(x), integral, 3e-7)
        for b in (100, 133, 180):
            x = 64/b**2
            check(X(x) >= 1+8/b**2 and cheb(b, X(x)) >= 3, 'growth')
            for j in range(20):
                v = j*x/20
                check(0 < (X(v+1e-8)-X(v))/1e-8 < 1.00001, 'slope')
            roots = [2.1, 2.6, 2.6]
            k = 16*len(roots)
            def P(y):
                return y**(2*k)*prod(((y-u)/(1+u))**2 for u in roots)
            check(all(P(y) == 0 for y in roots), 'repeated roots')
            # Direct integration on x with 2 <= Y <= 3, testing the Jacobian
            # lower bound even when there are repeated zeros.
            n = 25000
            values = [cheb(b, X(x*(i+.5)/n)) for i in range(n)]
            integral = x/n*fsum(P(y) for y in values if 2 <= y <= 3)
            check(integral >= exp(.8*k)/(3*b*b), 'endpoint integral')
        for L in (1.e12, 1.e20):
            for lam in (2, log(L), L**.25):
                k = ceil(12*(log(L)+lam))
                b = floor(.001*L/(4*k))
                check(2*b*(k+k//16) <= .001*L and .001*log(5) < .03, 'degree budget')
                if b >= 100:
                    check(.8*k-log(6)-.5*log(L)-2*log(b) > log(3)+lam, 'cost')
        for gamma in (.05, .5, .95):
            close(3.5-1.5*gamma, 1+2+(1-gamma)*.5-gamma)

    def extra_start_damping():
        for chi in (-1., -.81, -.2, 0., .36, 1.):
            for l, omega, r, k in ((.35, 2.1, .65, 3), (-.7, .7, .8, 1),
                                    (-.25, 1.8, .52, 8)):
                n = 2000
                h = 22/n
                def integrand(i):
                    x = (i+.5)*h-11
                    v = chi*l/omega + sqrt(1-chi*chi)*x
                    return h*exp(-x*x/2)/sqrt(2*pi)*cmath.exp(1j*k*omega*r*v)
                actual = sum(map(integrand, range(n)))
                theory = cmath.exp(1j*k*r*chi*l-.5*(k*omega*r)**2*(1-chi*chi))
                close(actual, theory, 1e-11)
                if chi == 0 and k == 8:
                    check(abs(actual) < 1e-10, 'loss of a harmonic')
        for alpha in (.1, .5, .9):
            for L in (1.e10, 1.e20, 1.e30):
                lam = L**alpha
                k = L/lam
                close(k*k*lam/L, L**(1-alpha), 1e-12)


    def residual_jets():
        # Parabolic jet operations as in jet_equations. The test
        # below independently forms both cross terms against a moving Gaussian.
        from itertools import product
        from functools import lru_cache
        # Independent exact jets from a two-dimensional formal heat solution.
        # Store derivatives (not Taylor coefficients) on a parabolic truncation.
        size = 10
        gen = random.Random(SEED+1)
        indices = [(a, b, c) for a in range(size//2+1)
                   for b in range(size+1-2*a) for c in range(size+1-2*a-b)]
        indices.sort(key=lambda k: (sum(k), k))
        zero = (0, 0, 0)
        weights = {k: 2*k[0]+k[1]+k[2] for k in indices}
        pairs = {}
        for k in indices:
            pairs[k] = [(r, tuple(u-v for u, v in zip(k, r)),
                         prod(comb(u, v) for u, v in zip(k, r)))
                        for r in product(*(range(y+1) for y in k))]
        init = {(j, k): gen.randrange(-3, 4) for j in range(size+1)
                for k in range(size+1-j)}
        init[0, 0] = 1
        den = {(a, b, c): sum(comb(a, j)*init[b+2*j, c+2*(a-j)]
                              for j in range(a+1)) for a, b, c in indices}
        inv = {zero: 1}
        for k in indices[1:]:
            inv[k] = -sum(v*den[r]*inv[t] for r, t, v in pairs[k] if r != zero)

        def d(u, i):
            return {k: u.get(tuple(y+int(a == i) for a, y in enumerate(k)), 0)
                    for k in indices}

        def add(*us):
            return {k: sum(u[k] for u in us) for k in indices}

        def scale(c, u):
            return {k: c*x for k, x in u.items()}

        def times(u, v):
            return {k: sum(c*u[r]*v[t] for r, t, c in pairs[k]) for k in indices}

        axes = (1, 2)
        f = {i: times(d(den, i), inv) for i in axes}

        def D(u):
            return add(d(u, 0), *(times(scale(-1, f[i]), d(u, i)) for i in axes))

        @lru_cache(None)
        def T(idx):
            if len(idx) == 1:
                return f[idx[0]]
            return d(T(idx[:-1]), idx[-1])

        def div(vec):
            return add(*(add(d(vec[i], i), times(f[i], vec[i])) for i in axes))

        def step(vec, sign):
            return {i: add(D(vec[i]), *(scale(sign, times(T((i,j)), vec[j]))
                                        for j in axes)) for i in axes}

        def same(u, v, bound):
            for t in indices:
                if weights[t] <= bound:
                    check(u[t] == v[t], "heat jet", bound, t, u[t], v[t])

        h, dh = [[T((i,j))[zero] for j in axes] for i in axes], [
            [D(T((i,j)))[zero] for j in axes] for i in axes]
        check(mm(h, dh) != mm(dh, h), "noncommuting example")
        g = ((-1, 0), (0, -2))
        check(mm(g, h) != mm(h, g), 'moving Gaussian fails to commute')
        @lru_cache(None)
        def reference(idx):
            if len(idx) != 2 or idx[0] != idx[1]:
                return {k:0 for k in indices}
            x = g[idx[0]-1][idx[0]-1]
            return {k: (factorial(k[0])*2**k[0]*x**(k[0]+1)
                        if k[1:] == (0, 0) else 0) for k in indices}

        def residual(idx):
            return add(T(idx), scale(-1, reference(idx)))

        for idx in [(1, 1), (1, 2), (2, 2), (1, 1, 2), (1, 2, 1, 2)]:
            m = len(idx)
            z = residual(idx)
            v = scale(0, z)
            for mask in range(1, 2**m-1):
                a = tuple(x for j,x in enumerate(idx) if mask & (1 << j))
                b = tuple(x for j,x in enumerate(idx) if not mask & (1 << j))
                for j in axes:
                    left, right = a+(j,), b+(j,)
                    v = add(v, times(residual(left), residual(right)),
                            times(residual(left), reference(right)),
                            times(reference(left), residual(right)))
            plus = minus = {i: T((i,)+idx) for i in axes}
            for k in range(1, (size-m)//2):
                z = D(z)
                same(z, add(div(plus), v), size-m-2*k)
                v = D(v)
                plus, minus = step(plus, 1), step(minus, -1)
                grad = {i: d(z, i) for i in axes}
                for i in axes:
                    same(minus[i], grad[i], size-m-2*k-1)
                lhs = add(D(z), scale(-1, div(grad)))
                rhs = add(div(plus), scale(-1, div(minus)), v)
                same(lhs, rhs, size-m-2*k-2)

    tests = (cache_and_masks, lower_parameters, resolvent_covariance, appell_cumulants,
             weights_and_products, residual_jets, schedules, linear_recurrence, numerical_sampler,
             initial_curvature, online_upper, dyadic_adversary, posterior_variance,
             cosine_flow, phase_aliases, fourier_witness, bandlimited_records,
             extra_start_damping)
    for test in tests:
        before = _checked
        test()
        if _checked <= before:
            raise AssertionError(("empty test", test.__name__))
        print("ok  %s (%d conditions)" % (test.__name__, _checked-before))
    return len(tests)



def scalar_checks_suite():
    """Small tests for scalar restrictions and exact-score sweeps."""
    def odd_moments():
        nodes = (F(-4, 5), F(1, 3), F(-1, 4), F(0), F(3, 5))
        weights = (F(2, 3), F(-1, 4), F(-3, 8), F(5), F(1, 2))
        for r in (F(0), F(1, 3), F(2, 3), F(1)):
            for j in range(10):
                exact = r**(2*j+2)/(2*j+2)
                first = sum(w*s**(2*j+1) for w, s in zip(weights, nodes))
                second = sum(2*w*s*(s*s)**j for w, s in zip(weights, nodes))
                require((r*r)**(j+1)/(j+1)-second == 2*(exact-first))
                require(sum(abs(2*w*s) for w, s in zip(weights, nodes))
                        <= 2*sum(map(abs, weights)))
        require(sum(w*s for w, s in zip(weights, nodes)) !=
                sum(w*abs(s) for w, s in zip(weights, nodes)))
        for c0, gamma in ((F(1, 25), F(1, 2)), (F(1, 5), F(1, 3)),
                          (F(1, 1000), F(997, 1000))):
            gap = (1-gamma-2*c0)/16
            require(gap > 0 and 1-2*gap-2*(c0+3*gap) == gamma+8*gap)
        require(.01*log(8*math.e)+.0001+.01*log(math.e/100)+1e-10 < -.003)

    def cosine_test():
        # Integrate over one Gaussian after conditioning, including the
        # cases with negative or singular correlation.
        w, u, ri, rj = 1.15, .9, .72, .83
        grid = [(i/200, exp(-.5*(i/200)**2)/(200*sqrt(2*pi))
                 ) for i in range(-2000, 2001)]
        base = exp(-.5*(w*w+u*u))
        tilt = fsum(p*cos(u*z)*(exp(-.5*w*w*(1-rj*rj))*cos(w*rj*z)
                    - exp(-.5*w*w)) for z, p in grid)
        near(tilt/base, math.cosh(w*u*rj)-1)
        for rho in (-1., -.6, 0., .8, 1.):
            v, b = ri*sqrt(1-ri**2), -1.2

            def observed(t):
                k = -t*b*w*v*exp(-.5*w*w*(1-ri**2))
                return exp(-.5*u*u*(1-rho**2))*fsum(
                    p*cos(u*(rho*z+k*sin(w*ri*z))) for z, p in grid)

            step = 1e-5
            derivative = (observed(step)-observed(-step))/(2*step)
            near(derivative/base, w*u*b*v*math.sinh(w*u*ri*rho), 1e-9)

    def panel_transfer():
        # Compare triangular elimination in physical units with local runs.
        # Two rows at 0 and h, linear integration to 2h, then a kick.
        h = 1/32
        stencil = ((.01, 2), (.02, -1))
        panels = [(a, 2-j*h) for a in (2., 1., .5) for j in range(32)]
        for variance in (1., 4., 1e5):
            def run(pulse, local):
                state, index, trace = .41, 0, []
                for step, (a, s) in enumerate(panels):
                    def velocity(y, v):
                        nonlocal index
                        result = 0.
                        for r, weight in stencil:
                            t = a*(v+r*r/2)
                            probe = y+r*(.25+sin(step))*(1 if local else sqrt(a))
                            trace.append(probe*sqrt(a if local else 1)/sqrt(variance+2*t))
                            e = int(index == pulse)
                            if local:
                                value = -probe/(variance/a+2*v+r*r)+e/sqrt(2*v+r*r)
                            else:
                                reply = -sqrt(2*t)*probe/(variance+2*t)+e
                                value = a*reply/sqrt(2*t)
                            result += weight*value
                            index += 1
                        return result
                    start = state/sqrt(a) if local else state
                    mid = start + h*velocity(start, s)
                    mean = start + 2*h*velocity(mid, s-h)
                    state = mean*(sqrt(a) if local else 1)+sqrt(2*h*a)*cos(step)
                return trace+[state/sqrt(variance)]
            base, reference = run(-1, False), run(-1, True)
            for index in (0, 1, 3, 125, 127, 128, 219, 254, 255, 256, 383):
                physical, local = run(index, False), run(index, True)
                for j, (y, z) in enumerate(zip(physical, local)):
                    near(y, z)
                    near(y-base[j], z-reference[j])
                    require(abs(y-base[j]) <= 1)
                    if j <= index:
                        require(y == base[j])
            require(abs(run(383, True)[-1]-reference[-1]) > 1e-8)

    def fixed_scale():
        # The forcing of one residual passes through one difference quotient.
        # Compare the affine recurrence with direct coefficient convolution.
        for D in (F(1, 10), F(1), F(32)):
            s, T = F(3, 2), F(1, 32)
            g = 1/(D+2*s)
            for alpha in (F(1, 4), F(1, 64), F(1, 1024)):
                x = F(9, 5)
                for v in (F(0), F(-5, 8), F(16)):
                    for e, f in ((0, 0), (1, 0), (0, 1)):
                        a = -g*(x+alpha*v)+e
                        b = -g*x+f
                        require(-(a-b)/alpha == g*v+(f-e)/alpha)
                for pulse in (None, 1, 6, 10):
                    B = [F(1, 3), -F(2, 5), F(1, 7), F(4, 9)] + [F(0)]*12
                    u, w = [B[0]], [B[0]]
                    # In the convolution equation the unscaled impulse r_j
                    # satisfies r_j-2*T*g*r_{j-1}=T*error_j in the derivative.
                    residual = F(0)
                    for j in range(1, 16):
                        direction = (2*j-3)*u[-1]-2*(j-1)*B[j-1]
                        err = F(int(j == pulse))/alpha
                        u.append(B[j]+T*(g*direction+err)/j)
                        residual = 2*T*g*residual + T*err
                        integral = sum(-g*(2*T*g)**(j-1-i)*w[i]
                                       for i in range(j))
                        w.append(B[j]+(T*integral+residual)/j)
                    require(u == w)
                # One correction on the proxy with a constant predictor.
                # Compare its endpoint with the exact square root.
                h = float(T)
                gg = float(g)
                rhs = [0.]+[-h*gg*(2*h*gg)**j/(j+1) for j in range(8)]+[0.]*16
                z = [0.]
                for j in range(1, len(rhs)):
                    z.append(rhs[j]+h*gg*((2*j-3)*z[-1]-2*(j-1)*rhs[j-1])/j)
                near(1+fsum(z), sqrt(1-2*h*gg), 2e-14)

    def implicit_sweep():
        # Integrated cardinal polynomials of the two-point Gauss rule.
        for h in (1/8, 1/16, 1/32):
            a, b = h*(.5-1/sqrt(12)), h*(.5+1/sqrt(12))

            def quadrature(t):
                return ((t*t/2-b*t)/(a-b), (t*t/2-a*t)/(b-a))

            for i in range(101):
                t = h*i/100
                w, z = quadrature(t)
                near(w+z, t)
                near(a*w+b*z, t*t/2)
                require(abs(w)+abs(z) <= h+1e-14)
            for w in quadrature(h):
                near(w, h/2)
            for scale in (0., .5, 100.):
                s = 1.5
                target = sqrt((scale+2*(s-h))/(scale+2*s))
                y = [1., 1.]
                last = None
                for _ in range(14):
                    v = [-x/(scale+2*(s-u)) for u, x in zip((a, b), y)]

                    def update(t):
                        return 1+sum(w*value for w, value in zip(quadrature(t), v))

                    endpoint = update(h)
                    new = [update(t) for t in (a, b)]
                    diff = max(abs(x-z) for x, z in zip(y, new))
                    if last is not None:
                        require(diff <= h*last+1e-15)
                    last, y = diff, new
                near(endpoint, target, 1e-3*h**5)
                require(abs(endpoint) <= 1+2*h*h)

    tests = (odd_moments, cosine_test, panel_transfer, fixed_scale, implicit_sweep)
    for test in tests:
        before = _checked
        test()
        if _checked <= before:
            raise AssertionError(("empty test", test.__name__))
        print("ok  %s (%d conditions)" % (test.__name__, _checked-before))
    return len(tests)


def main():
    before = _checked
    total = 0
    for name, run, expected in (("Core", core_checks, 62),
                                ("Polynomial correction", correction_checks_suite, 20),
                                ("Precision and curvature", curvature_checks_suite, 18),
                                ("Scalar updates and exact scores", scalar_checks_suite, 5)):
        print("\n"+name, flush=True)
        groups = run()
        if groups != expected:
            raise AssertionError((name, groups, expected))
        total += groups
    print("PASS: %d groups, %d conditions. Finite checks only." % (total, _checked-before))


if __name__ == "__main__":
    main()
