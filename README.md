# Diffusion sampling with marginal score error
## Polylogarithmic bounds and their limits

Qian Peng and Peiwei Wu · December 20, 2026 · Expanded December 22, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Finite checks](verify.py) · [Citation metadata](CITATION.cff) · [Zenodo series](https://doi.org/10.5281/zenodo.25440471)

A sampler chooses where to query. An estimator is tested on a random point from the true noisy distribution. We ask how many vector queries suffice for one draw from the clean distribution when a small change in the query law can expose arbitrarily large errors.

### The experiment

Write $P_t=P*N(0,2tI)$ and $s_t=\nabla\log p_t$. One call returns the full vector $\widehat s_t(y)$ from a fixed jointly Borel field. At every promised level,

$$
2t\,\mathbb E_{Y\sim P_t}\Vert\widehat s_t(Y)-s_t(Y)\Vert_2^2\le\epsilon^2.
$$

The squared norm includes all coordinates. The sampler has no initial draw from $P$. It has private randomness and free real arithmetic. The cap counts every query on every execution. A zero allowance permits changes on marginal null sets. Pointwise exact access requires equality everywhere.

Let $L=\log d$. On the regular class, $\mathbb E_P\Vert X\Vert^2\le2d$ and $(1+2t)\sup_y\Vert\nabla s_t(y)\Vert_{\rm op}\le B_1$ for all $t>0$ with fixed $B_1\ge1$. The latter is equivalent to a uniform Lipschitz bound on the Ornstein–Uhlenbeck scores. Write $q(d,\epsilon)$ for the least all-level cap at total variation (TV) tolerance $1/10$.

### Results for regular paths

**Theorem A** gives $O(L^{5/2}\log L)$ calls and TV error $O(d^{-C}\sqrt L)$ at $\epsilon=d^{-C}$ for every fixed $C>0$. On a regular heat window of $J=O(L)$ octaves it uses $O(JL^{3/2}\log L)$ calls, with explicit endpoint errors. Section 5 explains how to estimate short products and solve the linearized equation from score values.

**Theorem B** allows unrestricted adaptive queries and measurable outputs. For $0<\epsilon\le1$ it gives

$$
q(d,\epsilon)\ge c\left(L^2+\frac{L^3}{\log L+\log(1/\epsilon)}\right).
$$

Section 7 constructs the fixed field used in the proof. At $\epsilon=d^{-C}$ the lower bound has order $(1+1/C)L^2$ with an absolute implied constant. The remaining factor in dimension is $\sqrt L\log L$. The $L^2$ term also holds for pointwise exact scores.

**Theorem C** imposes one extra condition. For some unknown positive definite $\Sigma$ and public upper bound $\Delta$,

$$
\sup_{t>0,\,y} t\,\Vert\nabla s_t(y)+(\Sigma+2tI)^{-1}\Vert_{\rm op}\le\Delta.
$$

At $\epsilon=d^{-C}$ the fixed-TV cost is $\Theta(L^2)$ when $\Delta\le d^{-c_0}$ for fixed $c_0>0$. For $\Delta\le\exp(-c_0 L^\alpha)$ with $0<\alpha<1$, the upper bound is $O(L^{5/2-\alpha/2}\log L)$. Section 6 gives the proof and a sufficient condition on the clean density.

**Proposition D** determines the $\Theta(m^2/\log m)$ node cost of exact integration of polynomials of degree below $m$ at each strict record in the upper half of the interval, from earlier nodes with polynomially bounded absolute weight sums. This restriction applies to a quadrature rule. It gives no lower bound for a sampler free to choose its queries and coupling.

### Other results and comparisons

The numbered results retain the direct causal sampler, the sharp uniform factorial exponent $3/2$ for heat-score material derivatives, Gaussian complexity and risk, prescribed trajectories and one-start algorithms. Sections 12–21 cover the role of smoothing, mixtures, dominated laws, unknown subspaces, finite grids, scalar spans, public frequencies, and smooth dissipative potentials.

The general-distribution results of [Wang and Zhang](https://arxiv.org/abs/2612.27482) and [Chen, Chen, Chewi, Lu, Wang and Zhang](https://arxiv.org/abs/2612.31494) address smoothed targets. At high score precision they identify a square-root dimension scale up to logarithms. Section 1.4 compares the grid budget and forward KL guarantee of the former with the per-level error and Hellinger guarantee of the latter. It also relates the regularity assumption to [Zou's parallel sampling model](https://github.com/aSleepyTree/parallel-diffusion-sampling).

### Reproduction

The bibliography is included in the source. The verifier uses Python 3.8 or later and the standard library. Run from this directory.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -W error -O verify.py
~~~

The 100 groups comprise 62 core groups, 20 on polynomial correction and related estimates, and 18 on precision, curvature and related examples. Both Python modes keep explicit failure checks active. The examples include rational identities and reduced numerical samplers. Some tests examine auxiliary online recurrences or Fourier examples beyond the stated theorems. They do not certify the uniform asymptotics, minimax statements, or a finite-bit implementation. Appendix A explains the scope.

### Formal verification in Lean 4

Lean verifies selected identities and conditional estimates used in Theorems 1–3, 6–7 and 11–14, while the sampler constructions, adaptive statistical reductions and end-to-end risk and complexity theorems are analytic, and the Python program tests finite examples.

The [archived Lean 4 companion](https://raw.githubusercontent.com/zxcipo753/diffusion-sampling-marginal-score-error/v2.1.0/DiffusionSamplingLean_4K.tar.gz) retains earlier theorem numbers. Use the mapping below for the numbered results. Theorems A–C and Proposition D are analytic. No formal verification of these four results is claimed.

| Theorem | What Lean checks | What the paper proves |
| --- | --- | --- |
| 1 | Stencil weights, extrapolation and the first-mark decomposition | Construction of the causal sampler and its total variation bound |
| 2 | A rational approximation obstruction on a prescribed grid under degree and dimension bounds | Reduction of adaptive Gaussian queries to that obstruction, including Haar conditioning |
| 3 | Rotation identities, filter estimates and a dyadic error sum | Risk bounds over target laws, score fields and samplers |
| 6–7 | Factorial convolutions, parity cancellation and a beta integral. The Legendre estimate assumes the scalar inequality `hcs`. | Heat-flow regularity and the polynomial projection that gives `hcs` |
| 11–12 | Strip and overlap bounds. The sum over scales assumes `hbranch`, `hsum_q` and `hsum_T`. | The trajectory lower bound, the per-scale alternative, the two budgets and $\Omega(L)$ scales needed for the $L^{7/3}$ lower bound |
| 13–14 | Masking and determinant identities and geometric-sum bounds in `theorem4_obstructions_core_bundle` | The lower bounds for arbitrary samplers under the stated oracle assumptions |

### License

[Creative Commons Attribution 4.0 International](LICENSE)
