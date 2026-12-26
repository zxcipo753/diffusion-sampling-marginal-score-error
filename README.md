# Diffusion sampling with marginal score error
## Polylogarithmic bounds and their limits

Qian Peng and Peiwei Wu · December 20, 2026; expanded December 27, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Finite checks](verify.py) · [Earlier manuscript and archived Lean sources](https://doi.org/10.5281/zenodo.25533712)

How many vector queries suffice for one draw from a clean distribution? A score estimate is tested on a random point from the true noisy distribution. A sampler queries points computed from previous replies. A small change in the query law can expose arbitrarily large errors.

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

**Theorem E** isolates the effect of bounding individual reply coefficients in the polynomial case of Theorem C. Allow up to $\lfloor d^\gamma\rfloor$ independent standard Gaussian vectors, with $c_0,\gamma>0$ and $2c_0+\gamma<1$. All queries and the output are scalar combinations of these vectors and earlier replies. Times and scalars can be adaptive. Freeze the decisions on each history and substitute a Gaussian score of variance $S$ plus a formal residual into each normalized reply. Section 7.7 defines the accumulated coefficients $B_{ji}(S)$ of those residuals.

* Imposing $|B_{ji}(S)|\le L^b$ on every history for all $S\ge 1$ and fixed $b\ge0$ gives minimax cost $\Theta(L^3/\log L)$. The lower bound uses centered products in a known basis. The upper bound achieves $|B_{ji}(S)|\le1$.
* With the same starts and no coefficient bound the cost is $\Theta(L^2)$. Both results use TV $1/10$ and positive allowance $d^{-C}$. Neither resolves the general OU upper and lower bound gap.

**Theorem F** lets the coefficient bound be any $G=G(d)\ge1$. Under the same hypotheses as Theorem E the cost is at least

$$
\Omega\!\left(L^2+\frac{L^3}{\log L+\log(1+G)}\right).
$$

Every fixed $G=d^\zeta$ with $\zeta>0$ allows $O_\zeta(L^2)$ calls with predetermined scalar updates. No $G=d^{o(1)}$ permits that order. The construction in Section 7.8 uses a fixed difference scale and proves vanishing TV, sufficient for the fixed tolerance. The precise cost for intermediate bounds such as $G=\exp(\sqrt L)$ is unresolved.

### Other results and comparisons

The numbered results retain the direct causal sampler, the sharp uniform factorial exponent $3/2$ for heat-score material derivatives, Gaussian complexity and risk, prescribed trajectories and one-start algorithms. Sections 12–21 cover the role of smoothing, mixtures, dominated laws, unknown subspaces, finite grids, scalar spans, public frequencies, and smooth dissipative potentials.

In the distinct experiment of **Theorem 20**, one initial Gaussian, predetermined scalar coefficients and pointwise exact smoothed scores suffice for $W_2\le\delta$ on centered $P\propto e^{-V}$ with $I\preceq\nabla^2 V\preceq\kappa I$. For $0<\delta\le1/4$ and $M=\log(ed/\delta)$ the call count is $O(M^{7/2}/\log(eM))$, uniformly in $\kappa$. This is an absolute Wasserstein guarantee.

The general-distribution results of [Wang and Zhang](https://arxiv.org/abs/2612.27482) and [Chen, Chen, Chewi, Lu, Wang and Zhang](https://arxiv.org/abs/2612.31494) address smoothed targets. At high score precision they identify a square-root dimension scale up to logarithms. Section 1.4 compares the grid budget and forward KL guarantee of the former with the per-level error and Hellinger guarantee of the latter. It also relates the regularity assumption to [Zou's parallel sampling model](https://github.com/aSleepyTree/parallel-diffusion-sampling).

### Reproduction

The source includes the bibliography. A first run of Tectonic may need to fetch its standard TeX bundle. The finite checks use only the Python standard library. The commands below were tested with Tectonic 0.17.0 and Python 3.12.16. Run them in order from this directory.

~~~sh
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -W error -O verify.py
~~~

Both runs keep explicit failure checks active. The program uses rational identities, fixed examples and reduced numerical schemes. The checks include signed odd moments, a direct Gaussian integration of the cosine test, individual residuals propagated through a three-octave scalar scheme, a fixed-scale affine correction and a two-node Gauss iteration. They do not establish the uniform estimates, asymptotic minimax statements or a finite-bit implementation. Appendix A separates the different kinds of evidence.

### Formal verification in Lean 4

The [archived companion](https://zenodo.org/records/25533712/files/DiffusionSamplingLean_4K.tar.gz) uses earlier theorem numbers and the toolchain pinned in its `lean-toolchain`. Its SHA-256 digest is `d4d48c17966e57ba53f1cfb2ece54736e2c4a320a272e5ddd4870b65d3719d1f`. The archive includes the source, the declarations selected for the axiom audit, and historical logs. The statements below refer to those sources. They do not imply a fresh kernel replay.

Theorems A–C, E and F, Proposition D and the complexity guarantee of Theorem 20 have analytic proofs. The formal results below are intermediate statements. In particular, the extension of the quadrature functional assumes a norm estimate. The archive does not prove the lower bound at successive records.

| Theorem | What Lean checks | What the paper proves |
| --- | --- | --- |
| 1 | Stencil weights, extrapolation and the first-mark decomposition | Construction of the causal sampler and its total variation bound |
| 2 | A rational approximation obstruction on a prescribed grid under degree and dimension bounds | Reduction of adaptive Gaussian queries to that obstruction, including Haar conditioning |
| 3 | Rotation identities, filter estimates and a dyadic error sum | Risk bounds over target laws, score fields and samplers |
| 6–7 | Factorial convolutions, parity cancellation and a beta integral. The Legendre implication assumes the scalar inequality `hcs`. | Heat-flow regularity and the polynomial projection that gives `hcs` |
| 11–12 | Strip and overlap bounds. The sum over scales assumes `hbranch`, `hsum_q` and `hsum_T`. | The trajectory lower bound, the per-scale alternative, the two budgets and $\Omega(L)$ scales needed for the $L^{7/3}$ lower bound |
| 13–14 | Masking and determinant identities and geometric-sum bounds in `theorem4_obstructions_core_bundle` | The lower bounds for arbitrary samplers under the stated oracle assumptions |

### License

[Creative Commons Attribution 4.0 International](LICENSE)
