# Diffusion sampling with marginal score error
## Polylogarithmic bounds and their limits

Qian Peng and Peiwei Wu · December 20, 2026 · Expanded December 22, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Lean 4 archive](DiffusionSamplingLean_4K.tar.gz) · [Citation metadata](CITATION.cff)  
[Repository](https://github.com/zxcipo753/diffusion-sampling-marginal-score-error) · [Zenodo series DOI](https://doi.org/10.5281/zenodo.25440471)

A score estimate can be accurate at a random noisy data point and unreliable at a point selected by a sampler. How many vector evaluations suffice for a single draw from the clean distribution? We give upper and lower bounds in the same marginal error model and identify a Gaussian class on which they match.

### What the oracle promises

At heat time $t>0$ put $P_t=P*N(0,2tI)$ and write $s_t$ for its score. A fixed jointly Borel field returns the full vector $\widehat s_t(y)$ at a queried pair $(y,t)$. The per-level promise is

$$
2t\,\mathbb E_{Y\sim P_t}\Vert\widehat s_t(Y)-s_t(Y)\Vert_2^2\le\epsilon^2.
$$

The square includes all coordinates. The sampler receives no initial draw from $P$. The cap counts all calls on every execution. In particular, a pointwise exact field is a special case of a field with zero marginal error. The latter can still be changed on null sets. Section 1.1 specifies the public information and the allowed decision rules.

### How many calls does one draw take?

Write $L=\log d$ and take $\epsilon=d^{-C}$ for fixed $C>0$. For sufficiently large $d$, the following bounds concern total calls at total variation (TV) tolerance $1/10$. The upper bounds can be run with one query per round.

| Target or restriction | Necessary | Sufficient | Results |
| --- | --- | --- | --- |
| Second moment at most $2d$ and uniformly Lipschitz Ornstein–Uhlenbeck scores with fixed bound at least one | $\Omega(L^2)$ | $O(L^{7/2}/\log L)$ | Theorems 1–3 |
| Gaussian with covariance at least $I$ and second moment at most $2d$ | $\Omega(L^2)$ | $O(L^2)$ | Theorems 2–3 |
| Smooth dissipative potential with bounded clean Hessian and second moment $O(d)$ | $\Omega(\sqrt{d/L}+d\epsilon^2)$ | $O(\sqrt d\,L^6+d\epsilon^2L^{14})$ | Theorems 14 and 26 |
| Arbitrary law on $[-1,1]^d$ smoothed at known standard deviation $1/d$ | $\Omega(\sqrt{dL}+dL^2\epsilon^2)$ | — | Theorem 14 |
| Scalar updates from one Gaussian vector with bounded response coefficients after elimination | $\Omega(L^{7/3})$ | — | Theorem 12 |

The first row remains open between the two bounds. The last row concerns a restricted sampler with a positive allowance. Even for a smooth finite Gaussian mixture, removing the lower scale altogether gives supremum TV risk one at every finite cap with pointwise exact answers (Theorem 13).

### Three distinctions behind the rates

**Regular paths and a specified coupling.** Theorems 6–7 give a sharp uniform factorial exponent $3/2$ for the root mean square of the material derivatives of the heat score in local units. Section 4 uses this to take $O(\sqrt L)$ steps per octave. The proof accounts for both ends of the noise window and for the first row where the likelihood comparison fails. On a product family, Theorem 11 shows that a stable scalar formula for a prescribed endpoint needs $\Omega(L^{5/2})$ exact trajectory observations even for Euclidean error $d^{1/20}$ with high probability. The matching formula has $o(1)$ RMS error. A sampler targeting a law can choose its coupling.

**Exact Gaussian scores and noisy ones.** For $2\le\kappa\le d^{1/4}$, a hidden eigenbasis with public spectrum in $[1,\kappa]$ forces $\Omega(L\log\kappa)$ exact queries even at TV $1/3$, with fully adaptive inputs and arbitrary outputs. The matching exact-score upper bound reaches inverse-polynomial error. With unknown means and marginally accurate scores, the fixed-TV Gaussian cost stays $\Theta(L^2)$ for $0\le\epsilon\le L^{-8}$. For $0<\epsilon\le1$, the infimum risk over arbitrary finite budgets is $\Theta(\min\{1,\epsilon\sqrt L\})$ (Proposition 10). The efficient sampler attains that order with $O_C(L^2)$ calls for $d^{-C}\le\epsilon\le L^{-8}$.

**Search and precision.** Section 9.3 explains why the $\sqrt{dL}$ search term at a shrinking cutoff follows from the proof of [Xun and Price](https://arxiv.org/abs/2604.10857v2). It checks uniformity in the scale ratio. The construction also builds on the codebook arguments of [Chen, Chen, Chewi, Lu, Wang and Zhang](https://optimal-diffusions.github.io/papers/lower.pdf) and the fixed-smoothing estimates of [Wang and Zhang](https://arxiv.org/abs/2612.27482). The precision terms distinguish the shrinking cutoff from the bounded clean Hessian setting.

### Further results

Sections 10–14 cover mixtures with access only to the mixture score, domination, products in unknown orthogonal subspaces, integrated error and finite training grids. They use the weighted derivative method of [Zou](https://doi.org/10.5281/zenodo.25329816). Section 15 treats absolute Wasserstein accuracy in an oblivious exact-score span. Section 16 determines the query and round tradeoff on products with public frequencies and a separate risk law on a class without a spectral gap. Sections 17–18 compare parallel obstructions and a general upper bound under smoothness of the clean potential.

### Reproduction

Run these commands from the directory containing the manuscript. The bibliography is included in the source. The single-threaded verifier uses Python 3.8 or later and the standard library. Both runs retain explicit failure checks.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -W error -O verify.py
~~~

The program checks finite identities, counterexamples to invalid simplifications and numerical instances. The uniform estimates and the minimax statements rely on the proofs. Appendix A specifies the scope of the computations.

### Formal verification in Lean 4

The release includes the companion archive [`DiffusionSamplingLean_4K.tar.gz`](DiffusionSamplingLean_4K.tar.gz) (Lean `v4.35.0` and Mathlib; 13 source modules, 7,877 lines, 164 audited headline declarations, 22 native `rfl` specification-gate locks, `0 sorry`, `0` custom axioms, `0 native_decide`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`). It is independently verified across all four checkers: clean `lake --wfail build` (0 warnings), `leanchecker`, `leanchecker-paranoid`, and Rust `nanoda_bin` verifying 52,243 exported declarations with 0 errors. It machine-verifies the algebraic, combinatorial, analytic, and finite-probability engines of all main theorems (including the sharp $(n!)^{3/2}$ factorial-weight convolutions, odd-parity commutator cancellation, $O(JL^{5/2}/\log L)$ step balance, shifted Legendre lower bound, complex $|\tanh|\le 1$ strip bound, discrete Grönwall $\Omega(L^{7/3})$ tradeoff, adaptive Newman reflection, Gaussian minimax filter, causal quadrature, first-mark decomposition, and planted-book obstructions), while scoping continuous-time SDE/ODE measurability, Haar deferred revelation, elliptic Sobolev regularity, Markov-chain KL telescoping, and Schatten/Khintchine tensor steps to the manuscript's analytic proofs and `verify.py`.
