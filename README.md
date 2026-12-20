# Diffusion sampling with marginal score error
## Polylogarithmic bounds and their limits

Qian Peng and Peiwei Wu · December 20, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py)

How many smoothed score evaluations suffice for a single draw? The problem is that
the error is measured at a true noisy sample, while the sampler chooses its own
query points. The paper controls this change of law, including for a mixture whose
individual components have regular heat paths. The sampler sees the mixture score
alone.

### The marginal oracle

At heat time $r>0$, let $\mu_r=P*N(0,2rI)$ and $s_r=\nabla\log\mu_r$.
One call returns a vector from a fixed field. The per-level promise is
$2r\,\mathbb E_{\mu_r}\|\widehat s_r-s_r\|^2\le\epsilon^2$ for the full vector.
The sampler knows bounds on the relevant parameters. Computation between queries
is free. Section 1.1 states the measurability requirements. Sections 1 and 4
also treat integrated error and a sufficiently fine finite grid.

Theorem 1 bounds total variation (TV) to the original law, including the initial
Gaussian discrepancy and the residual smoothing error. A point mass illustrates
why the endpoint terms are necessary. Section 5 gives sufficient conditions for
making them small.

### Structured upper bounds

Let $L=\log d$. The table gives upper bounds on **total calls** up to constants
when the curvature parameter is bounded, the window has $O(L)$ octaves and the
order is $O(L)$. For example, the number of components and inverse requested
accuracy can be polynomial in $d$. The second sampler has an additional quadratic
score penalty, absorbed by the linear one at $\epsilon=d^{-C}$ for fixed $C>0$
in this regime.

| Promise in Theorem 1 | Sampler I | Sampler II |
| --- | ---: | ---: |
| One regular heat path | $L^8$ | $L^6/\log L$ |
| Mixture of regular components | $L^{12}$ | $L^{10}/\log L$ |
| Domination by a log-concave law with log density ratio at most $O(L)$ | $L^9$ | $L^7/\log L$ |
| Independent blocks of dimension $O(L)$ in an unknown orthogonal basis | $L^9$ | $L^7/\log L$ |
| Domination by such a block product with log density ratio at most $O(L)$ | $L^{12}$ | $L^{10}/\log L$ |

Corollary 2 answers [Zou's fixed-width question](https://doi.org/10.5281/zenodo.25329816).
With a known $O(d)$ second-moment bound and uniformly Lipschitz
Ornstein–Uhlenbeck scores, width one gives $O(d^{-1}+d^{-C}\sqrt L)$ TV in
$O(L^6/\log L)$ calls.

### Other models and limits

- **Exact scores.** Theorem 6 starts from one Gaussian and uses predetermined
  scalar linear combinations. For centered potentials with Hessian between
  $I$ and $\kappa I$, it attains absolute $W_2$ error $\delta$ in
  $O(\log^5(ed/\delta))$ calls. Proposition 7 gives the Gaussian benchmark.
- **Public frequencies.** On the oscillatory products of Theorem 8 the worst-case
  total calls and polynomial-width rounds for TV at most $1/3$ both have order
  $L^2/\log(1/\epsilon)$ when $8\log L\le\log(1/\epsilon)\le CL$.
- **Indistinguishability.** Theorem 9 determines minimax TV risk as a function
  of per-level score error on a specified zero-gap class, allowing any finite
  call cap. It leaves optimal query powers on the full structured classes open.
- **Smooth dissipative potentials.** Theorem 10 requires at least order
  $\sqrt{d/\log d}$ calls for TV at most $1/3$ on a smooth class with bounded
  original Hessian. Section 9 proves an upper bound for bounded original
  Hessian and second moment $O(d)$ under a jointly Borel all-level oracle.
  At $\epsilon=d^{-C}$ the dimension exponents agree for $C\ge1/4$.
  The dependence for $C<1/4$ remains open.

The introduction and Sections 3, 8 and 9 describe the predictor, correction and
lower-bound ideas from [Chen, Chen, Chewi, Lu, Wang and Zhang](https://github.com/optimal-diffusions/papers).
Section 9 derives the unrestricted comparison internally.

### Reproducing the checks

Run these commands in the directory containing the source. The bibliography
is part of the LaTeX file. The verifier uses only the Python standard library.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
python3 -I -B -W error -O verify.py
~~~

The program checks finite identities and selected numerical examples. It uses
explicit failure conditions in both modes. Its first scalar estimates test an
earlier, more conservative schedule. Appendix A explains which claims require
the analytic arguments. [Citation metadata](CITATION.cff) accompanies the manuscript.
