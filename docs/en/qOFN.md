# qOFN — stepped ordered fuzzy numbers in vofnq

[Polska wersja](../pl/qOFN.md) · [User guide](README.md)

**qOFN** is the name of the fuzzy numbers used in vofnq: a K-level (stepped)
generalisation of the vectorial ordered fuzzy numbers **vOFN** of Zarzycki,
Żak and Czerniak. In this repository "vOFN" means only the classical vOFN of
that paper; everything vofnq computes is qOFN. In code: class `QOFN`
(`StepVOFN` remains as a compatibility alias).

Three parts: the history from OFN to qOFN, the mathematical basis (with a
formal comparison of vOFN and qOFN in §2.8), and the significance for the solution.

---

## 1. History: from OFN through vOFN to qOFN

| Stage | Who, when | Representation | Contribution | Left open |
| --- | --- | --- | --- | --- |
| **OFN** | W. Kosiński, P. Prokopowicz, D. Ślęzak, c. 2002–2003 | a pair of functions `(f, g)` on [0, 1]: rising and falling slope | order (direction), pointwise arithmetic on functions, a linear space: `A − A = 0`, no growth of fuzziness | "improper" numbers, functional representation is hard to compute with |
| **vOFN** | H. Zarzycki, A. Żak, J. M. Czerniak, *Applied Sciences* 15(13):7427, 2025 | trapezoid `A[a, b, c, d]` as two vectors `F_A`, `G_A` | finite representation (4 numbers), componentwise arithmetic, order `S_A ∈ {−1, 0, 1}`, shape normalisation operator (SNO), comparison metric | a slope is a single segment; real numbers only |
| **qOFN (stepped)** | Ewald, vofnq project, December 2026 | `2K` coordinates on a shared grid of levels `μ_1 … μ_K` | slope shape through K points, complex coordinates, application to quantum simulation | independent errors between gates are not expressible by the arithmetic (handled by `vofnq.independent`, see §3) |

### Changes introduced in vofnq, step by step

1. **From angle to amplitude.** A gate angle is to be fuzzy and the simulation
   must keep the linearity of quantum mechanics. Componentwise vOFN arithmetic
   is linear and has additive inverses, so it suits amplitudes — unlike
   classical fuzzy arithmetic, where fuzziness grows with every operation.
2. **K points instead of 2 (steps).** A trapezoid describes a slope by one
   segment. A quantum circuit's output depends on the angle through cos and
   sin, so the output slope is not a segment. qOFN describes each slope by K
   points on a shared level grid; K = 2 is exactly vOFN.
3. **Complex coordinates.** Amplitudes are complex; the rules stay the same
   (componentwise). Shape quantities (support, core, direction, centroid) are
   computed only for real qOFN, e.g. probabilities.
4. **Own auxiliary definitions:** shape normalisation by sorting the
   coordinates (an analogue of SNO, not its definition in the paper),
   direction `sign(last − first coordinate)`, centroid of the polyline.
5. **Triangle as the drift model** (after the Monte Carlo validation). A
   trapezoid with a flat core does not sample the neighbourhood of the nominal
   value; a triangle (`QOFN.drift(θ, δ, G)`) does.
6. **The recognised limit and how it is closed.** Componentwise arithmetic
   describes a common error (drift of the whole device). Independent errors
   between gates are added by `vofnq.independent`: each alpha-cut is widened by
   the sum of |∂P/∂θ_g|·δ_g (Zadeh extension of the linearised response),
   keeping the direction of the common part.

---

## 2. Mathematical basis

### 2.1 Definition

Let `K ≥ 2` and let the grid of membership levels be shared:

```latex
\Lambda_K = \{\mu_1, \dots, \mu_K\}, \qquad \mu_k = \frac{k-1}{K-1}.
```

A qOFN over a field 𝔽 ∈ {ℝ, ℂ} is a vector

```latex
a = (F_1, \dots, F_K,\; G_K, \dots, G_1) \in \mathbb{F}^{2K},
```

where `F_k` and `G_k` are the points of the rising and falling slope at level
`μ_k`. A real qOFN is **proper** when its coordinates are non-decreasing in
this layout.

### 2.2 Relation to OFN and vOFN: sampling

An OFN is a pair of functions `(f, g)` on [0, 1] with pointwise operations.
The sampling map

```latex
E_K(f, g) = \big(f(\mu_1), \dots, f(\mu_K),\; g(\mu_K), \dots, g(\mu_1)\big)
```

preserves the operations, because OFN operations are pointwise:

```latex
E_K(A \circ B) = E_K(A) \circ E_K(B), \qquad \circ \in \{+, -, \cdot, /\}.
```

So a qOFN is an **exact image of OFN arithmetic on K levels**, not an
approximation of it: the result of an operation on qOFN is exactly the samples
of the result of the operation on OFN. For K = 2 and linear slopes this gives
the vOFN `[a, b, c, d]`.

### 2.3 Algebraic structure

`(𝔽^{2K}, +, ·)` with componentwise operations is the direct product of 2K
copies of 𝔽:

- a vector space and a commutative ring with unit `(1, …, 1)`;
- an element is invertible ⇔ no coordinate is zero; zero divisors exist, so
  division by a qOFN with a zero coordinate is undefined (vofnq raises);
- `A − A = 0` for every A (inherited from OFN).

Operations on numbers from different grids make no sense (coordinate j must lie
on the same level), which is why the grid is global.

### 2.4 Quantum state with qOFN amplitudes

The state of n qubits with amplitudes in ℂ^{2K} is an element

```latex
\Psi \in \mathbb{C}^{2K} \otimes \mathcal{H}_n, \qquad \Psi = \sum_{j=1}^{2K} |j\rangle \otimes |\psi_j\rangle .
```

A gate with a fuzzy angle `θ̃ = (θ_1, …, θ_{2K})` acts block-diagonally:

```latex
\tilde U(\tilde\theta) = \sum_{j=1}^{2K} |j\rangle\langle j| \otimes U(\theta_j).
```

**Theorem (scenario decomposition).** A circuit with qOFN gates is a direct sum
of 2K ordinary circuits: `|ψ_j⟩` is the state of the ordinary circuit in which
every gate has angle `θ_j`. This follows because all `Ũ` are block-diagonal in
the same basis `|j⟩`. The probability of outcome x is the qOFN

```latex
P(x) = \big(|\langle x|\psi_1\rangle|^2, \dots, |\langle x|\psi_{2K}\rangle|^2\big).
```

The theorem gives the simulator's exactness (each coordinate is an exact
circuit; tests compare with Qiskit) and its cost: 2K ordinary runs.

### 2.5 Possibilistic interpretation

For an angle `θ̃ = drift(θ, δ)` the pair `(F_k, G_k)` is the end points of the
alpha-cut at `α = μ_k`. If an outcome probability is a **monotone** function of
the angle on that cut, the image of the cut is determined by the images of its
end points:

```latex
p\big([\theta_{F_k}, \theta_{G_k}]\big) = \big[\min(p(\theta_{F_k}), p(\theta_{G_k})),\; \max(\cdot)\big],
```

i.e. the output qOFN is the **exact** Zadeh extension. When the function is not
monotone, an extremum inside the cut is not seen — this explains why the
trapezoid (no points inside its core) underestimates the range and why a
triangle with larger K closes the gap.

Because all gates use the same coordinate j, the scenarios are
**comonotone**: at level k all angles shift together. This is the common-drift
model. Independent errors would require cuts of the Cartesian product of all
angles, i.e. `(2K)^G` combinations for G gates — or, as `vofnq.independent`
does, a first-order (linearised) treatment.

### 2.6 Derived quantities

- **Direction:** `S = sign(a_{2K} − a_1)` with a tolerance; S = −1 means the
  output decreases as the parameters move from the F side to the G side.
- **Normalisation:** sorted coordinates; from it the support `[min, max]` and
  the core `[a_(K), a_(K+1)]`.
- **Centroid:** centre of mass of the polyline through the points `(x_i, μ_i)`
  after normalisation, computed in double precision.

### 2.7 Linear functions: QUBO energy and linearised responses

The QUBO energy `E(x) = Σ h_i x_i + Σ J_ij x_i x_j` is linear in the
coefficients. For independent fuzzy errors of the coefficients, the Zadeh
extension of a linear function is computed exactly on alpha-cuts:

```latex
E_\alpha = \Big[\sum_i \underline{c}_{i,\alpha}\, s_i,\; \sum_i \overline{c}_{i,\alpha}\, s_i\Big] \quad (\text{taking the signs of } s_i \text{ into account}),
```

with no exponential number of combinations. The width grows linearly with the
number n of independent errors, while a probabilistic spread grows like √n —
which is why random errors are better described probabilistically and qOFN is
kept for the systematic part. The same construction, applied to the
linearised outcome probability, is used by `vofnq.independent`.

### 2.8 Formal difference between vOFN and qOFN

**Spaces.** A vOFN is a vector `v = (a, b, c, d) ∈ ℝ⁴` whose slopes are
segments. A qOFN is a vector `q = (F_1, …, F_K, G_K, …, G_1) ∈ 𝔽^{2K}`,
𝔽 ∈ {ℝ, ℂ}, on the grid `μ_k = (k−1)/(K−1)`. Both use componentwise operations.

**Projection and embedding.** Define two maps:

```latex
\pi : \mathbb{F}^{2K} \to \mathbb{F}^{4}, \qquad \pi(q) = (F_1,\, F_K,\, G_K,\, G_1),
```

```latex
\iota_K : \mathbb{R}^{4} \to \mathbb{R}^{2K}, \qquad
\iota_K(a,b,c,d) = \big(a + (b-a)\mu_k\big)_{k=1}^{K} \,\Vert\, \big(d + (c-d)\mu_k\big)_{k=K}^{1}.
```

1. **π is a ring homomorphism** (it selects coordinates): for every operation
   ∘ ∈ {+, −, ·, /}, `π(A ∘ B) = π(A) ∘ π(B)`. vOFN arithmetic is therefore
   exactly qOFN arithmetic restricted to the levels μ = 0 and μ = 1.
2. **ι_K is a right inverse of π and a linear map:** `π ∘ ι_K = id`,
   `ι_K(A + B) = ι_K(A) + ι_K(B)`, `ι_K(λA) = λ ι_K(A)`. For K = 2, ι_K is the
   identity — a vOFN is a qOFN with K = 2.
3. **For K > 2, ι_K does not preserve multiplication.** The product of two
   linear slopes is quadratic in μ, and vOFN replaces it by the chord between
   the products of the end points. The difference is explicit:

   ```latex
   \big(\iota_K(A)\cdot\iota_K(B)\big)_{F_k} - \iota_K(A\cdot B)_{F_k}
     = -\,\mu_k(1-\mu_k)\,(b_A-a_A)(b_B-a_B),
   ```

   and likewise for the G slope with `(c − d)` in place of `(b − a)`. It
   vanishes only at the ends (μ = 0, 1) or when a slope is vertical (a crisp
   value on that slope). Example: A = B = [0, 1, 1, 2], K = 3, μ = 0.5: qOFN
   gives 0.25, vOFN 0.5.
4. **Consequence: qOFN keeps curvature, vOFN linearises it.** The qOFN product
   is the exact samples of the OFN product (`(f_A f_B)(μ_k)`, §2.2); the vOFN
   product is their linear interpolation between the ends. The same holds for
   division, powers and nonlinear functions (cos, sin in gates): vOFN knows
   them only at the slope ends, qOFN at each of the K levels.
5. **Shape representation error.** If an OFN slope `f` is C², its qOFN
   polyline satisfies

   ```latex
   \max_{\mu\in[0,1]} \big| f(\mu) - (I_K f)(\mu) \big| \;\le\; \frac{\max|f''|}{8\,(K-1)^2},
   ```

   while for vOFN (K = 2) the bound is `max|f''| / 8` and does not shrink.
   The convergence of the triangle to Monte Carlo as K grows (E1) is a
   consequence.
6. **Direction is consistent.** `S_qOFN(A) = sign(G_1 − F_1) = sign(d − a) =
   S_vOFN(π(A))`: qOFN inherits the vOFN orientation, because direction
   depends only on the ends, which π keeps.
7. **Field of coefficients.** vOFN is over ℝ; qOFN over ℂ, which amplitudes
   need. Shape quantities (support, core, direction, centroid) are defined only
   for real qOFN.

| | vOFN | qOFN |
| --- | --- | --- |
| Space | ℝ⁴ | 𝔽^{2K}, 𝔽 ∈ {ℝ, ℂ} |
| Slope | segment | polyline through K points |
| Relation | `vOFN = π(qOFN)` | `qOFN ⊇ ι_K(vOFN)` |
| Addition, scalar multiplication | compatible with ι_K | compatible with ι_K |
| Multiplication, division, nonlinear functions | chord between the ends | exact samples on K levels |
| Shape error of a C² slope | ≤ max\|f''\|/8 | ≤ max\|f''\|/(8(K−1)²) |
| Direction | `S_A` | `S(π(A)) = S_A` |

Identities 1–3 and 6 are checked in `tests/test_vofn_vs_qofn.py`.

---

## 3. Significance for the solution

| Property of qOFN | What it gives in vofnq | Evidence |
| --- | --- | --- |
| Componentwise arithmetic = image of OFN arithmetic | the simulation is exact, not approximate; every coordinate can be checked with an ordinary simulator | unit tests, agreement with Qiskit to 1e-12 |
| `A − A = 0`, no growth of fuzziness | amplitudes can cancel (interference) without artificial widening of intervals | arithmetic tests |
| 2K scenarios instead of thousands of samples | a sensitivity profile of the output in 4–32 runs instead of 4000 | validation: ~260× faster than Monte Carlo at 24 qubits |
| K points per slope | the shape of the output, not only its edges; convergence to the Monte Carlo range as K grows | triangle, K = 16: excess ≤ 0.0001 |
| Direction | whether the output rises or falls under drift — not available from a Monte Carlo point cloud | 100% agreement for δ ≤ 0.1 rad |
| Comonotone scenarios | a good model of calibration drift of the whole device (the systematic part μ of D-Wave errors) | — |
| Componentwise arithmetic does not cover independent errors | on its own it underestimates their spread 2–4×; `vofnq.independent` adds them as a symmetric widening of alpha-cuts (first order), keeping the direction of the common part; in the QUBO tool the random part is Gaussian | coverage: common drift alone 65–83%, with `vofnq.independent` 100% for δ ≤ 0.1 rad |

**Conclusion.** qOFN combines the exactness of an ordinary simulator with a
cheap sensitivity analysis to systematic error. In the QUBO tool qOFN
describes the systematic part of hardware errors (a guarantee), while the
random part is described by a probabilistic model (a realistic spread).

## References

- W. Kosiński, P. Prokopowicz, D. Ślęzak — the OFN model (papers from
  2002–2003); overview: P. Prokopowicz, J. Czerniak, D. Mikołajewski,
  Ł. Apiecionek, D. Ślęzak (eds.), *Theory and Applications of Ordered Fuzzy
  Numbers*, Springer, 2017.
- H. Zarzycki, A. Żak, J. M. Czerniak, *A Novel Approach to the Vectorial
  Redefinition of Ordered Fuzzy Numbers for Improved Arithmetic and Directional
  Representation*, Applied Sciences 15(13):7427, 2025.
