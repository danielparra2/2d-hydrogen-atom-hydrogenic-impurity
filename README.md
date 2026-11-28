<div align="center">

# The hydrogen atom you know is 3D. What if the electron lives in a plane?

### Analytic solution + finite elements from scratch for the 2D Coulomb problem

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Figures: CC BY 4.0](https://img.shields.io/badge/Figures-CC%20BY%204.0-lightgrey.svg)](figures/LICENSE)

</div>

---

## 1. Motivation

The 3D hydrogen atom is solved in every textbook. The 2D version — an electron confined to a
plane by a Coulomb potential — almost never appears in courses, yet it is directly relevant to
quantum wells and 2D materials, where carriers are strongly confined.

This repository solves that 2D problem **analytically and with finite elements from scratch**,
and then applies the same solver to a hydrogenic donor in a semiconductor. No external FEM
library is used.

The analytic solutions, in terms of the Bohr radius `a₀`, are:

$$
\text{3D:}\quad \psi_{nlm}(r,\theta,\phi) = R_{nl}(r)\,Y_l^m(\theta,\phi),
$$

$$
R_{nl}(r) = \sqrt{\left(\frac{2}{n a_0}\right)^3
\frac{(n-l-1)!}{2n\,(n+l)!}}\;
e^{-r/(n a_0)}
\left(\frac{2r}{n a_0}\right)^{l}
L_{n-l-1}^{2l+1}\!\left(\frac{2r}{n a_0}\right),
$$

$$
\text{2D:}\quad \psi_{nm}(r,\phi) = R_{nm}(r)\,\Phi_m(\phi),
\qquad
\Phi_m(\phi) = \frac{1}{\sqrt{2\pi}}\,e^{im\phi},
$$

$$
R_{nm}(r) = N_{nm}\,\rho^{|m|}e^{-\rho/2}
L_{n-|m|}^{2|m|}(\rho),
\qquad
\rho = \frac{2r}{\left(n+\tfrac12\right)a_0},
$$

with `n = 1, 2, …`, `0 ≤ l ≤ n−1`, `−l ≤ m ≤ l` in 3D and `n = 0, 1, 2, …`, `|m| ≤ n` in 2D.

---

## 2. Hydrogenic impurity in GaAs (R = 200 nm)

<p align="center">
  <img src="figures/orbitals_gaas.png" alt="Probability density of the eight hydrogenic donor orbitals in GaAs, R = 200 nm" width="96%">
  <br><sub><b>Eight orbitals of a hydrogenic donor in GaAs</b> computed with the P2 FEM solver
  (R = 200 nm, a* = 10.19 nm). Probability density |ψ|².</sub>
</p>

The 2D Coulomb equation also describes a donor impurity confined in a quantum well; only two
material parameters change. The values used here are:

| Parameter | Symbol | GaAs value |
|---|---|---|
| Effective mass | m* | 0.067 m₀ |
| Relative permittivity | εᵣ | 12.9 |
| Effective Bohr radius | a* = εᵣ (m₀/m*) a₀ | **10.19 nm** |
| Effective Rydberg | Ry* = (m*/m₀) εᵣ⁻² Ry | **5.4779 meV** |
| Ground-state energy | −4 Ry* | **−21.9117 meV** |

**Theory vs FEM** — exact levels `Eₙ = −Ry*/(n + ½)²` against the solver at R = 200 nm:

| State | (n, m) | E theory (meV) | E FEM (meV) | Δ (meV) |
|---|---|---|---|---|
| 1s | (0, 0) | −21.9117 | −21.9105 | +0.0012 |
| 2s | (1, 0) | −2.4346 | −2.4346 | +0.0001 |
| 2px | (1, +1) | −2.4346 | −2.4346 | +0.0000 |
| 2py | (1, −1) | −2.4346 | −2.4346 | +0.0000 |
| 3s | (2, 0) | −0.8765 | −0.8675 | +0.0090 |
| 3px | (2, +1) | −0.8765 | −0.8695 | +0.0070 |
| 3py | (2, −1) | −0.8765 | −0.8695 | +0.0070 |
| 3dxy | (2, −2) | −0.8765 | −0.8737 | +0.0028 |

The residual on the 1s level comes from the `1/r` singularity at the origin, not from the
finite boundary.

---

## 3. Same solver — the 2D hydrogen atom in vacuum

Nothing in the solver depends on GaAs: the problem is written in units of `a*` and `Ry*`.
Setting `m* = m₀` and `εᵣ = 1` gives the 2D hydrogen atom, four times deeper and four
times more compact than the 3D one.

<p align="center">
  <img src="figures/orbitals_vacuum.png" alt="Probability density of the eight 2D hydrogen orbitals" width="96%">
  <br><sub><b>The 2D hydrogen atom in vacuum</b> (a* = 0.0529 nm). Same equation and solver;
  only the length and energy scales change.</sub>
</p>

| State | E theory (meV) | E FEM (meV) | Δ (meV) |
|---|---|---|---|
| 1s | −54422.7725 | −54419.8204 | +2.9521 |
| 2s | −6046.9747 | −6046.8566 | +0.1182 |
| 3s | −2176.9109 | −2176.8842 | +0.0267 |

The absolute error is a few meV on a 54 eV scale, i.e. a relative error of **~5 × 10⁻⁵**.

---

## 4. 2D vs 3D: key numbers

All values are analytic (`a₀ = 1`, `Ry = 13.606 eV`).

<p align="center">
  <img src="figures/compare_3d_2d.png" alt="Radial probability density of the 3D and 2D hydrogen ground states" width="72%">
</p>

| Property | 3D | 2D |
|---|---|---|
| Energy levels | −Ry / n², n = 1, 2, … | −Ry / (n + ½)², n = 0, 1, … |
| Ground-state energy | −1 Ry (−13.61 eV) | −4 Ry (−54.42 eV) |
| Ground-state wavefunction | exp(−r/a₀) | exp(−2r/a₀) |
| Most probable radius | a₀ | a₀/4 |
| ⟨r⟩ in the ground state | 1.5 a₀ | 0.5 a₀ |
| Degeneracy at level n | n² | 2n + 1 |

The radial probability densities are:

- **3D 1s:** `P(r) = 4 r² exp(−2r)`.
- **2D ground state:** `P(r) = 16 r exp(−4r)`.

---

## 5. Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python make_figures.py
```

`make_figures.py` runs the FEM solver on both systems (a few minutes on a laptop) and
writes:

```
data/energies.csv            exact vs FEM energies
figures/orbitals_gaas.png    hydrogenic donor, R = 200 nm
figures/orbitals_vacuum.png  2D hydrogen atom
figures/compare_3d_2d.png    3D vs 2D radial density
```

---

## 6. Method

- Unstructured **Delaunay** mesh with geometric refinement towards the `1/r` singularity.
- **P2 (quadratic Lagrange)** elements; sparse assembly of `K`, `M` and `Lz`.
- Generalized eigenproblem `K u = E M u` solved with SciPy `eigsh` (shift-invert).
- The solver is dimensionless (`x/a*`, `E/Ry*`), so one code covers both GaAs and vacuum.

---

## 7. Related work

This is the hydrogenic building block of a larger problem: it extends naturally to donor
impurities inside quantum-dot chains.

- **[quantum-dot-chain-impurity](https://github.com/danielparra2/quantum-dot-chain-impurity)** —
  effect of a donor impurity on a linear chain of five quantum dots.

---

## 8. Citation and license

If you use this material, please cite it via [`CITATION.cff`](CITATION.cff).

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Figures:** CC BY 4.0 — see [`figures/LICENSE`](figures/LICENSE).

<div align="center">

**Author:** [Daniel Parra Parra](https://github.com/danielparra2) · sasukeda25@gmail.com

</div>
