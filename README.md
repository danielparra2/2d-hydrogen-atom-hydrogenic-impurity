<div align="center">

# The hydrogen atom you know is 3D. What if the electron lives in a plane?

### Analytic solution + finite elements from scratch

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Figures: CC BY 4.0](https://img.shields.io/badge/Figures-CC%20BY%204.0-lightgrey.svg)](figures/LICENSE)
[![Thesis](https://img.shields.io/badge/Thesis-Laureate%205.0-blueviolet)](https://github.com/danielparra2)

</div>

The 3D hydrogen atom is in every textbook. The 2D version — an electron confined to a plane
by a Coulomb potential — rarely appears in courses, yet it is directly relevant to quantum
wells and 2D materials where carriers are strongly confined. The energy levels are four times
deeper and the orbitals are four times more compact.

<p align="center">
  <img src="figures/compare_3d_2d.png" alt="Radial probability density of the 3D and 2D hydrogen 1s state" width="80%">
</p>

## 3D vs 2D: key numbers

All values computed analytically by [`scripts/compare_3d_2d.py`](scripts/compare_3d_2d.py).

| Property | 3D | 2D |
|---|---|---|
| Energy levels | −Ry / n², n = 1, 2, … | −Ry / (n + ½)², n = 0, 1, … |
| Ground state energy | −1 Ry (−13.61 eV) | −4 Ry (−54.42 eV) |
| Ground state wavefunction | exp(−r/a₀) | exp(−2r/a₀) |
| Most probable radius | a₀ | a₀/4 |
| ⟨r⟩ in ground state | 1.5 a₀ | 0.5 a₀ |
| Degeneracy at level n | n² | 2n + 1 |

The radial probability density for each case (atomic units, a₀ = 1):

- **3D 1s:** P(r) = 4 r² exp(−2r), normalised on [0, ∞).
- **2D ground state:** P(r) = 16 r exp(−4r), normalised on [0, ∞).

---

## Hydrogenic impurity in GaAs

The same 2D Coulomb equation applies to a donor impurity confined in a semiconductor
quantum well. Only two material parameters change:

| Parameter | Symbol | GaAs value |
|---|---|---|
| Effective mass | m* | 0.067 m₀ |
| Relative permittivity | εᵣ | 12.9 |
| Effective Bohr radius | a* = εᵣ (m₀/m*) a₀ | **10.19 nm** (~193× larger) |
| Effective Rydberg | Ry* = (m*/m₀) / εᵣ² Ry | **5.478 meV** (~2484× weaker) |
| Ground state energy | −4 Ry* | **−21.91 meV** |

<p align="center">
  <img src="figures/orbitals_gaas.png" alt="Eight hydrogenic donor orbitals in GaAs" width="96%">
  <br><sub><b>Eight orbitals of a hydrogenic donor in GaAs</b> computed with the P2 FEM solver
  (R = 200 nm, a* = 10.19 nm). Probability density |ψ|² on the same colour scale as the thesis.</sub>
</p>

<p align="center">
  <img src="figures/orbitals_vacuum.png" alt="Eight orbitals of the 2D hydrogen atom in vacuum" width="96%">
  <br><sub><b>Same solver, same equation, different scale:</b> the 2D hydrogen atom in vacuum
  (a* = 0.0529 nm). Compare the nodal structure with the GaAs panel.</sub>
</p>

---

## FEM validation

The solver uses P2 (quadratic Lagrange) elements on a Delaunay mesh with geometric refinement
toward the singularity, and a shift-invert eigensolver via SciPy `eigsh`.

Relative errors from [`results/energies.csv`](results/energies.csv), larger domain (R_check):

| Level | Analytic (meV) | FEM (meV) | Relative error |
|---|---|---|---|
| GaAs 1s | −21.9117 | −21.9105 | 5.5 × 10⁻⁵ |
| GaAs 2s | −2.4346 | −2.4346 | < 10⁻⁵ |
| Vacuum 1s | −54422.77 | −54419.82 | 5.4 × 10⁻⁵ |

Full tables and implementation details: [`docs/metodo.md`](docs/metodo.md).

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# analytic 3D vs 2D comparison + figure
python scripts/compare_3d_2d.py

# FEM validation (a few minutes on a laptop)
python scripts/validar.py
```

---

## Documentation

- [`docs/analitica.md`](docs/analitica.md) — full analytic derivation of the 2D Coulomb problem.
- [`docs/metodo.md`](docs/metodo.md) — FEM implementation: mesh, elements, assembly, eigensolver.

---

## Repository layout

```
2d-hydrogen-atom-hydrogenic-impurity/
├── src/atomo2d/
│   ├── analitica.py          energies, radial functions, real orbitals
│   ├── fem.py                Delaunay mesh, P2, assembly, eigensolver
│   └── figuras.py            orbital and mesh figures
├── scripts/
│   ├── compare_3d_2d.py      analytic 3D vs 2D comparison (this README's figures/numbers)
│   └── validar.py            runs FEM for both cases, writes results/ and figures/
├── notebooks/atomo_2d_fem.ipynb    step-by-step walkthrough (uses precomputed results)
├── results/
│   ├── resultados.json
│   └── energies.csv
├── figures/                  orbital, mesh and comparison figures
├── models/AH2D_material_base.mph   COMSOL reference model (GaAs, provenance only)
├── docs/
│   ├── analitica.md
│   └── metodo.md
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Citation and license

If you use this material, please cite it via [`CITATION.cff`](CITATION.cff).

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Figures:** CC BY 4.0 — see [`figures/LICENSE`](figures/LICENSE).

<div align="center">

**Author:** [Daniel Parra Parra](https://github.com/danielparra2) · Universidad Industrial de Santander (UIS) · sasukeda25@gmail.com

</div>
