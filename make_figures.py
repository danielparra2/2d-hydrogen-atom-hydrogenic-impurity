#!/usr/bin/env python3
"""Reproduce the figures of the 2D hydrogen / hydrogenic-impurity repository.

Run from the repository root:

    python make_figures.py

The in-house P2 finite-element solver is used for two systems that share the
same dimensionless 2D Coulomb equation:

1. a hydrogenic donor in GaAs confined to a disk of radius R = 200 nm;
2. the 2D hydrogen atom in vacuum (same equation, atomic scale).

The analytic 3D-vs-2D comparison is built on top of the exact solution.

Outputs
-------
``data/energies.csv``
    Exact vs FEM energies for both systems at two domain sizes.
``figures/orbitals_gaas.png``
    Probability density of the eight donor orbitals (R = 200 nm).
``figures/orbitals_vacuum.png``
    Probability density of the eight 2D hydrogen orbitals.
``figures/compare_3d_2d.png``
    Radial probability density of the 3D and 2D ground states.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

import atomo2d.analitica as an
import atomo2d.fem as fem
from atomo2d.fem import GAAS, VACIO
from atomo2d.figuras import plot_orbitals


CASOS = [
    {
        "name": "gaas",
        "material": GAAS,
        "R_nm": 200.0,
        "R_check_nm": 300.0,
        "r0_nm": 0.001,
        "hmax_nm": 2.5,
        "zoom_nm": 200.0,
        "title": "Hydrogenic donor in GaAs",
        "fig_title": "Hydrogenic donor in GaAs — probability density (FEM, R = 200 nm)",
        "fig": "orbitals_gaas.png",
    },
    {
        "name": "vacuum",
        "material": VACIO,
        "R_nm": 40.0 * VACIO.a_star_nm,
        "R_check_nm": 60.0 * VACIO.a_star_nm,
        "r0_nm": 0.0001 * VACIO.a_star_nm,
        "hmax_nm": 0.2 * VACIO.a_star_nm,
        "zoom_nm": 20.0 * VACIO.a_star_nm,
        "title": "2D hydrogen atom in vacuum",
        "fig_title": "2D hydrogen atom — probability density (FEM)",
        "fig": "orbitals_vacuum.png",
    },
]


# ---------------------------------------------------------------------------
# FEM: solve and build the real orbitals
# ---------------------------------------------------------------------------

def construir_y_resolver(caso: dict, R_nm: float):
    material = caso["material"]
    mesh = fem.construir_malla(
        R_nm=R_nm,
        r0_nm=caso["r0_nm"],
        n_theta=96,
        alpha=0.18,
        hmax_nm=caso["hmax_nm"],
        incluir_origen=True,
        conectividad="delaunay",
        offset_alternado=False,
        a_star_nm=material.a_star_nm,
    )
    K, M, D = fem.ensamblar(mesh)
    vals, vecs, free, Mff = fem.resolver_modos(mesh, K, M, k=16, sigma=-3.0)
    return mesh, K, M, D, vals, vecs, free, Mff


def fase_relativa(phi: np.ndarray, free: np.ndarray, iref: int) -> np.ndarray:
    """Fix the global phase using the coefficient of a reference node."""
    j = int(np.where(free == iref)[0][0])
    coef = phi[j]
    if abs(coef) < 1e-300:
        return phi
    return phi * np.exp(-1j * np.angle(coef))


def normalizar(v: np.ndarray, Mff) -> np.ndarray:
    return v / np.sqrt(np.real(v.conj() @ (Mff @ v)))


def construir_orbitales(mesh, D, vecs, free, Mff) -> dict[str, np.ndarray]:
    """Build the eight real orbitals with their (n, m) labels."""
    grupos = [[0], [1, 2, 3], [4, 5, 6, 7, 8]]
    desc = fem.descomponer_angular(mesh, D, vecs, free, grupos)

    def phi_m(g, m):
        return g["phi"][:, int(np.argmin(np.abs(g["m"] - m)))]

    pos_free = {int(g): i for i, g in enumerate(free)}
    vertices_libres = [i for i in range(mesh["nv"]) if i in pos_free]
    r_ref = 0.5  # in units of a*
    iref_x = min(
        vertices_libres,
        key=lambda i: np.hypot(
            mesh["p2_pts"][i, 0] - r_ref, mesh["p2_pts"][i, 1]
        ),
    )

    def s_orbital(g):
        phi = fase_relativa(phi_m(g, 0), free, 0)
        return fem.incrustar(normalizar(np.real(phi), Mff), free, mesh["ndof"])

    def real_orbital(g, m, parte):
        phi = fase_relativa(phi_m(g, m), free, iref_x)
        v = np.real(phi) if parte == "re" else np.imag(phi)
        return fem.incrustar(normalizar(v, Mff), free, mesh["ndof"])

    g0, g1, g2 = desc
    return {
        "1s": s_orbital(g0),
        "2s": s_orbital(g1),
        "2px": real_orbital(g1, +1, "re"),
        "2py": real_orbital(g1, +1, "im"),
        "3s": s_orbital(g2),
        "3px": real_orbital(g2, +1, "re"),
        "3py": real_orbital(g2, +1, "im"),
        "3dxy": real_orbital(g2, +2, "im"),
    }


def energias_de_orbitales(orb, K, M, ry_star_mev: float) -> dict[str, float]:
    return {
        name: float((u @ (K @ u)) / (u @ (M @ u)) * ry_star_mev)
        for name, u in orb.items()
    }


def filas_tabla(caso, energias_R, energias_Rcheck):
    material = caso["material"]
    filas = []
    for nombre, n, m, _kind in an.ESTADOS:
        eteo = an.energia(n, material)
        eR = energias_R[nombre]
        eRc = energias_Rcheck[nombre]
        filas.append(
            [
                nombre,
                f"({n},{m:+d})" if m != 0 else f"({n},0)",
                f"{eteo:.4f}",
                f"{eR:.4f}",
                f"{eR - eteo:+.4f}",
                f"{eRc:.4f}",
                f"{eRc - eteo:+.4f}",
            ]
        )
    return filas


def procesar_caso(caso: dict) -> dict:
    material = caso["material"]
    print(f"\n=== {caso['title']} ===")
    print(f"a* = {material.a_star_nm:.6f} nm, Ry* = {material.ry_star_mev:.6f} meV")
    print(f"R = {caso['R_nm']:.4f} nm, r0 = {caso['r0_nm']:.6g} nm")

    print("  solving R ...")
    mesh, K, M, D, vals, vecs, free, Mff = construir_y_resolver(caso, caso["R_nm"])
    orb = construir_orbitales(mesh, D, vecs, free, Mff)
    ev = fem.evaluador_p2(mesh)
    energias = energias_de_orbitales(orb, K, M, material.ry_star_mev)

    print("  solving R_check ...")
    mesh_c, Kc, Mc, Dc, valsc, vecsc, freec, Mffc = construir_y_resolver(
        caso, caso["R_check_nm"]
    )
    orbc = construir_orbitales(mesh_c, Dc, vecsc, freec, Mffc)
    energias_c = energias_de_orbitales(orbc, Kc, Mc, material.ry_star_mev)

    plot_orbitals(
        orb,
        energias,
        ev,
        material.a_star_nm,
        an.ESTADOS,
        r_zoom_nm=caso["zoom_nm"],
        title=caso["fig_title"],
        outfile=REPO / "figures" / caso["fig"],
    )

    filas = filas_tabla(caso, energias, energias_c)

    print(f"\nTable — {caso['title']} (meV)")
    print(
        f"{'State':<8}{'(n,m)':<8}{'E_theory':>12}"
        f"{'E_FEM_R':>12}{'diff':>10}{'E_FEM_Rc':>12}{'diff':>10}"
    )
    for fila in filas:
        print(
            f"{fila[0]:<8}{fila[1]:<8}{fila[2]:>12}"
            f"{fila[3]:>12}{fila[4]:>10}{fila[5]:>12}{fila[6]:>10}"
        )

    return {"name": caso["name"], "table": filas}


# ---------------------------------------------------------------------------
# Analytic 3D vs 2D comparison
# ---------------------------------------------------------------------------

def P_3D(r):
    """Radial probability density of the 3D hydrogen 1s state (a0 = 1)."""
    return 4.0 * r**2 * np.exp(-2.0 * r)


def P_2D(r):
    """Radial probability density of the 2D hydrogen ground state (a0 = 1)."""
    return 16.0 * r * np.exp(-4.0 * r)


def _expectation(P) -> float:
    val, _ = quad(lambda r: r * P(r), 0.0, np.inf, limit=200)
    return val


def plot_compare_3d_2d() -> None:
    """Radial probability density of the 3D and 2D ground states."""
    r_prob_3D, r_prob_2D = 1.0, 0.25
    r_mean_3D, r_mean_2D = _expectation(P_3D), _expectation(P_2D)

    print("\n=== 3D vs 2D hydrogen atom — analytic comparison ===")
    print(f"  {'Property':<30} {'3D':>10} {'2D':>10}")
    print(f"  {'-' * 50}")
    print(f"  {'Ground state energy (Ry)':<30} {-1.0:>10.1f} {-4.0:>10.1f}")
    print(f"  {'Ground state energy (eV)':<30} {-13.6057:>10.4f} {-54.4228:>10.4f}")
    print(f"  {'Most probable radius (a0)':<30} {r_prob_3D:>10.4f} {r_prob_2D:>10.4f}")
    print(f"  {'<r> (a0)':<30} {r_mean_3D:>10.4f} {r_mean_2D:>10.4f}")

    r = np.linspace(0, 6, 1000)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r, P_3D(r), label="3D hydrogen 1s", color="#1f77b4", linewidth=2)
    ax.plot(r, P_2D(r), label="2D hydrogen ground state", color="#d62728", linewidth=2)
    ax.axvline(r_prob_3D, color="#1f77b4", linestyle="--", linewidth=1.2,
               label=r"$r_{prob}^{3D} = a_0$")
    ax.axvline(r_prob_2D, color="#d62728", linestyle="--", linewidth=1.2,
               label=r"$r_{prob}^{2D} = a_0/4$")
    ax.set_xlabel(r"$r \;/\; a_0$", fontsize=12)
    ax.set_ylabel("Radial probability density", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 6)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(REPO / "figures" / "compare_3d_2d.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPO.joinpath("data").mkdir(exist_ok=True)
    REPO.joinpath("figures").mkdir(exist_ok=True)

    filas_csv = []
    for caso in CASOS:
        datos = procesar_caso(caso)
        for fila in datos["table"]:
            filas_csv.append([caso["name"]] + fila)

    with (REPO / "data" / "energies.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "case",
                "state",
                "(n,m)",
                "E_theory_meV",
                "E_FEM_R_meV",
                "diff_R",
                "E_FEM_Rcheck_meV",
                "diff_Rcheck",
            ]
        )
        writer.writerows(filas_csv)

    plot_compare_3d_2d()

    print("\nResults written to")
    print(f"  {REPO / 'data' / 'energies.csv'}")
    for caso in CASOS:
        print(f"  {REPO / 'figures' / caso['fig']}")
    print(f"  {REPO / 'figures' / 'compare_3d_2d.png'}")


if __name__ == "__main__":
    main()
