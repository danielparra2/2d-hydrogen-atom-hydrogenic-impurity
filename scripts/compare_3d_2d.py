"""
compare_3d_2d.py
================
Pure analytic comparison of the 3D and 2D hydrogen atom ground states.
No FEM, no external data files.

All quantities are in atomic units (a0 = 1, Ry = 1) unless otherwise noted.

Physical context
----------------
3D hydrogen atom:
    psi_3D(r) = (1/sqrt(pi)) * exp(-r)
    P_3D(r) = 4*pi * r^2 * |psi_3D|^2 = 4 * r^2 * exp(-2r)

2D hydrogen atom ground state (n=0, m=0):
    The 2D Coulomb problem gives E_n = -Ry / (n + 1/2)^2.
    For n=0: E_0 = -4 Ry.
    Normalized wavefunction with a0=1:
        N = 2*sqrt(2) / sqrt(pi)
        psi_2D(r) = N * exp(-2r)
    Radial probability density (cylindrical geometry):
        P_2D(r) = 2*pi * r * |psi_2D|^2 = 16 * r * exp(-4r)

References
----------
- Yang, X.L. et al., Phys. Rev. A 43, 1186 (1991)  [2D hydrogen energy spectrum]
- Loudon, R., Am. J. Phys. 27, 649 (1959)          [1D/2D Coulomb problem]
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from pathlib import Path

# ---------------------------------------------------------------------------
# Radial probability densities (normalized, a0 = 1)
# ---------------------------------------------------------------------------

def P_3D(r):
    """Radial probability density for the 3D hydrogen 1s state.

    P_3D(r) = 4 r^2 exp(-2r), normalised so that int_0^inf P_3D dr = 1.
    """
    return 4.0 * r**2 * np.exp(-2.0 * r)


def P_2D(r):
    """Radial probability density for the 2D hydrogen ground state (n=0).

    psi_2D(r) = (2*sqrt(2) / sqrt(pi)) * exp(-2r)
    P_2D(r) = 2*pi * r * |psi_2D|^2 = 16 * r * exp(-4r),
    normalised so that int_0^inf P_2D dr = 1.
    """
    return 16.0 * r * np.exp(-4.0 * r)


# ---------------------------------------------------------------------------
# Numerical verification
# ---------------------------------------------------------------------------

def integrate(f, a=0.0, b=np.inf):
    val, _ = quad(f, a, b, limit=200)
    return val


def r_expectation(P):
    """<r> = int_0^inf r * P(r) dr."""
    return integrate(lambda r: r * P(r))


def r_most_probable_3D():
    """Maximum of P_3D: dP/dr = 0 → 8r exp(-2r) - 8r^2 exp(-2r) = 0 → r = 1."""
    return 1.0


def r_most_probable_2D():
    """Maximum of P_2D: dP/dr = 0 → 16 exp(-4r) - 64r exp(-4r) = 0 → r = 1/4."""
    return 0.25


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- normalization check ---
    norm_3D = integrate(P_3D)
    norm_2D = integrate(P_2D)

    # --- energies (analytic, exact) ---
    E_3D_Ry  = -1.0   # E_n = -1/n^2 Ry, n=1
    E_2D_Ry  = -4.0   # E_n = -1/(n+0.5)^2 Ry, n=0
    E_3D_eV  = E_3D_Ry * 13.605693  # 1 Ry = 13.6057 eV
    E_2D_eV  = E_2D_Ry * 13.605693

    # --- expectation values ---
    r_mean_3D = r_expectation(P_3D)
    r_mean_2D = r_expectation(P_2D)

    # --- most probable radii ---
    r_prob_3D = r_most_probable_3D()
    r_prob_2D = r_most_probable_2D()

    # --- print table ---
    print("=" * 55)
    print("  3D vs 2D hydrogen atom — analytic comparison")
    print("  (atomic units: a0 = 1, Ry = 13.606 eV)")
    print("=" * 55)
    print(f"  Normalization check:  3D = {norm_3D:.6f},  2D = {norm_2D:.6f}")
    print()
    print(f"  {'Property':<30} {'3D':>10} {'2D':>10}")
    print(f"  {'-'*50}")
    print(f"  {'Ground state energy (Ry)':<30} {E_3D_Ry:>10.1f} {E_2D_Ry:>10.1f}")
    print(f"  {'Ground state energy (eV)':<30} {E_3D_eV:>10.4f} {E_2D_eV:>10.4f}")
    print(f"  {'Most probable radius (a0)':<30} {r_prob_3D:>10.4f} {r_prob_2D:>10.4f}")
    print(f"  {'<r> (a0)':<30} {r_mean_3D:>10.4f} {r_mean_2D:>10.4f}")
    print("=" * 55)

    # --- plot ---
    r = np.linspace(0, 6, 1000)
    p3 = P_3D(r)
    p2 = P_2D(r)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r, p3, label="3D hydrogen 1s", color="#1f77b4", linewidth=2)
    ax.plot(r, p2, label="2D hydrogen 1s (ground state)", color="#d62728", linewidth=2)

    ax.axvline(r_prob_3D, color="#1f77b4", linestyle="--", linewidth=1.2,
               label=f"$r_{{prob}}^{{3D}} = a_0$")
    ax.axvline(r_prob_2D, color="#d62728", linestyle="--", linewidth=1.2,
               label=f"$r_{{prob}}^{{2D}} = a_0/4$")

    ax.set_xlabel(r"$r \;/\; a_0$", fontsize=12)
    ax.set_ylabel("Radial probability density", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 6)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    out_dir = Path(__file__).parent.parent / "figures"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "compare_3d_2d.png"
    fig.savefig(out_path, dpi=150)
    print(f"\n  Figure saved → {out_path}")


if __name__ == "__main__":
    main()
