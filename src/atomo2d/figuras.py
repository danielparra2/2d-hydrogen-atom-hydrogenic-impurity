"""Orbital figures in the thesis colour style."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _etiqueta_energia(e_mev: float) -> str:
    """Energy label: eV for atomic scales, meV for semiconductor scales."""
    if abs(e_mev) >= 1000.0:
        return f"$E = {e_mev / 1000.0:.3f}$ eV"
    return f"$E = {e_mev:.4f}$ meV"


def _panel(densidades, energias, estados, r_nm, title, outfile):
    """2 x 4 grid of probability densities in the thesis style.

    Rainbow colour map on a light-blue background, linear scale, a disk with
    a black outline and no axes.
    """
    from .fem import dibujar_orbital

    fig, axs = plt.subplots(2, 4, figsize=(16, 8.6))
    for ax, (name, _n, _m, _kind) in zip(axs.ravel(), estados):
        dibujar_orbital(ax, densidades[name], r_nm)
        ax.set_title(f"{name}    {_etiqueta_energia(energias[name])}",
                     fontsize=13, pad=8)
    fig.suptitle(title, fontsize=17, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5, w_pad=1.0)
    fig.savefig(outfile, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_orbitals(orb, energies, evaluator, a_star_nm, estados, r_zoom_nm,
                  title, outfile, npts: int = 501):
    """Probability density |psi|^2 of the FEM orbitals (thesis style)."""
    x = np.linspace(-r_zoom_nm, r_zoom_nm, npts)
    X, Y = np.meshgrid(x, x)
    dens = {
        name: evaluator(orb[name], X / a_star_nm, Y / a_star_nm)
        for name, *_ in estados
    }
    _panel(dens, energies, estados, r_zoom_nm, title, outfile)
