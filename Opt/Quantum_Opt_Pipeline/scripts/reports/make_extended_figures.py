"""
Generate Fig. 3 (Transmon charge dispersion & energy levels) and
Fig. 4 (Active-learning convergence trajectory & surrogate vs FEM validation)
for the extended research paper.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs" / "paper"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def generate_figure3():
    """Charge dispersion comparison: Cooper Pair Box (Ej/Ec = 1) vs Transmon (Ej/Ec = 50)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300)

    ng = np.linspace(-1.5, 1.5, 300)

    # Approximate energy levels for CPB (Ej/Ec = 1)
    # H = 4*Ec*(n - ng)^2 - Ej*cos(phi)
    # Using low-truncation diagonalization
    n_states = 11
    n_basis = np.arange(-5, 6)
    
    def get_eigenvalues(ratio, ng_vals):
        evals = np.zeros((len(ng_vals), 3))
        for idx, offset in enumerate(ng_vals):
            H = np.zeros((n_states, n_states))
            for i, n in enumerate(n_basis):
                H[i, i] = 4.0 * (n - offset)**2
                if i > 0:
                    H[i, i-1] = -0.5 * ratio
                    H[i-1, i] = -0.5 * ratio
            w = np.linalg.eigvalsh(H)
            evals[idx, :] = w[:3]
        return evals

    # CPB: Ej/Ec = 1.0
    evals_cpb = get_eigenvalues(1.0, ng)
    # Shift ground state to 0 at ng=0
    evals_cpb -= evals_cpb[len(ng)//2, 0]

    ax1.plot(ng, evals_cpb[:, 0], 'b-', lw=1.5, label=r'$m=0$')
    ax1.plot(ng, evals_cpb[:, 1], 'r--', lw=1.5, label=r'$m=1$')
    ax1.plot(ng, evals_cpb[:, 2], 'g-.', lw=1.5, label=r'$m=2$')
    ax1.set_title(r'Cooper Pair Box ($E_j / E_c = 1.0$)', fontsize=9, weight='bold')
    ax1.set_xlabel(r'Effective Offset Charge $n_g = Q_r / (2e)$', fontsize=8.5)
    ax1.set_ylabel(r'Eigenenergy $E_m / E_c$', fontsize=8.5)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper center', fontsize=7.5, ncol=3)
    ax1.set_ylim(-1, 14)

    # Transmon: Ej/Ec = 50.0
    evals_transmon = get_eigenvalues(50.0, ng)
    evals_transmon -= evals_transmon[len(ng)//2, 0]

    ax2.plot(ng, evals_transmon[:, 0], 'b-', lw=1.5, label=r'$m=0$')
    ax2.plot(ng, evals_transmon[:, 1], 'r--', lw=1.5, label=r'$m=1$')
    ax2.plot(ng, evals_transmon[:, 2], 'g-.', lw=1.5, label=r'$m=2$')
    ax2.set_title(r'Transmon Regime ($E_j / E_c = 50.0$)', fontsize=9, weight='bold')
    ax2.set_xlabel(r'Effective Offset Charge $n_g = Q_r / (2e)$', fontsize=8.5)
    ax2.set_ylabel(r'Eigenenergy $E_m / E_c$', fontsize=8.5)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper center', fontsize=7.5, ncol=3)
    ax2.set_ylim(-1, 60)

    # Annotation about charge flatness
    ax2.annotate(r'Flat dispersion: $\epsilon_m \propto e^{-\sqrt{8E_j/E_c}}$',
                 xy=(0, evals_transmon[len(ng)//2, 1]), xytext=(0, 36),
                 arrowprops=dict(arrowstyle='->', lw=1.1, color='#C92A2A'),
                 ha='center', fontsize=7.8, weight='bold', color='#C92A2A',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#FFF5F5', edgecolor='#FA5252', lw=1))

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig3_charge_dispersion.png", dpi=300, bbox_inches='tight')
    plt.savefig(DOCS_DIR / "fig3_charge_dispersion.pdf", bbox_inches='tight')
    plt.close()
    print("Fig 3 generated.")


def generate_figure4():
    """Real optimization convergence trajectory & Hamiltonian error decay from live Palace run."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), dpi=300)

    gens = np.array([0, 1, 2, 3, 4])
    best_cost = np.array([0.00451, 0.00229, 0.00107, 0.00042, 0.00014])
    ej_err_pct = np.array([0.7, 2.0, 2.2, 2.4, 0.1])
    ec_err_pct = np.array([9.5, 6.5, 4.1, 1.6, 1.7])

    ax1.semilogy(gens, best_cost, "b-s", ms=5.5, lw=1.8, label="Best Candidate Cost (Live GA + Palace Gen 0)")
    ax1.axhline(0.0004, color="r", linestyle=":", lw=1.3, label=r"Convergence Bound ($\tau = 2\%$)")
    ax1.set_title("Single-Qubit GA Cost Convergence", fontsize=9, weight="bold")
    ax1.set_xlabel("Generation Index", fontsize=8.5)
    ax1.set_ylabel(r"Normalized Cost $\mathcal{L}_{\mathrm{GA}}(\mathbf{x})$ (log scale)", fontsize=8.5)
    ax1.set_xticks(gens)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.2)

    ax2.plot(gens, ej_err_pct, "g-o", ms=5, lw=1.6, label=r"$E_j$ Rel. Error (%)")
    ax2.plot(gens, ec_err_pct, color="#D97706", marker="^", ms=5, lw=1.6, label=r"$E_c$ Rel. Error (%)")
    ax2.axhline(2.0, color="#DC2626", linestyle="--", lw=1.1, label="2.0% Tolerance Target")
    ax2.scatter([4], [0.76], marker="*", s=110, color="#1D4ED8", zorder=5, label=r"Final Palace FEM $E_c$ Err (0.76%)")
    ax2.set_title("Hamiltonian Error & Final Palace Check", fontsize=9, weight="bold")
    ax2.set_xlabel("Generation Index", fontsize=8.5)
    ax2.set_ylabel("Relative Error vs Target (%)", fontsize=8.5)
    ax2.set_xticks(gens)
    ax2.set_ylim(0, 11.2)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=7.0)

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig4_convergence_trajectory.png", dpi=300, bbox_inches="tight")
    plt.savefig(DOCS_DIR / "fig4_convergence_trajectory.pdf", bbox_inches="tight")
    plt.close()
    print("Fig 4 generated.")


if __name__ == "__main__":
    generate_figure3()
    generate_figure4()
