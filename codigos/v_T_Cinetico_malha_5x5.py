#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# 1. Matriz de cargas eletrônicas Q (malha 5x5, carga total = 4.0)
Q = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q.shape[0]
h = 1.0  # Espaçamento da grade (unidades atômicas)

# Orbital coletivo Phi = sqrt(Q)
Phi = np.sqrt(Q)

# =======================================================================
# 2. Energia Cinética na Grade 5x5 (Diferenças Finitas, Stencil 5 pontos)
# =======================================================================
T_Phi = np.zeros_like(Phi)  # Ação do operador (T * Phi)(i, j)

for i in range(N):
    for j in range(N):
        vizinhos = 0.0
        if i > 0:
            vizinhos += Phi[i - 1, j]
        if i < N - 1:
            vizinhos += Phi[i + 1, j]
        if j > 0:
            vizinhos += Phi[i, j - 1]
        if j < N - 1:
            vizinhos += Phi[i, j + 1]
        T_Phi[i, j] = -0.5 / (h ** 2) * (vizinhos - 4.0 * Phi[i, j])

# Densidade local de energia cinética t_local(i, j) = Phi(i, j) * (T * Phi)(i, j)
t_local = Phi * T_Phi
T_total_grade = np.sum(t_local)

# =====================================================================
# 3. Energia Cinética via Matriz T (25x25)
# =====================================================================
T_mat = np.zeros((N * N, N * N))

for i in range(N):
    for j in range(N):
        k = i * N + j
        # Diagonal principal: +4 / (2 * h^2) = +2.0
        T_mat[k, k] = 4.0 * 0.5 / (h ** 2)

        # Primeiros vizinhos (hopping = -0.5 / h^2)
        if i > 0:
            T_mat[k, (i - 1) * N + j] = -0.5 / (h ** 2)
        if i < N - 1:
            T_mat[k, (i + 1) * N + j] = -0.5 / (h ** 2)
        if j > 0:
            T_mat[k, i * N + (j - 1)] = -0.5 / (h ** 2)
        if j < N - 1:
            T_mat[k, i * N + (j + 1)] = -0.5 / (h ** 2)

# Valor esperado matricial: <Phi | T | Phi>
Phi_vec = Phi.flatten()
T_total_matriz = Phi_vec @ T_mat @ Phi_vec

# Impressão formatada no terminal
np.set_printoptions(precision=4, suppress=True, linewidth=100)
print("=== Ação do Operador Cinético (T * Phi) (5x5) ===")
print(T_Phi)
print("\n=== Densidade Local de Energia Cinética t_local (5x5) ===")
print(t_local)
print("\n=== Comparação dos Métodos ===")
print(f"Energia Cinética via Grade 5x5   : T = {T_total_grade:+.4f}")
print(f"Energia Cinética via Matriz 25x25: T = {T_total_matriz:+.4f}")


# # =====================================================================
# # 3.1. Equação de Autovalores Cinéticos: T_mat * c_n = eps_cin_n * c_n
# # =====================================================================
# autovalores_T, autovetores_T = np.linalg.eigh(T_mat)

# # Ocupação de Pauli para 4 elétrons (2 no fundamental, 2 nos 1ºs excitados)
# ocupacoes = np.zeros(N * N)
# ocupacoes[0] = 2.0  # Estado fundamental cinético (n = 0)
# ocupacoes[1] = 1.0  # 1º estado excitado degenerado (n = 1)
# ocupacoes[2] = 1.0  # 1º estado excitado degenerado (n = 2)

# T_KS_ocupados = np.sum(ocupacoes * autovalores_T)

# print("\n=== Autovalores da Matriz Cinética T (25x25) ===")
# for n in range(6):
#     print(f"n = {n:2d}: eps_cin = {autovalores_T[n]:.4f}  (f_n = {ocupacoes[n]:.1f})")
# print(f"Soma das autoenergias cinéticas (4 elétrons): {T_KS_ocupados:.4f}")


# =====================================================================
# 3.1. Equação de Autovalores Cinéticos: T_mat * c_n = eps_cin_n * c_n
# =====================================================================
autovalores_T, autovetores_T = np.linalg.eigh(T_mat)

# Ocupação de Pauli para 4 elétrons
ocupacoes = np.zeros(N * N)
ocupacoes[0] = 2.0  # Estado fundamental cinético (n = 0)
ocupacoes[1] = 1.0  # 1º estado excitado degenerado (n = 1)
ocupacoes[2] = 1.0  # 1º estado excitado degenerado (n = 2)

T_KS_ocupados = np.sum(ocupacoes * autovalores_T)

print("\n=== Autovalores e Autoestados da Matriz Cinética T (25x25) ===")
print(f"Soma das autoenergias cinéticas (4 elétrons): {T_KS_ocupados:.4f}\n")

for n in range(4):  # Exibe os 4 primeiros autoestados na malha 5x5
    psi_n = autovetores_T[:, n].reshape(N, N)
    prob_n = psi_n ** 2

    print(f"--- Estado n = {n} | eps_cin = {autovalores_T[n]:.4f} | Ocupação f_n = {ocupacoes[n]:.1f} ---")
    print("Amplitude c_n(i, j) (5x5):")
    print(psi_n)
    print("\nDensidade de probabilidade |c_n(i, j)|^2 (5x5):")
    print(prob_n)
    print()



# =====================================================================
# 4. Plota Q, (T * Phi) e t_local lado a lado
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Phi, "Blues", "Orbital Coletivo ($\Phi = \sqrt{Q}$)"),
    (T_Phi, "RdBu_r", "Operador Cinético ($\\hat{T}\\Phi$)"),
    (
        t_local,
        "Oranges",
        f"Densidade Cinética ($t_{{\\mathrm{{local}}}}$)\n"
        f"Energia $T = {T_total_grade:.4f}$",
    ),
]

for ax, (matriz, cmap, titulo) in zip(axes, dados):
    im = ax.imshow(matriz, cmap=cmap)
    ax.set_title(titulo, fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    vmin, vmax = matriz.min(), matriz.max()
    meio = vmin + 0.4 * (vmax - vmin) if vmin < 0 else vmax * 0.6

    for i in range(N):
        for j in range(N):
            if vmin < 0:
                cor_texto = "white" if matriz[i, j] < meio else "black"
            else:
                cor_texto = "white" if matriz[i, j] > meio else "black"

            ax.text(
                j,
                i,
                f"{matriz[i, j]:.2f}",
                ha="center",
                va="center",
                color=cor_texto,
                fontsize=9,
            )

plt.tight_layout()
plt.savefig("fig_T_cin_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()


# =====================================================================
# 5. Plota e Salva Painéis Separados para n = 0, 1 e 2 (Amp | Dens)
# =====================================================================
for n in [0, 1, 2]:
    psi_n = autovetores_T[:, n].reshape(N, N)
    prob_n = psi_n ** 2

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # --- Painel 1: Amplitude c_n(i, j) ---
    vmax_amp = np.max(np.abs(psi_n))
    im0 = axes[0].imshow(psi_n, cmap="RdBu_r", vmin=-vmax_amp, vmax=vmax_amp)
    axes[0].set_title(
        f"Amplitude $c_{n}(i,j)$\n"
        f"($\\varepsilon_{n}^{{\\mathrm{{cin}}}} = {autovalores_T[n]:.4f}$, "
        f"$f_{n} = {ocupacoes[n]:.1f}$)",
        fontsize=12,
    )
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    for i in range(N):
        for j in range(N):
            val = psi_n[i, j]
            cor_texto = "white" if abs(val) > 0.55 * vmax_amp else "black"
            axes[0].text(
                j,
                i,
                f"{val:+.3f}",
                ha="center",
                va="center",
                color=cor_texto,
                fontsize=9,
            )

    # --- Painel 2: Densidade de Probabilidade |c_n(i, j)|^2 ---
    vmax_prob = np.max(prob_n)
    im1 = axes[1].imshow(prob_n, cmap="Oranges", vmin=0.0, vmax=vmax_prob)
    axes[1].set_title(
        f"Densidade de Probabilidade $|c_{n}(i,j)|^2$\n"
        f"($\\sum |c_{n}(i,j)|^2 = {np.sum(prob_n):.4f}$)",
        fontsize=12,
    )
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    for i in range(N):
        for j in range(N):
            val = prob_n[i, j]
            cor_texto = "white" if val > 0.60 * vmax_prob else "black"
            axes[1].text(
                j,
                i,
                f"{val:.4f}",
                ha="center",
                va="center",
                color=cor_texto,
                fontsize=9,
            )

    for ax in axes:
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))
        ax.set_xlabel("Coluna $j$")
        ax.set_ylabel("Linha $i$")

    plt.tight_layout()
    plt.savefig(
        f"fig_T_estado_n{n}.png", dpi=300, bbox_inches="tight", pad_inches=0.15
    )
    plt.show()


# =====================================================================
# 6. Comparação entre Densidade Inicial Q e Reconstruída Q_novo
# =====================================================================
Q_novo = np.zeros((N, N))
for n in [0, 1, 2]:
    psi_n = autovetores_T[:, n].reshape(N, N)
    Q_novo += ocupacoes[n] * (psi_n ** 2)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

# Escala de cores comum para comparação visual direta
vmax_q = max(np.max(Q), np.max(Q_novo))

# --- Painel 1: Densidade Inicial Q ---
im0 = axes[0].imshow(Q, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[0].set_title(
    f"Densidade Inicial $Q(i,j)$\n"
    f"($\\sum Q(i,j) = {np.sum(Q):.4f}$)",
    fontsize=12,
)
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

for i in range(N):
    for j in range(N):
        val = Q[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[0].text(
            j,
            i,
            f"{val:.4f}",
            ha="center",
            va="center",
            color=cor_texto,
            fontsize=9,
        )

# --- Painel 2: Densidade Reconstruída Q_novo (n = 0, 1, 2) ---
im1 = axes[1].imshow(Q_novo, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[1].set_title(
    f"Densidade Reconstruída $Q_{{\\mathrm{{novo}}}}(i,j)$\n"
    f"($n = 0, 1, 2$ | $\\sum Q_{{\\mathrm{{novo}}}}(i,j) = {np.sum(Q_novo):.4f}$)",
    fontsize=12,
)
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

for i in range(N):
    for j in range(N):
        val = Q_novo[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[1].text(
            j,
            i,
            f"{val:.4f}",
            ha="center",
            va="center",
            color=cor_texto,
            fontsize=9,
        )

for ax in axes:
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")

plt.tight_layout()
plt.savefig(
    "fig_Q_inicial_vs_Q_novo.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15,
)
plt.show()

