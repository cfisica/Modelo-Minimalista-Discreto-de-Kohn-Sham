#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# 1. Matriz de cargas eletrônicas Q (malha 5x5, carga total = 4.0)
# =====================================================================
Q = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q.shape[0]
h_grid = 1.0  # Espaçamento da grade (unidades atômicas)
Phi = np.sqrt(Q)  # Orbital coletivo inicial

# =====================================================================
# 2. Parte Potencial (v_eff) e Energias Locais
# =====================================================================
# 2.1 Potencial de Hartree (v_H)
v_H = np.zeros_like(Q)
for i in range(N):
    for j in range(N):
        potencial = 0.0
        for x in range(N):
            for y in range(N):
                if i != x or j != y:
                    dist = np.sqrt((i - x) ** 2 + (j - y) ** 2)
                    potencial += Q[x, y] / dist
        v_H[i, j] = potencial
e_H_local = 0.5 * Q * v_H

# 2.2 Potencial Externo (v_ext)
v_ext = np.zeros_like(Q)
Z = 4.0
x_nuc, y_nuc = 2, 2
a_suav = 1.0
for i in range(N):
    for j in range(N):
        dist2 = (i - x_nuc) ** 2 + (j - y_nuc) ** 2
        v_ext[i, j] = -Z / np.sqrt(dist2 + a_suav ** 2)
e_ext_local = Q * v_ext

# 2.3 Potencial de Troca de Dirac-Slater (v_x)
C_x = (3.0 / np.pi) ** (1.0 / 3.0)
v_x = -C_x * (Q ** (1.0 / 3.0))
e_x_local = 0.75 * Q * v_x

# 2.4 Potencial de Correlação de Wigner (v_c)
v_c = np.zeros_like(Q)
e_c_local = np.zeros_like(Q)
a_wigner = 0.44
b_wigner = 7.80
mask = Q > 0.0
r_s = (3.0 / (4.0 * np.pi * Q[mask])) ** (1.0 / 3.0)
eps_c = -a_wigner / (r_s + b_wigner)
v_c[mask] = eps_c - (a_wigner * r_s) / (3.0 * (r_s + b_wigner) ** 2)
e_c_local[mask] = Q[mask] * eps_c

# Potencial Efetivo e Energia Potencial Total
v_eff = v_H + v_ext + v_x + v_c
e_eff_local = e_H_local + e_ext_local + e_x_local + e_c_local
E_pot_total = np.sum(e_eff_local)

# =====================================================================
# 3. Parte Cinética Local (T * Phi) e Hamiltoniano Local (H * Phi)
# =====================================================================
T_Phi = np.zeros_like(Phi)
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
        T_Phi[i, j] = -0.5 / (h_grid ** 2) * (vizinhos - 4.0 * Phi[i, j])

t_local = Phi * T_Phi
T_total_grade = np.sum(t_local)

# Ação do Hamiltoniano (H * Phi)(i, j) = (T * Phi)(i, j) + v_eff(i, j) * Phi(i, j)
H_Phi = T_Phi + v_eff * Phi

# Densidade local do valor esperado <Phi | H | Phi>
h_local = Phi * H_Phi  # Equivalente a t_local + Q * v_eff
H_esperado_Phi = np.sum(h_local)

# Energia Total Física de Kohn-Sham inicial (com correção de dupla contagem)
E_KS_inicial = T_total_grade + E_pot_total

np.set_printoptions(precision=4, suppress=True, linewidth=100)
print("=== Ação do Operador Hamiltoniano (H * Phi) (5x5) ===")
print(H_Phi)
print("\n=== Densidade Local h_local = Phi * (H * Phi) (5x5) ===")
print(h_local)
print("\n=== Balanço Energético Inicial (Orbital Coletivo Phi) ===")
print(f"Energia Cinética T[Phi]            : {T_total_grade:+.4f}")
print(f"Soma Ponderada Potencial <Q*v_eff> : {np.sum(Q * v_eff):+.4f}")
print(f"Valor Esperado <Phi | H | Phi>     : {H_esperado_Phi:+.4f}")
print(f"Energia Potencial Real E_pot[Q]    : {E_pot_total:+.4f}")
print(f"Energia Total KS Inicial E_KS[Q]   : {E_KS_inicial:+.4f}")

# =====================================================================
# 4. Construção e Diagonalização da Matriz Hamiltoniana H (25x25)
# =====================================================================
T_mat = np.zeros((N * N, N * N))
for i in range(N):
    for j in range(N):
        k = i * N + j
        T_mat[k, k] = 4.0 * 0.5 / (h_grid ** 2)
        if i > 0:
            T_mat[k, (i - 1) * N + j] = -0.5 / (h_grid ** 2)
        if i < N - 1:
            T_mat[k, (i + 1) * N + j] = -0.5 / (h_grid ** 2)
        if j > 0:
            T_mat[k, i * N + (j - 1)] = -0.5 / (h_grid ** 2)
        if j < N - 1:
            T_mat[k, i * N + (j + 1)] = -0.5 / (h_grid ** 2)

V_mat = np.diag(v_eff.flatten())
H_mat = T_mat + V_mat

# Verifica identidade matricial para <Phi | H | Phi>
Phi_vec = Phi.flatten()
H_esperado_mat = Phi_vec @ H_mat @ Phi_vec
print(f"Valor Esperado Matricial Phi^T H Phi: {H_esperado_mat:+.4f}")

# Diagonalização: H @ c_n = eps_n * c_n
autovalores_H, autovetores_H = np.linalg.eigh(H_mat)

# Ocupação de Pauli para 4 elétrons (f_0 = 2, f_1 = 1, f_2 = 1)
ocupacoes = np.zeros(N * N)
ocupacoes[0] = 2.0
ocupacoes[1] = 1.0
ocupacoes[2] = 1.0

soma_eps_H = np.sum(ocupacoes * autovalores_H)

print("\n=== Autoenergias de Kohn-Sham (H = T + V_eff) — 8 menores ===")
for n in range(8):
    print(
        f"n = {n:2d} | eps_n = {autovalores_H[n]:+.4f} | "
        f"ocupação f_n = {ocupacoes[n]:.1f}"
    )
print(f"Soma das autoenergias ocupadas (sum f_n * eps_n): {soma_eps_H:+.4f}")

# =====================================================================
# 5. Reconstrução da Nova Densidade Q_novo(i, j)
# =====================================================================
Q_novo = np.zeros((N, N))
for n in [0, 1, 2]:
    psi_n = autovetores_H[:, n].reshape(N, N)
    Q_novo += ocupacoes[n] * (psi_n ** 2)

delta_Q = Q_novo - Q
print(f"\nCarga Total Inicial   : {np.sum(Q):.4f}")
print(f"Carga Total Reconstruída: {np.sum(Q_novo):.4f}")

# =====================================================================
# 6. Painel 1 (3 subplots): Q, (H * Phi) e h_local
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados_locais = [
    (Q, "Blues", f"Carga Inicial $Q(i,j)$\n($\\sum Q = {np.sum(Q):.4f}$)"),
    (H_Phi, "RdBu_r", "Operador Hamiltoniano ($\\hat{H}\\Phi$)"),
    (
        h_local,
        "YlGnBu_r",
        f"Densidade Local ($h_{{\\mathrm{{local}}}}$)\n"
        f"$\\langle\\Phi|\\hat{{H}}|\\Phi\\rangle = {H_esperado_Phi:.4f}$",
    ),
]

for ax, (matriz, cmap, titulo) in zip(axes, dados_locais):
    im = ax.imshow(matriz, cmap=cmap)
    ax.set_title(titulo, fontsize=13)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    vmin, vmax = matriz.min(), matriz.max()
    if vmin < 0 and vmax > 0:
        vabs = max(abs(vmin), abs(vmax))
        im.set_clim(-vabs, vabs)
        for i in range(N):
            for j in range(N):
                cor_texto = "white" if abs(matriz[i, j]) > 0.55 * vabs else "black"
                ax.text(
                    j, i, f"{matriz[i, j]:.2f}",
                    ha="center", va="center", color=cor_texto, fontsize=9,
                )
    else:
        meio = vmin + 0.4 * (vmax - vmin) if vmin < 0 else vmax * 0.6
        for i in range(N):
            for j in range(N):
                if vmin < 0:
                    cor_texto = "white" if matriz[i, j] < meio else "black"
                else:
                    cor_texto = "white" if matriz[i, j] > meio else "black"
                ax.text(
                    j, i, f"{matriz[i, j]:.2f}",
                    ha="center", va="center", color=cor_texto, fontsize=9,
                )

    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")

plt.tight_layout()
plt.savefig("fig_H_local_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

# =====================================================================
# 7. Painel 2 (3 subplots): Q Inicial, Q_novo e Diferença Delta Q
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
vmax_q = max(np.max(Q), np.max(Q_novo))

# --- Subplot 1: Q Inicial ---
im0 = axes[0].imshow(Q, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[0].set_title(
    f"Densidade Inicial $Q(i,j)$\n($\\sum Q = {np.sum(Q):.4f}$)",
    fontsize=13,
)
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = Q[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[0].text(
            j, i, f"{val:.4f}",
            ha="center", va="center", color=cor_texto, fontsize=9,
        )

# --- Subplot 2: Q_novo (Diagonalização de H) ---
im1 = axes[1].imshow(Q_novo, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[1].set_title(
    f"Densidade Reconstruída $Q_{{\\mathrm{{novo}}}}(i,j)$\n"
    f"($n = 0, 1, 2$ | $\\sum Q_{{\\mathrm{{novo}}}} = {np.sum(Q_novo):.4f}$)",
    fontsize=13,
)
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = Q_novo[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[1].text(
            j, i, f"{val:.4f}",
            ha="center", va="center", color=cor_texto, fontsize=9,
        )

# --- Subplot 3: Redistribuição de Carga Delta Q = Q_novo - Q ---
vmax_dq = np.max(np.abs(delta_Q))
im2 = axes[2].imshow(delta_Q, cmap="RdBu_r", vmin=-vmax_dq, vmax=vmax_dq)
axes[2].set_title(
    f"Redistribuição $\\Delta Q = Q_{{\\mathrm{{novo}}}} - Q$\n"
    f"($\\sum \\Delta Q = {np.sum(delta_Q):+.4f}$)",
    fontsize=13,
)
plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = delta_Q[i, j]
        cor_texto = "white" if abs(val) > 0.55 * vmax_dq else "black"
        axes[2].text(
            j, i, f"{val:+.4f}",
            ha="center", va="center", color=cor_texto, fontsize=9,
        )

for ax in axes:
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")

plt.tight_layout()
plt.savefig(
    "fig_H_Q_inicial_vs_Q_novo.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15,
)
plt.show()





# =====================================================================
# 8. Plota e Salva Painéis Separados para n = 0, 1 e 2 (Amp | Dens)
# =====================================================================
for n in [0, 1, 2]:
    psi_n = autovetores_H[:, n].reshape(N, N)
    prob_n = psi_n ** 2

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # --- Painel 1: Amplitude c_n(i, j) ---
    vmax_amp = np.max(np.abs(psi_n))
    im0 = axes[0].imshow(psi_n, cmap="RdBu_r", vmin=-vmax_amp, vmax=vmax_amp)
    axes[0].set_title(
        f"Amplitude $c_{n}(i,j)$\n"
        f"($\\varepsilon_{n} = {autovalores_H[n]:+.4f}$, "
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
        f"fig_H_estado_n{n}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.show()


