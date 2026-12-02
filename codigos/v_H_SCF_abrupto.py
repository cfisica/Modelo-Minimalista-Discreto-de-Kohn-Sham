#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# 1. Função de um passo de Kohn-Sham: Q_in -> (v_eff, eps, Q_out, E_KS)
# =====================================================================
def passo_kohn_sham(Q_in, T_mat, h_grid=1.0):
    N = Q_in.shape[0]
    Z = 4.0
    x_nuc, y_nuc = 2, 2
    a_suav = 0.5  # <--- ALTERE AQUI (ex.: 1.0, 0.5, 0.35 ou 0.25)

    # 1.1 Potencial de Hartree (v_H) e energia local (e_H)
    v_H = np.zeros_like(Q_in)
    for i in range(N):
        for j in range(N):
            pot = 0.0
            for x in range(N):
                for y in range(N):
                    if i != x or j != y:
                        dist = np.sqrt((i - x) ** 2 + (j - y) ** 2)
                        pot += Q_in[x, y] / dist
            v_H[i, j] = pot
    e_H_local = 0.5 * Q_in * v_H

    # 1.2 Potencial Externo (v_ext)
    v_ext = np.zeros_like(Q_in)
    for i in range(N):
        for j in range(N):
            dist2 = (i - x_nuc) ** 2 + (j - y_nuc) ** 2
            v_ext[i, j] = -Z / np.sqrt(dist2 + a_suav ** 2)

    # 1.3 Potencial de Troca de Dirac-Slater (v_x) e energia local (e_x)
    C_x = (3.0 / np.pi) ** (1.0 / 3.0)
    Q_pos = np.maximum(Q_in, 0.0)
    v_x = -C_x * (Q_pos ** (1.0 / 3.0))
    e_x_local = 0.75 * Q_pos * v_x

    # 1.4 Potencial de Correlação de Wigner (v_c) e energia local (e_c)
    v_c = np.zeros_like(Q_in)
    e_c_local = np.zeros_like(Q_in)
    a_wigner = 0.44
    b_wigner = 7.80
    mask = Q_pos > 1e-14
    r_s = (3.0 / (4.0 * np.pi * Q_pos[mask])) ** (1.0 / 3.0)
    eps_c = -a_wigner / (r_s + b_wigner)
    v_c[mask] = eps_c - (a_wigner * r_s) / (3.0 * (r_s + b_wigner) ** 2)
    e_c_local[mask] = Q_pos[mask] * eps_c

    # Potencial Efetivo e Hamiltoniano Matricial (25x25)
    v_eff = v_H + v_ext + v_x + v_c
    V_mat = np.diag(v_eff.flatten())
    H_mat = T_mat + V_mat

    # Diagonalização: H @ c_n = eps_n * c_n
    autovalores, autovetores = np.linalg.eigh(H_mat)

    # Ocupação de Pauli para 4 elétrons (f_0 = 2.0, f_1 = 1.0, f_2 = 1.0)
    ocupacoes = np.zeros(N * N)
    ocupacoes[0] = 2.0
    ocupacoes[1] = 1.0
    ocupacoes[2] = 1.0

    # Reconstrução da nova densidade Q_out
    Q_out = np.zeros((N, N))
    for n in [0, 1, 2]:
        psi_n = autovetores[:, n].reshape(N, N)
        Q_out += ocupacoes[n] * (psi_n ** 2)

    # Energia Total de Kohn-Sham (com correção exata de dupla contagem)
    soma_eps = np.sum(ocupacoes * autovalores)
    E_H = np.sum(e_H_local)
    E_xc = np.sum(e_x_local + e_c_local)
    int_Q_vxc = np.sum(Q_pos * (v_x + v_c))
    E_KS = soma_eps - E_H + E_xc - int_Q_vxc

    return v_eff, autovalores, autovetores, ocupacoes, Q_out, E_KS


# =====================================================================
# 2. Inicialização da Malha 5x5 e Matriz Cinética T
# =====================================================================
Q_inicial = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q_inicial.shape[0]
h_grid = 1.0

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

# =====================================================================
# 3. Ciclo Autoconsistente (SCF)
# =====================================================================
tol_Q = 1e-3      # Critério de convergência: max |Q_out - Q_in| < 0.001
alpha = 0.50      # Fator de mistura linear (AMIX = 0.50 evita oscilações)
max_iter = 50

Q_in = Q_inicial.copy()

hist_iter = []
hist_E_KS = []
hist_eps0 = []
hist_eps1 = []
hist_eps2 = []
hist_erro_Q = []

print("=== Iniciando Ciclo Autoconsistente (SCF) ===")
print(f"Critério de parada: max|Q_out - Q_in| < {tol_Q:.4f} | Mistura alpha = {alpha:.2f}\n")
print(f"{'Iter':>4} | {'E_KS':>10} | {'eps_0':>9} | {'eps_1':>9} | {'eps_2':>9} | {'max|dQ|':>10}")
print("-" * 66)

convergiu = False
for it in range(1, max_iter + 1):
    v_eff, eps, autovet, ocup, Q_out, E_KS = passo_kohn_sham(Q_in, T_mat, h_grid)

    erro_Q = np.max(np.abs(Q_out - Q_in))

    hist_iter.append(it)
    hist_E_KS.append(E_KS)
    hist_eps0.append(eps[0])
    hist_eps1.append(eps[1])
    hist_eps2.append(eps[2])
    hist_erro_Q.append(erro_Q)

    print(
        f"{it:4d} | {E_KS:+10.4f} | {eps[0]:+9.4f} | "
        f"{eps[1]:+9.4f} | {eps[2]:+9.4f} | {erro_Q:10.6f}"
    )

    if erro_Q < tol_Q:
        convergiu = True
        Q_scf = Q_out.copy()
        print("-" * 66)
        print(f"CONVERGÊNCIA ATINGIDA na iteração {it}! (max|dQ| = {erro_Q:.6f} < {tol_Q})")
        break

    # Mistura linear para a próxima iteração
    Q_in = (1.0 - alpha) * Q_in + alpha * Q_out

if not convergiu:
    Q_scf = Q_out.copy()
    print("AVISO: Número máximo de iterações atingido sem convergência.")

print("\n=== Matriz de Carga Convergida Q_SCF (5x5) ===")
np.set_printoptions(precision=4, suppress=True)
print(Q_scf)
print(f"Carga Total Integrada: {np.sum(Q_scf):.4f}")

# =====================================================================
# 4. Gráfico 1: Curvas de Convergência SCF (com inset em eps_1 e eps_2)
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

# --- Painel A: Energia Total E_KS ---
axes[0].plot(hist_iter, hist_E_KS, "o-", color="navy", lw=2, markersize=5)
axes[0].set_title("Energia Total de Kohn-Sham ($E_{\\mathrm{KS}}$)", fontsize=12)
axes[0].set_xlabel("Iteração SCF")
axes[0].set_ylabel("$E_{\\mathrm{KS}}$ (u.a.)")
axes[0].grid(True, linestyle="--", alpha=0.5)

# --- Painel B: Evolução das Autoenergias Ocupadas ---
axes[1].plot(hist_iter, hist_eps0, "o-", color="tab:blue", lw=2, label="$\\varepsilon_0$ ($f_0=2$)")
axes[1].plot(hist_iter, hist_eps1, "s-", color="tab:red", lw=2, label="$\\varepsilon_1$ ($f_1=1$)")
axes[1].plot(hist_iter, hist_eps2, "^--", color="darkorange", lw=1.8, label="$\\varepsilon_2$ ($f_2=1$)")
axes[1].axhline(0.0, color="black", linestyle=":", lw=1.2)
axes[1].set_title("Autoenergias Ocupadas ($\\varepsilon_n$)", fontsize=12)
axes[1].set_xlabel("Iteração SCF")
axes[1].set_ylabel("$\\varepsilon_n$ (u.a.)")
#axes[1].legend(loc="center left", fontsize=9.5)
axes[1].legend(loc="upper left", bbox_to_anchor=(0.01, 0.85), fontsize=9.5)
axes[1].grid(True, linestyle="--", alpha=0.5)

# Quadro ampliado (inset) mostrando a separação de eps_1 e eps_2
#ax_ins = axes[1].inset_axes([0.42, 0.35, 0.54, 0.38])
#ax_ins.plot(hist_iter, hist_eps1, "s-", color="tab:red", lw=1.5, markersize=3.5)
#ax_ins.plot(hist_iter, hist_eps2, "^--", color="darkorange", lw=1.5, markersize=3.5)
#ax_ins.set_ylim(0.14, 0.28)
#ax_ins.set_title("Ampliação $\\varepsilon_1, \\varepsilon_2$", fontsize=8.5)
#ax_ins.tick_params(labelsize=8)
#ax_ins.grid(True, linestyle=":", alpha=0.6)

# --- Painel C: Critério de Convergência max|dQ| ---
axes[2].semilogy(hist_iter, hist_erro_Q, "d-", color="darkgreen", lw=2, markersize=5)
axes[2].axhline(tol_Q, color="red", linestyle="--", lw=1.5, label=f"Critério ({tol_Q})")
axes[2].set_title("Convergência da Densidade ($\\max|\\Delta Q|$)", fontsize=12)
axes[2].set_xlabel("Iteração SCF")
axes[2].set_ylabel("$\\max |Q_{\\mathrm{out}} - Q_{\\mathrm{in}}|$")
axes[2].legend(fontsize=10)
axes[2].grid(True, which="both", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("fig_H_SCF_convergencia_abrupto.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

# =====================================================================
# 5. Gráfico 2: Comparação Q Inicial vs. Q Convergida (SCF) vs. Delta Q
# =====================================================================
delta_Q_scf = Q_scf - Q_inicial
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
vmax_q = max(np.max(Q_inicial), np.max(Q_scf))

# --- Subplot 1: Q Inicial ---
im0 = axes[0].imshow(Q_inicial, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[0].set_title(
    f"Densidade Inicial $Q_{{\\mathrm{{in}}}}(i,j)$\n"
    f"($\\sum Q_{{\\mathrm{{in}}}} = {np.sum(Q_inicial):.4f}$)",
    fontsize=12.5,
)
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = Q_inicial[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[0].text(j, i, f"{val:.4f}", ha="center", va="center", color=cor_texto, fontsize=9)

# --- Subplot 2: Q Convergida (SCF) ---
im1 = axes[1].imshow(Q_scf, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[1].set_title(
    f"Densidade Convergida $Q_{{\\mathrm{{SCF}}}}(i,j)$\n"
    f"(Iteração {len(hist_iter)} | $\\sum Q_{{\\mathrm{{SCF}}}} = {np.sum(Q_scf):.4f}$)",
    fontsize=12.5,
)
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = Q_scf[i, j]
        cor_texto = "white" if val > 0.60 * vmax_q else "black"
        axes[1].text(j, i, f"{val:.4f}", ha="center", va="center", color=cor_texto, fontsize=9)

# --- Subplot 3: Redistribuição Total Delta Q ---
vmax_dq = np.max(np.abs(delta_Q_scf))
im2 = axes[2].imshow(delta_Q_scf, cmap="RdBu_r", vmin=-vmax_dq, vmax=vmax_dq)
axes[2].set_title(
    f"Variação Total $\\Delta Q = Q_{{\\mathrm{{SCF}}}} - Q_{{\\mathrm{{in}}}}$\n"
    f"($\\sum \\Delta Q = {np.sum(delta_Q_scf):+.4f}$)",
    fontsize=12.5,
)
plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
for i in range(N):
    for j in range(N):
        val = delta_Q_scf[i, j]
        cor_texto = "white" if abs(val) > 0.55 * vmax_dq else "black"
        axes[2].text(j, i, f"{val:+.4f}", ha="center", va="center", color=cor_texto, fontsize=9)

for ax in axes:
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")

plt.tight_layout()
plt.savefig("fig_H_SCF_densidade_final_abrupto.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

