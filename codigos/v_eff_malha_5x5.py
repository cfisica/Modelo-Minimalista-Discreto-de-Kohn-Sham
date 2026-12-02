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

# =====================================================================
# 2. Cálculo das quatro contribuições do potencial e da energia
# =====================================================================

# 2.1 Potencial de Hartree (v_H) e energia local (e_H)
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

# 2.2 Potencial Externo (v_ext) e energia local (e_ext)
v_ext = np.zeros_like(Q)
Z = 4.0
x_nuc, y_nuc = 2, 2
a_suav = 1.0

for i in range(N):
    for j in range(N):
        dist2 = (i - x_nuc) ** 2 + (j - y_nuc) ** 2
        v_ext[i, j] = -Z / np.sqrt(dist2 + a_suav ** 2)

e_ext_local = Q * v_ext

# 2.3 Potencial de Troca de Dirac-Slater (v_x) e energia local (e_x)
C_x = (3.0 / np.pi) ** (1.0 / 3.0)
v_x = -C_x * (Q ** (1.0 / 3.0))
e_x_local = 0.75 * Q * v_x

# 2.4 Potencial de Correlação de Wigner (v_c) e energia local (e_c)
v_c = np.zeros_like(Q)
e_c_local = np.zeros_like(Q)
a_wigner = 0.44
b_wigner = 7.80

mask = Q > 0.0
r_s = (3.0 / (4.0 * np.pi * Q[mask])) ** (1.0 / 3.0)
eps_c = -a_wigner / (r_s + b_wigner)
v_c[mask] = eps_c - (a_wigner * r_s) / (3.0 * (r_s + b_wigner) ** 2)
e_c_local[mask] = Q[mask] * eps_c

# =====================================================================
# 3. Potencial Efetivo Total (v_eff) e Energia Potencial Total (e_eff)
# =====================================================================
v_eff = v_H + v_ext + v_x + v_c
e_eff_local = e_H_local + e_ext_local + e_x_local + e_c_local
E_eff_total = np.sum(e_eff_local)

# Impressão formatada no terminal
np.set_printoptions(precision=4, suppress=True, linewidth=100)
print("=== Matriz do Potencial Efetivo v_eff (5x5) ===")
print(v_eff)
print("\n=== Balanço das Energias Totais ===")
print(f"E_H   = {np.sum(e_H_local):+.4f}")
print(f"E_ext = {np.sum(e_ext_local):+.4f}")
print(f"E_x   = {np.sum(e_x_local):+.4f}")
print(f"E_c   = {np.sum(e_c_local):+.4f}")
print(f"E_eff = {E_eff_total:+.4f}")


# ==========================================================================
# 4. Estica a matriz v_eff (5x5) para um vetor de 25 elementos (k = 5*i + j)
# ==========================================================================
v_eff_vec = v_eff.flatten()

print("\n=== Vetor v_eff Esticado (25 posições) ===")
print(v_eff_vec)

print("\n=== Mapeamento Índice (k) -> Sítio (i, j) ===")
for k, val in enumerate(v_eff_vec):
    i, j = divmod(k, N)  # equivalente a i = k // N e j = k % N
    print(f"k = {k:2d} | sítio ({i},{j}) | v_eff = {val:+.4f}")



# =====================================================================
# 5. Diagonalização de Kohn-Sham no limite T = 0 (Matriz 25x25)
# =====================================================================

# Constrói a matriz Hamiltoniana H (25x25) puramente diagonal
H = np.diag(v_eff_vec)

# Resolve H @ psi_n = eps_n * psi_n
autovalores, autovetores = np.linalg.eigh(H)

print("\n=== Autoenergias de Kohn-Sham (T = 0) — 10 menores ===")
for n in range(10):
    # Descobre em qual sítio (i, j) o autovetor n está localizado
    idx_max = np.argmax(np.abs(autovetores[:, n]))
    i_loc, j_loc = divmod(idx_max, N)
    print(f"n = {n:2d} | eps_{n} = {autovalores[n]:+.4f} | localizado em ({i_loc},{j_loc})")

# =====================================================================
# 6. Comparação: Autovalores vs. Orbital Único (Phi = sqrt(Q)) vs. E_eff
# =====================================================================

# A) Soma das autoenergias ocupando os 2 primeiros estados com f_n = 2 (total = 4 elétrons)
soma_eps_ocupados = 2.0 * autovalores[0] + 2.0 * autovalores[1]

# B) Valor esperado usando o orbital coletivo único Phi = sqrt(Q)
Phi = np.sqrt(Q)
soma_eps_Phi = np.sum(Phi * v_eff * Phi)       # igual a np.sum(Q * v_eff)
eps_medio_Phi = soma_eps_Phi / np.sum(Q)       # autoenergia média por elétron

# C) Correção exata de dupla contagem para recuperar E_eff a partir de Phi
corr_hartree = -np.sum(e_H_local)
corr_xc = np.sum(e_x_local + e_c_local) - np.sum(Q * (v_x + v_c))
E_eff_reconstruida = soma_eps_Phi + corr_hartree + corr_xc

print("\n=== Comparação Energética e Dupla Contagem ===")
print(f"1. Soma autoenergias exatas (2*eps_0 + 2*eps_1) : {soma_eps_ocupados:+.4f}")
print(f"2. Soma via orbital coletivo (<Phi|v_eff|Phi>)   : {soma_eps_Phi:+.4f} (média = {eps_medio_Phi:+.4f}/elétron)")
print(f"3. Energia potencial real (E_eff = sum(e_eff))   : {E_eff_total:+.4f}")
print(f"4. E_eff reconstruída com dupla contagem         : {E_eff_reconstruida:+.4f}")


print("----------------------------------------------------------------------")
# 1. Soma pura de TODOS os 25 autovalores (o traço da matriz H = np.sum(v_eff))
soma_todos_autovalores = np.sum(autovalores)

# 2. Soma apenas dos 4 primeiros autovalores (ocupação f_n = 1 cada)
soma_4_menores = np.sum(autovalores[:4])

# 3. Soma dos 2 estados mais baixos duplamente ocupados (f_n = 2 cada, total = 4 elétrons)
soma_2_duplos = 2.0 * np.sum(autovalores[:2])

print(f"Soma de TODOS os 25 autovalores (Traço de H) : {soma_todos_autovalores:+.4f}")
print("    NOTA: Estados desocupados têm energia positiva.")
print(f"Soma dos 4 menores (f_n = 1)                 : {soma_4_menores:+.4f}")
print(f"Soma dos 2 menores duplamente ocupados (f=2) : {soma_2_duplos:+.4f}")

print("--------------------------------------------------------------------------------------------------------")
print("n = 0 | eps_0 = -2.3312 | no centro (2,2) | comporta 2 elétrons")
print("n = 1, 2, 3, 4 | quádruplo degenerado com eps_1 = -0.9821 | nos 4 primeiros vizinhos | outros 2 elétrons")
print("Totalizando Qtot = 4, ou seja, N_e = 4 elétrons")
print("--------------------------------------------------------------------------------------------------------")


# =====================================================================
# 7. Plota Q, v_eff e e_eff_local lado a lado
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Q, "Blues", "Carga ($Q$)"),
    (v_eff, "RdPu_r", "Potencial Efetivo ($v_{\\mathrm{eff}}$)"),
    (
        e_eff_local,
        "YlGnBu_r",
        f"Densidade de energia ($e_{{\\mathrm{{eff}}}}$)\n"
        f"Energia $E_{{\\mathrm{{eff}}}} = {E_eff_total:.4f}$",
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
plt.savefig("fig_veff_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()



# =====================================================================
# 8. Comparação entre Densidade Inicial Q e Reconstruída Q_novo (V_eff)
# =====================================================================
ocupacoes_veff = [2.0, 0.5, 0.5, 0.5, 0.5]
Q_novo_veff = np.zeros((N, N))

for n, f_n in enumerate(ocupacoes_veff):
    psi_n = autovetores[:, n].reshape(N, N)
    Q_novo_veff += f_n * (psi_n ** 2)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

# Escala de cores comum para comparação visual direta
vmax_q = max(np.max(Q), np.max(Q_novo_veff))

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

# --- Painel 2: Densidade Reconstruída Q_novo (n = 0..4) ---
im1 = axes[1].imshow(Q_novo_veff, cmap="Oranges", vmin=0.0, vmax=vmax_q)
axes[1].set_title(
    f"Densidade Reconstruída $Q_{{\\mathrm{{novo}}}}(i,j)$\n"
    f"($n = 0\\text{{--}}4$ | $\\sum Q_{{\\mathrm{{novo}}}}(i,j) = {np.sum(Q_novo_veff):.4f}$)",
    fontsize=12,
)
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

for i in range(N):
    for j in range(N):
        val = Q_novo_veff[i, j]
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
    "fig_Q_inicial_vs_Q_novo_veff.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15,
)
plt.show()


