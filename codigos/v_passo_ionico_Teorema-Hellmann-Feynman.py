#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# 1. Função de um passo de Kohn-Sham: Q_in -> (v_eff, eps, Q_out, E_KS)
# =====================================================================
def passo_kohn_sham(Q_in, T_mat, x_nuc, y_nuc, a_suav=0.5, h_grid=1.0):
    N = Q_in.shape[0]
    Z = 4.0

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

    # 1.2 Potencial Externo (v_ext) com coordenadas contínuas (x_nuc, y_nuc)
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
# 2. Ciclo Autoconsistente (SCF) para uma posição nuclear fixa (x_nuc, y_nuc)
# =====================================================================
def resolver_scf(Q_chute, T_mat, x_nuc, y_nuc, a_suav=0.5, h_grid=1.0,
                 tol_Q=1e-5, alpha_mix=0.50, max_iter=80):
    Q_in = Q_chute.copy()
    for it in range(1, max_iter + 1):
        v_eff, eps, autovet, ocup, Q_out, E_KS = passo_kohn_sham(
            Q_in, T_mat, x_nuc, y_nuc, a_suav=a_suav, h_grid=h_grid
        )
        erro_Q = np.max(np.abs(Q_out - Q_in))
        if erro_Q < tol_Q:
            return Q_out, E_KS, eps, it
        Q_in = (1.0 - alpha_mix) * Q_in + alpha_mix * Q_out

    return Q_out, E_KS, eps, max_iter


# =====================================================================
# 3. Otimização de Geometria via Teorema de Hellmann-Feynman
# =====================================================================
def otimizar_geometria(x_ini, y_ini, Q_inicial, T_mat, a_suav=0.5,
                       passo_ionico=0.02, alpha_passo_ini=0.05,
                       tol_forca=1e-2, max_passos_geom=35):
    N = Q_inicial.shape[0]
    Z = 4.0
    x_nuc, y_nuc = float(x_ini), float(y_ini)
    Q_atual = Q_inicial.copy()
    alpha_passo = alpha_passo_ini

    traj_x = [x_nuc]
    traj_y = [y_nuc]
    hist_E = []
    hist_F = []
    hist_scf_total = []

    Fx_ant, Fy_ant = 0.0, 0.0

    print(f"\n>>> Partida em (x={x_nuc:.2f}, y={y_nuc:.2f}) | a={a_suav} | Método: Hellmann-Feynman")
    print(f"{'Passo':>5} | {'x_nuc':>7} | {'y_nuc':>7} | {'E_KS':>10} | {'Fx':>8} | {'Fy':>8} | {'|F|':>8} | {'SCFs':>4}")
    print("-" * 74)

    for passo in range(1, max_passos_geom + 1):
        # 1) Ciclo SCF apenas na posição atual (x_nuc, y_nuc)
        Q_atual, E_0, eps_0, it0 = resolver_scf(
            Q_atual, T_mat, x_nuc, y_nuc, a_suav=a_suav, tol_Q=1e-6, max_iter=150
        )

        # 2) Força analítica exata pelo Teorema de Hellmann-Feynman
        Fx, Fy = 0.0, 0.0
        for i in range(N):
            for j in range(N):
                dx = i - x_nuc
                dy = j - y_nuc
                denom = (dx**2 + dy**2 + a_suav**2) ** 1.5
                Fx += Q_atual[i, j] * Z * dx / denom
                Fy += Q_atual[i, j] * Z * dy / denom

        norma_F = np.hypot(Fx, Fy)

        hist_E.append(E_0)
        hist_F.append(norma_F)
        hist_scf_total.append(it0)

        print(f"{passo:5d} | {x_nuc:7.3f} | {y_nuc:7.3f} | {E_0:+10.4f} | {Fx:+8.4f} | {Fy:+8.4f} | {norma_F:8.4f} | {it0:4d}")

        if norma_F < tol_forca:
            print(f"CONVERGIDO no passo {passo}: |F| = {norma_F:.5f} < {tol_forca}")
            break

        # Freio adaptativo: se a força inverteu de direção (cruzou o fundo do poço),
        # reduz o tamanho do passo pela metade para evitar oscilação
        if passo > 1 and (Fx * Fx_ant + Fy * Fy_ant) < 0:
            alpha_passo *= 0.5

        Fx_ant, Fy_ant = Fx, Fy

        desloc_x = np.clip(alpha_passo * Fx, -0.25, 0.25)
        desloc_y = np.clip(alpha_passo * Fy, -0.25, 0.25)

        x_novo = np.clip(x_nuc + desloc_x, 0.0, N - 1.0)
        y_novo = np.clip(y_nuc + desloc_y, 0.0, N - 1.0)

        if np.hypot(x_novo - x_nuc, y_novo - y_nuc) < 1e-5:
            print(f"ESTAGNADO no passo {passo}.")
            break

        x_nuc, y_nuc = x_novo, y_novo
        traj_x.append(x_nuc)
        traj_y.append(y_nuc)

    return {
        "traj_x": np.array(traj_x),
        "traj_y": np.array(traj_y),
        "hist_E": np.array(hist_E),
        "hist_F": np.array(hist_F),
        "Q_final": Q_atual,
        "E_final": hist_E[-1],
        "scfs_total": sum(hist_scf_total),
    }


# =====================================================================
# 4. Inicialização da Malha 5x5 e Matriz Cinética T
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
# 5. Execução de Múltiplas Partidas na Malha 5x5
# =====================================================================
a_suav = 0.5
passo_ionico = 0.02

partidas = [
    {"nome": "Partida 1 (Canto 0.3, 0.3)", "pos": (0.3, 0.3), "cor": "cyan"},
    {"nome": "Partida 2 (Borda 0.6, 3.7)", "pos": (0.6, 3.7), "cor": "lime"},
    {"nome": "Partida 3 (Interm. 3.4, 1.3)", "pos": (3.4, 1.3), "cor": "magenta"},
    {"nome": "Partida 4 (Centro 2.3, 1.7)", "pos": (2.3, 1.7), "cor": "orange"},
]

resultados = []
for p in partidas:
    res = otimizar_geometria(
        x_ini=p["pos"][0],
        y_ini=p["pos"][1],
        Q_inicial=Q_inicial,
        T_mat=T_mat,
        a_suav=a_suav,
        passo_ionico=passo_ionico,
        alpha_passo_ini=0.05,
        tol_forca=1e-2,
        max_passos_geom=35,
    )
    res["nome"] = p["nome"]
    res["cor"] = p["cor"]
    resultados.append(res)


# =====================================================================
# 6. Painel Gráfico: Trajetórias na Malha 5x5 e Relaxamento Energético
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

Q_ref = resultados[-1]["Q_final"]
im0 = axes[0].imshow(Q_ref, cmap="inferno", origin="upper")
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Densidade $Q_{\\mathrm{SCF}}$ (Mín. Global)")

for i in range(N):
    for j in range(N):
        axes[0].plot(j, i, "w+", markersize=6, alpha=0.6)

for res in resultados:
    tx, ty = res["traj_x"], res["traj_y"]
    axes[0].plot(
        ty, tx, "-o", color=res["cor"], lw=2.2, markersize=5,
        label=f"{res['nome']} $\\rightarrow$ ({tx[-1]:.3f}, {ty[-1]:.3f})"
    )
    axes[0].plot(ty[0], tx[0], "s", color=res["cor"], markersize=9, markeredgecolor="black")
    axes[0].plot(ty[-1], tx[-1], "*", color="gold", markersize=14, markeredgecolor="black")

axes[0].set_title(f"Mínimos Locais vs. Global na Malha 5x5\n($a={a_suav}$)", fontsize=11.5)
axes[0].set_xlabel("Coluna $y_{\\mathrm{nuc}}$ ($j$)")
axes[0].set_ylabel("Linha $x_{\\mathrm{nuc}}$ ($i$)")
axes[0].set_xticks(range(N))
axes[0].set_yticks(range(N))
axes[0].legend(loc="lower right", fontsize=7, framealpha=0.88)


# --- Painel B: Evolução da Energia Total E_KS ---
for res in resultados:
    passos = np.arange(1, len(res["hist_E"]) + 1)
    axes[1].plot(passos, res["hist_E"], "-o", color=res["cor"], lw=2, markersize=4,
                 markeredgecolor="black", label=f"{res['nome']} ($E_f={res['E_final']:.3f}$)")

axes[1].set_title("Relaxamento da Energia Total $E_{\\mathrm{KS}}$", fontsize=11.5)
axes[1].set_xlabel("Passo de Otimização de Geometria")
axes[1].set_ylabel("$E_{\\mathrm{KS}}$ (u.a.)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=8)


# --- Painel C: Evolução da Norma da Força Residual |F| ---
for res in resultados:
    passos = np.arange(1, len(res["hist_F"]) + 1)
    axes[2].semilogy(passos, res["hist_F"], "-s", color=res["cor"], lw=2, markersize=4,
                     markeredgecolor="black", label=f"{res['nome']} ({res['scfs_total']} SCFs)")

axes[2].axhline(1e-2, color="red", linestyle="--", lw=1.4, label="Critério $|\\mathbf{F}| < 0.01$")
axes[2].set_title("Convergência da Força Nuclear $|\\mathbf{F}|$", fontsize=11.5)
axes[2].set_xlabel("Passo de Otimização de Geometria")
axes[2].set_ylabel("$|\\mathbf{F}| = \\sqrt{F_x^2 + F_y^2}$ (u.a.)")
axes[2].grid(True, which="both", linestyle="--", alpha=0.5)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("Teorema_H_otimizacao_geometria_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()




# =====================================================================
# 7. Blocos Separados para o PDF: Painel 1 Sozinho + Painéis 2 e 3 Juntos
# =====================================================================
# --- Figura A: Painel 1 Sozinho (Mapa da Malha 5x5 e Trajetórias) ---
fig1, ax1 = plt.subplots(figsize=(6.8, 5.8))

Q_ref = resultados[-1]["Q_final"]
im0 = ax1.imshow(Q_ref, cmap="inferno", origin="upper")
plt.colorbar(im0, ax=ax1, fraction=0.046, pad=0.04, label="Densidade $Q_{\\mathrm{SCF}}$ (Mín. Global)")

for i in range(N):
    for j in range(N):
        ax1.plot(j, i, "w+", markersize=7, alpha=0.6)

for res in resultados:
    tx, ty = res["traj_x"], res["traj_y"]
    ax1.plot(
        ty, tx, "-o", color=res["cor"], lw=2.2, markersize=5,
        label=f"{res['nome']} $\\rightarrow$ ({tx[-1]:.3f}, {ty[-1]:.3f})"
    )
    ax1.plot(ty[0], tx[0], "s", color=res["cor"], markersize=9, markeredgecolor="black")
    ax1.plot(ty[-1], tx[-1], "*", color="gold", markersize=14, markeredgecolor="black")

ax1.set_title(f"Mínimos Locais vs. Global na Malha 5x5\n($a={a_suav}$)", fontsize=12)
ax1.set_xlabel("Coluna $y_{\\mathrm{nuc}}$ ($j$)", fontsize=11)
ax1.set_ylabel("Linha $x_{\\mathrm{nuc}}$ ($i$)", fontsize=11)
ax1.set_xticks(range(N))
ax1.set_yticks(range(N))
ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.88)

plt.tight_layout()
plt.savefig("Teorema_H_otimizacao_painel1_trajetorias.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

# --- Figura B: Painéis 2 e 3 Juntos (Energia Total e Força Residual) ---
fig2, axes2 = plt.subplots(1, 2, figsize=(12.5, 4.8))

for res in resultados:
    passos = np.arange(1, len(res["hist_E"]) + 1)
    axes2[0].plot(passos, res["hist_E"], "-o", color=res["cor"], lw=2, markersize=4.5,
                  markeredgecolor="black", label=f"{res['nome']} ($E_f={res['E_final']:.3f}$)")

axes2[0].set_title("Relaxamento da Energia Total $E_{\\mathrm{KS}}$", fontsize=12)
axes2[0].set_xlabel("Passo de Otimização de Geometria", fontsize=11)
axes2[0].set_ylabel("$E_{\\mathrm{KS}}$", fontsize=11)
axes2[0].grid(True, linestyle="--", alpha=0.5)
axes2[0].legend(fontsize=8.5)

for res in resultados:
    passos = np.arange(1, len(res["hist_F"]) + 1)
    axes2[1].semilogy(passos, res["hist_F"], "-s", color=res["cor"], lw=2, markersize=4.5,
                      markeredgecolor="black", label=f"{res['nome']} ({res['scfs_total']} SCFs)")

axes2[1].axhline(1e-2, color="red", linestyle="--", lw=1.4, label="Critério $|\\mathbf{F}| < 0.01$")
axes2[1].set_title("Convergência da Força Nuclear $|\\mathbf{F}|$", fontsize=12)
axes2[1].set_xlabel("Passo de Otimização de Geometria", fontsize=11)
axes2[1].set_ylabel("$|\\mathbf{F}| = \\sqrt{F_x^2 + F_y^2}$", fontsize=11)
axes2[1].grid(True, which="both", linestyle="--", alpha=0.5)
axes2[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig("Teorema_H_otimizacao_paineis23_convergencia.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()



# =====================================================================
# 8. Bloco Adicional: 3 Painéis Lado a Lado (Fundos das Partidas 1, 2 e 3)
# =====================================================================
fig3, axes3 = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

vmin_loc = min(resultados[k]["Q_final"].min() for k in [0, 1, 2])
vmax_loc = max(resultados[k]["Q_final"].max() for k in [0, 1, 2])

paineis_fundos = [
    (0, f"Painel 1 — Fundo: Partida 1\nMínimo de Canto $({resultados[0]['traj_x'][-1]:.3f}, {resultados[0]['traj_y'][-1]:.3f})$"),
    (1, f"Painel 2 — Fundo: Partida 2\nMínimo de Borda $({resultados[1]['traj_x'][-1]:.3f}, {resultados[1]['traj_y'][-1]:.3f})$"),
    (2, f"Painel 3 — Fundo: Partida 3\nMínimo Intermediário $({resultados[2]['traj_x'][-1]:.3f}, {resultados[2]['traj_y'][-1]:.3f})$"),
]

im_ref = None
for ax, (idx_fundo, titulo) in zip(axes3, paineis_fundos):
    im_ref = ax.imshow(
        resultados[idx_fundo]["Q_final"],
        cmap="inferno",
        origin="upper",
        vmin=vmin_loc,
        vmax=vmax_loc,
    )

    for i in range(N):
        for j in range(N):
            ax.plot(j, i, "w+", markersize=6.5, alpha=0.6)

    for res in resultados:
        tx, ty = res["traj_x"], res["traj_y"]
        ax.plot(ty, tx, "-o", color=res["cor"], lw=2.2, markersize=4.5, label=res["nome"])
        ax.plot(ty[0], tx[0], "s", color=res["cor"], markersize=8.5, markeredgecolor="black")
        ax.plot(ty[-1], tx[-1], "*", color="gold", markersize=13.5, markeredgecolor="black")

    ax.set_title(titulo, fontsize=11.5)
    ax.set_xlabel("Coluna $y_{\\mathrm{nuc}}$ ($j$)", fontsize=11)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))

axes3[0].set_ylabel("Linha $x_{\\mathrm{nuc}}$ ($i$)", fontsize=11)
axes3[2].legend(loc="lower right", fontsize=8.0, framealpha=0.90)

cbar3 = fig3.colorbar(im_ref, ax=axes3, shrink=0.88, pad=0.02)
cbar3.set_label("Densidade $Q_{\\mathrm{SCF}}$ (Mínimos Locais)", fontsize=11)

fig3.suptitle(
    f"Mínimos Locais na Malha 5x5 ($a={a_suav}$): Partidas 1, 2 e 3",
    fontsize=13,
    fontweight="bold",
)

plt.savefig("Teorema_H_otimizacao_paineis123_fundos_locais.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

