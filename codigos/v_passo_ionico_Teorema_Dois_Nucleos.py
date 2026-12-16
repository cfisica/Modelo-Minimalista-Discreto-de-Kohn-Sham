#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# 1. Passo de Kohn-Sham para Dois Núcleos: Q_in -> (v_eff, eps, Q_out, E_KS)
# =====================================================================
def passo_kohn_sham_diatomico(
    Q_in, T_mat, rA, rB, Z_A=2.0, Z_B=2.0, a_suav=0.5, h_grid=1.0
):
    N = Q_in.shape[0]
    xA, yA = rA
    xB, yB = rB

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

    # 1.2 Potencial Externo (v_ext) gerado simultaneamente por A e B (Eq. 1)
    v_ext = np.zeros_like(Q_in)
    for i in range(N):
        for j in range(N):
            distA2 = (i - xA) ** 2 + (j - yA) ** 2
            distB2 = (i - xB) ** 2 + (j - yB) ** 2
            v_ext[i, j] = (
                -Z_A / np.sqrt(distA2 + a_suav ** 2)
                - Z_B / np.sqrt(distB2 + a_suav ** 2)
            )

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
    # Nota: E_nn não entra em H_KS (aproximação de Born-Oppenheimer)
    v_eff = v_H + v_ext + v_x + v_c
    V_mat = np.diag(v_eff.flatten())
    H_mat = T_mat + V_mat

    # Diagonalização: H @ c_m = eps_m * c_m (retorna ordenado crescente)
    autovalores, autovetores = np.linalg.eigh(H_mat)

    # Ocupação de Pauli para 4 elétrons em estado singleto fechado (m=0, 1)
    ocupacoes = np.zeros(N * N)
    ocupacoes[0] = 2.0
    ocupacoes[1] = 2.0

    # Reconstrução da nova densidade Q_out (Eq. 10)
    Q_out = np.zeros((N, N))
    for m in [0, 1]:
        psi_m = autovetores[:, m].reshape(N, N)
        Q_out += ocupacoes[m] * (psi_m ** 2)

    # Energia Eletrônica de Kohn-Sham (com correção de dupla contagem)
    soma_eps = np.sum(ocupacoes * autovalores)
    E_H = np.sum(e_H_local)
    E_xc = np.sum(e_x_local + e_c_local)
    int_Q_vxc = np.sum(Q_pos * (v_x + v_c))
    E_KS = soma_eps - E_H + E_xc - int_Q_vxc

    return v_eff, autovalores, autovetores, ocupacoes, Q_out, E_KS


# =====================================================================
# 2. Ciclo Autoconsistente (SCF) para Geometria Fixa (rA, rB)
# =====================================================================
def resolver_scf_diatomico(
    Q_chute,
    T_mat,
    rA,
    rB,
    Z_A=2.0,
    Z_B=2.0,
    a_suav=0.5,
    h_grid=1.0,
    tol_Q=1e-6,
    alpha_mix=0.50,
    max_iter=150,
):
    Q_in = Q_chute.copy()
    for it in range(1, max_iter + 1):
        v_eff, eps, autovet, ocup, Q_out, E_KS = passo_kohn_sham_diatomico(
            Q_in,
            T_mat,
            rA,
            rB,
            Z_A=Z_A,
            Z_B=Z_B,
            a_suav=a_suav,
            h_grid=h_grid,
        )
        erro_Q = np.max(np.abs(Q_out - Q_in))
        if erro_Q < tol_Q:
            return Q_out, E_KS, eps, it
        Q_in = (1.0 - alpha_mix) * Q_in + alpha_mix * Q_out

    return Q_out, E_KS, eps, max_iter


# =====================================================================
# 3. Otimização Simultânea de Dois Núcleos via Hellmann-Feynman
# =====================================================================
def otimizar_diatomico(
    rA_ini,
    rB_ini,
    Q_inicial,
    T_mat,
    Z_A=2.0,
    Z_B=2.0,
    a_suav=0.5,
    alpha_passo_ini=0.05,
    tol_forca=1e-2,
    max_passos_geom=60,
):
    N = Q_inicial.shape[0]
    xA, yA = float(rA_ini[0]), float(rA_ini[1])
    xB, yB = float(rB_ini[0]), float(rB_ini[1])
    Q_atual = Q_inicial.copy()
    alpha_passo = alpha_passo_ini

    traj_xA, traj_yA = [xA], [yA]
    traj_xB, traj_yB = [xB], [yB]
    hist_E_KS = []
    hist_E_nn = []
    hist_E_tot = []
    hist_FA = []
    hist_FB = []
    hist_dist = []
    hist_scf_total = []

    FAx_ant, FAy_ant = 0.0, 0.0
    FBx_ant, FBy_ant = 0.0, 0.0

    print(
        f"\n>>> Partida: A=({xA:.2f}, {yA:.2f}), B=({xB:.2f}, {yB:.2f}) "
        f"| Z_A={Z_A}, Z_B={Z_B} | a={a_suav}"
    )
    print(
        f"{'Passo':>5} | {'Pos A':>11} | {'Pos B':>11} | {'d_AB':>6} | "
        f"{'E_tot':>9} | {'|F_A|':>7} | {'|F_B|':>7} | {'SCFs':>4}"
    )
    print("-" * 82)

    for passo in range(1, max_passos_geom + 1):
        # 1) Convergência eletrônica SCF para (rA, rB) congelados
        Q_atual, E_KS, eps_0, it_scf = resolver_scf_diatomico(
            Q_atual,
            T_mat,
            (xA, yA),
            (xB, yB),
            Z_A=Z_A,
            Z_B=Z_B,
            a_suav=a_suav,
            tol_Q=1e-6,
            max_iter=150,
        )

        # 2) Energia de repulsão núcleo-núcleo E_nn (Eq. 2) e Energia Total
        dx_AB = xA - xB
        dy_AB = yA - yB
        r_AB_suav = np.sqrt(dx_AB ** 2 + dy_AB ** 2 + a_suav ** 2)
        E_nn = (Z_A * Z_B) / r_AB_suav
        E_tot = E_KS + E_nn
        d_AB = np.hypot(dx_AB, dy_AB)

        # 3) Forças Analíticas de Hellmann-Feynman (Eqs. 3 a 6)
        # 3a) Parcela de atração eletrônica (somatória em toda a malha 0..4)
        FAx_el, FAy_el = 0.0, 0.0
        FBx_el, FBy_el = 0.0, 0.0
        for i in range(N):
            for j in range(N):
                q_ij = Q_atual[i, j]

                dx_iA = i - xA
                dy_jA = j - yA
                denom_A = (dx_iA ** 2 + dy_jA ** 2 + a_suav ** 2) ** 1.5
                FAx_el += Z_A * q_ij * dx_iA / denom_A
                FAy_el += Z_A * q_ij * dy_jA / denom_A

                dx_iB = i - xB
                dy_jB = j - yB
                denom_B = (dx_iB ** 2 + dy_jB ** 2 + a_suav ** 2) ** 1.5
                FBx_el += Z_B * q_ij * dx_iB / denom_B
                FBy_el += Z_B * q_ij * dy_jB / denom_B

        # 3b) Parcela de repulsão internuclear (3ª Lei de Newton)
        denom_nn = r_AB_suav ** 3
        Fnn_Ax = (Z_A * Z_B * dx_AB) / denom_nn
        Fnn_Ay = (Z_A * Z_B * dy_AB) / denom_nn
        Fnn_Bx = -Fnn_Ax
        Fnn_By = -Fnn_Ay

        # 3c) Forças resultantes sobre A e B
        FAx = FAx_el + Fnn_Ax
        FAy = FAy_el + Fnn_Ay
        FBx = FBx_el + Fnn_Bx
        FBy = FBy_el + Fnn_By

        norma_FA = np.hypot(FAx, FAy)
        norma_FB = np.hypot(FBx, FBy)

        hist_E_KS.append(E_KS)
        hist_E_nn.append(E_nn)
        hist_E_tot.append(E_tot)
        hist_FA.append(norma_FA)
        hist_FB.append(norma_FB)
        hist_dist.append(d_AB)
        hist_scf_total.append(it_scf)

        print(
            f"{passo:5d} | ({xA:4.2f},{yA:4.2f}) | ({xB:4.2f},{yB:4.2f}) | "
            f"{d_AB:6.3f} | {E_tot:+9.4f} | {norma_FA:7.4f} | {norma_FB:7.4f} | {it_scf:4d}"
        )

        # Critério de parada simultâneo (||F_A|| < tol e ||F_B|| < tol)
        if norma_FA < tol_forca and norma_FB < tol_forca:
            print(
                f"CONVERGIDO no passo {passo}: d_eq = {d_AB:.4f} | "
                f"|F_A| = {norma_FA:.5f}, |F_B| = {norma_FB:.5f}"
            )
            break

        # Freio adaptativo caso o produto escalar das forças mude de sinal
        if passo > 1:
            prod_escalar = (
                FAx * FAx_ant + FAy * FAy_ant + FBx * FBx_ant + FBy * FBy_ant
            )
            if prod_escalar < 0:
                alpha_passo *= 0.6

        FAx_ant, FAy_ant = FAx, FAy
        FBx_ant, FBy_ant = FBx, FBy

        # 4) Atualização simultânea das coordenadas (Eqs. 11 a 13)
        dxA = np.clip(alpha_passo * FAx, -0.20, 0.20)
        dyA = np.clip(alpha_passo * FAy, -0.20, 0.20)
        dxB = np.clip(alpha_passo * FBx, -0.20, 0.20)
        dyB = np.clip(alpha_passo * FBy, -0.20, 0.20)

        xA_novo = np.clip(xA + dxA, 0.0, N - 1.0)
        yA_novo = np.clip(yA + dyA, 0.0, N - 1.0)
        xB_novo = np.clip(xB + dxB, 0.0, N - 1.0)
        yB_novo = np.clip(yB + dyB, 0.0, N - 1.0)

        desloc_max = max(
            np.hypot(xA_novo - xA, yA_novo - yA),
            np.hypot(xB_novo - xB, yB_novo - yB),
        )
        if desloc_max < 1e-5:
            print(f"ESTAGNADO no passo {passo}: d_eq = {d_AB:.4f}")
            break

        xA, yA = xA_novo, yA_novo
        xB, yB = xB_novo, yB_novo
        traj_xA.append(xA)
        traj_yA.append(yA)
        traj_xB.append(xB)
        traj_yB.append(yB)

    return {
        "traj_xA": np.array(traj_xA),
        "traj_yA": np.array(traj_yA),
        "traj_xB": np.array(traj_xB),
        "traj_yB": np.array(traj_yB),
        "hist_E_KS": np.array(hist_E_KS),
        "hist_E_nn": np.array(hist_E_nn),
        "hist_E_tot": np.array(hist_E_tot),
        "hist_FA": np.array(hist_FA),
        "hist_FB": np.array(hist_FB),
        "hist_dist": np.array(hist_dist),
        "Q_final": Q_atual,
        "eps_final": eps_0,
        "E_final": hist_E_tot[-1],
        "d_eq": hist_dist[-1],
        "scfs_total": sum(hist_scf_total),
    }


# =====================================================================
# 4. Inicialização da Malha 5x5 (Q_chute ativo no miolo 3x3) e Matriz T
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
# 5. Execução de Geometrias Iniciais no Miolo 3x3
# =====================================================================
a_suav = 0.65  # Parâmetro de suavização calibrado para confinamento no miolo 3x3

partidas_diatomicas = [
    {
        "nome": "Partida 1 (Diagonal Assimétrica)",
        "rA": (1.15, 1.20),
        "rB": (2.80, 2.75),
    },
    {
        "nome": "Partida 2 (Núcleos Próximos)",
        "rA": (1.80, 1.85),
        "rB": (2.25, 2.15),
    },
]

resultados = []
for p in partidas_diatomicas:
    res = otimizar_diatomico(
        rA_ini=p["rA"],
        rB_ini=p["rB"],
        Q_inicial=Q_inicial,
        T_mat=T_mat,
        Z_A=2.0,
        Z_B=2.0,
        a_suav=a_suav,
        alpha_passo_ini=0.06,
        tol_forca=1e-2,
        max_passos_geom=60,
    )
    res["nome"] = p["nome"]
    resultados.append(res)

# Impressão única das 25 autoenergias convergidas ao final de cada partida
for res in resultados:
    print(f"\n=== Autoenergias Finais: {res['nome']} ===")
    for m, eps in enumerate(res["eps_final"]):
        status = "Ocupado (f=2)" if m in [0, 1] else "Virtual (f=0)"
        print(f"Orbital m={m:2d}: eps = {eps:10.6f} Ha  [{status}]")


# =====================================================================
# 6. Painel Gráfico: Trajetórias (A em Azul, B em Vermelho) e Convergência
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

# --- Painel 1: Densidade Final e Trajetórias dos Núcleos A e B (Partida 1) ---
res0 = resultados[0]
im0 = axes[0].imshow(res0["Q_final"], cmap="inferno", origin="upper")
cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
cbar0.set_label("Densidade Eletrônica $Q_{\\mathrm{SCF}}$", fontsize=10)

for i in range(N):
    for j in range(N):
        axes[0].plot(j, i, "w+", markersize=6, alpha=0.6)

# Trajetória Núcleo A (Azul)
axes[0].plot(
    res0["traj_yA"], res0["traj_xA"], "-o", color="deepskyblue", lw=2.2,
    markersize=4.5, label=f"Núcleo A $\\rightarrow$ ({res0['traj_xA'][-1]:.2f}, {res0['traj_yA'][-1]:.2f})"
)
axes[0].plot(res0["traj_yA"][0], res0["traj_xA"][0], "s", color="deepskyblue", markersize=8, markeredgecolor="black")
axes[0].plot(res0["traj_yA"][-1], res0["traj_xA"][-1], "*", color="deepskyblue", markersize=15, markeredgecolor="black")

# Trajetória Núcleo B (Vermelho)
axes[0].plot(
    res0["traj_yB"], res0["traj_xB"], "-o", color="red", lw=2.2,
    markersize=4.5, label=f"Núcleo B $\\rightarrow$ ({res0['traj_xB'][-1]:.2f}, {res0['traj_yB'][-1]:.2f})"
)
axes[0].plot(res0["traj_yB"][0], res0["traj_xB"][0], "s", color="red", markersize=8, markeredgecolor="black")
axes[0].plot(res0["traj_yB"][-1], res0["traj_xB"][-1], "*", color="red", markersize=15, markeredgecolor="black")

# Eixo da ligação no equilíbrio
axes[0].plot(
    [res0["traj_yA"][-1], res0["traj_yB"][-1]],
    [res0["traj_xA"][-1], res0["traj_xB"][-1]],
    "--", color="gold", lw=1.8, label=f"Ligação $d_{{\\mathrm{{eq}}}} = {res0['d_eq']:.3f}$"
)

axes[0].set_title(f"Relaxação Diatômica na Malha 5x5\n($Z_A=Z_B=2$, $a={a_suav}$)", fontsize=11.5)
axes[0].set_xlabel("Coluna $y$ ($j$)")
axes[0].set_ylabel("Linha $x$ ($i$)")
axes[0].set_xticks(range(N))
axes[0].set_yticks(range(N))
axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.88)

# --- Painel 2: Evolução da Energia Total E_total = E_KS + E_nn ---
cores_partidas = ["navy", "darkorange"]
for res, cor in zip(resultados, cores_partidas):
    passos = np.arange(1, len(res["hist_E_tot"]) + 1)
    axes[1].plot(
        passos, res["hist_E_tot"], "-o", color=cor, lw=2, markersize=4,
        markeredgecolor="black",
        label=f"{res['nome']}\n($E_{{\\mathrm{{tot}}}}={res['E_final']:.3f}$, $d_{{\\mathrm{{eq}}}}={res['d_eq']:.3f}$)"
    )

axes[1].set_title("Relaxamento da Energia Total $E_{\\mathrm{total}} = E_{\\mathrm{KS}} + E_{\\mathrm{nn}}$", fontsize=11)
axes[1].set_xlabel("Passo de Otimização de Geometria")
axes[1].set_ylabel("$E_{\\mathrm{total}}$ (u.a.)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=8)

# --- Painel 3: Convergência das Forças |F_A| e |F_B| e Distância d_AB ---
passos0 = np.arange(1, len(res0["hist_FA"]) + 1)
axes[2].semilogy(passos0, res0["hist_FA"], "-o", color="blue", lw=2, markersize=4, label="$|\\mathbf{F}_A|$ (Partida 1)")
axes[2].semilogy(passos0, res0["hist_FB"], "--s", color="red", lw=2, markersize=4, label="$|\\mathbf{F}_B|$ (Partida 1)")
axes[2].axhline(1e-2, color="green", linestyle=":", lw=1.5, label="Critério $|\\mathbf{F}| < 0.01$")

axes[2].set_title("Convergência das Forças Nucleares (Partida 1)", fontsize=11.5)
axes[2].set_xlabel("Passo de Otimização de Geometria")
axes[2].set_ylabel("Norma da Força $|\\mathbf{F}|$ (u.a.)")
axes[2].grid(True, which="both", linestyle="--", alpha=0.5)
axes[2].legend(fontsize=8.5)

plt.savefig("Diatomico_2nucleos_otimizacao_5x5.png", dpi=300, bbox_inches="tight")
plt.show()


# =====================================================================
# 7. Painel Gráfico: Partida 2 (Mínimo Local Axial)
# =====================================================================
fig2, axes2 = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

# --- Painel 1: Densidade Final e Trajetórias dos Núcleos A e B (Partida 2) ---
res1 = resultados[1]
im1 = axes2[0].imshow(res1["Q_final"], cmap="inferno", origin="upper")
cbar1 = plt.colorbar(im1, ax=axes2[0], fraction=0.046, pad=0.04)
cbar1.set_label("Densidade Eletrônica $Q_{\\mathrm{SCF}}$", fontsize=10)

for i in range(N):
    for j in range(N):
        axes2[0].plot(j, i, "w+", markersize=6, alpha=0.6)

# Trajetória Núcleo A (Azul)
axes2[0].plot(
    res1["traj_yA"], res1["traj_xA"], "-o", color="deepskyblue", lw=2.2,
    markersize=4.5, label=f"Núcleo A $\\rightarrow$ ({res1['traj_xA'][-1]:.2f}, {res1['traj_yA'][-1]:.2f})"
)
axes2[0].plot(res1["traj_yA"][0], res1["traj_xA"][0], "s", color="deepskyblue", markersize=8, markeredgecolor="black")
axes2[0].plot(res1["traj_yA"][-1], res1["traj_xA"][-1], "*", color="deepskyblue", markersize=15, markeredgecolor="black")

# Trajetória Núcleo B (Vermelho)
axes2[0].plot(
    res1["traj_yB"], res1["traj_xB"], "-o", color="red", lw=2.2,
    markersize=4.5, label=f"Núcleo B $\\rightarrow$ ({res1['traj_xB'][-1]:.2f}, {res1['traj_yB'][-1]:.2f})"
)
axes2[0].plot(res1["traj_yB"][0], res1["traj_xB"][0], "s", color="red", markersize=8, markeredgecolor="black")
axes2[0].plot(res1["traj_yB"][-1], res1["traj_xB"][-1], "*", color="red", markersize=15, markeredgecolor="black")

# Eixo da ligação no equilíbrio
axes2[0].plot(
    [res1["traj_yA"][-1], res1["traj_yB"][-1]],
    [res1["traj_xA"][-1], res1["traj_xB"][-1]],
    "--", color="gold", lw=1.8, label=f"Ligação $d_{{\\mathrm{{eq}}}} = {res1['d_eq']:.3f}$"
)

axes2[0].set_title(f"Partida 2 — Mínimo Local Axial na Malha 5x5\n($Z_A=Z_B=2$, $a={a_suav}$)", fontsize=11.5)
axes2[0].set_xlabel("Coluna $y$ ($j$)")
axes2[0].set_ylabel("Linha $x$ ($i$)")
axes2[0].set_xticks(range(N))
axes2[0].set_yticks(range(N))
axes2[0].legend(loc="lower left", fontsize=7.5, framealpha=0.88)

# --- Painel 2: Evolução da Energia Total E_total = E_KS + E_nn ---
cores_partidas = ["navy", "darkorange"]
for res, cor in zip(resultados, cores_partidas):
    passos = np.arange(1, len(res["hist_E_tot"]) + 1)
    axes2[1].plot(
        passos, res["hist_E_tot"], "-o", color=cor, lw=2, markersize=4,
        markeredgecolor="black",
        label=f"{res['nome']}\n($E_{{\\mathrm{{tot}}}}={res['E_final']:.3f}$, $d_{{\\mathrm{{eq}}}}={res['d_eq']:.3f}$)"
    )

axes2[1].set_title("Relaxamento da Energia Total $E_{\\mathrm{total}} = E_{\\mathrm{KS}} + E_{\\mathrm{nn}}$", fontsize=11)
axes2[1].set_xlabel("Passo de Otimização de Geometria")
axes2[1].set_ylabel("$E_{\\mathrm{total}}$ (u.a.)")
axes2[1].grid(True, linestyle="--", alpha=0.5)
axes2[1].legend(fontsize=8)

# --- Painel 3: Convergência das Forças |F_A| e |F_B| (Partida 2) ---
passos1 = np.arange(1, len(res1["hist_FA"]) + 1)
axes2[2].semilogy(passos1, res1["hist_FA"], "-o", color="blue", lw=2, markersize=4, label="$|\\mathbf{F}_A|$ (Partida 2)")
axes2[2].semilogy(passos1, res1["hist_FB"], "--s", color="red", lw=2, markersize=4, label="$|\\mathbf{F}_B|$ (Partida 2)")
axes2[2].axhline(1e-2, color="green", linestyle=":", lw=1.5, label="Critério $|\\mathbf{F}| < 0.01$")

axes2[2].set_title("Convergência das Forças Nucleares (Partida 2)", fontsize=11.5)
axes2[2].set_xlabel("Passo de Otimização de Geometria")
axes2[2].set_ylabel("Norma da Força $|\\mathbf{F}|$ (u.a.)")
axes2[2].grid(True, which="both", linestyle="--", alpha=0.5)
axes2[2].legend(fontsize=8.5)

plt.savefig("Diatomico_2nucleos_otimizacao_5x5_partida2.png", dpi=300, bbox_inches="tight")
plt.show()






# =====================================================================
# 8. Painel Didático: Densidades Orbitais |c_0|^2, |c_1|^2 e Soma Q_out
# =====================================================================
res0 = resultados[0]
pos_A_eq = (res0["traj_xA"][-1], res0["traj_yA"][-1])
pos_B_eq = (res0["traj_xB"][-1], res0["traj_yB"][-1])

# Recupera os autovetores convergidos na geometria de equilíbrio
_, autoval_eq, autovet_eq, _, Q_out_eq, _ = passo_kohn_sham_diatomico(
    res0["Q_final"],
    T_mat,
    pos_A_eq,
    pos_B_eq,
    Z_A=2.0,
    Z_B=2.0,
    a_suav=a_suav,
)

# Reconstrução espacial dos dois orbitais ocupados (engenharia reversa 25 -> 5x5)
c0_quad = autovet_eq[:, 0].reshape(N, N) ** 2
c1_quad = autovet_eq[:, 1].reshape(N, N) ** 2

fig3, axes3 = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

mapas = [
    (
        c0_quad,
        f"Orbital $m=0$: $|c_0(i,j)|^2$\n($\\varepsilon_0 = {autoval_eq[0]:.4f}$ Ha, $f_0 = 2$)",
        "$|c_0(i,j)|^2$",
    ),
    (
        c1_quad,
        f"Orbital $m=1$: $|c_1(i,j)|^2$\n($\\varepsilon_1 = {autoval_eq[1]:.4f}$ Ha, $f_1 = 2$)",
        "$|c_1(i,j)|^2$",
    ),
    (
        Q_out_eq,
        "Densidade Total: $Q_{\\mathrm{out}}(i,j) = 2|c_0|^2 + 2|c_1|^2$\n(Soma ponderada sobre os 25 sítios)",
        "$Q_{\\mathrm{out}}(i,j)$",
    ),
]

for ax, (dados, titulo, label_cbar) in zip(axes3, mapas):
    im = ax.imshow(dados, cmap="inferno", origin="upper", vmin=0.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(label_cbar, fontsize=10)

    # Marca os 25 pontos da malha e anota o valor numérico em cada sítio
    for i in range(N):
        for j in range(N):
            valor = dados[i, j]
            cor_texto = "black" if valor > 0.55 * np.max(dados) else "white"
            ax.text(
                j, i, f"{valor:.2f}",
                ha="center", va="center", color=cor_texto, fontsize=8.5, fontweight="bold"
            )

    # Marca apenas as posições finais dos núcleos A e B (sem trajetórias)
    ax.plot(pos_A_eq[1], pos_A_eq[0], "^", color="deepskyblue", markersize=11,
            markeredgecolor="black", label="Núcleo A")
    ax.plot(pos_B_eq[1], pos_B_eq[0], "^", color="lime", markersize=11,
            markeredgecolor="black", label="Núcleo B")

    ax.set_title(titulo, fontsize=11)
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.legend(loc="lower left", fontsize=8, framealpha=0.85)

plt.savefig("Diatomico_orbitais_c0_c1_Qout_5x5.png", dpi=300, bbox_inches="tight")
plt.show()



