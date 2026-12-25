#!/usr/bin/env python3
"""
Modelo minimalista 5x5 para reproduzir um cálculo VASP SPE (Single-Point Energy)
não-autoconsistente com Acoplamento Spin-Órbita (SOC) e DOS projetada por spin:
  - ICHARG = 11              (densidade/potencial congelados do cálculo colinear)
  - LSORBIT = .TRUE.         (adiciona H_SOC = lambda * L . S em cada esfera PAW)
  - LNONCOLLINEAR = .TRUE.   (base espinorial de 2 componentes: matriz 50x50)
  - ISYM = -1                (sem simetria imposta)
  - SAXIS = 0 0 1 vs 1 0 0   (cálculo da Anisotropia Magnética, MAE)
  - ISMEAR = 0, SIGMA = 0.01 (alargamento Gaussiano)
  - LORBIT = 11, NEDOS = 6001 (DOS total e projetada por spin)
"""

import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# 1. Densidade congelada do cálculo colinear (ICHARG = 11)
# =====================================================================
Q = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q.shape[0]
n_sites = N * N
h_grid = 1.0

# Decomposição colinear (Q_up = 2.50, Q_down = 1.50 -> m_z = 1.00)
Q_up = (2.5 / 4.0) * Q
Q_down = (1.5 / 4.0) * Q

# =====================================================================
# 2. Potenciais Efetivos Congelados (v_eff_up e v_eff_down)
# =====================================================================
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

v_ext = np.zeros_like(Q)
Z = 4.0
x_nuc, y_nuc = 2, 2
a_suav = 1.0
for i in range(N):
    for j in range(N):
        dist2 = (i - x_nuc) ** 2 + (j - y_nuc) ** 2
        v_ext[i, j] = -Z / np.sqrt(dist2 + a_suav ** 2)

C_x_spin = (6.0 / np.pi) ** (1.0 / 3.0)
v_x_up = -C_x_spin * (Q_up ** (1.0 / 3.0))
v_x_down = -C_x_spin * (Q_down ** (1.0 / 3.0))

v_c = np.zeros_like(Q)
a_wigner, b_wigner = 0.44, 7.80
mask = Q > 0.0
r_s = (3.0 / (4.0 * np.pi * Q[mask])) ** (1.0 / 3.0)
eps_c = -a_wigner / (r_s + b_wigner)
v_c[mask] = eps_c - (a_wigner * r_s) / (3.0 * (r_s + b_wigner) ** 2)

v_eff_up = v_H + v_ext + v_x_up + v_c
v_eff_down = v_H + v_ext + v_x_down + v_c

# =====================================================================
# 3. Construção da Matriz Cinética T (25x25)
# =====================================================================
T_mat = np.zeros((n_sites, n_sites))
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
# 4. Operador Spin-Órbita Local (LSORBIT = .TRUE.) nas esferas PAW
# =====================================================================
sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
sigma_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

lambda_soc = 0.08  # u.a.
Lz_grid = 1.0 * (Q / Q.max())
Lx_grid = 0.35 * (Q / Q.max())
Ly_grid = 0.35 * (Q / Q.max())


def montar_hamiltoniano_soc(saxis, com_soc=True):
    n_hat = np.array(saxis, dtype=float)
    n_hat /= np.linalg.norm(n_hat)
    nx, ny, nz = n_hat

    v_avg = 0.5 * (v_eff_up + v_eff_down).flatten()
    v_diff = 0.5 * (v_eff_up - v_eff_down).flatten()

    H_ncl = np.zeros((2 * n_sites, 2 * n_sites), dtype=complex)
    H_ncl[:n_sites, :n_sites] += T_mat + np.diag(v_avg)
    H_ncl[n_sites:, n_sites:] += T_mat + np.diag(v_avg)

    B_sigma = nx * sigma_x + ny * sigma_y + nz * sigma_z
    for k in range(n_sites):
        bloco = v_diff[k] * B_sigma
        H_ncl[k, k] += bloco[0, 0]
        H_ncl[k, k + n_sites] += bloco[0, 1]
        H_ncl[k + n_sites, k] += bloco[1, 0]
        H_ncl[k + n_sites, k + n_sites] += bloco[1, 1]

    if com_soc:
        for i in range(N):
            for j in range(N):
                k = i * N + j
                if Q[i, j] == 0.0:
                    continue
                L_dot_S = 0.5 * (
                    Lx_grid[i, j] * sigma_x
                    + Ly_grid[i, j] * sigma_y
                    + Lz_grid[i, j] * sigma_z
                )
                bloco_soc = lambda_soc * L_dot_S
                H_ncl[k, k] += bloco_soc[0, 0]
                H_ncl[k, k + n_sites] += bloco_soc[0, 1]
                H_ncl[k + n_sites, k] += bloco_soc[1, 0]
                H_ncl[k + n_sites, k + n_sites] += bloco_soc[1, 1]

    return H_ncl


def resolver_spe(saxis, com_soc=True, n_eletrons=4):
    H = montar_hamiltoniano_soc(saxis, com_soc=com_soc)
    autovalores, autovetores = np.linalg.eigh(H)

    ocup = np.zeros(2 * n_sites)           # vetor de tamanho 50
    ocup[:n_eletrons] = 1.0                # f0 = f1 = f2 = f3 = 1
    E_bandas = np.sum(ocup * autovalores)  # E_x = ε0 + ε1 + ε2 + ε3 (mesmo para E_z)

    # Pesos Projetados por Spin (LORBIT = 11)
    # Probabilidade Global de Spin por Autoestado
    w_up = np.sum(np.abs(autovetores[:n_sites, :]) ** 2, axis=0)
    w_dn = np.sum(np.abs(autovetores[n_sites:, :]) ** 2, axis=0)

    Q_final = np.zeros((N, N))   # cria a matriz 5x5
    m_vec = np.zeros((N, N, 3))  # cria o tensor 5x5x3 (com 3 eixos)
    for n in range(n_eletrons):
        psi_up = autovetores[:n_sites, n].reshape(N, N)              # pega o bloco_up e reorganiza para a grade
        psi_dn = autovetores[n_sites:, n].reshape(N, N)              # mesmo para o bloco_down
        Q_final += np.abs(psi_up) ** 2 + np.abs(psi_dn) ** 2         # Q final em cada célula (i,j)
        m_vec[:, :, 0] += 2.0 * np.real(np.conj(psi_up) * psi_dn)    # toda a grade da componente m_x
        m_vec[:, :, 1] += 2.0 * np.imag(np.conj(psi_up) * psi_dn)    # toda a grade da componente m_y
        m_vec[:, :, 2] += np.abs(psi_up) ** 2 - np.abs(psi_dn) ** 2  # toda a grade da componente m_z

    return autovalores, E_bandas, Q_final, m_vec, w_up, w_dn


def calcular_dos(autovalores, w_up, w_dn, E_grid, sigma=0.01):
    """
    Calcula DOS total e projetada por spin com alargamento Gaussiano
    (ISMEAR = 0, SIGMA = 0.01).
    """
    norm = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
    dos_tot = np.zeros_like(E_grid)
    dos_up = np.zeros_like(E_grid)
    dos_dn = np.zeros_like(E_grid)

    for en, wu, wd in zip(autovalores, w_up, w_dn):
        gauss = norm * np.exp(-0.5 * ((E_grid - en) / sigma) ** 2)
        dos_tot += gauss
        dos_up += wu * gauss
        dos_dn += wd * gauss

    return dos_tot, dos_up, dos_dn




# =====================================================================
# 5. Execução: Eixo 1 (SAXIS = 0 0 1) e Eixo 2 (SAXIS = 1 0 0)
# =====================================================================
n_eletrons = 4
ev_z, E_z, Q_z, m_z, wu_z, wd_z = resolver_spe([0, 0, 1], com_soc=True, n_eletrons=n_eletrons)
ev_x, E_x, Q_x, m_x, wu_x, wd_x = resolver_spe([1, 0, 0], com_soc=True, n_eletrons=n_eletrons)
_, E_nosoc, _, _, _, _ = resolver_spe([0, 0, 1], com_soc=False, n_eletrons=n_eletrons)

MAE = E_x - E_z
eixo_facil = "z (out-of-plane)" if MAE > 0 else "x (in-plane)"

print("=== Resultados SPE Não-Autoconsistente  ===")
print(f"E_bandas sem SOC         : {E_nosoc:+.6f} ")
print(f"E_bandas SAXIS = [0,0,1] : {E_z:+.6f}      | M_tot = {m_z.sum(axis=(0,1))}")  # soma espacial sobre toda a grade
print(f"E_bandas SAXIS = [1,0,0] : {E_x:+.6f}      | M_tot = {m_x.sum(axis=(0,1))}")
print(f"MAE = E(100) - E(001)    : {MAE:+.6f}     ")
print(f"Eixo fácil de magnetização: {eixo_facil}")

print("\n=== 6 Menores Autovalores ===")
print("  n |  ev_z (001)  |  ev_x (100)  |  ΔE = ev_x - ev_z")
for n in range(6):
    print(f" {n:2d} | {ev_z[n]:+12.6f} | {ev_x[n]:+12.6f} | {ev_x[n]-ev_z[n]:+12.6f}")

print("\n=== Probabilidade Total de Encontrar o Elétron com Spin Up (Down) o Longo de Toda a Grade no Autoestado n ===")
print("  n |  ev_z (001)  |  w_up_z |  w_dn_z ||  ev_x (100)  |  w_up_x |  w_dn_x")
for n in range(6):
    print(
        f" {n:2d} | {ev_z[n]:+12.6f} | {wu_z[n]:7.4f} | {wd_z[n]:7.4f} || "
        f"{ev_x[n]:+12.6f} | {wu_x[n]:7.4f} | {wd_x[n]:7.4f}"
    )




# =====================================================================
# 6. Cálculo da DOS (LORBIT = 11, ISMEAR = 0, SIGMA = 0.01, NEDOS = 6001)
# =====================================================================
NEDOS = 6001
SIGMA = 0.01
E_min = min(ev_z.min(), ev_x.min()) - 0.15
E_max = max(ev_z[:10].max(), ev_x[:10].max()) + 0.15
E_grid = np.linspace(E_min, E_max, NEDOS)

dos_tot_z, dos_up_z, dos_dn_z = calcular_dos(ev_z, wu_z, wd_z, E_grid, sigma=SIGMA)
dos_tot_x, dos_up_x, dos_dn_x = calcular_dos(ev_x, wu_x, wd_x, E_grid, sigma=SIGMA)

E_F_z = 0.5 * (ev_z[n_eletrons - 1] + ev_z[n_eletrons])
E_F_x = 0.5 * (ev_x[n_eletrons - 1] + ev_x[n_eletrons])

cabecalho = "E(u.a.)       DOS_tot       DOS_up        DOS_down"
np.savetxt(
    "DOS_SOC_5x5_001.dat",
    np.column_stack([E_grid, dos_tot_z, dos_up_z, dos_dn_z]),
    fmt="%+13.6f",
    header=cabecalho,
)
print(f"\nArquivo DOS salvo: DOS_SOC_5x5_001.dat ({NEDOS} pontos, SIGMA = {SIGMA})")




# =====================================================================
# 7. Figura 1 (2x2): Carga e Magnetização para [0,0,1] e [1,0,0]
# =====================================================================
fig1, axes = plt.subplots(2, 2, figsize=(11, 9.2))

vmax_q = max(Q_z.max(), Q_x.max())
vmax_m = max(np.max(np.abs(m_z[:, :, 2])), np.max(np.abs(m_x[:, :, 0])))

# --- Linha 1: SAXIS = [0, 0, 1] ---
# --- Carga ---
im00 = axes[0, 0].imshow(Q_z, cmap="Blues", vmin=0, vmax=vmax_q) #--> Q_z recebe Q_final da função resolver_spe
axes[0, 0].set_title(                                 # Q_z já é a SOMA de todos os estados ocupados (n=0,1,2,3)
   #f"Carga SPE+SOC ($SAXIS = [0,0,1]$)\n"
    f"Eixo $\\hat{{u}} = \\hat{{z}}$: carga SPE+SOC \n $\\sum Q = {Q_z.sum():.4f}$",
    fontsize=12,
)
plt.colorbar(im00, ax=axes[0, 0], fraction=0.046, pad=0.04)

# --- Magnetização --- usa o índice 2 --- está mostrando exclusivamente a componente z local e global
im01 = axes[0, 1].imshow(m_z[:, :, 2], cmap="RdBu_r", vmin=-vmax_m, vmax=vmax_m) #--> m_z recebe m_vec da função resolver_spe
axes[0, 1].set_title(                                               # m_z já é a SOMA de todos os estados ocupados (n=0,1,2,3)
   #f"Magnetização $m_z$ ($SAXIS = [0,0,1]$) \n ($M_z = {m_z[:,:,2].sum():+.4f}$)",
   #f"Magnetização $m_z$ ($SAXIS = [0,0,1]$)\nComponente $M_z = {m_z[:,:,2].sum():+.4f}$",
   f"Eixo $\\hat{{u}} = \\hat{{z}}$: magnetização $m_z(i,j)$ \n e componente $M_z = {m_z[:,:,2].sum():+.4f}$",
    fontsize=12,
)
plt.colorbar(im01, ax=axes[0, 1], fraction=0.046, pad=0.04)


# --- Linha 2: SAXIS = [1, 0, 0] ---
# --- Carga ---
im10 = axes[1, 0].imshow(Q_x, cmap="Blues", vmin=0, vmax=vmax_q) #--> Q_x recebe Q_final da função resolver_spe
axes[1, 0].set_title(                                # Q_x já é a SOMA de todos os estados ocupados (n=0,1,2,3)
   #f"Carga SPE+SOC ($SAXIS = [1,0,0]$) \n ($\\sum Q = {Q_x.sum():.4f}$ | $E_x = {E_x:+.4f}$)",
    f"Eixo $\\hat{{u}} = \\hat{{x}}$: carga SPE+SOC \n $\\sum Q = {Q_x.sum():.4f}$",
    fontsize=12,
)
plt.colorbar(im10, ax=axes[1, 0], fraction=0.046, pad=0.04)


# --- Magnetização --- usa o índice 0 --- está mostrando exclusivamente a componente x local e global
im11 = axes[1, 1].imshow(m_x[:, :, 0], cmap="RdBu_r", vmin=-vmax_m, vmax=vmax_m) #--> m_x recebe m_vec da função resolver_spe
axes[1, 1].set_title(                                              # m_x já é a SOMA de todos os estados ocupados (n=0,1,2,3)
   #f"Magnetização $m_x$ ($SAXIS = [1,0,0]$) \n ($M_x = {m_x[:,:,0].sum():+.4f}$ | MAE = {MAE:+.5f})",
   #f"Magnetização $m_x$ ($SAXIS = [1,0,0]$) \nComponente $M_x = {m_x[:,:,0].sum():+.4f}$",
   f"Eixo $\\hat{{u}} = \\hat{{x}}$: magnetização $m_x$(i,j) \n e componente $M_x = {m_x[:,:,0].sum():+.4f}$",
    fontsize=12,
)
plt.colorbar(im11, ax=axes[1, 1], fraction=0.046, pad=0.04)

# Preenche os valores numéricos em cada célula
for row, (q_mat, m_mat) in enumerate([(Q_z, m_z[:, :, 2]), (Q_x, m_x[:, :, 0])]):
    for i in range(N):
        for j in range(N):
            cor_q = "white" if q_mat[i, j] > 0.6 * vmax_q else "black"
            axes[row, 0].text(j, i, f"{q_mat[i, j]:.3f}", ha="center", va="center", color=cor_q, fontsize=8.5)
            
            cor_m = "white" if abs(m_mat[i, j]) > 0.55 * vmax_m else "black"
            axes[row, 1].text(j, i, f"{m_mat[i, j]:+.3f}", ha="center", va="center", color=cor_m, fontsize=8.5)

for ax in axes.flat:
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Coluna $j$")
    ax.set_ylabel("Linha $i$")

fig1.tight_layout()
fig1.savefig("fig_quadro_2x2_carga_mag.png", dpi=300, bbox_inches="tight", pad_inches=0.15)


# =====================================================================
# 8. Figura 2: DOS projetada por spin (SAXIS = [0,0,1] vs [1,0,0])
# =====================================================================
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

for ax, (titulo, d_tot, d_up, d_dn, ef) in zip(
    axes2,
    [
        ("DOS + SOC ($SAXIS = [0,0,1]$)", dos_tot_z, dos_up_z, dos_dn_z, E_F_z),
        ("DOS + SOC ($SAXIS = [1,0,0]$)", dos_tot_x, dos_up_x, dos_dn_x, E_F_x),
    ],
):
    ax.plot(E_grid, d_tot, color="black", lw=1.2, alpha=0.6, label="DOS total")
    ax.fill_between(E_grid, 0, d_up, color="tab:blue", alpha=0.45, label=r"Spin $\uparrow$ ($w^\uparrow$)")
    ax.fill_between(E_grid, 0, -d_dn, color="tab:orange", alpha=0.45, label=r"Spin $\downarrow$ ($w^\downarrow$)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(ef, color="red", ls="--", lw=1.1, label=f"$E_F = {ef:+.3f}$")
    ax.set_title(titulo, fontsize=12)
    ax.set_xlabel("Energia (u.a.)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)

axes2[0].set_ylabel("DOS (estados / u.a.)")
fig2.tight_layout()
fig2.savefig("fig_dos_soc_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)



# =====================================================================
# 9. Figura 3: Diferença de Densidade Delta Q = Q_x - Q_z (efeito do SAXIS)
# =====================================================================
delta_Q_soc = Q_x - Q_z
vmax_dq = np.max(np.abs(delta_Q_soc))

fig3, ax3 = plt.subplots(figsize=(6.2, 5.2))
im3 = ax3.imshow(delta_Q_soc, cmap="RdBu_r", vmin=-vmax_dq, vmax=vmax_dq)
ax3.set_title(
    f"Diferença de Densidade $\\Delta Q = Q_x - Q_z$\n"
    f"($\\sum \\Delta Q = {delta_Q_soc.sum():+.2e}$ | "
    f"$\\max|\\Delta Q| = {vmax_dq:.4f}$)",
    fontsize=12,
)
plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

for i in range(N):
    for j in range(N):
        val = delta_Q_soc[i, j]
        cor = "white" if abs(val) > 0.55 * vmax_dq else "black"
        ax3.text(
            j,
            i,
            f"{val:+.4f}",
            ha="center",
            va="center",
            color=cor,
            fontsize=8.5,
        )

ax3.set_xticks(range(N))
ax3.set_yticks(range(N))
ax3.set_xlabel("Coluna $j$")
ax3.set_ylabel("Linha $i$")

fig3.tight_layout()
fig3.savefig(
    "fig_deltaQ_soc_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15
)



# =====================================================================
# 10. Figura 4: Apenas a magnetização m_x (SAXIS = [1, 0, 0])
# =====================================================================
mx_grid = m_x[:, :, 0]
vmax_mx = np.max(np.abs(mx_grid))

fig4, ax4 = plt.subplots(figsize=(6.2, 5.2))
im4 = ax4.imshow(mx_grid, cmap="RdBu_r", vmin=-vmax_mx, vmax=vmax_mx)
ax4.set_title(
   #f"Magnetização $m_x$ ($SAXIS = [1,0,0]$)\n"
   #f"($M_x = {mx_grid.sum():+.4f}$)",
   f"Eixo $\\hat{{u}} = \\hat{{x}}$: magnetização $m_x$ \n e componente $M_x = {m_x[:,:,0].sum():+.4f}$",
    fontsize=12,
)
plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

for i in range(N):
    for j in range(N):
        val = mx_grid[i, j]
        cor = "white" if abs(val) > 0.55 * vmax_mx else "black"
        ax4.text(
            j,
            i,
            f"{val:+.3f}",
            ha="center",
            va="center",
            color=cor,
            fontsize=8.5,
        )

ax4.set_xticks(range(N))
ax4.set_yticks(range(N))
ax4.set_xlabel("Coluna $j$")
ax4.set_ylabel("Linha $i$")

fig4.tight_layout()
fig4.savefig("fig_tabuleiro_mx.png", dpi=300, bbox_inches="tight", pad_inches=0.15)



plt.show()
