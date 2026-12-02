#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# 1. Matriz de carga total Q (malha 5x5, Q_tot = 4.00)
Q = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q.shape[0]

# Decomposição colinear de spin: Q_up = 2.50 (62.5%) e Q_down = 1.50 (37.5%)
Q_up = (2.5 / 4.0) * Q
Q_down = (1.5 / 4.0) * Q

# 2. Constante de troca de Dirac polarizada por spin: (6 / pi)^(1/3)
# Nota: quando Q_up = Q_down = Q/2, recupera-se -(3/pi)^(1/3) * Q^(1/3)
C_x_spin = (6.0 / np.pi) ** (1.0 / 3.0)  # ~ 1.2407 u.a.

# Potenciais de troca locais dependentes de spin
v_x_up = -C_x_spin * (Q_up ** (1.0 / 3.0))
v_x_down = -C_x_spin * (Q_down ** (1.0 / 3.0))

# 3. Densidades locais de energia de troca e Energias Totais por canal
e_x_up = 0.75 * Q_up * v_x_up
e_x_down = 0.75 * Q_down * v_x_down

E_x_up = np.sum(e_x_up)
E_x_down = np.sum(e_x_down)
E_x_total = E_x_up + E_x_down

# 4. Plota os 3 painéis para Spin Up (tons de azul) e Spin Down (tons de laranja)
fig, axes = plt.subplots(2, 3, figsize=(15, 9.0))

linhas = [
    (
        r"\uparrow",
        Q_up,
        v_x_up,
        e_x_up,
        2.50,
        E_x_up,
        ("Blues", "PuBu_r", "GnBu_r"),
    ),
    (
        r"\downarrow",
        Q_down,
        v_x_down,
        e_x_down,
        1.50,
        E_x_down,
        ("Oranges", "Oranges_r", "YlOrBr_r"),
    ),
]

# Limites compartilhados por coluna para comparação visual direta entre spins
limites_colunas = [
    (0.0, Q_up.max()),
    (v_x_up.min(), 0.0),
    (e_x_up.min(), 0.0),
]

for row_idx, (
    spin_lbl,
    q_mat,
    vx_mat,
    ex_mat,
    q_tot_s,
    ex_tot_s,
    cmaps,
) in enumerate(linhas):
  dados_linha = [
      (q_mat, cmaps[0], f"Carga ($Q^{{{spin_lbl}}}$) | Total = {q_tot_s:.2f}"),
      (vx_mat, cmaps[1], f"Potencial ($v_x^{{{spin_lbl}}}$)"),
      (
          ex_mat,
          cmaps[2],
          f"Densidade ($e_x^{{{spin_lbl}}}$) | $E_x^{{{spin_lbl}}} ="
          f" {ex_tot_s:.4f}$",
      ),
  ]

  for col_idx, (matriz, cmap, titulo) in enumerate(dados_linha):
    ax = axes[row_idx, col_idx]
    vmin, vmax = limites_colunas[col_idx]

    im = ax.imshow(matriz, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(titulo, fontsize=13)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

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

#fig.suptitle(
#    f"Magnetismo Colinear ($Q_{{\\mathrm{{tot}}}} = 4.00$): "
#    f"$E_x^{{\\mathrm{{total}}}} = E_x^\\uparrow + E_x^\\downarrow = "
#    f"{E_x_up:.4f} + ({E_x_down:.4f}) = {E_x_total:.4f}$ u.a.",
#    fontsize=14,
#    y=1.01,
#)

plt.tight_layout()
plt.savefig(
    "fig_mag_colinear_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15
)
plt.show()

