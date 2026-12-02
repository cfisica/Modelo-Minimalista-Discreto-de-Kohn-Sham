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
v_c = np.zeros_like(Q)
e_c_local = np.zeros_like(Q)

# Parâmetros da parametrização de correlação de Wigner (em Hartree)
a_wigner = 0.44
b_wigner = 7.80

# 2. Calcula o Potencial de Correlação v_c e a Densidade de Energia e_c
# Onde Q == 0, rs -> infinito e tanto v_c quanto e_c são nulos
mask = Q > 0.0
r_s = (3.0 / (4.0 * np.pi * Q[mask])) ** (1.0 / 3.0)

# Energia de correlação por partícula: eps_c = -0.44 / (r_s + 7.8)
eps_c = -a_wigner / (r_s + b_wigner)

# Potencial de correlação: v_c = d(Q * eps_c)/dQ = eps_c - (r_s / 3) * deps_c/dr_s
v_c[mask] = eps_c - (a_wigner * r_s) / (3.0 * (r_s + b_wigner) ** 2)

# 3. Densidade local de energia e_c(i, j) = Q * eps_c e Energia Total E_c
e_c_local[mask] = Q[mask] * eps_c
E_c_total = np.sum(e_c_local)

# 4. Plota Q, v_c e e_c_local lado a lado
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Q, "Blues", "Carga ($Q$)", False),
    (v_c, "PuRd_r", "Potencial de Correlação ($v_c$)", True),
    (
        e_c_local,
        "GnBu_r",
        f"Densidade de energia ($e_c$)\n"
        f"Energia $E_c = {E_c_total:.4f}$",
        True,
    ),
]

for ax, (matriz, cmap, titulo, negativo) in zip(axes, dados):
    im = ax.imshow(matriz, cmap=cmap)
    ax.set_title(titulo, fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Ajusta o contraste do texto para valores positivos ou negativos
    if negativo:
        limite_cor = matriz.min() * 0.6
    else:
        limite_cor = matriz.max() * 0.6

    for i in range(N):
        for j in range(N):
            if negativo:
                cor_texto = "white" if matriz[i, j] < limite_cor else "black"
            else:
                cor_texto = "white" if matriz[i, j] > limite_cor else "black"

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
plt.savefig("fig_vc_wigner_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

