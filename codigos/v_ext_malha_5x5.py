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
v_ext = np.zeros_like(Q)

# Parâmetros do núcleo didático no centro (2, 2)
Z = 4.0          # Neutraliza a carga eletrônica total (sum(Q) = 4.0)
x_nuc, y_nuc = 2, 2
a_suav = 1.0     # Parâmetro de suavização (= espaçamento da grade)

# 2. Calcula o Potencial Externo v_ext (atrativo: negativo)
for i in range(N):
    for j in range(N):
        dist2 = (i - x_nuc) ** 2 + (j - y_nuc) ** 2
        v_ext[i, j] = -Z / np.sqrt(dist2 + a_suav ** 2)

# 3. Densidade local de energia e_ext(i, j) e Energia Total E_ext
# Nota: não há fator 1/2 na interação elétron-núcleo
e_ext_local = Q * v_ext
E_ext_total = np.sum(e_ext_local)

# 4. Plota Q, v_ext e e_ext_local lado a lado
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Q, "Blues", "Carga ($Q$)", False),
    (v_ext, "YlOrRd_r", "Potencial Externo ($v_{\\mathrm{ext}}$)", True),
    (
        e_ext_local,
        "Greens_r",
        f"Densidade de energia ($e_{{\\mathrm{{ext}}}}$)\n"
        f"Energia $E_{{\\mathrm{{ext}}}} = {E_ext_total:.4f}$",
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
plt.savefig("fig_vext_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()
