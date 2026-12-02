#!/usr/bin/env python3

import matplotlib.pyplot as plt
import numpy as np

# 1. Matriz de cargas Q (malha 5x5)
Q = np.array([
    [0.0, 0.00, 0.00, 0.00, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.50, 1.00, 0.50, 0.0],
    [0.0, 0.25, 0.50, 0.25, 0.0],
    [0.0, 0.00, 0.00, 0.00, 0.0],
])

N = Q.shape[0]
C_x = (3.0 / np.pi) ** (1.0 / 3.0)  # Constante de troca de Dirac (~0.9847)

# 2. Calcula o Potencial de Troca v_x (LDA não-polarizado, dx = dy = 1)
v_x = -C_x * (Q ** (1.0 / 3.0))

# 3. Densidade local de energia e_x(i, j) e Energia Total E_x
# Nota: e_x = -(3/4) * C_x * Q^(4/3) = (3/4) * Q * v_x
e_x_local = 0.75 * Q * v_x
E_x_total = np.sum(e_x_local)

# 4. Plota Q, v_x e e_x_local lado a lado
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Q, "Blues", "Carga ($Q$)"),
    (v_x, "Purples_r", "Potencial ($v_x$)"),
    (
        e_x_local,
        "BuPu_r",
        f"Densidade de energia ($e_x$)\nEnergia $E_x = {E_x_total:.4f}$",
    ),
]

for ax, (matriz, cmap, titulo) in zip(axes, dados):
  im = ax.imshow(matriz, cmap=cmap)
  ax.set_title(titulo, fontsize=14)
  plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

  # Escreve o valor numérico dentro de cada célula da grade
  # Como v_x e e_x são negativos, valores mais profundos ficam nas cores escuras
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
plt.savefig("fig_vx_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

