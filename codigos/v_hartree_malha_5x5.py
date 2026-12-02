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
v_H = np.zeros_like(Q)

# 2. Calcula o Potencial de Hartree v_H
for i in range(N):
  for j in range(N):
    potencial = 0.0
    for x in range(N):
      for y in range(N):
        if i != x or j != y:
          dist = np.sqrt((i - x) ** 2 + (j - y) ** 2)
          potencial += Q[x, y] / dist
    v_H[i, j] = potencial

# 3. Densidade local de energia e_H(i, j) e Energia Total E_H
e_H_local = 0.5 * Q * v_H
E_H_total = np.sum(e_H_local)

# 4. Plota Q, v_H e e_H_local lado a lado
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

dados = [
    (Q, "Blues", "Carga ($Q$)"),
    (v_H, "YlOrRd", "Potencial ($v_H$)"),
    (
        e_H_local,
        "Greens",
        f"Densidade de energia ($e_H$)\nEnergia $E_H = {E_H_total:.4f}$",
    ),
]

for ax, (matriz, cmap, titulo) in zip(axes, dados):
  im = ax.imshow(matriz, cmap=cmap)
  ax.set_title(titulo, fontsize=14)
  plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

  # Escreve o valor numérico dentro de cada célula da grade
  limite_cor = matriz.max() * 0.6
  for i in range(N):
    for j in range(N):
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
plt.savefig("fig_vH_5x5.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.show()

