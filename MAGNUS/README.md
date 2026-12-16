# Colocación Espectral y Expansión de Magnus en Álgebras de Lie

Implementación en Julia y estudio comparativo de integradores geométricos para ecuaciones diferenciales matriciales lineales no autónomas sobre grupos de Lie matriciales:

$$Y'(t) = A(t)\,Y(t), \qquad Y(0) = I, \qquad A(t) \in \mathfrak{g}.$$

Mediante la parametrización exponencial $Y(t) = \exp(\Omega(t))\,Y_n$ en el álgebra de Lie $\mathfrak{g}$, la evolución numérica preserva la estructura del grupo ($\mathrm{SO}(3)$, $\mathrm{SL}(2,\mathbb{R})$) a precisión de máquina sin proyecciones externas.

## Métodos implementados (`src/`)

- **Magnus 4 (`Magnus4Integrator.jl`):** integrador explícito de orden 4 basado en cuadratura de Gauss–Legendre de 2 nodos.
- **Magnus 6 (`Magnus6Integrator.jl`):** integrador explícito de orden 6 basado en cuadratura de Gauss–Legendre de 3 nodos y conmutadores anidados.
- **Colocación Espectral Diferencial (`SpectralCollocationDiff.jl`):** discretización en nodos de Chebyshev–Gauss–Lobatto resolviendo $\Omega' = \operatorname{dexp}_{\Omega}^{-1}(A)$.
- **Colocación Espectral Integral (`SpectralCollocationInt.jl`):** formulación integral sobre nodos de Gauss–Legendre con superconvergencia de orden $2N$ en el extremo del paso.
- **RK4 clásico (`ClassicRK4Integrator.jl`):** referencia no geométrica para cuantificar deriva de ortogonalidad y colapso de determinante.
- **Núcleo algebraico (`LieAlgebraCore.jl`):** constantes de estructura, operador adjunto $\operatorname{ad}_\Omega$ y evaluación de $\operatorname{dexp}_\Omega^{-1}$ con serie de Bernoulli y escalado.

## Experimento principal: pulso gaussiano chirpeado en $\mathrm{SO}(3)$

$$A(t) = 1.5\,e^{-(t-2)^2}L_1 + 0.5\sin(2t)\,L_2 + 0.6(t-2)\,L_3 \in \mathfrak{so}(3)$$

### Resumen del benchmark ($t \in [0, 4]$)

| Método | Tolerancia $\le 10^{-6}$ (tiempo / evals) | Tolerancia $\le 10^{-9}$ (tiempo / evals) | Tolerancia $\le 10^{-12}$ (tiempo / evals) | Error ortogonalidad $\|Y^\top Y - I_3\|_2$ |
| :--- | :---: | :---: | :---: | :---: |
| **RK4 clásico** | 0.226 ms (512) | 0.849 ms (2048) | No alcanzada | $2.64 \times 10^{-13}$ – $7.26 \times 10^{-3}$ |
| **Magnus 4** | 0.143 ms (256) | 1.219 ms (1024) | No alcanzada | $\sim 10^{-15}$ |
| **Magnus 6** | **0.104 ms** (48) | **0.243 ms** (192) | No alcanzada* | $\sim 10^{-15}$ |
| **Col. Diferencial** | 4.724 ms (32) | 9.591 ms (48) | 10.985 ms (64) | $\sim 10^{-16}$ |
| **Col. Integral** | 2.469 ms (**20**) | 4.377 ms (**32**) | **7.180 ms (40)** | $\sim 10^{-16}$ |

*\*Con 128 pasos (384 evals), Magnus 6 alcanza $1.08\times 10^{-12}$ en 0.528 ms.*

### Visualizaciones

| Precisión y convergencia | Preservación geométrica en $\mathrm{SO}(3)$ |
| :---: | :---: |
| ![Convergencia y eficiencia](figures/chirpeado_convergencia_eficiencia.png) | ![Propiedades geométricas](figures/chirpeado_propiedades_geometricas.png) |

| Benchmark computacional | Dinámica 3D sobre $S^2$ (pulso chirpeado) |
| :---: | :---: |
| ![Benchmark](figures/chirpeado_benchmark.png) | ![Animación chirpeado](figures/animacion_chirpeado_so3.gif) |

## Requisitos y ejecución

Requiere Julia $\ge 1.10$. Desde la raíz del repositorio:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'