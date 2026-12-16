using LinearAlgebra
using Printf
using LieGroups
using CairoMakie

if !isdefined(Main, :LieAlgebraCore)
    include("src/LieAlgebraCore.jl")
    include("src/SpectralCollocationDiff.jl")
    include("src/SpectralCollocationInt.jl")
    include("src/Magnus4Integrator.jl")
    include("src/Magnus6Integrator.jl")
end
if !isdefined(Main, :ClassicRK4Integrator)
    include("src/ClassicRK4Integrator.jl")
end

using .LieAlgebraCore
using .SpectralCollocationDiff
using .SpectralCollocationInt
using .Magnus4Integrator
using .Magnus6Integrator
using .ClassicRK4Integrator

# ------------------------------------------------------------------
# 1. Problema: pulso gaussiano chirpeado en SO(3)
# ------------------------------------------------------------------
G = SpecialOrthogonalGroup(3)
ctx = LieAlgebraContext(G)

const L1 = [ 0.0  0.0  0.0;
             0.0  0.0 -1.0;
             0.0  1.0  0.0]

const L2 = [ 0.0  0.0  1.0;
             0.0  0.0  0.0;
            -1.0  0.0  0.0]

const L3 = [ 0.0 -1.0  0.0;
             1.0  0.0  0.0;
             0.0  0.0  0.0]

const Ω0 = 1.5
const β_chirp = 0.6
const γ_mod = 0.5

function A_rabi(t::Float64)
    return (Ω0 * exp(-(t - 2.0)^2)) * L1 +
           (γ_mod * sin(2.0 * t)) * L2 +
           (β_chirp * (t - 2.0)) * L3
end

err_floor(x) = max(x, 1e-16)
ort_err(M)   = err_floor(opnorm(M' * M - I))

# ------------------------------------------------------------------
# 2. Régimen corto t ∈ [0, 4]: ortogonalidad en el tiempo y vs. paso h
# ------------------------------------------------------------------
const tspan_short = (0.0, 4.0)

res_rk4_16 = integrate_rk4(A_rabi, tspan_short, 16)
res_m4_16  = integrate_magnus4(G, A_rabi, tspan_short, 16)
res_m6_16  = integrate_magnus6(G, A_rabi, tspan_short, 16)
res_diff_4 = integrate_spectral_diff(ctx, A_rabi, tspan_short, 4; N = 12)
res_int_4  = integrate_spectral_int(ctx, A_rabi, tspan_short, 4; N = 6)

println("=== 1. Invariantes de SO(3) en t = 4.0 ===")
for (name, res) in [
    ("RK4 clasico      (16 pasos, h=0.25)", res_rk4_16),
    ("Magnus 4         (16 pasos, h=0.25)", res_m4_16),
    ("Magnus 6         (16 pasos, h=0.25)", res_m6_16),
    ("Col. Diferencial (4 pasos,  N=12)  ", res_diff_4),
    ("Col. Integral    (4 pasos,  N=6)   ", res_int_4),
]
    @printf("%-36s | ‖YᵀY - I‖₂ = %.3e | |det Y - 1| = %.3e\n",
            name, opnorm(res.Y_end' * res.Y_end - I), abs(det(res.Y_end) - 1.0))
end

# Barrido en paso h (potencias de 2)
nsteps_h = [4, 8, 16, 32, 64]
hs = 4.0 ./ nsteps_h
ort_h_rk4  = [ort_err(integrate_rk4(A_rabi, tspan_short, m).Y_end) for m in nsteps_h]
ort_h_m4   = [ort_err(integrate_magnus4(G, A_rabi, tspan_short, m).Y_end) for m in nsteps_h]
ort_h_m6   = [ort_err(integrate_magnus6(G, A_rabi, tspan_short, m).Y_end) for m in nsteps_h]
ort_h_diff = [ort_err(integrate_spectral_diff(ctx, A_rabi, tspan_short, m; N = 6).Y_end) for m in nsteps_h]
ort_h_int  = [ort_err(integrate_spectral_int(ctx, A_rabi, tspan_short, m; N = 3).Y_end) for m in nsteps_h]

# ------------------------------------------------------------------
# 3. Horizonte largo 
# ------------------------------------------------------------------
const h_long = 0.25
const nsteps_long = 108
const tspan_long = (0.0, nsteps_long * h_long)
const t_crit = 2.0 + (2.0 * sqrt(2.0)) / (β_chirp * h_long) # ≈ 20.86

println("\n=== 2. Horizonte largo t ∈ [0, 27] con h = 0.25 ===")
rk4_long  = integrate_rk4(A_rabi, tspan_long, nsteps_long)
m4_long   = integrate_magnus4(G, A_rabi, tspan_long, nsteps_long)
m6_long   = integrate_magnus6(G, A_rabi, tspan_long, nsteps_long)
diff_long = integrate_spectral_diff(ctx, A_rabi, tspan_long, nsteps_long; N = 8)
int_long  = integrate_spectral_int(ctx, A_rabi, tspan_long, nsteps_long; N = 4)

norm_rk4 = [err_floor(norm(M[:, 1])) for M in rk4_long.Y]
det_rk4  = [err_floor(abs(det(M)))   for M in rk4_long.Y]
norm_m4  = [norm(M[:, 1]) for M in m4_long.Y]
norm_int = [norm(M[:, 1]) for M in int_long.Y]

@printf("Frontera de estabilidad RK4 (h‖ω‖ = 2√2): t ≈ %.2f\n", t_crit)
@printf("RK4: mínimo ‖y(t)‖₂ = %.4e | mínimo |det Y| = %.3e | ‖y(27)‖₂ = %.3e\n",
        minimum(norm_rk4), minimum(det_rk4), norm_rk4[end])
@printf("M6 : máx |‖y‖₂ - 1| = %.2e | máx |det Y - 1| = %.2e\n",
        maximum(abs(norm(M[:, 1]) - 1.0) for M in m6_long.Y),
        maximum(abs(det(M) - 1.0) for M in m6_long.Y))

# Recorte limpio para la esfera 3D fija en [-1.2, 1.2]
k_out = findfirst(k -> rk4_long.t[k] > t_crit && maximum(abs, rk4_long.Y[k][:, 1]) > 1.2, eachindex(rk4_long.t))
nframes_3d = isnothing(k_out) ? length(rk4_long.t) : max(1, k_out - 1)

to_pts3d(res) = [Point3f(res.Y[k][1, 1], res.Y[k][2, 1], res.Y[k][3, 1]) for k in 1:nframes_3d]
pts_rk4  = to_pts3d(rk4_long)
pts_m4   = to_pts3d(m4_long)
pts_m6   = to_pts3d(m6_long)
pts_diff = to_pts3d(diff_long)
pts_int  = to_pts3d(int_long)

# ------------------------------------------------------------------
# 4. Figura 3: 4 paneles de propiedades geométricas
# ------------------------------------------------------------------
set_theme!(theme_latexfonts())
fig3 = Figure(size = (1280, 920), fontsize = 14)

c_rk4  = :crimson
c_m4   = Makie.wong_colors()[1]
c_m6   = Makie.wong_colors()[2]
c_diff = Makie.wong_colors()[3]
c_int  = Makie.wong_colors()[4]

# --- Panel (1,1): Preservación de ortogonalidad en [0, 4] ---
ax1 = Axis(fig3[1, 1];
    title  = L"(a) Preservación de ortogonalidad en $\mathrm{SO}(3)$ ($t \in [0, 4]$)",
    xlabel = L"t",
    ylabel = L"\|Y(t)^\top Y(t) - I_3\|_2",
    yscale = log10,
    limits = ((0.0, 4.0), (1e-16, 1e-1))
)
scatterlines!(ax1, res_rk4_16.t, [ort_err(M) for M in res_rk4_16.Y]; color = c_rk4,  linewidth = 2.4, markersize = 6, label = "RK4 clasico (16 pasos)")
scatterlines!(ax1, res_m4_16.t,  [ort_err(M) for M in res_m4_16.Y];  color = c_m4,   linewidth = 1.8, markersize = 5, label = "Magnus 4 (16 pasos)")
scatterlines!(ax1, res_m6_16.t,  [ort_err(M) for M in res_m6_16.Y];  color = c_m6,   linewidth = 1.8, markersize = 5, marker = :rect, label = "Magnus 6 (16 pasos)")
scatterlines!(ax1, res_diff_4.t, [ort_err(M) for M in res_diff_4.Y]; color = c_diff, linewidth = 1.8, markersize = 7, marker = :diamond, label = "Col. Dif. (4 pasos, N=12)")
scatterlines!(ax1, res_int_4.t,  [ort_err(M) for M in res_int_4.Y];  color = c_int,  linewidth = 1.8, linestyle = :dash, markersize = 7, marker = :utriangle, label = "Col. Int. (4 pasos, N=6)")
axislegend(ax1; position = :rc, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (1,2): Error de ortogonalidad vs. tamaño de paso h ---
ax2 = Axis(fig3[1, 2];
    title  = L"(b) Error de ortogonalidad en $t = 4$ vs. tamaño de paso $h$",
    xlabel = L"Tamaño de paso $h$",
    ylabel = L"\|Y(4)^\top Y(4) - I_3\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e0))
)
scatterlines!(ax2, hs, ort_h_rk4;  color = c_rk4,  linewidth = 2.4, markersize = 8, label = "RK4 clasico (abandona SO(3))")
scatterlines!(ax2, hs, ort_h_m4;   color = c_m4,   linewidth = 1.9, markersize = 7, label = "Magnus 4")
scatterlines!(ax2, hs, ort_h_m6;   color = c_m6,   linewidth = 1.9, markersize = 7, marker = :rect, label = "Magnus 6")
scatterlines!(ax2, hs, ort_h_diff; color = c_diff, linewidth = 1.9, markersize = 7, marker = :diamond, label = "Col. Dif. (N=6)")
scatterlines!(ax2, hs, ort_h_int;  color = c_int,  linewidth = 1.9, linestyle = :dash, markersize = 7, marker = :utriangle, label = "Col. Int. (N=3)")
axislegend(ax2; position = :rc, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (2,1): Colapso y explosión de norma y determinante a largo plazo ---
ax3 = Axis(fig3[2, 1];
    title  = L"(c) Norma y determinante a largo plazo ($t \in [0, 27],\, h=0.25$)",
    xlabel = L"t",
    ylabel = L"\|\mathbf{y}(t)\|_2,\; |\det Y(t)|",
    yscale = log10,
    limits = ((0.0, 27.0), nothing)
)
lines!(ax3, rk4_long.t, norm_rk4; color = c_rk4, linewidth = 2.4, label = L"RK4: $\|\mathbf{y}(t)\|_2$")
lines!(ax3, rk4_long.t, det_rk4;  color = :darkorange, linewidth = 2.0, linestyle = :dash, label = L"RK4: $|\det Y(t)|$")
lines!(ax3, m4_long.t,  norm_m4;  color = c_m4, linewidth = 2.4, label = L"Magnus 4: $\|\mathbf{y}(t)\|_2 = 1$")
scatter!(ax3, int_long.t[1:3:end], norm_int[1:3:end]; color = c_int, marker = :utriangle, markersize = 6, label = L"Col. Int.: $\|\mathbf{y}(t)\|_2 = 1$")
vlines!(ax3, [t_crit]; color = :gray25, linestyle = :dot, linewidth = 1.6)
text!(ax3, t_crit - 0.5, 4.0; text = L"h\|\omega\| = 2\sqrt{2}",
      align = (:right, :bottom), fontsize = 12, color = :gray20)
axislegend(ax3; position = :lb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (2,2): Esfera 3D estática S^2 fija en [-1.2, 1.2] ---
lim3 = 1.2
ax4 = Axis3(fig3[2, 2];
    title  = @sprintf("(d) Geometría en S^2: y(t)=Y(t)e1 (t in [0, %.2f], h=0.25)", rk4_long.t[nframes_3d]),
    xlabel = L"y_1",
    ylabel = L"y_2",
    zlabel = L"y_3",
    aspect = :data,
    azimuth = 0.78,
    elevation = 0.34,
    limits = ((-lim3, lim3), (-lim3, lim3), (-lim3, lim3))
)

u_sph = range(0, 2π; length = 36)
v_sph = range(0, π; length = 20)
xs = [cos(u) * sin(v) for u in u_sph, v in v_sph]
ys = [sin(u) * sin(v) for u in u_sph, v in v_sph]
zs = [cos(v)          for u in u_sph, v in v_sph]
wireframe!(ax4, xs, ys, zs; color = (:gray55, 0.24), linewidth = 0.7)

eq = [Point3f(cos(u), sin(u), 0.0) for u in range(0, 2π; length = 100)]
lines!(ax4, eq; color = (:gray40, 0.45), linewidth = 1.0, linestyle = :dot)
scatter!(ax4, [Point3f(0, 0, 0)]; color = :gray25, marker = :xcross, markersize = 10)
scatter!(ax4, [Point3f(1, 0, 0)]; color = :black, markersize = 10)

lines!(ax4, pts_m4;   color = (c_m4, 0.70),   linewidth = 1.5)
lines!(ax4, pts_m6;   color = (c_m6, 0.80),   linewidth = 1.8)
lines!(ax4, pts_diff; color = (c_diff, 0.85), linewidth = 1.7, linestyle = :dash)
lines!(ax4, pts_int;  color = (c_int, 0.90),  linewidth = 1.7, linestyle = :dot)
lines!(ax4, pts_rk4;  color = c_rk4,          linewidth = 2.4)

scatter!(ax4, [pts_m6[end]];  color = c_m6,  marker = :rect,      markersize = 10, strokecolor = :black, strokewidth = 0.8)
scatter!(ax4, [pts_int[end]]; color = c_int, marker = :utriangle, markersize = 11, strokecolor = :black, strokewidth = 0.8)
scatter!(ax4, [pts_rk4[end]]; color = c_rk4, marker = :star5,     markersize = 15, strokecolor = :black, strokewidth = 0.9)

Label(fig3[0, 1:2], L"Pulso chirpeado en $\mathrm{SO}(3)$: preservación geométrica de Lie vs. fallo de RK4 clásico";
      fontsize = 18, font = :bold)

save("chirpeado_propiedades_geometricas.png", fig3; px_per_unit = 2)
println("\nFigura 3 guardada: chirpeado_propiedades_geometricas.png")