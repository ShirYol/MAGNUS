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
# 1. Integración del pulso chirpeado a largo plazo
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

const Ω0 = 1
const β_chirp = 0.6
const γ_mod = 0.5

function A_rabi(t::Float64)
    return (Ω0 * exp(-(t - 2.0)^2)) * L1 +
           (γ_mod * sin(2.0 * t)) * L2 +
           (β_chirp * (t - 2.0)) * L3
end

# Se sugieren distintos h_step y nsteps_total para obtener diversas animaciones
# y observar la deriva de RK4
const h_step = 0.25
const nsteps_total = 250
const tspan = (0.0, nsteps_total * h_step)
const t_crit = 2.0 + (2.0 * sqrt(2.0)) / (β_chirp * h_step) # ≈ 20.86

println("Calculando trayectorias del pulso chirpeado (h = $h_step)...")
res_rk4  = integrate_rk4(A_rabi, tspan, nsteps_total)
res_m4   = integrate_magnus4(G, A_rabi, tspan, nsteps_total)
res_m6   = integrate_magnus6(G, A_rabi, tspan, nsteps_total)
res_diff = integrate_spectral_diff(ctx, A_rabi, tspan, nsteps_total; N = 8)
res_int  = integrate_spectral_int(ctx, A_rabi, tspan, nsteps_total; N = 4)

# Rango fijo [-1.2, 1.2] y recorte limpio antes de que RK4 salga del cubo
const lim3 = 1.2
k_out = findfirst(k -> res_rk4.t[k] > t_crit && maximum(abs, res_rk4.Y[k][:, 1]) > lim3, eachindex(res_rk4.t))
nframes = isnothing(k_out) ? length(res_rk4.t) : max(1, k_out - 1)
ts = res_rk4.t[1:nframes]

to_pts(res)   = [Point3f(res.Y[k][1, 1], res.Y[k][2, 1], res.Y[k][3, 1]) for k in 1:nframes]
to_norms(res) = [norm(res.Y[k][:, 1]) for k in 1:nframes]

pts_rk4  = to_pts(res_rk4)
pts_m4   = to_pts(res_m4)
pts_m6   = to_pts(res_m6)
pts_diff = to_pts(res_diff)
pts_int  = to_pts(res_int)

n_rk4   = to_norms(res_rk4)
n_m4    = to_norms(res_m4)
n_m6    = to_norms(res_m6)
n_diff  = to_norms(res_diff)
n_int   = to_norms(res_int)
det_rk4 = [det(res_rk4.Y[k]) for k in 1:nframes]
ort_rk4 = [opnorm(res_rk4.Y[k]' * res_rk4.Y[k] - I) for k in 1:nframes]
ort_int = [opnorm(res_int.Y[k]' * res_int.Y[k] - I) for k in 1:nframes]

trail(pts, k::Int) = k <= 1 ? Point3f[pts[1], pts[1]] : pts[1:k]

# ------------------------------------------------------------------
# 2. Escena y grabación de la animación en CairoMakie
# ------------------------------------------------------------------
set_theme!(theme_latexfonts())

c_rk4  = :crimson
c_m4   = Makie.wong_colors()[1]
c_m6   = Makie.wong_colors()[2]
c_diff = Makie.wong_colors()[3]
c_int  = Makie.wong_colors()[4]

obs_tr_rk4  = Observable(trail(pts_rk4, 1))
obs_tr_m4   = Observable(trail(pts_m4, 1))
obs_tr_m6   = Observable(trail(pts_m6, 1))
obs_tr_diff = Observable(trail(pts_diff, 1))
obs_tr_int  = Observable(trail(pts_int, 1))

obs_hd_rk4  = Observable(Point3f[pts_rk4[1]])
obs_hd_m4   = Observable(Point3f[pts_m4[1]])
obs_hd_m6   = Observable(Point3f[pts_m6[1]])
obs_hd_diff = Observable(Point3f[pts_diff[1]])
obs_hd_int  = Observable(Point3f[pts_int[1]])

obs_title = Observable("Pulso chirpeado en S^2 | t = 0.00")
obs_stats = Observable("")

fig_anim = Figure(size = (1100, 760), fontsize = 14)

ax_a = Axis3(fig_anim[1, 1];
    title  = obs_title,
    xlabel = L"y_1",
    ylabel = L"y_2",
    zlabel = L"y_3",
    aspect = :data,
    azimuth = 0.78,
    elevation = 0.34,
    limits = ((-lim3, lim3), (-lim3, lim3), (-lim3, lim3))
)

# Esfera unitaria S^2, ecuador, origen y punto inicial (1,0,0)
u_sph = range(0, 2π; length = 40)
v_sph = range(0, π; length = 22)
xs = [cos(u) * sin(v) for u in u_sph, v in v_sph]
ys = [sin(u) * sin(v) for u in u_sph, v in v_sph]
zs = [cos(v)          for u in u_sph, v in v_sph]
wireframe!(ax_a, xs, ys, zs; color = (:gray55, 0.24), linewidth = 0.7)

eq = [Point3f(cos(u), sin(u), 0.0) for u in range(0, 2π; length = 100)]
lines!(ax_a, eq; color = (:gray40, 0.45), linewidth = 1.0, linestyle = :dot)
scatter!(ax_a, [Point3f(0, 0, 0)]; color = :gray25, marker = :xcross, markersize = 11)
scatter!(ax_a, [Point3f(1, 0, 0)]; color = :black, markersize = 11)

al_m4   = lines!(ax_a, obs_tr_m4;   color = (c_m4, 0.75),   linewidth = 1.6)
al_m6   = lines!(ax_a, obs_tr_m6;   color = (c_m6, 0.85),   linewidth = 2.0)
al_diff = lines!(ax_a, obs_tr_diff; color = (c_diff, 0.85), linewidth = 1.8, linestyle = :dash)
al_int  = lines!(ax_a, obs_tr_int;  color = (c_int, 0.90),  linewidth = 1.8, linestyle = :dot)
al_rk4  = lines!(ax_a, obs_tr_rk4;  color = c_rk4,          linewidth = 2.5)

scatter!(ax_a, obs_hd_m4;   color = c_m4,   marker = :circle,    markersize = 11, strokecolor = :black, strokewidth = 1)
scatter!(ax_a, obs_hd_m6;   color = c_m6,   marker = :rect,      markersize = 11, strokecolor = :black, strokewidth = 1)
scatter!(ax_a, obs_hd_diff; color = c_diff, marker = :diamond,   markersize = 11, strokecolor = :black, strokewidth = 1)
scatter!(ax_a, obs_hd_int;  color = c_int,  marker = :utriangle, markersize = 12, strokecolor = :black, strokewidth = 1)
scatter!(ax_a, obs_hd_rk4;  color = c_rk4,  marker = :star5,     markersize = 17, strokecolor = :black, strokewidth = 1)

side = fig_anim[1, 2] = GridLayout()
Legend(side[1, 1],
    [al_rk4, al_m4, al_m6, al_diff, al_int],
    ["RK4 clasico (estrella)", "Magnus 4 (circulo)", "Magnus 6 (cuadro)",
     "Col. Dif. (rombo)", "Col. Int. (triangulo)"];
    framevisible = true, labelsize = 12, tellheight = true
)
Label(side[2, 1], obs_stats;
      fontsize = 12, halign = :left, valign = :top, justification = :left,
      tellheight = false)

outfile = "animacion_chirpeado_so3.gif" # cambia a .mp4 si prefieres video
println("Grabando $outfile ($nframes cuadros, t ∈ [0, $(ts[end])])...")

record(fig_anim, outfile, 1:nframes; framerate = 16) do k
    obs_tr_rk4[]  = trail(pts_rk4, k)
    obs_tr_m4[]   = trail(pts_m4, k)
    obs_tr_m6[]   = trail(pts_m6, k)
    obs_tr_diff[] = trail(pts_diff, k)
    obs_tr_int[]  = trail(pts_int, k)

    obs_hd_rk4[]  = Point3f[pts_rk4[k]]
    obs_hd_m4[]   = Point3f[pts_m4[k]]
    obs_hd_m6[]   = Point3f[pts_m6[k]]
    obs_hd_diff[] = Point3f[pts_diff[k]]
    obs_hd_int[]  = Point3f[pts_int[k]]

    fase = ts[k] < t_crit ? "Disipacion (h|w| < 2*sqrt(2))" : "Inestabilidad (h|w| > 2*sqrt(2))"
    obs_title[] = @sprintf("Pulso chirpeado en S^2 | t = %5.2f  (paso %d/%d)", ts[k], k - 1, nframes - 1)
    obs_stats[] = @sprintf(
        "Regimen RK4 (t_crit=%.2f):\n%s\n\nRK4:\n  |y(t)|    = %.5f\n  det Y(t)  = %.3e\n  |Y'Y - I| = %.3e\n\nMetodos de Lie:\n  Magnus 4 |y| = %.6f\n  Magnus 6 |y| = %.6f\n  Col. Dif |y| = %.6f\n  Col. Int |y| = %.6f\n  |Y'Y - I|    = %.2e",
        t_crit, fase, n_rk4[k], det_rk4[k], ort_rk4[k],
        n_m4[k], n_m6[k], n_diff[k], n_int[k], ort_int[k]
    )

    ax_a.azimuth[] = 0.78 + 2.4 * (k - 1) / max(1, nframes - 1)
end

println("Animación guardada en: $outfile")