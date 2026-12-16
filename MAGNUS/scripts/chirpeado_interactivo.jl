using LinearAlgebra
using Printf
using LieGroups
using GLMakie

GLMakie.activate!(title = "Pulso chirpeado en SO(3) - Interactivo")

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
# 1. Pulso gaussiano chirpeado a largo plazo (h = 0.25 exacto en binario)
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

const h_step = 0.025
const nsteps_total = 1000            # t ∈ [0, 25.0]
const tspan = (0.0, nsteps_total * h_step)
const t_crit = 2.0 + (2.0 * sqrt(2.0)) / (β_chirp * h_step) 

println("Integrando pulso chirpeado en t ∈ [0, $(tspan[2])] con h = $h_step...")
res_rk4  = integrate_rk4(A_rabi, tspan, nsteps_total)
res_m4   = integrate_magnus4(G, A_rabi, tspan, nsteps_total)
res_m6   = integrate_magnus6(G, A_rabi, tspan, nsteps_total)
res_diff = integrate_spectral_diff(ctx, A_rabi, tspan, nsteps_total; N = 8)
res_int  = integrate_spectral_int(ctx, A_rabi, tspan, nsteps_total; N = 4)

k_over = findfirst(k -> res_rk4.t[k] > t_crit && norm(res_rk4.Y[k][:, 1]) > 2.4, eachindex(res_rk4.t))
nframes = if isnothing(k_over)
    length(res_rk4.t)
elseif k_over > 1 && norm(res_rk4.Y[k_over - 1][:, 1]) > 1.45
    k_over - 1
else
    k_over
end

ts = res_rk4.t[1:nframes]

# Guardamos trayectorias tanto para Y(t)e_1 (col=1) como para Y(t)e_3 (col=3)
make_pts_map(res) = Dict(
    1 => [Point3f(res.Y[k][1, 1], res.Y[k][2, 1], res.Y[k][3, 1]) for k in 1:nframes],
    3 => [Point3f(res.Y[k][1, 3], res.Y[k][2, 3], res.Y[k][3, 3]) for k in 1:nframes],
)
make_norm_map(res) = Dict(
    1 => [norm(res.Y[k][:, 1]) for k in 1:nframes],
    3 => [norm(res.Y[k][:, 3]) for k in 1:nframes],
)

pts_rk4  = make_pts_map(res_rk4)
pts_m4   = make_pts_map(res_m4)
pts_m6   = make_pts_map(res_m6)
pts_diff = make_pts_map(res_diff)
pts_int  = make_pts_map(res_int)

n_rk4   = make_norm_map(res_rk4)
n_m4    = make_norm_map(res_m4)
n_m6    = make_norm_map(res_m6)
n_diff  = make_norm_map(res_diff)
n_int   = make_norm_map(res_int)
det_rk4 = [det(res_rk4.Y[k]) for k in 1:nframes]

max_coord = max(
    maximum(maximum(abs, p) for p in pts_rk4[1]),
    maximum(maximum(abs, p) for p in pts_rk4[3])
)
lim3 = 1.2

trail(pts, k::Int) = k <= 1 ? Point3f[pts[1], pts[1]] : pts[1:k]

# ------------------------------------------------------------------
# 2. Ventana interactiva en GLMakie
# ------------------------------------------------------------------
fig = Figure(size = (1220, 840), fontsize = 14)

c_rk4  = :crimson
c_m4   = Makie.wong_colors()[1]
c_m6   = Makie.wong_colors()[2]
c_diff = Makie.wong_colors()[3]
c_int  = Makie.wong_colors()[4]

# Controles inferiores
ctrl = fig[2, 1:2] = GridLayout()
btn_play  = Button(ctrl[1, 1]; label = "Reproducir", width = 115)
btn_reset = Button(ctrl[1, 2]; label = "t = 0", width = 70)
btn_col   = Button(ctrl[1, 3]; label = "Vector: Y(t)e1", width = 135)
sl_k      = Slider(ctrl[1, 4]; range = 1:nframes, startvalue = nframes)

k_obs   = sl_k.value
col_obs = Observable(1) # 1 = Y(t)e_1, 3 = Y(t)e_3

lbl_t_obs = lift(k_obs) do k
    ki = Int(k)
    @sprintf("t = %5.2f  (%3d/%d)", ts[ki], ki - 1, nframes - 1)
end
Label(ctrl[1, 5], lbl_t_obs; width = 165, halign = :left)

# Panel derecho: interruptores y métricas en vivo
side = fig[1, 2] = GridLayout(valign = :top)
Label(side[1, 1:2], "Mostrar / ocultar curvas"; font = :bold, halign = :left)

methods_info = [
    ("RK4 clasico (estrella)", c_rk4),
    ("Magnus 4 (circulo)",     c_m4),
    ("Magnus 6 (cuadro)",      c_m6),
    ("Col. Dif. (rombo)",      c_diff),
    ("Col. Int. (triangulo)",  c_int),
    ("Malla esfera S^2",       :gray40),
]

toggles = Toggle[]
for (idx, (name, col)) in enumerate(methods_info)
    tog = Toggle(side[idx + 1, 1]; active = true)
    Label(side[idx + 1, 2], name; color = col, halign = :left, font = :bold)
    push!(toggles, tog)
end

stats_text = lift(k_obs, col_obs) do k, c
    ki = Int(k)
    fase = ts[ki] < t_crit ? "Disipacion (h|w| < 2*sqrt(2))" : "Inestabilidad (h|w| > 2*sqrt(2))"
    @sprintf(
        "\nRegimen RK4 (t_crit=%.2f):\n%s\n\nVector: Y(t)e%d\nRK4 |y(t)|:   %.5f\nRK4 det Y(t): %.3e\n\nMetodos de Lie |y(t)|:\nMagnus 4: %.6f\nMagnus 6: %.6f\nCol. Dif: %.6f\nCol. Int: %.6f\n\nControles 3D:\n- Arrastrar izq.: rotar\n- Rueda: zoom\n- Arrastrar der.: mover",
        t_crit, fase, c, n_rk4[c][ki], det_rk4[ki],
        n_m4[c][ki], n_m6[c][ki], n_diff[c][ki], n_int[c][ki]
    )
end
Label(side[length(methods_info) + 2, 1:2], stats_text;
      fontsize = 13, halign = :left, valign = :top, justification = :left)

# Escena 3D interactiva
title_obs = lift(k_obs, col_obs) do k, c
    @sprintf("Pulso chirpeado en S^2  |  Y(t)e%d  |  t = %5.2f  (h = 0.25)", c, ts[Int(k)])
end

ax = Axis3(fig[1, 1];
    title  = title_obs,
    xlabel = "y1",
    ylabel = "y2",
    zlabel = "y3",
    aspect = :data,
    perspectiveness = 0.4,
    azimuth = 0.78,
    elevation = 0.34,
    limits = ((-lim3, lim3), (-lim3, lim3), (-lim3, lim3))
)

# Esfera unitaria S^2, ecuador, origen y punto inicial dinámico
u_sph = range(0, 2π; length = 40)
v_sph = range(0, π; length = 22)
xs = [cos(u) * sin(v) for u in u_sph, v in v_sph]
ys = [sin(u) * sin(v) for u in u_sph, v in v_sph]
zs = [cos(v)          for u in u_sph, v in v_sph]

wireframe!(ax, xs, ys, zs; color = (:gray55, 0.25), linewidth = 0.7, visible = toggles[6].active)
eq = [Point3f(cos(u), sin(u), 0.0) for u in range(0, 2π; length = 100)]
lines!(ax, eq; color = (:gray40, 0.45), linewidth = 1.0, linestyle = :dot, visible = toggles[6].active)
scatter!(ax, [Point3f(0, 0, 0)]; color = :gray25, marker = :xcross, markersize = 12)

init_pt_obs = lift(col_obs) do c
    c == 1 ? Point3f[Point3f(1, 0, 0)] : Point3f[Point3f(0, 0, 1)]
end
scatter!(ax, init_pt_obs; color = :black, markersize = 12)

# Curvas y marcadores móviles
datasets = [
    (pts_rk4,  c_rk4,  2.5, :solid, :star5,     18, toggles[1].active),
    (pts_m4,   c_m4,   1.8, :solid, :circle,    11, toggles[2].active),
    (pts_m6,   c_m6,   2.0, :solid, :rect,      11, toggles[3].active),
    (pts_diff, c_diff, 1.9, :dash,  :diamond,   11, toggles[4].active),
    (pts_int,  c_int,  1.9, :dot,   :utriangle, 12, toggles[5].active),
]

for (pts_map, col, lw, ls, mk, msz, vis) in datasets
    tr_obs = lift((k, c) -> trail(pts_map[c], Int(k)), k_obs, col_obs)
    hd_obs = lift((k, c) -> Point3f[pts_map[c][Int(k)]], k_obs, col_obs)
    lines!(ax, tr_obs; color = col, linewidth = lw, linestyle = ls, visible = vis)
    scatter!(ax, hd_obs; color = col, marker = mk, markersize = msz,
             strokecolor = :black, strokewidth = 1.0, visible = vis)
end

# ------------------------------------------------------------------
# 3. Lógica interactiva
# ------------------------------------------------------------------
is_playing = Observable(false)

on(btn_play.clicks) do _
    is_playing[] = !is_playing[]
    btn_play.label[] = is_playing[] ? "Pausar" : "Reproducir"
    if is_playing[]
        if Int(k_obs[]) >= nframes
            set_close_to!(sl_k, 1)
        end
        @async while is_playing[] && events(fig.scene).window_open[]
            next_k = Int(k_obs[]) + 1
            if next_k > nframes
                is_playing[] = false
                btn_play.label[] = "Reproducir"
                break
            end
            set_close_to!(sl_k, next_k)
            sleep(0.06)
        end
    end
end

on(btn_reset.clicks) do _
    is_playing[] = false
    btn_play.label[] = "Reproducir"
    set_close_to!(sl_k, 1)
end

on(btn_col.clicks) do _
    col_obs[] = col_obs[] == 1 ? 3 : 1
    btn_col.label[] = col_obs[] == 1 ? "Vector: Y(t)e1" : "Vector: Y(t)e3"
end

screen = display(fig)
if !isinteractive()
    wait(screen)
end