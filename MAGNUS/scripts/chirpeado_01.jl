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
const tspan = (0.0, 4.0)
const T_end = tspan[2]

function A_rabi(t::Float64)
    return (Ω0 * exp(-(t - 2.0)^2)) * L1 +
           (γ_mod * sin(2.0 * t)) * L2 +
           (β_chirp * (t - 2.0)) * L3
end

err_floor(x) = max(x, 1e-16)

# ------------------------------------------------------------------
# 2. Referencia continua espectral y validación cruzada contra Magnus 6
# ------------------------------------------------------------------
function build_spectral_reference(ctx, A_fun, tspan, nsteps; N = 14)
    t0, tf = tspan
    h = (tf - t0) / nsteps
    Y_curr = Matrix{Float64}(I, ctx.n, ctx.n)
    Y_starts = Vector{Matrix{Float64}}(undef, nsteps)
    funs_list = Vector{Any}(undef, nsteps)

    for step in 1:nsteps
        tn = t0 + (step - 1) * h
        Y_starts[step] = copy(Y_curr)
        sol = solve_step_int(ctx, A_fun, tn, h; N = N)
        funs_list[step] = sol.Ω_funs
        Y_curr = compose(ctx.G, sol.Y_step, Y_curr)
    end
    return (ctx = ctx, tspan = tspan, nsteps = nsteps, h = h,
            Y_starts = Y_starts, funs = funs_list, Y_end = Y_curr)
end

function eval_ref(ref, t::Float64)
    t0, tf = ref.tspan
    tc = clamp(t, t0, tf)
    tc == tf && return ref.Y_end
    idx = clamp(floor(Int, (tc - t0) / ref.h) + 1, 1, ref.nsteps)
    tn = t0 + (idx - 1) * ref.h
    t_in = clamp(tc, tn, tn + ref.h)
    wt = [f(t_in) for f in ref.funs[idx]]
    return compose(ref.ctx.G, exp(ref.ctx.G, iota(ref.ctx, wt)), ref.Y_starts[idx])
end

println("=== 1. Construyendo y validando referencia continua en t ∈ [0, 4] ===")
ref_sp = build_spectral_reference(ctx, A_rabi, tspan, 16; N = 14)
ref_m6 = integrate_magnus6(G, A_rabi, tspan, 512)
Y_ref_end = ref_sp.Y_end

cross_err_end = opnorm(Y_ref_end - ref_m6.Y_end)
cross_err_max = maximum(opnorm(ref_m6.Y[k] - eval_ref(ref_sp, ref_m6.t[k])) for k in eachindex(ref_m6.t))
@printf("Discrepancia cruzada en t=4: %.3e | máxima uniforme en [0,4]: %.3e\n",
        cross_err_end, cross_err_max)

# Helper: trayectoria continua + error continuo para colocación diferencial e integral
function eval_spectral_full(ctx, A_fun, ref, tspan, nsteps, N, solver_step; pts_per_step = 50)
    t0, tf = tspan
    h = (tf - t0) / nsteps
    Y_curr = Matrix{Float64}(I, ctx.n, ctx.n)

    t_cont = Float64[]
    y_cols = Vector{Vector{Float64}}()
    err_cont = Float64[]
    t_nodes = Float64[t0]
    y_nodes = Vector{Vector{Float64}}([Y_curr[:, 3]])

    for step in 1:nsteps
        tn = t0 + (step - 1) * h
        sol = solver_step(ctx, A_fun, tn, h; N = N)
        t_local = range(tn, tn + h; length = pts_per_step)
        start_idx = step == 1 ? 1 : 2

        for k in start_idx:length(t_local)
            t = clamp(t_local[k], tn, tn + h)
            wt = [f(t) for f in sol.Ω_funs]
            Yt = compose(ctx.G, exp(ctx.G, iota(ctx, wt)), Y_curr)
            push!(t_cont, t)
            push!(y_cols, Yt[:, 3])
            push!(err_cont, err_floor(opnorm(Yt - eval_ref(ref, t))))
        end
        Y_curr = compose(ctx.G, sol.Y_step, Y_curr)
        push!(t_nodes, tn + h)
        push!(y_nodes, Y_curr[:, 3])
    end

    return (
        t_cont = t_cont,
        y_cont = hcat(y_cols...),
        err_cont = err_cont,
        err_max = maximum(err_cont),
        t_nodes = t_nodes,
        y_nodes = hcat(y_nodes...),
        Y_end = Y_curr
    )
end

# ------------------------------------------------------------------
# 3. Cálculos para la Figura 1 (4 paneles de precisión y convergencia)
# ------------------------------------------------------------------
println("Calculando curvas de error temporal, h-refinamiento, p-refinamiento y eficiencia...")

# (a) Error temporal con presupuesto comparable de evaluaciones de A(t)
#     M4: 24 pasos (48 evals) | M6: 16 pasos (48 evals) | RK4: 16 pasos (64 evals)
#     Col. Dif: 4 pasos, N=12 (48 evals) | Col. Int: 4 pasos, N=6 (24 evals)
res_m4_t  = integrate_magnus4(G, A_rabi, tspan, 24)
res_m6_t  = integrate_magnus6(G, A_rabi, tspan, 16)
res_rk4_t = integrate_rk4(A_rabi, tspan, 16)

e_m4_t  = [err_floor(opnorm(res_m4_t.Y[k]  - eval_ref(ref_sp, res_m4_t.t[k])))  for k in 2:length(res_m4_t.t)]
e_m6_t  = [err_floor(opnorm(res_m6_t.Y[k]  - eval_ref(ref_sp, res_m6_t.t[k])))  for k in 2:length(res_m6_t.t)]
e_rk4_t = [err_floor(opnorm(res_rk4_t.Y[k] - eval_ref(ref_sp, res_rk4_t.t[k]))) for k in 2:length(res_rk4_t.t)]

sp_diff_t = eval_spectral_full(ctx, A_rabi, ref_sp, tspan, 4, 12, solve_step_diff)
sp_int_t  = eval_spectral_full(ctx, A_rabi, ref_sp, tspan, 4, 6,  solve_step_int)

# (b) Convergencia en paso h (potencias de 2 -> extremos binarios exactos)
nsteps_h = [4, 8, 16, 32, 64]
hs = T_end ./ nsteps_h

err_h_rk4  = [err_floor(opnorm(integrate_rk4(A_rabi, tspan, m).Y_end - Y_ref_end)) for m in nsteps_h]
err_h_m4   = [err_floor(opnorm(integrate_magnus4(G, A_rabi, tspan, m).Y_end - Y_ref_end)) for m in nsteps_h]
err_h_m6   = [err_floor(opnorm(integrate_magnus6(G, A_rabi, tspan, m).Y_end - Y_ref_end)) for m in nsteps_h]
err_h_int2 = [err_floor(opnorm(integrate_spectral_int(ctx, A_rabi, tspan, m; N = 2).Y_end - Y_ref_end)) for m in nsteps_h]
err_h_int3 = [err_floor(opnorm(integrate_spectral_int(ctx, A_rabi, tspan, m; N = 3).Y_end - Y_ref_end)) for m in nsteps_h]

# (c) Convergencia espectral (p-refinamiento, 4 subintervalos fijos de ancho h = 1)
Ns = collect(2:14)
nsteps_p = 4
err_p_diff = [err_floor(opnorm(integrate_spectral_diff(ctx, A_rabi, tspan, nsteps_p; N = N).Y_end - Y_ref_end)) for N in Ns]
err_p_int  = [err_floor(opnorm(integrate_spectral_int(ctx, A_rabi, tspan, nsteps_p; N = N).Y_end - Y_ref_end)) for N in Ns]

# (d) Eficiencia: error final vs. número total de evaluaciones de A(t)
evals_rk4  = 4 .* nsteps_h
evals_m4   = 2 .* nsteps_h
evals_m6   = 3 .* nsteps_h
evals_diff = nsteps_p .* Ns
evals_int  = nsteps_p .* Ns

# ------------------------------------------------------------------
# 4. Figura 1: Error temporal, h-refinamiento, espectral y eficiencia
# ------------------------------------------------------------------
set_theme!(theme_latexfonts())
fig1 = Figure(size = (1260, 880), fontsize = 14)

c_rk4  = :crimson
c_m4   = Makie.wong_colors()[1]
c_m6   = Makie.wong_colors()[2]
c_diff = Makie.wong_colors()[3]
c_int  = Makie.wong_colors()[4]

# --- Panel (1,1): Error temporal ---
ax1 = Axis(fig1[1, 1];
    title  = "(a) Error temporal con presupuesto similar de evaluaciones",
    xlabel = L"t",
    ylabel = L"\|Y(t) - Y_{\mathrm{ref}}(t)\|_2",
    yscale = log10,
    limits = ((0.0, 4.0), (1e-16, 1e-1))
)
scatterlines!(ax1, res_rk4_t.t[2:end], e_rk4_t; color = c_rk4,  linewidth = 2.0, markersize = 6, label = "RK4 (16 pasos, 64 evals)")
scatterlines!(ax1, res_m4_t.t[2:end],  e_m4_t;  color = c_m4,   linewidth = 2.0, markersize = 6, label = "Magnus 4 (24 pasos, 48 evals)")
scatterlines!(ax1, res_m6_t.t[2:end],  e_m6_t;  color = c_m6,   linewidth = 2.0, markersize = 6, marker = :rect, label = "Magnus 6 (16 pasos, 48 evals)")
lines!(ax1, sp_diff_t.t_cont[2:end], sp_diff_t.err_cont[2:end]; color = c_diff, linewidth = 2.2, label = "Col. Dif. (4 pasos, N=12, 48 evals)")
lines!(ax1, sp_int_t.t_cont[2:end],  sp_int_t.err_cont[2:end];  color = c_int,  linewidth = 2.2, linestyle = :dash, label = "Col. Int. (4 pasos, N=6, 24 evals)")
axislegend(ax1; position = :rb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (1,2): Convergencia en paso h (log-log) ---
ax2 = Axis(fig1[1, 2];
    title  = L"(b) Convergencia en paso $h$ (escala log-log)",
    xlabel = L"Tamaño de paso $h$",
    ylabel = L"\|Y(4) - Y_{\mathrm{ref}}(4)\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e0))
)
scatterlines!(ax2, hs, err_h_rk4;  color = c_rk4,  linewidth = 2.0, markersize = 7, label = "RK4 clasico")
scatterlines!(ax2, hs, err_h_m4;   color = c_m4,   linewidth = 2.0, markersize = 7, label = "Magnus 4")
scatterlines!(ax2, hs, err_h_m6;   color = c_m6,   linewidth = 2.0, markersize = 7, marker = :rect, label = "Magnus 6")
scatterlines!(ax2, hs, err_h_int2; color = c_diff, linewidth = 1.8, linestyle = :dot,  marker = :diamond,   label = "Col. Int. (N=2, GL-RK4)")
scatterlines!(ax2, hs, err_h_int3; color = c_int,  linewidth = 1.8, linestyle = :dash, marker = :utriangle, label = "Col. Int. (N=3, GL-RK6)")
lines!(ax2, hs, 1.8 * err_h_m4[1] .* (hs ./ hs[1]).^4; color = :gray45, linestyle = :dashdot, linewidth = 1.3, label = L"\mathcal{O}(h^4)")
lines!(ax2, hs, 1.8 * err_h_m6[1] .* (hs ./ hs[1]).^6; color = :gray20, linestyle = :dot,     linewidth = 1.3, label = L"\mathcal{O}(h^6)")
axislegend(ax2; position = :rb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (2,1): Convergencia espectral (p-refinamiento) ---
ax3 = Axis(fig1[2, 1];
    title  = "(c) Convergencia espectral (4 subintervalos fijos, h = 1)",
    xlabel = L"Grado / nodos por paso $N$",
    ylabel = L"\|Y(4) - Y_{\mathrm{ref}}(4)\|_2",
    yscale = log10,
    xticks = Ns,
    limits = (nothing, (1e-16, 1e0))
)
scatterlines!(ax3, Ns, err_p_diff; color = c_diff, linewidth = 2.2, markersize = 8, label = "Col. Diferencial (Chebyshev-Lobatto)")
scatterlines!(ax3, Ns, err_p_int;  color = c_int,  linewidth = 2.2, markersize = 8, marker = :utriangle, label = "Col. Integral (Gauss-Legendre)")
hlines!(ax3, [err_h_m4[3]]; color = c_m4, linestyle = :dash, linewidth = 1.4, label = "Ref. Magnus 4 (16 pasos)")
hlines!(ax3, [err_h_m6[3]]; color = c_m6, linestyle = :dot,  linewidth = 1.6, label = "Ref. Magnus 6 (16 pasos)")
hlines!(ax3, [err_floor(cross_err_end)]; color = :gray35, linestyle = :dashdot, linewidth = 1.2, label = "Discrepancia ref. cruzada")
axislegend(ax3; position = :rt, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

# --- Panel (2,2): Eficiencia (trabajo vs. precisión) ---
ax4 = Axis(fig1[2, 2];
    title  = L"(d) Eficiencia: error final vs. evaluaciones de $A(t)$",
    xlabel = L"Número total de evaluaciones de $A(t)$",
    ylabel = L"\|Y(4) - Y_{\mathrm{ref}}(4)\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e0))
)
scatterlines!(ax4, evals_rk4,  err_h_rk4;  color = c_rk4,  linewidth = 2.0, markersize = 7, label = "RK4 (h-refinamiento)")
scatterlines!(ax4, evals_m4,   err_h_m4;   color = c_m4,   linewidth = 2.0, markersize = 7, label = "Magnus 4 (h-refinamiento)")
scatterlines!(ax4, evals_m6,   err_h_m6;   color = c_m6,   linewidth = 2.0, markersize = 7, marker = :rect, label = "Magnus 6 (h-refinamiento)")
scatterlines!(ax4, evals_diff, err_p_diff; color = c_diff, linewidth = 2.2, markersize = 8, marker = :diamond, label = "Col. Dif. (p-refinamiento)")
scatterlines!(ax4, evals_int,  err_p_int;  color = c_int,  linewidth = 2.2, markersize = 8, marker = :utriangle, label = "Col. Int. (p-refinamiento)")
axislegend(ax4; position = :lb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 10)

Label(fig1[0, 1:2], L"Pulso gaussiano chirpeado en $\mathrm{SO}(3)$: precisión, convergencia y eficiencia ($t \in [0, 4]$)";
      fontsize = 18, font = :bold)

save("chirpeado_convergencia_eficiencia.png", fig1; px_per_unit = 2)
println("Figura 1 guardada: chirpeado_convergencia_eficiencia.png")

# ------------------------------------------------------------------
# 5. Figura 2: Solución de referencia vs. cada uno de los 4 métodos de Lie
# ------------------------------------------------------------------
t_fine = ref_m6.t
y_ref_fine = hcat([M[:, 3] for M in ref_m6.Y]...)
y_m4 = hcat([M[:, 3] for M in res_m4_t.Y]...)
y_m6 = hcat([M[:, 3] for M in res_m6_t.Y]...)

fig2 = Figure(size = (1220, 860), fontsize = 14)
cols_y = [c_m4, c_m6, c_diff]

function plot_ref!(ax)
    for j in 1:3
        lines!(ax, t_fine, y_ref_fine[j, :]; color = (cols_y[j], 0.45), linewidth = 3.2)
    end
end

ax_s1 = Axis(fig2[1, 1];
    title  = @sprintf("(a) Magnus 4 (24 pasos) | máx err = %.2e", maximum(e_m4_t)),
    xlabel = L"t", ylabel = L"y_j(t) = (Y(t)\mathbf{e}_3)_j",
    limits = ((0.0, 4.0), (-1.08, 1.08))
)
plot_ref!(ax_s1)
for j in 1:3
    scatter!(ax_s1, res_m4_t.t, y_m4[j, :]; color = cols_y[j], markersize = 7,
             strokecolor = :black, strokewidth = 0.7)
end

ax_s2 = Axis(fig2[1, 2];
    title  = @sprintf("(b) Magnus 6 (16 pasos) | máx err = %.2e", maximum(e_m6_t)),
    xlabel = L"t", ylabel = L"y_j(t) = (Y(t)\mathbf{e}_3)_j",
    limits = ((0.0, 4.0), (-1.08, 1.08))
)
plot_ref!(ax_s2)
for j in 1:3
    scatter!(ax_s2, res_m6_t.t, y_m6[j, :]; color = cols_y[j], marker = :rect, markersize = 7,
             strokecolor = :black, strokewidth = 0.7)
end

ax_s3 = Axis(fig2[2, 1];
    title  = @sprintf("(c) Colocación Dif. (4 pasos, N=12) | máx err = %.2e", sp_diff_t.err_max),
    xlabel = L"t", ylabel = L"y_j(t) = (Y(t)\mathbf{e}_3)_j",
    limits = ((0.0, 4.0), (-1.08, 1.08))
)
plot_ref!(ax_s3)
for j in 1:3
    lines!(ax_s3, sp_diff_t.t_cont, sp_diff_t.y_cont[j, :]; color = cols_y[j], linewidth = 1.8, linestyle = :dash)
    scatter!(ax_s3, sp_diff_t.t_nodes, sp_diff_t.y_nodes[j, :]; color = cols_y[j], marker = :diamond,
             markersize = 8, strokecolor = :black, strokewidth = 0.8)
end

ax_s4 = Axis(fig2[2, 2];
    title  = @sprintf("(d) Colocación Int. (4 pasos, N=6) | máx err = %.2e", sp_int_t.err_max),
    xlabel = L"t", ylabel = L"y_j(t) = (Y(t)\mathbf{e}_3)_j",
    limits = ((0.0, 4.0), (-1.08, 1.08))
)
plot_ref!(ax_s4)
for j in 1:3
    lines!(ax_s4, sp_int_t.t_cont, sp_int_t.y_cont[j, :]; color = cols_y[j], linewidth = 1.8, linestyle = :dash)
    scatter!(ax_s4, sp_int_t.t_nodes, sp_int_t.y_nodes[j, :]; color = cols_y[j], marker = :utriangle,
             markersize = 9, strokecolor = :black, strokewidth = 0.8)
end

leg_elems = [
    LineElement(color = cols_y[1], linewidth = 3.0),
    LineElement(color = cols_y[2], linewidth = 3.0),
    LineElement(color = cols_y[3], linewidth = 3.0),
    LineElement(color = (:black, 0.45), linewidth = 3.2),
    LineElement(color = :black, linewidth = 1.8, linestyle = :dash),
    MarkerElement(color = :white, marker = :circle, markersize = 8, strokecolor = :black, strokewidth = 1.1)
]
leg_labels = [
    L"y_1(t)", L"y_2(t)", L"y_3(t)",
    "Referencia continua (trazo grueso)",
    "Aproximación espectral continua",
    "Pasos / extremos de subintervalo"
]
Legend(fig2[3, 1:2], leg_elems, leg_labels; orientation = :horizontal, nbanks = 2, framevisible = true)

Label(fig2[0, 1:2], L"Pulso chirpeado en $\mathrm{SO}(3)$: referencia vs. cada integrador geométrico";
      fontsize = 18, font = :bold)

save("chirpeado_soluciones_metodos.png", fig2; px_per_unit = 2)
save("chirpeado_soluciones_metodos.pdf", fig2)
println("Figura 2 guardada: chirpeado_soluciones_metodos.png y .pdf")