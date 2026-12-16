using LinearAlgebra
using Statistics
using Printf
using BenchmarkTools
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
# 1. Problema de prueba: pulso gaussiano chirpeado en SO(3), t ∈ [0, 4]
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

function A_rabi(t::Float64)
    return (Ω0 * exp(-(t - 2.0)^2)) * L1 +
           (γ_mod * sin(2.0 * t)) * L2 +
           (β_chirp * (t - 2.0)) * L3
end

err_floor(x) = max(x, 1e-16)

# Referencia de alta precisión (validada a ~1e-15 en chirpeado_01)
println("Calculando referencia de alta precisión en t ∈ [0, 4]...")
Y_ref = integrate_spectral_int(ctx, A_rabi, tspan, 16; N = 14).Y_end

# ------------------------------------------------------------------
# 2. Motor de benchmark (warm-up + BenchmarkTools)
# ------------------------------------------------------------------
struct BenchRow
    method::String
    config::String
    evals::Int
    err_Y::Float64
    err_ort::Float64
    t_med_ms::Float64
    t_min_ms::Float64
    mem_kb::Float64
    allocs::Int
end

function run_case(method::String, config::String, evals::Int, f::F) where {F}
    # Warm-up (compilación JIT) y cálculo exacto de errores
    res = f()
    Y = res.Y_end
    err_Y   = err_floor(opnorm(Y - Y_ref))
    err_ort = err_floor(opnorm(Y' * Y - I))

    # Medición con BenchmarkTools (tiempo mediano/mínimo, memoria y asignaciones)
    b = @benchmark $f() samples = 30 seconds = 0.4
    med = median(b)
    mn  = minimum(b)

    return BenchRow(
        method, config, evals, err_Y, err_ort,
        med.time / 1e6,
        mn.time / 1e6,
        mn.memory / 1024.0,
        mn.allocs
    )
end

# ------------------------------------------------------------------
# 3. Ejecución del barrido completo de los 5 integradores
# ------------------------------------------------------------------
println("Ejecutando benchmarks (esto toma ~15-30 segundos)...")

rows_rk4  = BenchRow[]
rows_m4   = BenchRow[]
rows_m6   = BenchRow[]
rows_diff = BenchRow[]
rows_int  = BenchRow[]

# RK4 clásico (h-refinamiento)
for m in (8, 16, 32, 64, 128, 256, 512, 1024)
    push!(rows_rk4, run_case("RK4 clasico", "nsteps=$m", 4 * m,
                             () -> integrate_rk4(A_rabi, tspan, m)))
end

# Magnus 4 (h-refinamiento)
for m in (4, 8, 16, 32, 64, 128, 256, 512)
    push!(rows_m4, run_case("Magnus 4", "nsteps=$m", 2 * m,
                            () -> integrate_magnus4(G, A_rabi, tspan, m)))
end

# Magnus 6 (h-refinamiento)
for m in (4, 8, 16, 32, 64, 128)
    push!(rows_m6, run_case("Magnus 6", "nsteps=$m", 3 * m,
                            () -> integrate_magnus6(G, A_rabi, tspan, m)))
end

# Colocación Diferencial (p-refinamiento en 4 subintervalos fijos, h = 1.0)
for N in (4, 6, 8, 10, 12, 14, 16)
    push!(rows_diff, run_case("Col. Diferencial", "4 pasos, N=$N", 4 * N,
                              () -> integrate_spectral_diff(ctx, A_rabi, tspan, 4; N = N)))
end

# Colocación Integral (p-refinamiento en 4 subintervalos fijos, h = 1.0)
for N in (3, 4, 5, 6, 8, 10, 12)
    push!(rows_int, run_case("Col. Integral", "4 pasos, N=$N", 4 * N,
                             () -> integrate_spectral_int(ctx, A_rabi, tspan, 4; N = N)))
end

all_groups = [
    ("RK4 clasico",      rows_rk4),
    ("Magnus 4",         rows_m4),
    ("Magnus 6",         rows_m6),
    ("Col. Diferencial", rows_diff),
    ("Col. Integral",    rows_int),
]

# ------------------------------------------------------------------
# 4. Tablas en consola y exportación a CSV
# ------------------------------------------------------------------
println("\n=== 1. Resultados detallados del benchmark (t ∈ [0, 4]) ===")
@printf("%-17s | %-13s | %5s | %9s | %9s | %9s | %9s | %8s\n",
        "Método", "Configuración", "Evals", "Err Y(4)", "‖YᵀY-I‖₂", "Med (ms)", "Mem (KiB)", "Allocs")
println("-"^98)
for (_, rows) in all_groups
    for r in rows
        @printf("%-17s | %-13s | %5d | %.3e | %.3e | %9.3f | %9.1f | %8d\n",
                r.method, r.config, r.evals, r.err_Y, r.err_ort,
                r.t_med_ms, r.mem_kb, r.allocs)
    end
    println("-"^98)
end

println("\n=== 2. Configuración más rápida que alcanza cada tolerancia objetivo ===")
for tol in (1e-6, 1e-9, 1e-12, 1e-14)
    @printf("\nTolerancia objetivo: ‖Y(4) - Y_ref(4)‖₂ ≤ %.0e\n", tol)
    for (name, rows) in all_groups
        valid = filter(r -> r.err_Y <= tol, rows)
        if isempty(valid)
            @printf("  %-17s | No alcanzada en el rango probado\n", name)
        else
            best = argmin(r -> r.t_med_ms, valid)
            @printf("  %-17s | %-13s | t = %7.3f ms | mem = %7.1f KiB | err = %.2e | ort = %.2e\n",
                    name, best.config, best.t_med_ms, best.mem_kb, best.err_Y, best.err_ort)
        end
    end
end

open("benchmark_chirpeado_so3.csv", "w") do io
    println(io, "metodo,config,evals,err_Y,err_ort,t_med_ms,t_min_ms,mem_kb,allocs")
    for (_, rows) in all_groups, r in rows
        @printf(io, "%s,%s,%d,%.6e,%.6e,%.6f,%.6f,%.3f,%d\n",
                r.method, r.config, r.evals, r.err_Y, r.err_ort,
                r.t_med_ms, r.t_min_ms, r.mem_kb, r.allocs)
    end
end
println("\nDatos exportados a: benchmark_chirpeado_so3.csv")

# ------------------------------------------------------------------
# 5. Figura de 4 paneles del benchmark en CairoMakie
# ------------------------------------------------------------------
set_theme!(theme_latexfonts())
fig = Figure(size = (1280, 900), fontsize = 14)

c_rk4  = :crimson
c_m4   = Makie.wong_colors()[1]
c_m6   = Makie.wong_colors()[2]
c_diff = Makie.wong_colors()[3]
c_int  = Makie.wong_colors()[4]

styles = [
    ("RK4 clasico",      rows_rk4,  c_rk4,  :circle,    :solid),
    ("Magnus 4",         rows_m4,   c_m4,   :circle,    :solid),
    ("Magnus 6",         rows_m6,   c_m6,   :rect,      :solid),
    ("Col. Diferencial", rows_diff, c_diff, :diamond,   :solid),
    ("Col. Integral",    rows_int,  c_int,  :utriangle, :dash),
]

# --- Panel (1,1): Trabajo vs. Precisión (Tiempo CPU mediano vs. Error final) ---
ax1 = Axis(fig[1, 1];
    title  = "(a) Diagrama trabajo-precisión: tiempo CPU vs. error final",
    xlabel = "Tiempo de CPU mediano (ms)",
    ylabel = L"\|Y(4) - Y_{\mathrm{ref}}(4)\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e0))
)
for (name, rows, col, mk, ls) in styles
    scatterlines!(ax1, [r.t_med_ms for r in rows], [r.err_Y for r in rows];
                  color = col, marker = mk, linestyle = ls, linewidth = 2.1, markersize = 7, label = name)
end
axislegend(ax1; position = :lb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 11)

# --- Panel (1,2): Memoria asignada vs. Error final ---
ax2 = Axis(fig[1, 2];
    title  = "(b) Memoria asignada vs. error final",
    xlabel = "Memoria asignada (KiB)",
    ylabel = L"\|Y(4) - Y_{\mathrm{ref}}(4)\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e0))
)
for (name, rows, col, mk, ls) in styles
    scatterlines!(ax2, [r.mem_kb for r in rows], [r.err_Y for r in rows];
                  color = col, marker = mk, linestyle = ls, linewidth = 2.1, markersize = 7, label = name)
end
axislegend(ax2; position = :lb, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 11)

# --- Panel (2,1): Tiempo CPU vs. Preservación de SO(3) ---
ax3 = Axis(fig[2, 1];
    title  = L"(c) Costo computacional vs. preservación de $\mathrm{SO}(3)$",
    xlabel = "Tiempo de CPU mediano (ms)",
    ylabel = L"\|Y(4)^\top Y(4) - I_3\|_2",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-16, 1e-1))
)
for (name, rows, col, mk, ls) in styles
    scatterlines!(ax3, [r.t_med_ms for r in rows], [r.err_ort for r in rows];
                  color = col, marker = mk, linestyle = ls, linewidth = 2.1, markersize = 7, label = name)
end
axislegend(ax3; position = :rc, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 11)

# --- Panel (2,2): Costo real por evaluación (Tiempo CPU vs. Evaluaciones de A(t)) ---
ax4 = Axis(fig[2, 2];
    title  = L"(d) Costo real vs. número de evaluaciones de $A(t)$",
    xlabel = L"Número total de evaluaciones de $A(t)$",
    ylabel = "Tiempo de CPU mediano (ms)",
    xscale = log10,
    yscale = log10
)
for (name, rows, col, mk, ls) in styles
    scatterlines!(ax4, [r.evals for r in rows], [r.t_med_ms for r in rows];
                  color = col, marker = mk, linestyle = ls, linewidth = 2.1, markersize = 7, label = name)
end
axislegend(ax4; position = :lt, framevisible = true, backgroundcolor = (:white, 0.88), labelsize = 11)

Label(fig[0, 1:2], L"Benchmark computacional en $\mathrm{SO}(3)$: pulso gaussiano chirpeado ($t \in [0, 4]$)";
      fontsize = 18, font = :bold)

save("chirpeado_benchmark.png", fig; px_per_unit = 2)
println("Figura guardada en: chirpeado_benchmark.png y chirpeado_benchmark")