module Magnus6Integrator

using LinearAlgebra
using LieGroups

export magnus6_generator, magnus6_step, integrate_magnus6

const C1_GL3 = 0.5 - sqrt(15.0) / 10.0
const C2_GL3 = 0.5
const C3_GL3 = 0.5 + sqrt(15.0) / 10.0

"""
    magnus6_generator(G, A_fun, tn, h) -> Matrix

Calcula el generador truncado de Magnus de orden 6 en 𝔤 = LieAlgebra(G)
usando la cuadratura de Gauss-Legendre de 3 nodos y 4 conmutadores.
"""
function magnus6_generator(G, A_fun::Function, tn::Float64, h::Float64)
    alg = LieAlgebra(G)
    A1 = A_fun(tn + C1_GL3 * h)
    A2 = A_fun(tn + C2_GL3 * h)
    A3 = A_fun(tn + C3_GL3 * h)

    α1 = h * A2
    α2 = (sqrt(15.0) / 3.0) * h * (A3 - A1)
    α3 = (10.0 / 3.0) * h * (A3 - 2.0 * A2 + A1)

    C1 = lie_bracket(alg, α1, α2)
    C2 = (-1.0 / 60.0) * lie_bracket(alg, α1, 2.0 * α3 + C1)
    Ω6 = α1 + (1.0 / 12.0) * α3 +
         (1.0 / 240.0) * lie_bracket(alg, -20.0 * α1 - α3 + C1, α2 + C2)
    return Ω6
end

"""
    magnus6_step(G, A_fun, tn, h, Yn) -> Matrix

Avanza un paso de tamaño `h` en el grupo de Lie G con Magnus orden 6.
"""
function magnus6_step(G, A_fun::Function, tn::Float64, h::Float64, Yn)
    Ω6 = magnus6_generator(G, A_fun, tn, h)
    return compose(G, exp(G, Ω6), Yn)
end

"""
    integrate_magnus6(G, A_fun, tspan, nsteps; Y0=nothing)

Integra Y'(t) = A(t) Y(t) en `tspan = (t0, tf)` con paso uniforme `h = (tf-t0)/nsteps`.
"""
function integrate_magnus6(
    G,
    A_fun::Function,
    tspan::Tuple{Float64, Float64},
    nsteps::Int;
    Y0 = nothing
)
    t0, tf = tspan
    h = (tf - t0) / nsteps
    A0 = A_fun(t0)
    n = size(A0, 1)
    Y = Y0 === nothing ? Matrix{Float64}(I, n, n) : copy(Y0)

    ts = Vector{Float64}(undef, nsteps + 1)
    Ys = Vector{Matrix{Float64}}(undef, nsteps + 1)
    ts[1] = t0
    Ys[1] = copy(Y)

    for step in 1:nsteps
        tn = t0 + (step - 1) * h
        Y = magnus6_step(G, A_fun, tn, h, Y)
        ts[step + 1] = tn + h
        Ys[step + 1] = copy(Y)
    end

    return (t = ts, Y = Ys, Y_end = Y)
end

end