module ClassicRK4Integrator

using LinearAlgebra

export rk4_step, integrate_rk4

"""
    rk4_step(A_fun, tn, h, Yn) -> Matrix{Float64}

Un paso del método Runge-Kutta clásico de orden 4 directamente en el espacio
ambiente ℝ^{n×n} para Y'(t) = A(t) Y(t), sin respetar la estructura del grupo de Lie.
"""
function rk4_step(A_fun::Function, tn::Float64, h::Float64, Yn::AbstractMatrix{Float64})
    K1 = A_fun(tn) * Yn
    K2 = A_fun(tn + 0.5 * h) * (Yn + 0.5 * h * K1)
    K3 = A_fun(tn + 0.5 * h) * (Yn + 0.5 * h * K2)
    K4 = A_fun(tn + h) * (Yn + h * K3)
    return Yn + (h / 6.0) * (K1 + 2.0 * K2 + 2.0 * K3 + K4)
end

"""
    integrate_rk4(A_fun, tspan, nsteps; Y0=nothing)

Integra Y'(t) = A(t) Y(t) en `tspan = (t0, tf)` con paso uniforme `h = (tf-t0)/nsteps`.
"""
function integrate_rk4(
    A_fun::Function,
    tspan::Tuple{Float64, Float64},
    nsteps::Int;
    Y0 = nothing
)
    t0, tf = tspan
    h = (tf - t0) / nsteps
    n = size(A_fun(t0), 1)
    Y = Y0 === nothing ? Matrix{Float64}(I, n, n) : copy(Y0)

    ts = Vector{Float64}(undef, nsteps + 1)
    Ys = Vector{Matrix{Float64}}(undef, nsteps + 1)
    ts[1] = t0
    Ys[1] = copy(Y)

    for step in 1:nsteps
        tn = t0 + (step - 1) * h
        Y = rk4_step(A_fun, tn, h, Y)
        ts[step + 1] = tn + h
        Ys[step + 1] = copy(Y)
    end

    return (t = ts, Y = Ys, Y_end = Y)
end

end # module ClassicRK4Integrator