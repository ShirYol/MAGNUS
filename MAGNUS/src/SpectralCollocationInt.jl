module SpectralCollocationInt

using LinearAlgebra
using ApproxFun
using FastGaussQuadrature
using LieGroups
using ..LieAlgebraCore

export gauss_legendre_collocation_tables,
       solve_step_int,
       integrate_spectral_int

"""
    gauss_legendre_collocation_tables(t0, t1, N)

Construye los N nodos de Gauss-Legendre τ_1,...,τ_N ∈ (t0, t1), la base de
Lagrange ℓ_k ∈ P_{N-1} como `Fun` en `Chebyshev(t0..t1)`, sus primitivas exactas
L_k(t) = ∫_{t0}^t ℓ_k(s) ds mediante `cumsum`, y las tablas `A_rk` (a_{mk}) y `b_rk` (b_k).
"""
function gauss_legendre_collocation_tables(t0::Float64, t1::Float64, N::Int)
    ξ, _ = gausslegendre(N)
    τ = 0.5 .* (t1 - t0) .* ξ .+ 0.5 * (t0 + t1)

    S = Chebyshev(t0 .. t1)

    # Matriz de Vandermonde de Chebyshev en los nodos de Gauss-Legendre
    V = zeros(Float64, N, N)
    for k in 0:(N - 1)
        coeffs = zeros(Float64, k + 1)
        coeffs[end] = 1.0
        Tk = Fun(S, coeffs)
        for m in 1:N
            V[m, k + 1] = Tk(τ[m])
        end
    end
    V_lu = lu(V)

    # Polinomios de Lagrange ℓ_k y primitivas exactas L_k(t) = ∫_{t0}^t ℓ_k(s) ds
    L_int = Vector{Fun}(undef, N)
    A_rk  = zeros(Float64, N, N)
    b_rk  = zeros(Float64, N)

    for k in 1:N
        ek = zeros(Float64, N)
        ek[k] = 1.0
        ℓk = Fun(S, V_lu \ ek)
        Lk = cumsum(ℓk)
        Lk = Lk - Lk(t0)          # Normalización exacta L_k(t0) = 0
        L_int[k] = Lk
        for m in 1:N
            A_rk[m, k] = Lk(τ[m])
        end
        b_rk[k] = Lk(t1)
    end

    return (nodes = τ, A_rk = A_rk, b_rk = b_rk, L_int = L_int, space = S)
end

"""
    solve_step_int(ctx, A_fun, t0, h; N=6, method=:newton, tol=1e-13, maxiter=30)

Resuelve el sistema de colocación integral en etapas k_m = ι^{-1}(Ω_N'(τ_m)):
    k_m = T(∑_{j=1}^N a_{mj} k_j) α(τ_m),   m = 1, ..., N
y reconstruye Ω_N(t) como `Vector{Fun}` y Ω_N(t0+h) = ι(∑_k b_k k_k).
"""
function solve_step_int(
    ctx::LieAlgebraContext,
    A_fun::Function,
    t0::Float64,
    h::Float64;
    N::Int = 6,
    method::Symbol = :newton,
    tol::Float64 = 1e-13,
    maxiter::Int = 30
)
    d = ctx.dim
    t1 = t0 + h
    tbl = gauss_legendre_collocation_tables(t0, t1, N)
    τ = tbl.nodes
    A_rk = tbl.A_rk
    b_rk = tbl.b_rk

    α_nodes = [iota_inv(ctx, A_fun(τ[m])) for m in 1:N]

    # Semilla inicial: k_m^{(0)} = α(τ_m) (corresponde a T(0) = I)
    K = zeros(Float64, N * d)
    for m in 1:N
        K[((m - 1) * d + 1):(m * d)] = α_nodes[m]
    end

    Id_Nd = Matrix{Float64}(I, N * d, N * d)
    converged = false
    iters = 0
    res_norm = Inf

    if method == :picard
        K_new = similar(K)
        for it in 1:maxiter
            iters = it
            for m in 1:N
                wm = zeros(Float64, d)
                for j in 1:N
                    wm .+= A_rk[m, j] .* view(K, ((j - 1) * d + 1):(j * d))
                end
                K_new[((m - 1) * d + 1):(m * d)] = T_operator(ctx, wm) * α_nodes[m]
            end
            res_norm = norm(K_new - K, Inf)
            K .= K_new
            if res_norm < tol
                converged = true
                break
            end
        end
    elseif method == :newton
        for it in 1:maxiter
            iters = it
            G_vec = zeros(Float64, N * d)
            J = copy(Id_Nd)

            for m in 1:N
                idx_m = ((m - 1) * d + 1):(m * d)
                wm = zeros(Float64, d)
                for j in 1:N
                    wm .+= A_rk[m, j] .* view(K, ((j - 1) * d + 1):(j * d))
                end

                km = K[idx_m]
                G_vec[idx_m] = km - T_operator(ctx, wm) * α_nodes[m]
                Jm = jacobian_T_alpha(ctx, wm, α_nodes[m])

                # Regla de la cadena: ∂G_m / ∂k_j = δ_{mj} I_d - a_{mj} J_m
                for j in 1:N
                    idx_j = ((j - 1) * d + 1):(j * d)
                    J[idx_m, idx_j] .-= A_rk[m, j] .* Jm
                end
            end

            res_norm = norm(G_vec, Inf)
            if res_norm < tol
                converged = true
                break
            end

            δK = J \ G_vec
            K .-= δK
            if norm(δK, Inf) < tol && res_norm < 10 * tol
                converged = true
                break
            end
        end
    else
        error("Método no soportado: $method. Usa :newton o :picard.")
    end

    # Reconstrucción continua Ω_N(t) = ∑_k L_k(t) k_k en ApproxFun.jl
    Ω_funs = Vector{Fun}(undef, d)
    for r in 1:d
        f_r = Fun(tbl.space, [0.0])
        for k in 1:N
            f_r += K[(k - 1) * d + r] * tbl.L_int[k]
        end
        Ω_funs[r] = f_r
    end

    # Evaluación en el extremo final w(t1) = ∑_k b_k k_k
    w_end = zeros(Float64, d)
    for k in 1:N
        w_end .+= b_rk[k] .* K[((k - 1) * d + 1):(k * d)]
    end
    Ω_end = iota(ctx, w_end)
    dom_check = check_domain_U(ctx, w_end)

    return (
        Ω_funs = Ω_funs,
        w_end = w_end,
        Ω_end = Ω_end,
        Y_step = exp(ctx.G, Ω_end),
        converged = converged,
        iterations = iters,
        residual = res_norm,
        domain_check = dom_check
    )
end

"""
    integrate_spectral_int(ctx, A_fun, tspan, nsteps; Y0=nothing, N=6, method=:newton, tol=1e-13)

Integra Y'(t) = A(t) Y(t) en `tspan` usando `nsteps` pasos de colocación espectral
integral (Gauss-Legendre de N nodos, orden clásico 2N).
"""
function integrate_spectral_int(
    ctx::LieAlgebraContext,
    A_fun::Function,
    tspan::Tuple{Float64, Float64},
    nsteps::Int;
    Y0 = nothing,
    N::Int = 6,
    method::Symbol = :newton,
    tol::Float64 = 1e-13
)
    t0, tf = tspan
    h = (tf - t0) / nsteps
    Y = Y0 === nothing ? Matrix{Float64}(I, ctx.n, ctx.n) : copy(Y0)

    ts = Vector{Float64}(undef, nsteps + 1)
    Ys = Vector{Matrix{Float64}}(undef, nsteps + 1)
    ts[1] = t0
    Ys[1] = copy(Y)
    min_pole = Inf

    for step in 1:nsteps
        tn = t0 + (step - 1) * h
        sol = solve_step_int(ctx, A_fun, tn, h; N=N, method=method, tol=tol)
        sol.converged || @warn "Colocación integral no convergió en paso $step (res=$(sol.residual))"
        min_pole = min(min_pole, sol.domain_check.min_pole_dist)
        Y = compose(ctx.G, sol.Y_step, Y)
        ts[step + 1] = tn + h
        Ys[step + 1] = copy(Y)
    end

    return (t = ts, Y = Ys, Y_end = Y, min_pole_dist = min_pole)
end

end