module SpectralCollocationDiff

using LinearAlgebra
using ApproxFun
using LieGroups
using ..LieAlgebraCore

export chebyshev_lobatto_diff_matrix,
       solve_step_diff,
       integrate_spectral_diff

"""
    chebyshev_lobatto_diff_matrix(t0, t1, N)

Construye los nodos de Chebyshev-Gauss-Lobatto s_0 = t0 < s_1 < ... < s_N = t1,
la matriz de Vandermonde de Chebyshev V y la matriz de diferenciación nodal D
usando el operador espectral `Derivative(Chebyshev(t0..t1))` de ApproxFun.jl.
"""
function chebyshev_lobatto_diff_matrix(t0::Float64, t1::Float64, N::Int)
    S = Chebyshev(t0 .. t1)
    D_op = Derivative(S)

    # Nodos Chebyshev-Gauss-Lobatto ordenados de t0 a t1
    s = [0.5 * (t0 + t1) - 0.5 * (t1 - t0) * cos(m * π / N) for m in 0:N]
    s[1], s[end] = t0, t1

    # Base de polinomios T_k trasladados en ApproxFun.jl y sus derivadas exactas
    V  = zeros(Float64, N + 1, N + 1)
    Vp = zeros(Float64, N + 1, N + 1)
    for k in 0:N
        coeffs = zeros(Float64, k + 1)
        coeffs[end] = 1.0
        ϕk  = Fun(S, coeffs)
        dϕk = D_op * ϕk
        for m in 1:(N + 1)
            V[m, k + 1]  = ϕk(s[m])
            Vp[m, k + 1] = dϕk(s[m])
        end
    end

    # Matriz nodal D = V' * V^{-1} tal que (D * u)_m = u'(s_m)
    D = Vp / V
    return (nodes = s, D = D, V = V, space = S)
end

"""
    solve_step_diff(ctx, A_fun, t0, h; N=12, method=:newton, tol=1e-13, maxiter=30)

Resuelve Ω'(t) = dexp_{Ω(t)}^{-1}(A(t)), Ω(t0) = 0 en [t0, t0+h] mediante
colocación espectral diferencial con grado polinomial N.
Devuelve las funciones espectrales `Ω_funs::Vector{Fun}`, `Ω_end`, y métricas.
"""
function solve_step_diff(
    ctx::LieAlgebraContext,
    A_fun::Function,
    t0::Float64,
    h::Float64;
    N::Int = 12,
    method::Symbol = :newton,
    tol::Float64 = 1e-13,
    maxiter::Int = 30
)
    d = ctx.dim
    t1 = t0 + h
    grid = chebyshev_lobatto_diff_matrix(t0, t1, N)
    s = grid.nodes
    D_sub = grid.D[2:(N + 1), 2:(N + 1)] # Eliminando fila/columna 0 por w_0 = 0

    # Evaluar α(s_m) = ι^{-1}(A(s_m)) en los N nodos activos m = 1..N
    α_nodes = [iota_inv(ctx, A_fun(s[m + 1])) for m in 1:N]

    # Semilla inicial: solución del problema linealizado T(0) = I -> D_sub * W = α
    rhs0 = zeros(Float64, N, d)
    for m in 1:N
        rhs0[m, :] = α_nodes[m]
    end
    D_lu = lu(D_sub)
    W_mat = D_lu \ rhs0                      # N × d
    W = vec(permutedims(W_mat))              # Apilado [w_1; w_2; ...; w_N] ∈ ℝ^{Nd}

    Id_d = Matrix{Float64}(I, d, d)
    converged = false
    iters = 0
    res_norm = Inf

    if method == :picard
        for it in 1:maxiter
            iters = it
            RHS = zeros(Float64, N, d)
            for m in 1:N
                wm = view(W, ((m - 1) * d + 1):(m * d))
                RHS[m, :] = T_operator(ctx, wm) * α_nodes[m]
            end
            W_new_mat = D_lu \ RHS
            W_new = vec(permutedims(W_new_mat))
            res_norm = norm(W_new - W, Inf)
            W .= W_new
            if res_norm < tol
                converged = true
                break
            end
        end
    elseif method == :newton
        # Matriz fija (D_sub ⊗ I_d)
        D_kron = kron(D_sub, Id_d)
        for it in 1:maxiter
            iters = it
            F_vec = zeros(Float64, N * d)
            J = copy(D_kron)

            for m in 1:N
                idx = ((m - 1) * d + 1):(m * d)
                wm = W[idx]
                F_vec[idx] = T_operator(ctx, wm) * α_nodes[m]
                Jm = jacobian_T_alpha(ctx, wm, α_nodes[m])
                J[idx, idx] .-= Jm
            end

            R = D_kron * W - F_vec
            res_norm = norm(R, Inf)
            if res_norm < tol
                converged = true
                break
            end

            δW = J \ R
            W .-= δW
            if norm(δW, Inf) < tol && res_norm < 10 * tol
                converged = true
                break
            end
        end
    else
        error("Método no soportado: $method. Usa :newton o :picard.")
    end

    # Reconstruir coeficientes de Chebyshev (Fun de ApproxFun.jl) en [t0, t1]
    W_full = zeros(Float64, N + 1, d) # fila 1 es w_0 = 0
    for m in 1:N
        W_full[m + 1, :] = W[((m - 1) * d + 1):(m * d)]
    end
    V_lu = lu(grid.V)
    Ω_funs = [Fun(grid.space, V_lu \ W_full[:, r]) for r in 1:d]

    w_end = W_full[end, :]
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
    integrate_spectral_diff(ctx, A_fun, tspan, nsteps; Y0=nothing, N=12, method=:newton, tol=1e-13)

Integra Y'(t) = A(t) Y(t) en `tspan = (t0, tf)` mediante `nsteps` subintervalos
espectrales diferenciales, componiendo Y_{n+1} = exp_G(Ω_n(h)) * Y_n.
"""
function integrate_spectral_diff(
    ctx::LieAlgebraContext,
    A_fun::Function,
    tspan::Tuple{Float64, Float64},
    nsteps::Int;
    Y0 = nothing,
    N::Int = 12,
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
        sol = solve_step_diff(ctx, A_fun, tn, h; N=N, method=method, tol=tol)
        sol.converged || @warn "Colocación diferencial no convergió en paso $step (res=$(sol.residual))"
        min_pole = min(min_pole, sol.domain_check.min_pole_dist)
        Y = compose(ctx.G, sol.Y_step, Y)
        ts[step + 1] = tn + h
        Ys[step + 1] = copy(Y)
    end

    return (t = ts, Y = Ys, Y_end = Y, min_pole_dist = min_pole)
end

end