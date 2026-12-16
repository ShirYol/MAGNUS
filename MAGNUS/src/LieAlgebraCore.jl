module LieAlgebraCore

using LinearAlgebra
using LieGroups

export LieAlgebraContext,
       sl3_chevalley_basis,
       iota, iota_inv,
       ad_matrix,
       dexp_inv_matrix,
       T_operator,
       check_domain_U,
       jacobian_T_alpha

"""
    LieAlgebraContext

Encapsula un grupo de Lie matricial `G`, su álgebra `alg = LieAlgebra(G)`,
una base ordenada `{E_1, ..., E_d}`, las constantes de estructura `C_ij^k`
y las matrices `C_mats[i]` tales que `(C_mats[i])[k, j] = C_{ij}^k`.
"""
struct LieAlgebraContext{TG, TAlg, TM<:AbstractMatrix{Float64}}
    G::TG
    alg::TAlg
    basis::Vector{TM}
    dim::Int
    n::Int
    basis_mat::Matrix{Float64}
    basis_qr::QRPivoted{Float64, Matrix{Float64}, Vector{Float64}, Vector{Int}}
    C_tensor::Array{Float64, 3}        # C_tensor[k, i, j] = C_{ij}^k
    C_mats::Vector{Matrix{Float64}}    # (C_mats[i])[k, j] = C_{ij}^k
end

"""
    LieAlgebraContext(G; basis=nothing)

Construye el contexto del álgebra de Lie usando `LieGroups.jl`.
Si `basis === nothing`, extrae la base canónica mediante `hat(LieAlgebra(G), e_j)`.
"""
function LieAlgebraContext(G; basis=nothing)
    alg = LieAlgebra(G)
    if basis === nothing
        d = manifold_dimension(G)
        E_list = Matrix{Float64}[]
        for j in 1:d
            ej = zeros(Float64, d)
            ej[j] = 1.0
            push!(E_list, Matrix{Float64}(hat(alg, ej)))
        end
    else
        E_list = [Matrix{Float64}(E) for E in basis]
    end

    d = length(E_list)
    n = size(E_list[1], 1)

    # Matriz de columnas vec(E_j) y QR pivoteado para coordenadas ι^{-1}(X)
    B = zeros(Float64, n * n, d)
    for j in 1:d
        B[:, j] = vec(E_list[j])
    end
    B_qr = qr(B, ColumnNorm())

    # Cálculo de constantes de estructura [E_i, E_j] = ∑_k C_{ij}^k E_k vía LieGroups.jl
    C_tensor = zeros(Float64, d, d, d)
    for i in 1:d, j in 1:d
        comm = lie_bracket(alg, E_list[i], E_list[j])
        coords = B_qr \ vec(comm)
        # Limpieza de ruido de redondeo (~1e-16)
        coords[abs.(coords) .< 1e-13] .= 0.0
        C_tensor[:, i, j] = coords
    end

    C_mats = [C_tensor[:, i, :] for i in 1:d]
    return LieAlgebraContext(G, alg, E_list, d, n, B, B_qr, C_tensor, C_mats)
end

"""
    iota(ctx, w) -> Matrix

Isomorfismo de coordenadas ι(w) = ∑_j w_j E_j ∈ 𝔤.
"""
function iota(ctx::LieAlgebraContext, w::AbstractVector{T}) where {T<:Number}
    X = zeros(T, ctx.n, ctx.n)
    @inbounds for j in 1:ctx.dim
        wj = w[j]
        if wj != 0
            X .+= wj .* ctx.basis[j]
        end
    end
    return X
end

"""
    iota_inv(ctx, X) -> Vector

Inversa de coordenadas ι^{-1}(X) ∈ ℝ^d (soporta bases no ortogonales).
"""
function iota_inv(ctx::LieAlgebraContext, X::AbstractMatrix{T}) where {T<:Number}
    return ctx.basis_qr \ vec(X)
end

"""
    ad_matrix(ctx, w) -> Matrix

Representación matricial d×d del operador adjunto ad(w) = ∑_i w_i C_i.
"""
function ad_matrix(ctx::LieAlgebraContext, w::AbstractVector{T}) where {T<:Number}
    M = zeros(T, ctx.dim, ctx.dim)
    @inbounds for i in 1:ctx.dim
        wi = w[i]
        if wi != 0
            M .+= wi .* ctx.C_mats[i]
        end
    end
    return M
end

# Coeficientes pares B_{2m} / (2m)! para m = 1, ..., 8 (B_{2m+1} = 0 para m >= 1)
const BERNOULLI_EVEN_COEFFS = (
    1.0 / 12.0,                   # B_2 / 2!
   -1.0 / 720.0,                  # B_4 / 4!
    1.0 / 30240.0,                # B_6 / 6!
   -1.0 / 1209600.0,              # B_8 / 8!
    1.0 / 47900160.0,             # B_10 / 10!
   -691.0 / 1307674368000.0,      # B_12 / 12!
    1.0 / 74724249600.0,          # B_14 / 14!
   -3617.0 / 10670622842880000.0  # B_16 / 16!
)

"""
    dexp_inv_matrix(M::AbstractMatrix{T}; theta=0.25) -> Matrix

Evalúa β(M) = M / (exp(M) - I) sin singularidad en λ = 0 y válido para bloques
de Jordan arbitrarios, usando serie de Bernoulli en M_0 = M / 2^s (‖M_0‖₁ ≤ theta)
y duplicación exacta β(2A) = 2 β(A) (exp(A) + I)^{-1}.
Soporta `Float64` y `ComplexF64` (habilitando derivadas exactas por paso complejo).
"""
function dexp_inv_matrix(M::AbstractMatrix{T}; theta::Float64=0.25) where {T<:Number}
    d = size(M, 1)
    Tfloat = promote_type(T, Float64)
    normM = opnorm(M, 1)
    s = normM > theta ? ceil(Int, log2(normM / theta)) : 0
    M0 = Matrix{Tfloat}(M) .* (2.0^(-s))

    Id = Matrix{Tfloat}(I, d, d)
    M2 = M0 * M0

    # Evaluación de Horner para ∑_{m=1}^8 (B_{2m}/(2m)!) (M0^2)^m
    P = BERNOULLI_EVEN_COEFFS[end] * Id
    for k in (length(BERNOULLI_EVEN_COEFFS) - 1):-1:1
        P = P * M2 + BERNOULLI_EVEN_COEFFS[k] * Id
    end
    B = Id - 0.5 * M0 + P * M2

    # Fase de duplicación
    if s > 0
        E = exp(M0)
        for _ in 1:s
            B = (E + Id) \ (2.0 * B)
            E = E * E
        end
    end
    return B
end

"""
    T_operator(ctx, w) -> Matrix

Operador T(w) = β(ad(w)) ∈ ℝ^{d×d} (o ℂ^{d×d} en paso complejo).
"""
T_operator(ctx::LieAlgebraContext, w::AbstractVector) = dexp_inv_matrix(ad_matrix(ctx, w))

"""
    check_domain_U(ctx, w; tol=1e-6) -> NamedTuple

Verifica si X = ι(w) pertenece al abierto U = {X ∈ 𝔤 : spec(ad_X) ∩ 2πi(ℤ\\{0}) = ∅}
y retorna la distancia espectral mínima a los polos de β.
"""
function check_domain_U(ctx::LieAlgebraContext, w::AbstractVector{Float64}; tol::Float64=1e-6)
    eigs = eigvals(ad_matrix(ctx, w))
    min_dist = Inf
    for λ in eigs
        # Entero no nulo más cercano sobre el eje imaginario
        k = round(Int, imag(λ) / (2π))
        if k == 0
            # Distancia a ±2πi
            d_pos = abs(λ - 2π * im)
            d_neg = abs(λ + 2π * im)
            min_dist = min(min_dist, d_pos, d_neg)
        else
            min_dist = min(min_dist, abs(λ - 2π * k * im))
        end
    end
    return (in_U = min_dist > tol, min_pole_dist = min_dist, eigenvalues = eigs)
end

"""
    jacobian_T_alpha(ctx, w, α; eps_step=1e-30) -> Matrix{Float64}

Calcula el Jacobiano exacto ∂/∂w [T(w) α] ∈ ℝ^{d×d} mediante diferenciación
por paso complejo (sin error de cancelación sustractiva).
"""
function jacobian_T_alpha(
    ctx::LieAlgebraContext,
    w::AbstractVector{Float64},
    α::AbstractVector{Float64};
    eps_step::Float64 = 1e-30
)
    d = ctx.dim
    J = zeros(Float64, d, d)
    wc = ComplexF64.(w)
    αc = ComplexF64.(α)
    for r in 1:d
        wc[r] += eps_step * im
        val = T_operator(ctx, wc) * αc
        J[:, r] .= imag.(val) ./ eps_step
        wc[r] = w[r]
    end
    return J
end

end