"""
    MarkovStopping

Finite-horizon optimal stopping for an asset whose quality follows a finite Markov chain.

In state `s` the owner sells for `R[s]`, or pays `c` to hold for one more period. The sale is
forced at time `T`. States are 1-indexed here; the paper numbers them from 0.
"""
module MarkovStopping

using LinearAlgebra: I, eigen, eigvals, norm
using Random: AbstractRNG

export MarkovAsset, stationary_distribution, slem, convergence_profile
export DynamicStoppingSolver, solve, cutoffs, one_step_gain, myopic_policy, policy_value
export is_stochastically_monotone, simulate, estimate_chain
export example_solver

struct MarkovAsset
    P::Matrix{Float64}
    M::Int
    function MarkovAsset(P::AbstractMatrix; atol = 1e-10)
        P = Float64.(P)
        @assert size(P, 1) == size(P, 2) "P must be square"
        @assert all(P .>= -atol) "P must have non-negative entries"
        @assert all(isapprox.(sum(P; dims = 2), 1.0; atol = atol)) "rows must sum to 1"
        new(P, size(P, 1))
    end
end

"Stationary distribution: the left eigenvector of `P` for eigenvalue 1, scaled to sum to 1."
function stationary_distribution(a::MarkovAsset)
    F = eigen(permutedims(a.P))
    v = real.(F.vectors[:, argmin(abs.(F.values .- 1.0))])
    v ./= sum(v)
    @assert all(v .> 0) "chain must be irreducible (stationary distribution > 0)"
    return v
end

"Second-largest eigenvalue modulus: the asymptotic convergence rate."
slem(a::MarkovAsset) = sort(abs.(eigvals(a.P)); rev = true)[2]

"Largest L2 distance between a row of `P^n` and the stationary distribution, for `n = 1:n_max`."
function convergence_profile(a::MarkovAsset; n_max = 50)
    target = stationary_distribution(a)
    Pn = Matrix{Float64}(I, a.M, a.M)
    return map(1:n_max) do _
        Pn = Pn * a.P
        maximum(norm(row .- target) for row in eachrow(Pn))
    end
end

"True when every upper-tail probability is nondecreasing in the current state."
function is_stochastically_monotone(a::MarkovAsset; atol = 1e-12)
    tails = reverse(cumsum(reverse(a.P; dims = 2); dims = 2); dims = 2)
    return all(diff(tails; dims = 1) .>= -atol)
end

struct DynamicStoppingSolver
    asset::MarkovAsset
    R::Vector{Float64}
    c::Float64
    T::Int
    function DynamicStoppingSolver(asset::MarkovAsset, R, c, T)
        R = Float64.(R)
        @assert length(R) == asset.M "R must give one payoff per state"
        @assert c >= 0 && T >= 1
        new(asset, R, Float64(c), Int(T))
    end
end

"The five-state example used in the notebooks and the paper."
function example_solver(; c = 2.0, T = 12, step = 20.0)
    P = [
        0.50 0.40 0.10 0.00 0.00
        0.20 0.45 0.30 0.05 0.00
        0.05 0.25 0.45 0.20 0.05
        0.00 0.10 0.30 0.45 0.15
        0.00 0.05 0.15 0.35 0.45
    ]
    return DynamicStoppingSolver(MarkovAsset(P), step .* (1:5), c, T)
end

"""
    solve(s) -> (V, policy)

Backward induction. Row `t + 1` holds time `t`; `policy` is 1 for SELL and 0 for HOLD.
Ties are broken in favour of selling.
"""
function solve(s::DynamicStoppingSolver)
    V = zeros(s.T + 1, s.asset.M)
    policy = ones(Int, s.T + 1, s.asset.M)           # forced sale at t = T
    V[s.T + 1, :] .= s.R
    for t in (s.T - 1):-1:0
        continuation = -s.c .+ s.asset.P * V[t + 2, :]
        V[t + 1, :] .= max.(s.R, continuation)
        policy[t + 1, :] .= Int.(s.R .>= continuation)
    end
    return V, policy
end

"Smallest selling state at each time, numbered from 0 as in the paper."
cutoffs(policy) = [findfirst(==(1), row) - 1 for row in eachrow(policy)]

"Expected gain from holding exactly one period and then selling, minus selling now."
one_step_gain(s::DynamicStoppingSolver) = -s.c .+ s.asset.P * s.R .- s.R

"One-step look-ahead rule: sell as soon as holding one more period does not pay."
function myopic_policy(s::DynamicStoppingSolver)
    policy = repeat(permutedims(Int.(one_step_gain(s) .<= 0)), s.T + 1)
    policy[s.T + 1, :] .= 1
    return policy
end

"Time-0 value, by state, of following any `policy` when the chain in `s` is the true one."
function policy_value(s::DynamicStoppingSolver, policy)
    v = copy(s.R)
    for t in (s.T - 1):-1:0
        v = ifelse.(policy[t + 1, :] .== 1, s.R, -s.c .+ s.asset.P * v)
    end
    return v
end

draw(rng::AbstractRNG, cdf) = min(searchsortedfirst(cdf, rand(rng)), length(cdf))
row_cdfs(P) = [cumsum(row) for row in eachrow(P)]

"Profit of `n` simulated sales under `policy`, each from a uniformly random starting state."
function simulate(rng::AbstractRNG, s::DynamicStoppingSolver, policy, n)
    cdfs = row_cdfs(s.asset.P)
    return map(1:n) do _
        state, t = rand(rng, 1:s.asset.M), 0
        while policy[t + 1, state] == 0
            state = draw(rng, cdfs[state])
            t += 1
        end
        s.R[state] - s.c * t
    end
end

"Chain estimated from `n` observed transitions out of each state (row-wise frequencies)."
function estimate_chain(rng::AbstractRNG, a::MarkovAsset, n)
    counts = zeros(a.M, a.M)
    for (i, cdf) in enumerate(row_cdfs(a.P)), _ in 1:n
        counts[i, draw(rng, cdf)] += 1
    end
    return MarkovAsset(counts ./ n)
end

end # module
