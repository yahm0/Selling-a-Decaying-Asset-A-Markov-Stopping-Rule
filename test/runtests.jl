# Run from the repo root with:  julia --project=. test/runtests.jl
# Every number reported in paper/markov-stopping.tex is asserted here.

using Test
using LinearAlgebra: dot, eigvals
using Random: MersenneTwister
using Statistics: mean, std, quantile

include(joinpath(@__DIR__, "..", "src", "MarkovStopping.jl"))
using .MarkovStopping

const s = example_solver()
const V, policy = solve(s)
const optimal = mean(V[1, :])

@testset "Markov environment" begin
    P = s.asset.P
    dist = stationary_distribution(s.asset)
    @test sum(dist) ≈ 1
    @test all(dist .> 0)
    @test P' * dist ≈ dist
    @test dist ≈ [0.1445, 0.2849, 0.3051, 0.1869, 0.0787] atol = 1e-4
    @test sort(real.(eigvals(P))) ≈ [0.0808, 0.1801, 0.3595, 0.6795, 1.0] atol = 1e-4
    @test slem(s.asset) ≈ 0.6795 atol = 1e-4
    @test dot(dist, s.R) ≈ 55.41 atol = 5e-3
    d = convergence_profile(s.asset; n_max = 30)
    @test d[30] / d[29] ≈ slem(s.asset) atol = 1e-6      # the rate holds in the limit,
    @test !isapprox(d[2] / d[1], slem(s.asset); atol = 1e-2)  # not from the first step
    @test_throws AssertionError MarkovAsset([0.5 0.4; 0.2 0.2])
end

@testset "Optimal stopping" begin
    @test V[s.T + 1, :] == s.R
    @test all(policy[s.T + 1, :] .== 1)
    @test V[1, :] ≈ [53.35, 57.25, 64.68, 80.0, 100.0] atol = 5e-3
    @test optimal ≈ 71.06 atol = 5e-3
    @test mean(s.R) == 60
    @test cutoffs(policy) == [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 0]
    @test policy_value(s, policy) ≈ V[1, :]
end

@testset "Threshold theorem" begin
    @test is_stochastically_monotone(s.asset)
    @test !is_stochastically_monotone(MarkovAsset([0.0 1.0; 1.0 0.0]))
    @test one_step_gain(s) ≈ [10, 2, -3, -9, -18]
    D = V .- s.R'
    @test all(diff(D; dims = 2) .<= 1e-12)               # nonincreasing in the state
    @test all(diff(D; dims = 1) .<= 1e-12)               # nonincreasing in time
    @test all(issorted, eachrow(policy))
    @test all(myopic_policy(s) .>= policy)               # look-ahead never sells later
    @test myopic_policy(s)[s.T, :] == policy[s.T, :]     # and agrees one step before T
end

@testset "Baselines and simulation" begin
    myopic = policy_value(s, myopic_policy(s))
    @test myopic ≈ [51.27, 54.71, 60, 80, 100] atol = 5e-3
    @test mean(myopic) ≈ 69.20 atol = 5e-3
    @test 100 * (optimal / 60 - 1) ≈ 18.4 atol = 0.05
    @test 100 * (optimal / mean(myopic) - 1) ≈ 2.7 atol = 0.05
    x = simulate(MersenneTwister(1), s, policy, 1_000_000)
    @test mean(x) ≈ 71.09 atol = 5e-3
    @test abs(mean(x) - optimal) < 1.96 * std(x) / sqrt(length(x))
    @test 1.96 * std(x) / sqrt(length(x)) ≈ 0.05 atol = 5e-3
end

@testset "Holding cost" begin
    myopic_loss(c) = (q = example_solver(; c); mean(solve(q)[1][1, :]) - mean(policy_value(q, myopic_policy(q))))
    @test myopic_loss(3.999) ≈ 0 atol = 1e-9             # the loss jumps at c = 4
    @test myopic_loss(4) ≈ 2.74 atol = 5e-3
    table = [
        (0, 79.31, 32.2, 9.5, 4), (1, 75.08, 25.1, 6.0, 3), (2, 71.06, 18.4, 2.7, 3),
        (4, 65.94, 9.9, 4.3, 2), (6, 62.71, 4.5, 0.5, 2), (8, 61.60, 2.7, 0.0, 1),
        (12, 60.00, 0.0, 0.0, 0),
    ]
    for (c, value, over_immediate, over_myopic, cutoff) in table
        q = example_solver(; c)
        W, p = solve(q)
        o, m = mean(W[1, :]), mean(policy_value(q, myopic_policy(q)))
        @test o ≈ value atol = 5.1e-3
        @test 100 * (o / 60 - 1) ≈ over_immediate atol = 0.051
        @test 100 * (o / m - 1) ≈ over_myopic atol = 0.051
        @test cutoffs(p)[1] == cutoff
    end
end

@testset "Estimated chain" begin
    table = [(10, 69.04, 63.11, 66.77), (25, 70.20, 69.02, 67.94), (50, 70.58, 69.17, 68.22),
        (100, 70.78, 69.20, 68.62), (500, 71.02, 70.91, 69.17)]
    for (n, average, low, one_period) in table
        rng = MersenneTwister(n)
        pairs = map(1:4000) do _
            q = DynamicStoppingSolver(estimate_chain(rng, s.asset, n), s.R, s.c, s.T)
            mean(policy_value(s, solve(q)[2])), mean(policy_value(s, myopic_policy(q)))
        end
        vals, simple = first.(pairs), last.(pairs)
        @test mean(simple) ≈ one_period atol = 5.1e-3    # one-period rule from the same estimates
        @test mean(vals) ≈ average atol = 5.1e-3
        @test quantile(vals, 0.05) ≈ low atol = 5.1e-3
        @test maximum(vals) <= optimal + 1e-9            # no rule beats the optimal one
    end
end
