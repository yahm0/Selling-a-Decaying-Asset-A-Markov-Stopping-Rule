# Prints every number reported in the paper.
# Run with:  julia --project=. scripts/results.jl
using LinearAlgebra: dot, eigvals
using Printf, Random, Statistics
include(joinpath(@__DIR__, "..", "src", "MarkovStopping.jl"))
using .MarkovStopping

const s = example_solver()
const V, policy = solve(s)

println("pi          ", round.(stationary_distribution(s.asset); digits = 4))
println("eigenvalues ", round.(eigvals(s.asset.P); digits = 4))
@printf("pi.R        %.2f\n", dot(stationary_distribution(s.asset), s.R))
println("monotone    ", is_stochastically_monotone(s.asset))
println("gain g      ", round.(one_step_gain(s); digits = 2))
println("V0          ", round.(V[1, :]; digits = 2))
println("cutoffs     ", cutoffs(policy))
opt, naive = mean(V[1, :]), mean(s.R)
my = policy_value(s, myopic_policy(s))
@printf("optimal %.2f  immediate %.2f (%+.1f%%)  myopic %.2f (%+.1f%%)\n",
    opt, naive, 100 * (opt / naive - 1), mean(my), 100 * (opt / mean(my) - 1))
println("myopic V0   ", round.(my; digits = 2))

x = simulate(MersenneTwister(1), s, policy, 1_000_000)
@printf("simulated   %.3f +- %.3f (95%%), sd %.1f\n", mean(x), 1.96 * std(x) / sqrt(length(x)), std(x))

println("\nholding cost: c, optimal, immediate gain %, myopic gain %, cutoffs")
for c in (0, 1, 2, 4, 6, 8, 10, 12)
    q = example_solver(; c)
    W, p = solve(q)
    o, m = mean(W[1, :]), mean(policy_value(q, myopic_policy(q)))
    @printf("%4d %7.2f %6.1f %6.1f  %s\n", c, o, 100 * (o / naive - 1), 100 * (o / m - 1), cutoffs(p))
end

println("\nestimated chain: n per state, mean value, 5th percentile, share of optimal timing gain, one-period rule from the same estimate")
for n in (10, 25, 50, 100, 500)
    rng = MersenneTwister(n)
    pairs = map(1:4000) do _
        q = DynamicStoppingSolver(estimate_chain(rng, s.asset, n), s.R, s.c, s.T)
        mean(policy_value(s, solve(q)[2])), mean(policy_value(s, myopic_policy(q)))
    end
    vals, simple = first.(pairs), last.(pairs)
    @printf("%4d %7.2f %7.2f %6.1f%% %7.2f\n", n, mean(vals), quantile(vals, 0.05), 100 * (mean(vals) - naive) / (opt - naive), mean(simple))
end
