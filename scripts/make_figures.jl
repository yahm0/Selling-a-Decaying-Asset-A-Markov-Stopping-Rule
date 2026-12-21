# Rebuilds the figures: PNG for the README, PDF for the paper.
# Run with:  julia --project=. scripts/make_figures.jl
ENV["GKSwstype"] = "100"                                 # no display needed
using Plots
include(joinpath(@__DIR__, "..", "src", "MarkovStopping.jl"))
using .MarkovStopping

const FIGDIR = joinpath(@__DIR__, "..", "figures")
const s = example_solver()
const _, policy = solve(s)
default(; fontfamily = "Computer Modern", size = (620, 330), grid = false, framestyle = :box,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)

function save(plt, name)
    savefig(plt, joinpath(FIGDIR, name * ".pdf"))
    plot!(plt; dpi = 200)
    savefig(plt, joinpath(FIGDIR, name * ".png"))
end

plt = heatmap(0:s.T, 0:4, permutedims(policy); color = cgrad([:steelblue, :sandybrown]),
    clims = (0, 1), colorbar = false, xlabel = "time t", ylabel = "quality state s",
    xticks = 0:s.T, yticks = 0:4)
for t in 0:s.T, q in 0:4
    sell = policy[t + 1, q + 1] == 1
    annotate!(plt, t, q, text(sell ? "S" : "H", 10, sell ? :black : :white))
end
save(plt, "policy_heatmap")

d = convergence_profile(s.asset; n_max = 30)
rate = slem(s.asset)
plt = plot(1:30, d; yscale = :log10, marker = :circle, ms = 3, lw = 1.5, color = :steelblue,
    label = "largest row distance", xlabel = "number of periods n",
    ylabel = "L2 distance to stationary", legend = :topright)
plot!(plt, 1:30, d[30] .* rate .^ ((1:30) .- 30); ls = :dash, lw = 1.5, color = :firebrick,
    label = "geometric rate $(round(rate; digits = 3))")
save(plt, "convergence")
