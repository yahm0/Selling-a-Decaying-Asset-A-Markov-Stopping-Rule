# Selling a Decaying Asset: A Markov Stopping Rule

[![CI](https://github.com/yahm0/Selling-a-Decaying-Asset-A-Markov-Stopping-Rule/actions/workflows/ci.yml/badge.svg)](https://github.com/yahm0/Selling-a-Decaying-Asset-A-Markov-Stopping-Rule/actions/workflows/ci.yml)

**[Read the paper (PDF)](paper/markov-stopping.pdf)**

An asset's quality changes at random from one period to the next. The owner can sell now, for a price that depends on quality, or pay a holding cost and wait. The sale is forced at a deadline. When should they sell?

## Results

- **The best rule is a threshold.** Sell when quality is at or above a cutoff. The cutoff never rises as the deadline gets closer. The paper gives two conditions, easy to check, under which this is proved.
- **In the example, it is worth 71.06** (thousand dollars, averaged over starting states). Selling at once earns 60.00. A simpler rule that looks one period ahead earns 69.20, so the optimal rule is 18.4% better than the first and 2.7% better than the second.
- **Estimation error matters.** If the transition probabilities come from only 10 observations per state, the "optimal" rule averages 69.04, slightly worse than the simple rule applied with the true probabilities. Given the same 10 observations, the simple rule averages only 66.77.

![Optimal policy by time and quality](figures/policy_heatmap.png)

The example's parameters are illustrative. They are not fitted to market data.

## Run it

Needs [Julia](https://julialang.org/downloads/) 1.10 or later. Package versions are pinned for 1.12.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl        # checks every number in the paper
julia --project=. scripts/results.jl      # prints them
julia --project=. scripts/make_figures.jl # rebuilds the figures
```

To rebuild the paper, run `latexmk -pdf markov-stopping.tex` in `paper/`.

## What's here

| Path | Contents |
|---|---|
| `paper/` | The paper: LaTeX source, bibliography, PDF |
| `src/MarkovStopping.jl` | The model: backward induction, baselines, simulation |
| `notebooks/` | A Jupyter notebook and an interactive Pluto notebook, both using the module |
| `test/runtests.jl` | Tests |
| `scripts/` | Results, figures and an optional lint check |
| `matlab/check_paper.m` | Independent MATLAB check: solves the example as a linear program (Optimization Toolbox) |

## License

[MIT](LICENSE) © Adam Nuccio
