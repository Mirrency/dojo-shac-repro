# Dojo + SHAC

Julia code for training locomotion policies with the Short-Horizon Actor-Critic (SHAC) algorithm in the [Dojo](https://github.com/dojo-sim/Dojo.jl) differentiable simulator. The examples cover **Ant, Hopper and Walker2D**. Each task includes a training entry point, a deterministic replay procedure and a fixed set of evaluation starts.

Research code by **刘轩玮**. This repository contains a modified Dojo 0.7.6 source tree. The examples load the copy in this checkout.

## Quick start

Tested on Linux with Julia 1.9.4. The first run downloads Julia dependencies and may spend several minutes compiling them. A CPU is sufficient. Logging to Weights & Biases is off by default.

```bash
git clone https://github.com/Mirrency/dojo-shac-repro.git
cd dojo-shac-repro
julia --startup-file=no scripts/setup.jl
julia --startup-file=no --threads=1 --project=examples scripts/smoke_test.jl
```

The smoke test trains Ant for one update in a temporary directory, reloads the saved policy and compares it with a zero-action baseline over a short rollout. For the simulator and solver tests, run the following command.

```bash
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

## Experiments

| Task | Training and replay | Evaluation starts |
|---|---|---|
| Ant | [Ant guide](docs/reproduction.md) | [CSV](configs/ant_starts.csv) |
| Hopper | [Planar task guide](docs/planar.md) | [CSV](configs/hopper_starts.csv) |
| Walker2D | [Planar task guide](docs/planar.md) | [CSV](configs/walker_starts.csv) |

Training samples a new initial state at reset. Replay evaluates the policy at its training frequency and physics step count. Of the eleven starts, one is nominal and ten are perturbed. The reported pass count uses the ten perturbed starts.

The release covers the Dojo experiments. Run logs, pretrained weights and the separate DFlex comparison stack are excluded. Only load checkpoints from sources you trust.

## License and citation

The [MIT license](LICENSE) retains the original Dojo copyright and covers the research additions. See [NOTICE](NOTICE) and the [source and license inventory](docs/release_audit.md) for the scope of third-party notices. Please cite the [software](CITATION.cff) and the [Dojo and SHAC papers](CITATION.bib) when using this work.
