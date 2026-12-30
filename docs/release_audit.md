# Source and license inventory

## Files distributed here

| Component | Source | License and scope |
|---|---|---|
| Dojo engine, original tests and visualization textures | [Dojo.jl 0.7.6 source revision](https://github.com/dojo-sim/Dojo.jl/tree/be7b5183965e2408a176c162b2d08bf9a810de5e) | [MIT](../LICENSE). The engine and tests include modifications. The four files under `assets/` match the upstream revision byte for byte. |
| Solver extensions, Julia SHAC integration, experiment scripts and evaluation starts | Research additions by 刘轩玮 | [MIT](../LICENSE), subject to the upstream notices. |
| Optional nine-link Ant adapter | [Julia adapter](../examples/learning/ant_dflex9_dojo.jl) with numerical model parameters from the Gym-derived Ant model | [OpenAI Gym Ant notice](../LICENSES/Gym-Ant-MIT.txt). The adapter uses the Dojo solver. No XML model or DFlex engine is included. The documented Ant experiment uses the native Dojo model. |

## Dependencies and reference implementations

The [example manifest](../examples/Manifest.toml) points to the local Dojo source and pins DojoEnvironments 0.6.1, tree `a142f8a0bba89c9b223efaaddb7d1e8975a61944`. This matches the [DojoEnvironments directory at the Dojo revision](https://github.com/dojo-sim/Dojo.jl/tree/be7b5183965e2408a176c162b2d08bf9a810de5e/DojoEnvironments), which has its own MIT notice. Julia installs the native Ant, Hopper and Walker model descriptions with that package. No robot URDFs or meshes are bundled. Dependencies and binary artifacts installed by Julia keep their own licenses.

[Mineral](https://github.com/etaoxing/mineral/tree/12a660435e6d71bf05872e5236234d90af02e6fd) served as a reference for SHAC training conventions. Its [top-level MIT notice](../LICENSES/Mineral-MIT.txt) is reproduced for attribution. Some files, including the Python SHAC implementation, carry separate NVIDIA notices. The NVIDIA Source Code License for DiffRL includes redistribution conditions and a non-commercial research or evaluation restriction in sections 3.1–3.3. No external simulator implementation, Python trainer, CUDA source or pretrained policy from those projects is distributed here. References to DFlex in Julia function names identify compatibility conventions.
