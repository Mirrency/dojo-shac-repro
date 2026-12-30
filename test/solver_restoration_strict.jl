using Test, Dojo

# Mixed contact/joint-limit regression state. With the former 10*btol
# intermediate certificate, restoration returned early at bilinear 1.71e-4;
# the outer Newton solve then stalled. The default must continue until btol.
state = [-0.0010662929914723664, 0.004728511901186841, 0.36300066949643006,
    -7.556042622940215e-6, -1.745668654799536e-6, 0.00831250798301912,
    -0.00010338523033284145, -0.000318820116851342, 0.0033293680690382743,
    0.0005057070871363828, 0.0002605335462185933, 0.015011197097576895,
    0.025879872817993508, -0.01981402125511542, 0.5236451760411724,
    0.0006397186235613496, -0.13969146203824775, -0.020964425522874246,
    -0.5236351996745374, -0.00048073694172651556, 0.057641869893016895,
    -0.020636407115913854, -0.5236744028944624, -0.0005107570954444409,
    -0.10532060636066427, -0.02007755116773416, 0.523662849678953,
    -0.0015702132817835006]
action = [-0.6866368651390076, 0.15374937653541565, -0.588595986366272,
    -0.025477496907114983, -0.6600887775421143, -0.12759271264076233,
    0.23699383437633514, -0.030401432886719704]
cfg = AntDFlexCompatConfig(episode_length=1000, timestep=1/60,
    physics_substeps=1, dampers=50., springs=25., action_scale=1.,
    action_mode="dflex", reward_mode="ars_velocity")

@test SolverOptions().restoration_btol_factor == 1.0
strict_opts = SolverOptions(rtol=1e-6, btol=1e-4, max_iter=1000)
result = ant_checked_transition!(ant_dflex_make_environment(cfg), state, action;
    cfg=cfg, gradients=false, opts=strict_opts)
@test result.max_residual <= strict_opts.rtol
@test result.max_bilinear <= strict_opts.btol

# Keep the old relaxed behavior available only as an explicit diagnostic
# control; this captured state demonstrates why it cannot be the default.
relaxed_opts = SolverOptions(rtol=1e-6, btol=1e-4, max_iter=1000,
    restoration_btol_factor=10.0)
@test_throws AntSimulationError ant_checked_transition!(ant_dflex_make_environment(cfg),
    state, action; cfg=cfg, gradients=false, opts=relaxed_opts)
