# Walker2D and Hopper share the same planar SHAC solver and adjoint.
include("hopper_shac.jl")
using DojoEnvironments: get_mechanism

const WALKER_FIELDS = split("x,height,pitch,thigh,leg,foot,thigh_left,leg_left,foot_left,vx,vz,omega,dthigh,dleg,dfoot,dthigh_left,dleg_left,dfoot_left", ',')
function walker_env(;hz=20,substeps=1)
    hz > 0 && substeps > 0 || throw(ArgumentError("positive Hz and substeps required"))
    dt = 1/(hz*substeps)
    native = get_mechanism(:walker; timestep=dt,input_scaling=dt,gravity=-9.81,
        parse_springs=false,springs=0.,parse_dampers=false,dampers=[0.;fill(.1,6)],
        contact_body=false,contact_feet=false)
    limbs = (:thigh,:leg,:foot,:thigh_left,:leg_left,:foot_left)
    HopperTask.planar_env(native,dt,substeps,limbs,(:foot,:foot_left),1.)
end

walker_fallen(x) = !(-.45 < x[2] < .75 && abs(x[3]) < 1.)
function walker_step!(e,x,a;gradients=false)
    length(x)==18 && length(a)==6 || throw(DimensionMismatch("Walker2D state/action"))
    HopperTask.planar_step!(e,x,a,100.,walker_fallen;gradients)
end

function walker_reset(rng)
    x = .1 .* (rand(rng,18) .- .5)
    x[2] *= .2
    x[[3,6,9]] .*= .5
    x[[4,5,7,8]] .= .0225 .+ .35 .* x[[4,5,7,8]]
    x
end

# Only physics collection is parallel. Each lane owns its solver and RNG.
# Gather in lane order before computing normalization, losses or gradients.
function collect_walker!(lanes,actor,mu,sigma,cfg,remaining,task)
    if Threads.nthreads()==1 || remaining < cfg.horizon*length(lanes)
        return collect_hopper!(lanes,actor,mu,sigma,cfg,remaining,task)
    end
    workers = map(lanes) do lane
        Threads.@spawn collect_hopper!([lane],actor,mu,sigma,cfg,cfg.horizon,task)
    end
    batches = fetch.(workers)
    function combine(field)
        data = getproperty.(batches,field)
        field===:attempted && return sum(data)
        cat(data...;dims=ndims(first(data)))
    end
    names = keys(first(batches))
    NamedTuple{names}(map(combine,names))
end

const WALKER_TASK = (;env=walker_env,reset=walker_reset,step=walker_step!,
    format="dojo_walker2d_shac_policy_v1",fields=WALKER_FIELDS,collect_batch! = collect_walker!)

if abspath(PROGRAM_FILE) == @__FILE__
    hopper_main(ARGS,WALKER_TASK)
end
