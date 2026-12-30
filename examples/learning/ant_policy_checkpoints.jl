using Statistics, TOML
using FileWatching.Pidfile: mkpidlock

const ANT_BEST_REWARD_WINDOW = 50

# Each numbered checkpoint is immutable after publication. Independent hard links
# keep the complete best/final snapshots even if the numbered files are archived.
function publish_checkpoint_link(dir, name, source)
    target = joinpath(dir, name)
    if isfile(target) && samefile(source, target)
        return
    end
    mktempdir(dir) do tmp
        link = joinpath(tmp, name)
        hardlink(source, link)
        Base.Filesystem.rename(link, target)
    end
end

function publish_policy_checkpoints(dir, through::Union{Nothing,Int}=nothing; final::Bool=false)
    mkpidlock(joinpath(dir, ".policy-checkpoints.pid"); stale_age=60) do
        write_policy_checkpoints(dir, through, final)
    end
end

function write_policy_checkpoints(dir, through, final)
    candidates = Dict{Int,String}()
    for name in readdir(dir)
        m = match(r"^checkpoint_update_(\d+)\.jld2$", name)
        isnothing(m) && continue
        u = parse(Int, only(m.captures))
        (isnothing(through) || u <= through) && (candidates[u] = name)
    end
    if isnothing(through)
        isempty(candidates) && return
        through = maximum(keys(candidates))
        metrics = joinpath(dir, "metrics.toml")
        endpoint = joinpath(dir, "final.jld2")
        final = (isfile(metrics) && TOML.parsefile(metrics)["updates"] == through) ||
                (isfile(endpoint) && samefile(endpoint, joinpath(dir, candidates[through])))
    end
    haskey(candidates, through) || error("No numbered checkpoint at update $through in $dir")
    window = ANT_BEST_REWARD_WINDOW
    rewards = fill(NaN, through)
    log = joinpath(dir, "updates.csv")
    if isfile(log)
        open(log) do io
            header = split(readline(io), ',')
            ucol = findfirst(==("update"), header)::Int
            rcol = findfirst(==("rollout_reward_mean"), header)::Int
            for line in eachline(io)
                fields = split(line, ','; limit=max(ucol,rcol)+1)
                u = parse(Int, fields[ucol])
                u > through && break
                u >= 1 || continue
                rewards[u] = parse(Float64, fields[rcol])
                u == through && break
            end
        end
    end
    info = Dict{String,Any}("metric"=>"rollout_reward_mean", "window_updates"=>window,
                            "through_update"=>through)
    for u in sort!(collect(keys(candidates)))
        u < window && continue
        score = mean(@view rewards[u-window+1:u])
        isfinite(score) || continue
        if !haskey(info,"best") || score > info["best"]["score"]
            info["best"] = Dict("update"=>u, "source"=>candidates[u], "score"=>score)
        end
    end
    if final
        info["final"] = Dict("update"=>through, "source"=>candidates[through])
    end
    for role in ("best","final")
        path = joinpath(dir, role * ".jld2")
        if haskey(info, role)
            publish_checkpoint_link(dir, basename(path), joinpath(dir, info[role]["source"]))
        elseif isfile(path)
            rm(path)
        end
    end
    mktempdir(dir) do tmp
        path = joinpath(tmp, "policy_checkpoints.toml")
        open(io -> TOML.print(io, info), path, "w")
        Base.Filesystem.rename(path, joinpath(dir, basename(path)))
    end
    info
end

# Backfill a historical or already running process without changing its training.
if abspath(PROGRAM_FILE) == @__FILE__
    for dir in ARGS
        publish_policy_checkpoints(dir)
    end
end
