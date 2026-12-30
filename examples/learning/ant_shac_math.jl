"""SHAC math independent of the simulator; boundaries and discounts are explicit."""
function td_lambda_returns(rewards,next_values,terminateds,truncateds,gamma,lambda,horizon,num_envs;
        valid=nothing)
    0<=lambda<=1 || throw(ArgumentError("lambda must be in [0,1]"))
    valid!==nothing && length(valid)==length(rewards) || valid===nothing ||
        throw(DimensionMismatch("validity length"))
    result=similar(rewards)
    for e in 1:num_envs
        last=e*horizon;first=last-horizon+1
        last_valid=valid===nothing ? last : findlast(valid[first:last])
        last_valid===nothing && (result[first:last].=zero(eltype(result)); continue)
        last_valid=first+last_valid-1;running=next_values[last_valid]
        result[last_valid+1:last].=zero(eltype(result))
        for t in last_valid:-1:first
            valid!==nothing && !valid[t] && (result[t]=zero(eltype(result)); continue)
            v=terminateds[t] ? zero(running) : next_values[t]
            boundary=terminateds[t]||truncateds[t]||t==last_valid
            running=rewards[t]+gamma*(boundary ? v : (1-lambda)*v+lambda*running)
            result[t]=running
        end
    end
    result
end

function clip_gradient_norm!(grads,params,threshold)
    threshold>0 || throw(ArgumentError("gradient threshold must be positive"))
    # Scaled norm avoids overflow even when each finite gradient is near floatmax.
    largest=0.0
    for p in params
        g=grads[p];g===nothing && continue
        all(isfinite,g) || throw(DomainError("nonfinite gradient; optimizer update rejected"))
        largest=max(largest,maximum(abs,g))
    end
    largest==0 && return 0.0
    scaled_sum=0.0
    for p in params
        g=grads[p];g===nothing && continue
        scaled_sum+=sum(x->(Float64(x)/largest)^2,g)
    end
    scaled_norm=sqrt(scaled_sum)
    n=largest*scaled_norm
    if n>threshold
        for p in params
            g=grads[p];g===nothing && continue
            grads[p]=eltype(g).((Float64.(g)./largest).*(threshold/scaled_norm))
        end
    end
    n
end
function update_target!(target,source,alpha)
    for (t,s) in zip(Flux.params(target),Flux.params(source))
        t .= Float32(alpha).*t .+ Float32(1-alpha).*s
    end
end

"""Return the per-transition actor-gradient validity mask.

Older synthetic rollouts and checkpoints do not carry a mask; those represent
the pre-gating contract and therefore remain fully valid.  New worker
rollouts carry `gradient_valids` for active-set branch decisions.
"""
function rollout_valid_mask(rollout,n::Integer)
    base=hasproperty(rollout,:valids) ? Bool.(collect(getproperty(rollout,:valids))) : trues(n)
    length(base)==n || throw(DimensionMismatch("rollout validity length"))
    base
end

"""Return the transition mask used for critic/normalization updates.

`mask_actor` keeps boundary transitions in these updates while
`mask_all` removes them everywhere.  The default preserves the historical
mask when evaluating older synthetic rollouts.
"""
function training_valid_mask(rollout,n::Integer;boundary_policy="none")
    boundary_policy in ("none","mask_actor","mask_all") ||
        throw(ArgumentError("unknown boundary transition policy"))
    base=rollout_valid_mask(rollout,n)
    if boundary_policy=="mask_all" && hasproperty(rollout,:boundary_transitions)
        boundary=Bool.(collect(getproperty(rollout,:boundary_transitions)))
        length(boundary)==n || throw(DimensionMismatch("boundary transition length"))
        base .&= .!boundary
    end
    base
end

"""Mask excess valid transitions while retaining fixed time-major storage."""
function cap_valid_transitions_per_env!(valids,horizon::Integer,num_envs::Integer,cap::Integer;
        boundary_transitions=nothing)
    horizon>0 && num_envs>0 || throw(ArgumentError("horizon and num_envs must be positive"))
    cap>=0 || throw(ArgumentError("transition cap must be nonnegative"))
    length(valids)==horizon*num_envs || throw(DimensionMismatch("validity length"))
    boundary_transitions!==nothing && length(boundary_transitions)==length(valids) ||
        boundary_transitions===nothing || throw(DimensionMismatch("boundary transition length"))
    cap==0 && return 0
    capped=0
    for env in 1:num_envs
        first=(env-1)*horizon+1;last=env*horizon
        ids=findall(view(valids,first:last))
        if length(ids)>cap
            keep=copy(ids[1:cap])
            if boundary_transitions!==nothing
                for boundary_id in ids
                    boundary_transitions[first+boundary_id-1] || continue
                    boundary_id in keep && continue
                    replace_at=findlast(local_id ->
                        !boundary_transitions[first+local_id-1],keep)
                    replace_at===nothing && continue
                    keep[replace_at]=boundary_id
                end
            end
            for local_id in ids
                local_id in keep && continue
                valids[first+local_id-1]=false
                capped+=1
            end
        end
    end
    capped
end

"""Classify a collected batch without silently accepting an empty batch."""
function batch_failure_policy(failed_envs::Integer, num_envs::Integer, threshold::Real)
    num_envs>0 || throw(ArgumentError("num_envs must be positive"))
    0<=failed_envs<=num_envs || throw(ArgumentError("invalid failed environment count"))
    0<=threshold<1 || throw(ArgumentError("failure threshold must be in [0,1)"))
    fraction=failed_envs/num_envs
    (;fraction,skip=fraction>threshold)
end

function gradient_valid_mask(rollout,n::Integer;boundary_policy="none")
    n >= 0 || throw(ArgumentError("transition count must be nonnegative"))
    boundary_policy in ("none","mask_actor","mask_all") ||
        throw(ArgumentError("unknown boundary transition policy"))
    base=rollout_valid_mask(rollout,n)
    if boundary_policy in ("mask_actor","mask_all") && hasproperty(rollout,:boundary_transitions)
        boundary=Bool.(collect(getproperty(rollout,:boundary_transitions)))
        length(boundary)==n || throw(DimensionMismatch("boundary transition length"))
        base .&= .!boundary
    end
    if hasproperty(rollout,:gradient_valids)
        mask=Bool.(collect(getproperty(rollout,:gradient_valids)))
        length(mask)==n || throw(DimensionMismatch("gradient validity length"))
        return base .& mask
    end
    base
end
gradient_valid_count(rollout,n::Integer;boundary_policy="none")=
    count(gradient_valid_mask(rollout,n;boundary_policy))
gradient_skipped_count(rollout,n::Integer;boundary_policy="none")=
    n-gradient_valid_count(rollout,n;boundary_policy)

"""Collect raw observations from valid prefixes only.

Each environment contributes its initial observation plus one observation per
valid transition. A rollout that fails before its first transition contributes
zero columns, rather than an uninitialized/zero placeholder that would bias
the running normalization statistics.
"""
function valid_raw_observations(rollout;boundary_policy="none")
    h=rollout.horizon
    n=length(rollout.rewards)
    n==h*rollout.num_envs || throw(DimensionMismatch("validity length"))
    valid=training_valid_mask(rollout,n;boundary_policy)
    cols=Vector{Matrix{Float32}}()
    for e in 1:rollout.num_envs
        first=(e-1)*h+1;last=e*h;nv=count(valid[first:last])
        rawfirst=(e-1)*(h+1)+1
        if nv==0
            push!(cols,zeros(Float32,size(rollout.raw_observations,1),0))
        else
            push!(cols,rollout.raw_observations[:,rawfirst:rawfirst+nv])
        end
    end
    isempty(cols) ? zeros(Float32,size(rollout.raw_observations,1),0) : hcat(cols...)
end

active_set_switch_count(rollout)=hasproperty(rollout,:active_set_switch_counts) ?
    sum(Int.(getproperty(rollout,:active_set_switch_counts))) : 0
active_set_near_switch_count(rollout)=hasproperty(rollout,:active_set_near_switch_counts) ?
    sum(Int.(getproperty(rollout,:active_set_near_switch_counts))) : 0

const GRADIENT_GATE_HEADER="update,active_set_switch_count,active_set_near_switch_count,switch_rate,near_switch_rate,gradient_valid_count,gradient_skipped_count,skip_rate,actor_update_skipped,boundary_transition_count,capped_transition_count,valid_transition_count,gradient_skip_reasons"

"""Migrate gate CSV columns and truncate rows beyond the resumed checkpoint.
Unavailable historical counters remain empty (unknown), never fabricated zero.
"""
function prepare_gradient_gate_log!(path;resume_update=nothing)
    rows=[GRADIENT_GATE_HEADER]
    if resume_update!==nothing && isfile(path) && filesize(path)>0
        lines=readlines(path);old=split(first(lines),',');new=split(GRADIENT_GATE_HEADER,',')
        for line in lines[2:end]
            values=split(line,',');length(values)==length(old) || error("malformed gradient gate row")
            data=Dict(zip(old,values))
            parse(Int,data["update"])<=resume_update || continue
            push!(rows,join((get(data,key,"") for key in new),','))
        end
    end
    tmp=path*".tmp"
    write(tmp,join(rows,"\n")*"\n");mv(tmp,path;force=true)
    nothing
end

"""Aggregate active-set and gradient-gate statistics for one rollout batch.

The counts are deliberately returned as raw events plus normalized rates.  A
physical control step can contain several solver substeps, so callers should
not interpret `switch_events` as a count of episodes.
"""
function active_set_gate_statistics(rollout,n::Integer;boundary_policy="none")
    n >= 0 || throw(ArgumentError("transition count must be nonnegative"))
    switches=hasproperty(rollout,:active_set_switch_counts) ?
        Int.(collect(getproperty(rollout,:active_set_switch_counts))) : zeros(Int,n)
    near=hasproperty(rollout,:active_set_near_switch_counts) ?
        Int.(collect(getproperty(rollout,:active_set_near_switch_counts))) : zeros(Int,n)
    length(switches)==n || throw(DimensionMismatch("active-set switch count length"))
    length(near)==n || throw(DimensionMismatch("active-set near-switch count length"))
    valid=gradient_valid_mask(rollout,n;boundary_policy)
    boundary_count=hasproperty(rollout,:boundary_transitions) ?
        count(identity,Bool.(collect(getproperty(rollout,:boundary_transitions)))) : 0
    (;total_steps=n,switch_events=sum(switches),near_switch_events=sum(near),
      valid_steps=count(valid),skipped_steps=n-count(valid),
      boundary_transition_count=boundary_count,
      capped_transition_count=hasproperty(rollout,:capped_transition_count) ?
          Int(getproperty(rollout,:capped_transition_count)) : 0,
      switch_rate=n==0 ? 0.0 : sum(switches)/n,
      near_switch_rate=n==0 ? 0.0 : sum(near)/n,
      skip_rate=n==0 ? 0.0 : (n-count(valid))/n,
      skip_reasons=gradient_skip_reason_summary(rollout,n;boundary_policy))
end

"""Compact, deterministic per-update summary of skipped-gradient reasons."""
function gradient_skip_reason_summary(rollout,n::Integer;boundary_policy="none")
    skipped=gradient_skipped_count(rollout,n;boundary_policy)
    skipped==0 && return ""
    reasons=hasproperty(rollout,:gradient_skip_reasons) ?
        string.(collect(getproperty(rollout,:gradient_skip_reasons))) : fill("invalid",n)
    length(reasons)==n || throw(DimensionMismatch("gradient skip reason length"))
    counts=Dict{String,Int}()
    boundary=hasproperty(rollout,:boundary_transitions) ?
        Bool.(collect(getproperty(rollout,:boundary_transitions))) : falses(n)
    for (ok,reason,is_boundary) in zip(gradient_valid_mask(rollout,n;boundary_policy),reasons,boundary)
        ok && continue
        key=is_boundary && boundary_policy in ("mask_actor","mask_all") ? "boundary_transition" :
            (isempty(reason) ? "invalid" : reason)
        counts[key]=get(counts,key,0)+1
    end
    join(("$(key):$(counts[key])" for key in sort!(collect(keys(counts)))),";")
end

"""Negative total bootstrapped return / (horizon * environments), as in mineral."""
function segmented_actor_loss(rewards,next_values,terminated,truncated,gamma,horizon,num_envs;
        valid=nothing)
    valid!==nothing && length(valid)==length(rewards) || valid===nothing ||
        throw(DimensionMismatch("validity length"))
    total=0.0
    count_valid=0
    for e in 1:num_envs
        discount=1.0
        for t in (e-1)*horizon+1:e*horizon
            valid!==nothing && !valid[t] && continue
            count_valid+=1
            total+=discount*rewards[t]
            if terminated[t]||truncated[t]||t==e*horizon
                !terminated[t] && (total+=discount*gamma*next_values[t])
                discount=1.0
            else
                discount*=gamma
            end
        end
    end
    -total/max(count_valid,1)
end

"""Reverse the CLOSED LOOP, with augmented previous-action state if present.

A/B differentiate next state with actions held fixed; P differentiates action
with respect to current state (same noise). r_next differentiates the reward
with respect to next state. Returned dJ/da includes discount weights, but not
the final 1/(N*H) normalization or negative sign.
"""
function closed_loop_action_gradients(A,B,r_next,P,bootstrap,terminated,truncated,gamma,horizon,num_envs;
        r_current=nothing,r_action=nothing,valid=nothing)
    nx=size(A,1);nu=size(B,2);n=size(A,3)
    r_current===nothing && (r_current=zeros(Float64,nx,n))
    r_action===nothing && (r_action=zeros(Float64,nu,n))
    size(r_current)==(nx,n) || throw(DimensionMismatch("r_current shape"))
    size(r_action)==(nu,n) || throw(DimensionMismatch("r_action shape"))
    valid!==nothing && (length(valid)==n || throw(DimensionMismatch("gradient validity length")))
    result=zeros(Float64,nu,n);discounts=ones(Float64,n)
    for e in 1:num_envs
        first=(e-1)*horizon+1;last=e*horizon
        for t in first+1:last
            discounts[t]=(terminated[t-1]||truncated[t-1]) ? 1.0 : discounts[t-1]*gamma
        end
        adj=zeros(Float64,nx)
        for t in last:-1:first
            if valid!==nothing && !valid[t]
                # No derivative is defined for this transition. Stop the
                # adjoint at the boundary so earlier samples do not consume
                # an invalid A/B or contact VJP.
                adj.=0
                continue
            end
            if terminated[t]
                adj.=0
            elseif truncated[t]||t==last
                adj.=discounts[t]*gamma.*bootstrap[:,t]
            end
            q=discounts[t].*r_next[:,t]+adj
            g=B[:,:,t]'*q .+ discounts[t].*r_action[:,t]
            result[:,t].=g
            adj=A[:,:,t]'*q+P[:,:,t]'*g .+ discounts[t].*r_current[:,t]
            all(isfinite,adj) && all(isfinite,g) || throw(DomainError(t,"nonfinite SHAC adjoint"))
        end
    end
    result
end

"""Add explicit action-reward derivatives with the same return discounts.

The dynamics adjoint already carries `discounts[t]`; direct action shaping
must use the identical factor.  Keeping this helper separate makes the
discount contract testable and prevents an un-discounted control penalty from
silently changing SHAC's objective.
"""
function add_discounted_direct_action_gradients!(result,direct,terminated,truncated,gamma,horizon,num_envs)
    size(result)==size(direct) || throw(DimensionMismatch("action gradient shape"))
    n=size(result,2)
    for e in 1:num_envs
        first=(e-1)*horizon+1;last=min(e*horizon,n);discount=1.0
        for t in first:last
            result[:,t].+=discount.*direct[:,t]
            discount=(terminated[t]||truncated[t]) ? 1.0 : discount*gamma
        end
    end
    result
end

function update_running_stats(mu,variance,count,samples)
    n=size(samples,2);m=vec(mean(samples;dims=2));v=vec(var(samples;dims=2,corrected=false))
    total=count+n;delta=m.-mu
    newmu=mu.+delta.*(n/total)
    newvar=(count.*variance+n.*v+(count*n/total).*delta.^2)./total
    Float32.(newmu),Float32.(max.(newvar,0)),total
end

function learning_rate(initial,minimum,update,target_updates,schedule)
    schedule=="constant" && return initial
    schedule=="linear" || throw(ArgumentError("unknown learning rate schedule"))
    initial+(minimum-initial)*(update/target_updates)
end
