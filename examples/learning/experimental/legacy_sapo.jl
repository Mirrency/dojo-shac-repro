# Legacy SAPO compatibility only, NOT verified as mineral SAPO.
function sampled_actor_gradients(actor,critic,observations,raw_actions,noises,rewards,next_values,
        terminateds,truncateds,cfg,log_alpha;horizon,num_envs)
    returns=td_lambda_returns(rewards,next_values,terminateds,truncateds,cfg.gamma,cfg.shac_lambda,horizon,num_envs)
    params=Flux.params(actor)
    Flux.gradient(params) do
        mu=actor(observations);ls=reshape(actor.logstd,:,1)
        lp=vec(sum(-0.5f0.*(((raw_actions.-mu)./exp.(ls)).^2 .+2f0.*ls.+log(2f0*pi));dims=1))
        advantage=returns.-vec(critic(observations))
        entropy=sum(ls.+0.5f0*log(2f0*pi*exp(1f0)))
        -mean(lp.*advantage .+(exp(log_alpha)+cfg.entropy_coef).*entropy)
    end
end

function ant_actor_gradient_dispatch(actor,critic,target,rollout,cfg,log_alpha,obs_mean,obs_std,next_values)
    obs=rollout.observations;action_max=0.
    if cfg.algorithm=="SAPO"
        actor_grads,action_grads=sapo_pathwise_actor_gradients(actor,critic,target,rollout,cfg,obs_mean,obs_std,exp(log_alpha))
        action_max=maximum(abs,action_grads)
    else
        actor_grads,action_grads=shac_actor_gradients(actor,target,rollout,cfg,obs_mean,obs_std)
        action_max=maximum(abs,action_grads)
    end
    actor_grads,action_max
end


ant_legacy_log_alpha(rollout,cfg,log_alpha)=cfg.algorithm=="SAPO" ?
    clamp(log_alpha-cfg.alpha_lr*(mean(rollout.entropies)-4),-5,2) : log_alpha
