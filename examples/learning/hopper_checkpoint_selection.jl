# Reuse Ant's 50-update window and its atomic publication of immutable policy weights.
include("ant_policy_checkpoints.jl")

# Each lane contributes its horizon return, including any valid prefix before
# failure. The rollout collector initializes the unused suffix rewards to zero.
hopper_rollout_reward(rewards,envs) = sum(rewards)/envs

function hopper_window_score(rewards,update)
    update < ANT_BEST_REWARD_WINDOW && return missing
    score = mean(@view rewards[update-ANT_BEST_REWARD_WINDOW+1:update])
    isfinite(score) ? score : missing
end

function rank_hopper_candidate(dir,path,rewards,update,best)
    score = hopper_window_score(rewards,update)
    if !ismissing(score) && (best===nothing || score>best.score)
        publish_checkpoint_link(dir,"policy_best.jls",path)
        return (;update,score)
    end
    best
end
