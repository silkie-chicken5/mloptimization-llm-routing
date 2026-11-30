# Shared code for the Julia scripts: loading the processed data, the baseline routers
# we compare the policy trees against, scoring helpers, and the tree tuning loop.
# Not run on its own; policy_trees.jl, sweep_lambda.jl and depth_comparison.jl include it.

using CSV, DataFrames, Statistics, CategoricalArrays

# ------- Loading the data -------
"Drop the provider prefix, e.g. \"meta/llama-2-70b-chat\" -> \"llama-2-70b-chat\", to match the reward column names."
short_name(model) = String(split(model, "/")[end])

"""
    load_data(root)

Read prompts.csv and pairs.csv from data/processed and build everything the scripts share:
the tree features `X` (every prompts.csv column except the id and split, with `task` categorical),
the short model names, and one prompts x models matrix per outcome (quality, dollar cost,
carbon cost in dollars, and Wh). All matrices follow the row order of prompts.csv.
"""
function load_data(root)
    prompts = CSV.read(joinpath(root, "data", "processed", "prompts.csv"), DataFrame)
    pairs = CSV.read(joinpath(root, "data", "processed", "pairs.csv"), DataFrame;
                     select = [:sample_id, :model, :quality, :cost, :wh, :carbon_cost])

    X = select(prompts, Not([:sample_id, :split]))
    X.task = categorical(X.task)

    pairs.model_short = short_name.(pairs.model)
    model_names = sort(unique(pairs.model_short))

    return (
        prompts = prompts,
        pairs = pairs,
        X = X,
        model_names = model_names,
        quality_of = outcome_matrix(pairs, prompts.sample_id, :quality, model_names),
        dollars_of = outcome_matrix(pairs, prompts.sample_id, :cost, model_names),
        carbon_of  = outcome_matrix(pairs, prompts.sample_id, :carbon_cost, model_names),
        wh_of      = outcome_matrix(pairs, prompts.sample_id, :wh, model_names),
    )
end

# ------- Reward calculation -------
"Upper bound: mean reward if every prompt went to the model that turned out best for it (not achievable in practice)."
oracle_reward(R) = mean(maximum.(eachrow(Matrix(R))))

"Mean reward of the models a fitted tree picks for the rows of `X`."
avg_reward(lnr, X, R) = mean(IAI.predict_outcomes(lnr, X, R))

"Mean reward of sending every prompt to one fixed model."
fixed_model_reward(R, model) = mean(R[!, model])

# ------- Model picking -------
"Baseline: the model with the highest mean reward on the training rows."
best_single_model(R_train) = argmax(name -> mean(R_train[!, name]), names(R_train))

"""
    cheapest_model(pairs, train_ids)

Baseline: the model with the lowest mean dollar + carbon cost over the training prompts.
It ignores quality and lambda, so it is the same model in every scenario.
"""
function cheapest_model(pairs, train_ids)
    ids = Set(train_ids)
    p = filter(row -> row.sample_id in ids, pairs)
    costs = combine(groupby(p, :model), [:cost, :carbon_cost] => ((c, cc) -> mean(c .+ cc)) => :total_cost)
    return short_name(costs.model[argmin(costs.total_cost)])
end

# ------- Outcome lookups (for quality / dollars / CO2 of each method's picks) -------
"""
    outcome_matrix(pairs, prompt_ids, column, model_names)

Turn one column of pairs.csv (e.g. :quality) into a prompts x models matrix,
with rows in the order of `prompt_ids` and columns in the order of `model_names`.
Fails if any prompt is missing a value for some model.
"""
function outcome_matrix(pairs, prompt_ids, column, model_names)
    wide = unstack(pairs, :sample_id, :model_short, column)
    wide = leftjoin(DataFrame(sample_id = prompt_ids), wide, on = :sample_id)
    M = Matrix(wide[:, model_names])
    @assert !any(ismissing, M) "missing outcomes for column $column"
    return Float64.(M)
end

"""
    picked_mean(outcomes, rows, picks, model_names)

Average of an outcome matrix when each row in `rows` goes to the model in `picks`
(one pick per row, given by name).
"""
function picked_mean(outcomes, rows, picks, model_names)
    col = Dict(name => j for (j, name) in enumerate(model_names))
    return mean(outcomes[row, col[model]] for (row, model) in zip(rows, picks))
end

"Model names a fitted tree recommends for the rows of `X` (IAI.predict can return a tuple; the picks come first)."
function tree_picks(lnr, X)
    p = IAI.predict(lnr, X)
    p = p isa Tuple ? p[1] : p
    return String.(p)
end

# ------- Tree tuning -------
"""
    tune_tree(X, R, train, val, cfg; localsearch, depths, verbose)

Grid search over max_depth and minbucket (grids from [tree] in config.toml). Each tree is fit on
the `train` rows and scored on the `val` rows; the one with the best validation reward is returned
as (score, lnr, depth, minbucket).

`localsearch = true` gives the optimal policy tree, `false` the greedy CART-style tree.
`depths` defaults to the config grid; pass a single depth to fix it.
cp is set to 0 because depth and minbucket already control the tree size.
"""
function tune_tree(X, R, train, val, cfg; localsearch, depths = cfg["tree"]["max_depth"], verbose = true)
    best = (score = -Inf, lnr = nothing, depth = 0, minbucket = 0)
    for depth in depths, minbucket in cfg["tree"]["minbucket"]
        lnr = IAI.OptimalTreePolicyMaximizer(
            max_depth = depth,
            minbucket = minbucket,
            cp = 0,
            localsearch = localsearch,
            random_seed = cfg["seed"],
        )
        IAI.fit!(lnr, X[train, :], R[train, :])

        val_score = avg_reward(lnr, X[val, :], R[val, :])
        if verbose
            train_score = avg_reward(lnr, X[train, :], R[train, :])
            println("  depth=$depth minbucket=$minbucket  train=$(round(train_score, digits=3))  val=$(round(val_score, digits=3))")
        end

        if val_score > best.score
            best = (score = val_score, lnr = lnr, depth = depth, minbucket = minbucket)
        end
    end
    return best
end

"""
Collapse a policy tree: if both sides of a split send every prompt to the same model,
the split does nothing, so count that subtree as one leaf.
Returns (model, leaves). `model` is the single model the subtree sends prompts to,
or `nothing` if it uses more than one.
"""
function collapse(lnr, node)
    if IAI.is_leaf(lnr, node)
        model = IAI.get_policy_treatment_rank(lnr, node)[1]   # the model this leaf prescribes
        return (model, 1)
    end

    lower_model, lower_leaves = collapse(lnr, IAI.get_lower_child(lnr, node))
    upper_model, upper_leaves = collapse(lnr, IAI.get_upper_child(lnr, node))

    if lower_model !== nothing && lower_model == upper_model
        return (lower_model, 1)
    end
    return (nothing, lower_leaves + upper_leaves)
end

"Number of leaves after merging splits that don't change the prescribed model."
merged_leaf_count(lnr) = collapse(lnr, 1)[2]   # node 1 is the root
