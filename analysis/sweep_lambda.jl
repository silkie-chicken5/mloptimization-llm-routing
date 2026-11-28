# Lambda sweep for the tradeoff plots: for each lambda in [sweep] in config.toml, fit the trees
# and record the quality, dollars and CO2 of each method's picks on the val and test sets.
# Lambdas are fixed inputs here (not tuned); for each one, the trees' depth and minbucket are
# tuned on val exactly as in policy_trees.jl.
#
# Writes results/lambda_sweep.csv, which make_plots.py reads.
#
# Run from the repo root:  julia +1.11.6/IAI/3.2.2 --project=. analysis/sweep_lambda.jl

# ------------------- Setup -------------------
using CSV, DataFrames, TOML, Statistics, CategoricalArrays

root = dirname(@__DIR__)
include(joinpath(@__DIR__, "baselines.jl"))
cfg = TOML.parsefile(joinpath(root, "config.toml"))

data = load_data(root)
prompts, X, model_names = data.prompts, data.X, data.model_names
quality_of, dollars_of, carbon_of, wh_of = data.quality_of, data.dollars_of, data.carbon_of, data.wh_of

train, val = prompts.split .== "train", prompts.split .== "val"
test_rows = findall(prompts.split .== "test")

"Reward table for one lambda pair, same formula as process_data.py: quality - lambda_dollar * dollars - lambda_carbon * carbon."
reward_table(ld, lc) = DataFrame(quality_of .- ld .* dollars_of .- lc .* carbon_of, model_names)

# Rows each split's metrics are reported on.
# val: use these curves to CHOOSE lambdas. test: report results for lambdas chosen ahead of time.
eval_rows = Dict("val" => findall(val), "test" => test_rows)

"Quality, dollars per 1,000 queries and kg CO2 per 1,000 queries when each of `rows` goes to its model in `picks`."
function outcomes(picks, rows)
    wh = picked_mean(wh_of, rows, picks, model_names)
    return (quality = picked_mean(quality_of, rows, picks, model_names),
            dollars_per_1k = 1000 * picked_mean(dollars_of, rows, picks, model_names),
            kg_co2_per_1k = wh / 1000 * cfg["grid_intensity"] * 1000)  # Wh -> kWh -> kg CO2, per 1,000 queries
end

"Name of the [lambdas] scenario in config.toml with this lambda pair, or \"\" if there isn't one."
scenario_at(ld, lc) = something(findfirst(l -> l["dollar"] == ld && l["carbon"] == lc, cfg["lambdas"]), "")

out = DataFrame()

# Reference points that do not depend on lambda: always sending every prompt to one model
for (split, rows) in eval_rows, m in model_names
    push!(out, (split = split, sweep = "reference", scenario = "", lambda_dollar = missing, lambda_carbon = missing,
                method = "always_model", model = m, depth = missing, minbucket = missing,
                reward = missing, outcomes(fill(m, length(rows)), rows)...); promote = true)
end

# Every (sweep name, lambda_dollar, lambda_carbon) to run
sweeps = vcat([("joint", l, l) for l in cfg["sweep"]["joint"]],
              [("carbon_only", 0, l) for l in cfg["sweep"]["carbon_only"]])
# Named scenarios that fall on neither sweep (e.g. social_efficiency_first) are run too, so they can be plotted
on_sweep = Set((ld, lc) for (_, ld, lc) in sweeps)
for (name, l) in sort(collect(cfg["lambdas"]), by = first)
    (l["dollar"], l["carbon"]) in on_sweep || push!(sweeps, ("off_sweep", l["dollar"], l["carbon"]))
end

for (sweep, ld, lc) in sweeps
    println("$sweep: lambda_dollar = $ld, lambda_carbon = $lc")
    R = reward_table(ld, lc)
    Rm = Matrix(R)

    # trees fit on train, depth/minbucket tuned on val (lambda itself is fixed, never tuned)
    opt = tune_tree(X, R, train, val, cfg; localsearch = true, verbose = false)
    greedy = tune_tree(X, R, train, val, cfg; localsearch = false, depths = [opt.depth], verbose = false)
    best_single = best_single_model(R[train, :])

    for (split, rows) in eval_rows
        oracle = [model_names[argmax(Rm[r, :])] for r in rows]  # best model per prompt, in hindsight
        for (method, model, depth, minbucket, picks) in [
                ("optimal_tree", "", opt.depth, opt.minbucket, tree_picks(opt.lnr, X[rows, :])),
                ("greedy_tree", "", greedy.depth, greedy.minbucket, tree_picks(greedy.lnr, X[rows, :])),
                ("best_single", best_single, missing, missing, fill(best_single, length(rows))),
                ("oracle", "", missing, missing, oracle)]
            push!(out, (split = split, sweep = sweep, scenario = scenario_at(ld, lc),
                        lambda_dollar = ld, lambda_carbon = lc, method = method, model = model,
                        depth = depth, minbucket = minbucket,
                        reward = picked_mean(Rm, rows, picks, model_names),
                        outcomes(picks, rows)...); promote = true)
        end
        # Sanity check: tree picks reproduce IAI's own reward on these rows
        @assert abs(picked_mean(Rm, rows, tree_picks(opt.lnr, X[rows, :]), model_names) -
                    avg_reward(opt.lnr, X[rows, :], R[rows, :])) < 1e-9
    end
end

sort!(out, [:split, :sweep, :lambda_dollar, :lambda_carbon])
CSV.write(joinpath(root, "results", "lambda_sweep.csv"), out)
show(transform(out, names(out, Union{Missing, Float64}) .=> (c -> round.(c, digits = 4)), renamecols = false),
     allrows = true, allcols = true)
println()
