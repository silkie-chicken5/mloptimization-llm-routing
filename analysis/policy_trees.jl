# Main experiment: for each lambda scenario in config.toml, fit the optimal and greedy policy trees
# (tuned on val) and compare them on the test set with the best single model, the cheapest model
# and the oracle.
#
# Writes to results/: comparison.csv, test_scores_by_scenario.csv, outcomes_by_method.csv,
# routing_by_task.csv, test_picks.csv (used by bootstrap.py) and one tree diagram per scenario.
#
# Run from the repo root:  julia +1.11.6/IAI/3.2.2 analysis/policy_trees.jl

# ------------------- Setup -------------------
using CSV, DataFrames, TOML, Statistics, CategoricalArrays

root = dirname(@__DIR__)
include(joinpath(@__DIR__, "baselines.jl"))
cfg = TOML.parsefile(joinpath(root, "config.toml"))

data = load_data(root)
prompts, pairs, X, model_names = data.prompts, data.pairs, data.X, data.model_names
quality_of, dollars_of, carbon_of, wh_of = data.quality_of, data.dollars_of, data.carbon_of, data.wh_of

# train/val/test masks
splits = Dict(s => prompts.split .== s for s in ["train", "val", "test"])
train, val = splits["train"], splits["val"]
test_rows = findall(splits["test"])

# Filled in scenario by scenario, then stacked and written out at the end
outcome_tables = DataFrame[]   # quality, $ and CO2 of each method's test picks
pick_tables = DataFrame[]      # every method's test picks, for bootstrap.py
routing_tables = DataFrame[]   # share of test prompts each tree sends to each model, by task

# The cheapest model doesn't depend on lambda, so pick it once
cheapest = cheapest_model(pairs, prompts.sample_id[train])
println("cheapest model (train): ", cheapest)


# ---------- Run every scenario ----------
results = DataFrame()
# Run scenarios in order of total weight (lambda_dollar + lambda_carbon), smallest first
scenario_names = collect(keys(cfg["lambdas"]))
scenarios = sort(scenario_names, by = name -> cfg["lambdas"][name]["dollar"] + cfg["lambdas"][name]["carbon"])

for scenario in scenarios
    lam = cfg["lambdas"][scenario]
    println("\n===== $scenario (lambda dollar = $(lam["dollar"]), carbon = $(lam["carbon"])) =====")
    rewards = CSV.read(joinpath(root, "data", "processed", "rewards_$scenario.csv"), DataFrame)
    @assert prompts.sample_id == rewards.sample_id   # rows must line up with X before we drop the id
    R = select(rewards, Not(:sample_id))

    println("optimal tree:")
    opt = tune_tree(X, R, train, val, cfg; localsearch = true)

    # The greedy tree gets the same depth as the optimal one, so the comparison is like for like
    println("greedy CART, depth fixed at $(opt.depth):")
    greedy = tune_tree(X, R, train, val, cfg; localsearch = false, depths = [opt.depth])

    best_single = best_single_model(R[train, :])

    # Each method's mean reward on any set of rows
    methods = [
        ("optimal_tree", "", opt.depth, opt.minbucket, rows -> avg_reward(opt.lnr, X[rows, :], R[rows, :])),
        ("greedy_tree", "", greedy.depth, greedy.minbucket, rows -> avg_reward(greedy.lnr, X[rows, :], R[rows, :])),
        ("best_single", best_single, missing, missing, rows -> fixed_model_reward(R[rows, :], best_single)),
        ("cheapest", cheapest, missing, missing, rows -> fixed_model_reward(R[rows, :], cheapest)),
        ("oracle", "", missing, missing, rows -> oracle_reward(R[rows, :])),
    ]

    for (method, model, depth, minbucket, score) in methods
        push!(results, (
            scenario = scenario, lambda_dollar = lam["dollar"], lambda_carbon = lam["carbon"],
            method = method, model = model,
            depth = depth, minbucket = minbucket,
            train = score(train), val = score(val), test = score(splits["test"]),
        ); promote = true)
    end

    # ---- Quality, dollars and CO2 of each method's picks on the test rows ----
    n_test = length(test_rows)
    picks_by_method = [
        "optimal_tree" => tree_picks(opt.lnr, X[test_rows, :]),
        "greedy_tree"  => tree_picks(greedy.lnr, X[test_rows, :]),
        "best_single"  => fill(best_single, n_test),
        "cheapest"     => fill(cheapest, n_test),
        "oracle"       => names(R)[argmax.(eachrow(Matrix(R[test_rows, :])))],  # best model per test prompt, in hindsight
    ]

    outcome_rows = DataFrame(method = String[], quality = Float64[],
                             dollars_per_1k = Float64[], kg_co2_per_1k = Float64[])
    for (method, picks) in picks_by_method
        @assert all(in(model_names), picks) "unexpected model names from $method: $(unique(picks))"
        quality = picked_mean(quality_of, test_rows, picks, model_names)
        dollars = picked_mean(dollars_of, test_rows, picks, model_names)
        carbon_dollars = picked_mean(carbon_of, test_rows, picks, model_names)
        wh = picked_mean(wh_of, test_rows, picks, model_names)

        # Sanity check: these pieces must add back up to the test reward computed above
        julia_test = only(results[(results.scenario .== scenario) .& (results.method .== method), :test])
        rebuilt = quality - lam["dollar"] * dollars - lam["carbon"] * carbon_dollars
        @assert abs(rebuilt - julia_test) < 1e-6 "picks for $method do not reproduce its test reward"

        push!(outcome_rows, (method, quality, dollars * 1000,
                             wh / 1000 * cfg["grid_intensity"] * 1000))  # Wh -> kWh -> kg CO2, per 1,000 queries
        push!(pick_tables, DataFrame(scenario = scenario, method = method,
                                     sample_id = prompts.sample_id[test_rows], model = picks))
    end

    # Compare with the best single model (positive "saved" = cheaper / cleaner than best single)
    base = only(eachrow(outcome_rows[outcome_rows.method .== "best_single", :]))
    outcome_rows.quality_retained = outcome_rows.quality ./ base.quality
    outcome_rows.dollars_saved_per_1k = base.dollars_per_1k .- outcome_rows.dollars_per_1k
    outcome_rows.kg_co2_saved_per_1k = base.kg_co2_per_1k .- outcome_rows.kg_co2_per_1k
    insertcols!(outcome_rows, 1, :scenario => scenario)
    push!(outcome_tables, outcome_rows)

    # ---- Where each tree routes the test prompts, per task (and overall) ----
    test_tasks = String.(prompts.task[test_rows])
    for (method, picks) in picks_by_method[1:2]   # optimal_tree, greedy_tree
        for task in vcat(sort(unique(test_tasks)), "all")
            idx = task == "all" ? trues(length(picks)) : test_tasks .== task
            for m in model_names
                n = count(==(m), picks[idx])
                push!(routing_tables, DataFrame(scenario = scenario, method = method, task = task, model = m,
                                                n_prompts = n, share = n / count(idx)))
            end
        end
    end

    println("leaves (raw / merged): optimal $(merged_leaf_count(opt.lnr) |> m -> "$((IAI.get_num_nodes(opt.lnr) + 1) ÷ 2) / $m"), ",
        "greedy $((IAI.get_num_nodes(greedy.lnr) + 1) ÷ 2) / $(merged_leaf_count(greedy.lnr))")

    # Interactive tree diagrams you can open in a browser
    IAI.write_html(joinpath(root, "results", "tree_$scenario.html"), opt.lnr)
    IAI.write_html(joinpath(root, "results", "greedy_tree_$scenario.html"), greedy.lnr)
end

# Share of the oracle's gain each method captures over the best single model:
# (method - best single) / (oracle - best single). 0 = no better than one model, 1 = as good as the oracle.
transform!(groupby(results, :scenario),
    [:method, :test] => ((m, t) -> begin
        single, oracle = t[m .== "best_single"][1], t[m .== "oracle"][1]
        (t .- single) ./ (oracle - single)
    end) => :share_oracle_gain)

CSV.write(joinpath(root, "results", "comparison.csv"), results)

# Wide summary: one row per scenario, one test-reward column per method
# (lambda_quality = 1 since reward = quality - lambda_dollar * dollars - lambda_carbon * carbon)
scores = unstack(results, [:scenario, :lambda_dollar, :lambda_carbon], :method, :test)
insertcols!(scores, 2, :lambda_quality => 1)
CSV.write(joinpath(root, "results", "test_scores_by_scenario.csv"), scores)

CSV.write(joinpath(root, "results", "routing_by_task.csv"), vcat(routing_tables...))

all_outcomes = vcat(outcome_tables...)
CSV.write(joinpath(root, "results", "outcomes_by_method.csv"), all_outcomes)

CSV.write(joinpath(root, "results", "test_picks.csv"), vcat(pick_tables...))

println("\n===== Quality, dollars and CO2 on the test rows =====")
show(transform(all_outcomes, names(all_outcomes, Real) .=> (c -> round.(c, digits = 4)), renamecols = false),
     allrows = true, allcols = true)
println()

println("\n===== Comparison (fit on train, tuned on val, reported on test) =====")
show(transform(results, [:train, :val, :test, :share_oracle_gain] .=> (c -> round.(c, digits = 4)), renamecols = false),
     allrows = true, allcols = true)
println()
