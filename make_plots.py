"""Make every figure for the report from the CSVs in results/.

  plot_tradeoffs()  from lambda_sweep.csv (sweep_lambda.jl)
      tradeoff_frontier_<split>.png  quality vs $ and vs CO2, one curve per method across lambda
      tradeoff_relative_<split>.png  % quality lost and % $ / CO2 saved vs always using Yi-34B, across lambda
      Use the *_val figures to choose lambdas; report the *_test figures (test never informs the choice).

  plot_routing()    from routing_by_task.csv (policy_trees.jl)
      routing_by_task_<method>.png   one panel per scenario, one 100% stacked bar per task,
                                     segments = share of test prompts sent to each model

  plot_depth()      from depth_comparison.csv and depth_differences.csv (depth_comparison.jl)
      depth_comparison.png           optimal vs greedy tree at each depth, one column per scenario

Run from anywhere:  python make_plots.py
"""
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
REFERENCE_MODEL = "Yi-34B-Chat"

# Categorical slots 1-5 of the reference palette (validated light mode); neutrals for text and references
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SURFACE = "#fcfcfb"


# ---------- Tradeoff plots ----------

TRADEOFF_STYLE = {
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False,
}
Y_FLOOR = -100   # relative chart: values below this are drawn as off-scale markers

# (x, y) label offsets in points, per x-axis column, to keep annotations from colliding
LABEL_OFFSETS = {
    "dollars_per_1k": {"quality_first": (-40, 22), "balanced": (-5, 30), "monetary_efficiency_first": (-10, -62),
                       "carbon_first": (-40, 22)},
    "kg_co2_per_1k": {"quality_first": (-30, 22), "balanced": (-20, -42), "monetary_efficiency_first": (14, -40),
                      "carbon_first": (-20, 22)},
}
# balanced and monetary_efficiency_first sit close together on the log axis: anchor them on opposite sides
SCENARIO_HA = {"balanced": "right", "monetary_efficiency_first": "left"}
MODEL_LABEL_OFFSET = {"Yi-34B-Chat": (8, 6), "mistral-7b-chat": (8, 4)}
SWEEP_TITLES = {
    "joint": "Joint sweep (λ_dollar = λ_carbon = λ)",
    "carbon_only": "Carbon-only sweep (λ_dollar = 0, λ_carbon = λ)",
}


def lam(df):
    """The swept lambda (lambda_carbon is the swept value in both sweeps)."""
    return df["lambda_carbon"]


def named_scenarios(sweep_df):
    """Where each named config.toml scenario sits on the sweeps, as {sweep: {lambda: scenario}}.

    Read from the scenario column sweep_lambda.jl fills in, so it stays in sync with config.toml.
    Scenarios on neither sweep (sweep == "off_sweep") are drawn separately.
    """
    named = {"joint": {}, "carbon_only": {}}
    rows = sweep_df[(sweep_df["scenario"] != "") & sweep_df["sweep"].isin(named)]
    for _, row in rows.drop_duplicates(["sweep", "lambda_carbon"]).iterrows():
        named[row["sweep"]][int(row["lambda_carbon"])] = row["scenario"]
    return named


def plot_frontier(sweep_df, refs, named, split):
    """Quality vs $ and vs CO2 for every method across lambda, one row of panels per sweep."""
    cost_cols = [("dollars_per_1k", "$ per 1,000 queries", "linear"),
                 ("kg_co2_per_1k", "kg CO₂ per 1,000 queries (log scale)", "log")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)

    for r, sweep in enumerate(["joint", "carbon_only"]):
        d = sweep_df[sweep_df["sweep"] == sweep].sort_values("lambda_carbon")
        for c, (col, xlabel, xscale) in enumerate(cost_cols):
            ax = axes[r, c]
            ax.set_xscale(xscale)

            # single-model references: every model as a hollow marker, labeled
            for _, m in refs.iterrows():
                ax.scatter(m[col], m["quality"], s=60, facecolors="none", edgecolors=MUTED, linewidths=1.5, zorder=2)
                ax.annotate(m["model"], (m[col], m["quality"]), textcoords="offset points",
                            xytext=MODEL_LABEL_OFFSET.get(m["model"], (6, -12)),
                            fontsize=8, color=INK_2)

            # best single model at each lambda (filled square; sits on top of a reference marker)
            bs = d[d["method"] == "best_single"]
            ax.scatter(bs[col], bs["quality"], marker="s", s=70, color=INK_2, edgecolors=SURFACE,
                       linewidths=2, zorder=3, label="Best single model (per λ)")

            # oracle frontier
            o = d[d["method"] == "oracle"]
            ax.plot(o[col], o["quality"], ls="--", lw=1.5, color=MUTED, marker="o", ms=4, zorder=3,
                    label="Oracle (hindsight best per prompt)")

            # tree curves
            for method, color, label in [("optimal_tree", BLUE, "Optimal policy tree"),
                                         ("greedy_tree", ORANGE, "Greedy (CART) policy tree")]:
                t = d[d["method"] == method]
                ax.plot(t[col], t["quality"], lw=2, color=color, marker="o", ms=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4, label=label)

            # label the named scenarios on the optimal tree curve
            t = d[d["method"] == "optimal_tree"]
            for lam_value, name in named[sweep].items():
                pt = t[lam(t) == lam_value]
                if len(pt):
                    ax.annotate(f"{name}\n(λ={lam_value:,})", (pt[col].iloc[0], pt["quality"].iloc[0]),
                                textcoords="offset points", xytext=LABEL_OFFSETS[col].get(name, (12, 20)),
                                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

            # named scenarios on neither sweep (social_efficiency_first: lambda_dollar=1000, lambda_carbon=5000)
            if sweep == "joint":
                off = sweep_df[(sweep_df["sweep"] == "off_sweep") & (sweep_df["method"] == "optimal_tree")]
                for _, pt in off.iterrows():
                    ax.scatter(pt[col], pt["quality"], marker="*", s=180, color=BLUE, edgecolors=SURFACE,
                               linewidths=1.5, zorder=5,
                               label=f"{pt['scenario']}, optimal tree (λ$={pt['lambda_dollar']:,.0f}, "
                                     f"λCO₂={pt['lambda_carbon']:,.0f})")

            ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_ylabel(f"Mean quality on {split} set")
            ax.set_title(SWEEP_TITLES[sweep] if c == 0 else "", loc="left", fontsize=11, color=INK)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"[{split.upper()} set] Quality vs. cost across λ: moving left saves $ / CO₂, moving down loses quality",
                 x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(RESULTS_DIR / f"tradeoff_frontier_{split}.png", dpi=200)
    plt.close(fig)


def plot_relative(sweep_df, refs, named, split):
    """Optimal tree's % quality lost and % $ / CO2 saved compared with always using the reference model."""
    base = refs.set_index("model").loc[REFERENCE_MODEL]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for ax, sweep in zip(axes, ["joint", "carbon_only"]):
        t = sweep_df[(sweep_df["sweep"] == sweep) & (sweep_df["method"] == "optimal_tree")].sort_values("lambda_carbon")
        x = lam(t)
        series = [
            ("Quality lost", BLUE, 100 * (1 - t["quality"] / base["quality"])),
            ("$ saved", ORANGE, 100 * (1 - t["dollars_per_1k"] / base["dollars_per_1k"])),
            ("CO₂ saved", AQUA, 100 * (1 - t["kg_co2_per_1k"] / base["kg_co2_per_1k"])),
        ]
        end_labels = []
        for name, color, y in series:
            shown = y.clip(lower=Y_FLOOR)
            ax.plot(x, shown, lw=2, color=color, marker="o", ms=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=name, zorder=3)
            # points below the floor: down-triangle at the floor + the real value
            off = y < Y_FLOOR
            ax.scatter(x[off], shown[off], marker="v", s=70, color=color, edgecolors=SURFACE, zorder=4)
            for xi, yi in zip(x[off], y[off]):
                ax.annotate(f"{yi:+.0f}%", (xi, Y_FLOOR), textcoords="offset points", xytext=(0, -14),
                            ha="center", fontsize=8, color=INK_2)
            end_labels.append([name, x.iloc[-1], shown.iloc[-1]])

        # direct labels at the line ends (text ink, not series color), nudged apart vertically
        end_labels.sort(key=lambda e: e[2])
        for i in range(1, len(end_labels)):
            end_labels[i][2] = max(end_labels[i][2], end_labels[i - 1][2] + 9)
        for name, xe, ye in end_labels:
            ax.annotate(name, (xe, ye), textcoords="offset points", xytext=(10, 0), va="center", fontsize=9, color=INK)

        # named scenarios: faint vertical rule + name just above the plot area (keeps the plot area clear)
        for lam_value, scen in named[sweep].items():
            ax.axvline(lam_value, color=GRID, lw=1.2, zorder=1)
            ax.annotate(scen, (lam_value, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha=SCENARIO_HA.get(scen, "center"), va="bottom", fontsize=8, color=INK_2)

        ax.axhline(0, color=MUTED, lw=1, zorder=2)
        ax.set_ylim(Y_FLOOR - 25, 100)
        ax.set_xscale("log")
        ax.set_xlabel("λ (log scale)")
        ax.set_title(SWEEP_TITLES[sweep], loc="left", fontsize=11, color=INK, pad=22)
        ax.margins(x=0.15)

    axes[0].set_ylabel(f"% vs. always using {REFERENCE_MODEL}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"[{split.upper()} set] Optimal policy tree: % saved vs. % quality lost, relative to always routing to {REFERENCE_MODEL}\n"
                 "Negative 'saved' = uses more than Yi; ▼ marks points below −100% with their actual value",
                 x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(RESULTS_DIR / f"tradeoff_relative_{split}.png", dpi=200)
    plt.close(fig)


def plot_tradeoffs():
    """Frontier and relative tradeoff figures, once for the val set and once for the test set."""
    df = pd.read_csv(RESULTS_DIR / "lambda_sweep.csv", keep_default_na=False, na_values=[""])
    df["scenario"] = df["scenario"].fillna("")
    with plt.rc_context(TRADEOFF_STYLE):
        for split in ["val", "test"]:
            d = df[df["split"] == split]
            refs = d[d["sweep"] == "reference"]
            sweep_df = d[d["sweep"] != "reference"]
            named = named_scenarios(sweep_df)
            plot_frontier(sweep_df, refs, named, split)
            plot_relative(sweep_df, refs, named, split)


# ---------- Routing plots ----------

ROUTING_STYLE = {
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
}
# Each model keeps its color in every panel (color follows the model).
# WizardLM goes last: placed between the others, no palette color stayed distinguishable from its neighbors.
MODELS = ["mistral-7b-chat", "mixtral-8x7b-chat", "Yi-34B-Chat", "llama-2-70b-chat", "WizardLM-13B-V1.2"]
MODEL_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
LABEL_ON_FILL = ["#ffffff", "#ffffff", "#ffffff", INK, INK]   # in-segment text: white, near-black on light fills
TASKS = ["mmlu", "hellaswag", "arc", "gsm8k", "mbpp", "all"]  # multiple choice, then math / code, then overall
TASK_LABELS = {"mmlu": "MMLU", "hellaswag": "HellaSwag", "arc": "ARC", "gsm8k": "GSM8K (math)",
               "mbpp": "MBPP (code)", "all": "All tasks"}
METHOD_TITLES = {"optimal_tree": "Optimal policy tree", "greedy_tree": "Greedy (CART) policy tree"}
MIN_LABEL_SHARE = 0.12   # only label segments wide enough to hold the text


def plot_routing_for(routing, lambdas, method):
    """Stacked bars of where one tree sends each task's test prompts, one panel per scenario."""
    d = routing[routing["method"] == method]
    # same scenario order as policy_trees.jl: by total weight
    scenarios = sorted(d["scenario"].unique(), key=lambda s: lambdas[s]["dollar"] + lambdas[s]["carbon"])

    fig, axes = plt.subplots(1, len(scenarios), figsize=(3.3 * len(scenarios), 4.6), sharey=True)
    y = [len(TASKS) - i for i in range(len(TASKS))]
    y[-1] -= 0.4   # small gap before the "All tasks" bar

    for ax, scenario in zip(axes, scenarios):
        # reindex (not .loc) so a model the tree never picked just gets a share of 0
        share = (d[d["scenario"] == scenario]
                 .pivot(index="task", columns="model", values="share")
                 .reindex(index=TASKS, columns=MODELS, fill_value=0.0)
                 .fillna(0.0))
        left = pd.Series(0.0, index=TASKS)
        for model, color, text_color in zip(MODELS, MODEL_COLORS, LABEL_ON_FILL):
            w = share[model]
            ax.barh(y, w, left=left, height=0.72, color=color, edgecolor=SURFACE, linewidth=1.5, label=model)
            for yi, wi, li in zip(y, w, left):
                if wi >= MIN_LABEL_SHARE:
                    ax.text(li + wi / 2, yi, f"{wi:.0%}", ha="center", va="center", fontsize=8, color=text_color)
            left += w

        lam_s = lambdas[scenario]
        ax.set_title(f"{scenario}\nλ$ = {lam_s['dollar']:,}, λCO₂ = {lam_s['carbon']:,}", fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(axis="y", length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)

    axes[0].set_yticks(y, [TASK_LABELS[t] for t in TASKS])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(MODELS), fontsize=9, bbox_to_anchor=(0.5, -0.01),
               title="Share of test prompts routed to", title_fontsize=9)
    fig.suptitle(f"{METHOD_TITLES[method]}: where each task's test prompts are routed, by scenario",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(RESULTS_DIR / f"routing_by_task_{method}.png", dpi=200)
    plt.close(fig)


def plot_routing():
    """Routing figure for the optimal tree and for the greedy tree."""
    routing = pd.read_csv(RESULTS_DIR / "routing_by_task.csv")
    with open(ROOT_DIR / "config.toml", "rb") as f:
        lambdas = tomllib.load(f)["lambdas"]
    with plt.rc_context(ROUTING_STYLE):
        for method in ["optimal_tree", "greedy_tree"]:
            plot_routing_for(routing, lambdas, method)


# ---------- Depth comparison plot ----------

def plot_depth():
    """Optimal vs greedy trees across depths, one column per scenario.

    Row 1: test reward vs max depth. Row 2: test reward vs number of leaves.
    Row 3: optimal minus greedy test reward, with its 95% bootstrap interval.
    """
    runs = pd.read_csv(RESULTS_DIR / "depth_comparison.csv")
    diffs = pd.read_csv(RESULTS_DIR / "depth_differences.csv")
    scenarios = list(runs["scenario"].unique())

    fig, axes = plt.subplots(3, len(scenarios), figsize=(4.5 * len(scenarios), 10), squeeze=False)

    for c, scenario in enumerate(scenarios):
        r = runs[runs["scenario"] == scenario]
        for method, color, label in [("optimal_tree", BLUE, "Optimal tree"), ("greedy_tree", ORANGE, "Greedy tree")]:
            m = r[r["method"] == method].sort_values("depth")
            axes[0, c].plot(m["depth"], m["test"], marker="o", color=color, label=label)
            axes[1, c].plot(m["leaves_merged"], m["test"], marker="o", color=color, label=label)

        d = diffs[diffs["scenario"] == scenario].sort_values("depth")
        below = (d["optimal_minus_greedy"] - d["ci_low"]).clip(lower=0)
        above = (d["ci_high"] - d["optimal_minus_greedy"]).clip(lower=0)
        axes[2, c].errorbar(d["depth"], d["optimal_minus_greedy"], yerr=[below, above],
                            fmt="o", color=BLUE, capsize=4)
        axes[2, c].axhline(0, color=MUTED, lw=1)

        axes[0, c].set_title(scenario, loc="left")
        axes[0, c].set_xlabel("Max depth")
        axes[1, c].set_xlabel("Leaves")
        axes[2, c].set_xlabel("Max depth")

    axes[0, 0].set_ylabel("Test reward")
    axes[1, 0].set_ylabel("Test reward")
    axes[2, 0].set_ylabel("Optimal − greedy\n(95% interval)")
    axes[0, 0].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "depth_comparison.png", dpi=200)
    plt.close(fig)


def main():
    plot_tradeoffs()
    plot_routing()
    plot_depth()
    print(f"saved figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
