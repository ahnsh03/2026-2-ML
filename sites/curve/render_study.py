"""Render the corrected CURVE study from the small, frozen public tables."""
import csv
import hashlib
import json
import math
from statistics import mean

from render_rd20 import read_follow_up

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

ARMS = ("Random", "OLS", "RF", "GP")
ROUNDS = ("round1", "round2", "round3")
COLORS = {"Random": "#5e6872", "OLS": "#90520f", "RF": "#176557", "GP": "#315c92"}
FILES = "results/independent/"


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def plot_study(folder, found, scores, budget, save_svg):
    fig = Figure(figsize=(5.6, 2.65))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.06, right=.94, top=.78, bottom=.06, wspace=.24)
    x = np.tile(np.arange(10), 10)
    y = np.repeat(np.arange(10), 10)
    for ax, arm in zip(axes, ("Random", "GP")):
        per_hundred = round(100 * found[arm] / budget)
        ax.scatter(x, y, marker="s", s=59, color="#e1e6e5", linewidths=0)
        ax.scatter(x[:per_hundred], y[:per_hundred], marker="s", s=59,
                   color="#286763", linewidths=0)
        ax.set(xlim=(-.6, 9.6), ylim=(9.6, -.6), aspect="equal")
        ax.set_title(f"{arm}  ·  {per_hundred} of 100", fontsize=13, weight="bold", pad=8)
        ax.set_axis_off()
    save_svg(fig, folder / "review-yield.svg")

    fig = Figure(figsize=(5.8, 2.65))
    ax = fig.subplots()
    fig.subplots_adjust(left=.17, right=.75, bottom=.23, top=.90)
    values = [[100 * (scores[r, arm] - scores[r, "Random"]) for arm in ARMS[1:]] for r in ROUNDS]
    largest = max(max(row) for row in values)
    ax.axvline(0, color="#526463", lw=1.1)
    for i, row in enumerate(values):
        ax.hlines(i, min(row), max(row), color="#397675", linewidth=2)
        ax.scatter(row, [i]*len(row), color="#286763", s=31, zorder=3)
        ax.text(1.03, i, f"{min(row):+.2f} to {max(row):+.2f}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=10)
    ax.set(ylim=(2.55, -.55), xlim=(-.14, max(4, math.ceil(largest))),
           yticks=range(3), yticklabels=["Collection 1", "Collection 2", "Collection 3"],
           xlabel="Test IoU gain over random (percentage points)")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="x", color="#dbe2e1", linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save_svg(fig, folder / "retraining-gain.svg")


def weather_hour_figure(folder, save_svg):
    """Compare paired mean gains on a common scale across all selectors."""
    weather = ("Sunny", "Cloudy", "Foggy", "Rainy", "Snowy", "Storm")
    rows = load_rows(folder / "weather-hour.csv")
    values = {(r["selector"], r["weather"], int(r["hour"])):float(r["gain_pp"]) for r in rows}
    if len(values) != len(ARMS[1:]) * len(weather) * 24:
        raise ValueError("Incomplete weather-by-hour results")
    limit = math.ceil(max(abs(value) for value in values.values()))
    chunks = ['<fieldset class="delta-views"><legend>Compare a selector with uniform random sampling</legend>']
    for arm in ARMS[1:]:
        fig = Figure(figsize=(6.0, 2.55))
        ax = fig.add_axes([.13, .33, .835, .57])
        colors = LinearSegmentedColormap.from_list("paired_iou", ["#934400", "#f7f5f0", "#005d67"])
        grid = [[values[arm, w, h] for h in range(24)] for w in weather]
        im = ax.imshow(grid, cmap=colors, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
        ax.set(xticks=[0, 3, 6, 9, 12, 15, 18, 21, 23], yticks=range(len(weather)), yticklabels=weather, xlabel="Hour of day")
        ax.tick_params(length=0, labelsize=9)
        ax.spines[:].set_visible(False)
        cb = fig.colorbar(im, cax=fig.add_axes([.22, .10, .66, .036]), orientation="horizontal",
                          ticks=[-limit,-limit/2,0,limit/2,limit])
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0,labelsize=8)
        ax.set_title(f"{arm} minus random sampling  ·  lane IoU (percentage points)",fontsize=10,loc="left")
        name = f"weather-hour-{arm.lower()}.svg"
        save_svg(fig, folder/name)
        suffix = arm.lower()
        rid = f"conditions-{suffix}"
        night = [values[arm,w,h] for w in weather for h in (*range(5), *range(19,24))]
        gain = sum(x > 0 for group in grid for x in group)
        desc = f"{arm} improved over random in {gain} of 144 weather–hour means. At night {sum(x > 0 for x in night)} of {len(night)} differences were positive. The range was {min(night):+.2f} to {max(night):+.2f} points."
        chunks.append(f'<input class="visually-hidden" type="radio" name="conditions" id="{rid}" aria-controls="{rid}-panel"{" checked" if arm=="GP" else ""}><label for="{rid}">{arm}</label>'
                      f'<div class="delta-panel" id="{rid}-panel"><figure class="study-chart"><a href="{FILES}{name}"><img width="600" height="255" loading="lazy" src="{FILES}{name}" alt="{desc}"></a><figcaption>{desc}</figcaption></figure></div>')
    chunks.append('</fieldset>')
    return "".join(chunks)


def quality_figure(folder, total, save_svg):
    counts = np.zeros((32, 32), dtype=int)
    for row in load_rows(folder / "quality-density.csv"):
        counts[int(row["measured_bin"]), int(row["estimate_bin"])] += int(row["frames"])
    if counts.sum() != total:
        raise ValueError("Density grid differs from the held-out frame count")
    fig = Figure(figsize=(5.6, 3.65))
    ax = fig.subplots()
    fig.subplots_adjust(left=.15, right=.83, bottom=.18, top=.96)
    colors = LinearSegmentedColormap.from_list("curve_count", ["#dfeeed", "#71afa9", "#267771", "#103f45"])
    bins = ax.imshow(np.ma.masked_equal(counts, 0), origin="lower", extent=(0, 1, 0, 1),
                     cmap=colors, norm=LogNorm(vmin=1, vmax=counts.max()), interpolation="nearest")
    ax.plot([0, 1], [0, 1], color="#352d32", linestyle="--", linewidth=1.1)
    for offset in (-.10, .10):
        start, end = max(0, -offset), min(1, 1-offset)
        ax.plot([start, end], [start+offset, end+offset], color="#605854", linestyle=":", linewidth=.95)
    ticks = [0, .25, .5, .75, 1]
    ax.set(xticks=ticks, yticks=ticks, xlabel="Estimated IoU before labeling",
           ylabel="Measured IoU after labeling", xlim=(0, 1), ylim=(0, 1))
    bar = fig.colorbar(bins, ax=ax, pad=.055, shrink=.88, ticks=[1, 10, 100, 1000])
    bar.ax.set_yticklabels(["1", "10", "100", "1,000"])
    bar.set_label("Frames per cell")
    save_svg(fig, folder / "estimated-vs-measured.svg")


def cumulative_trajectories(folder, stages, budget, save_svg, *, relative=False):
    labels = [stage * budget for stage in range(4)]
    fig = Figure(figsize=(6.1, 3.55))
    ax = fig.subplots()
    fig.subplots_adjust(left=.14, right=.97, top=.79, bottom=.20)
    styles = {"Random": ("--", "s"), "OLS": (":", "^"), "RF": ("-.", "D"), "GP": ("-", "o")}
    for arm in ARMS:
        values = [100 * stages[stage, arm][0] for stage in range(4)]
        if relative:
            values = [value - 100 * stages[stage, "Random"][0] for stage, value in enumerate(values)]
        line, marker = styles[arm]
        ax.plot(labels, values, label=arm, color=COLORS[arm], linestyle=line, marker=marker,
                linewidth=1.9, markersize=6, markerfacecolor="white", markeredgewidth=1.35)
    ax.set(xlabel="Cumulative new labels", ylabel="Lane IoU gain over random (pp)" if relative else "Held-out lane IoU (%)",
           xticks=labels, xticklabels=[f"{n:,}" for n in labels])
    ax.yaxis.set_major_locator(MultipleLocator(1 if relative else 5))
    ax.margins(x=.045, y=.12)
    ax.grid(axis="y", color="#dbe2e1", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=4, frameon=False,
              borderaxespad=0, handlelength=2, columnspacing=1.2)
    save_svg(fig, folder / ("cumulative-relative.svg" if relative else "cumulative-trajectories.svg"))


def cumulative_gains(folder, stages, budget, save_svg):
    fig = Figure(figsize=(6, 2.8))
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.11, right=.97, bottom=.29, top=.83, wspace=.18)
    x = np.arange(1, 4)
    changes = [[100 * (stages[n, arm][0] - stages[n, "Random"][0]) for n in x] for arm in ARMS[1:]]
    low = min(-1, math.floor(min(min(row) for row in changes)))
    high = max(1, math.ceil(max(max(row) for row in changes)))
    for ax, arm, values in zip(axes, ARMS[1:], changes):
        ax.axhline(0, color="#526463", lw=.9, linestyle="--")
        ax.plot(x, values, marker="o", lw=1.6, markersize=5, color=COLORS[arm])
        ax.set(title=arm, xticks=x, xticklabels=["1", "2", "3"],
               xlim=(.8, 3.36), ylim=(low-.12, high+.12))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
    axes[0].set_ylabel("IoU gain (pp)")
    fig.supxlabel(f"Cumulative stage  ·  {budget:,} new labels per stage", y=.05, fontsize=11)
    save_svg(fig, folder / "cumulative-gain.svg")


def cumulative_endpoints(folder, first_round, parent, budget):
    """A frozen first stage is always available. Later stages need the signed-off lineage."""
    stages = {(0, a): (float(parent["confirmation_cell_macro"]), "baseline") for a in ARMS}
    stages.update({(1, a): (float(first_round[a]["confirmation_cell_macro"]), "shared") for a in ARMS})
    audit_path = folder / "cumulative-final-audit.json"
    score_path = folder / "cumulative-endpoints.csv"
    if not audit_path.exists() and not score_path.exists():
        return stages
    audit = json.loads(audit_path.read_text())
    if audit["verified_cumulative"] != 12 or audit["additional_training"] != 8:
        raise ValueError("Incomplete cumulative audit")
    records = {(int(row["round"].removeprefix("round")), row["arm"]):row for row in audit["records"]}
    endpoints = {(int(row["round"]), row["arm"]):row for row in load_rows(score_path)}
    for arm in ARMS:
        previous = parent["checkpoint_sha256"]
        for n in (1, 2, 3):
            record, row = records[n, arm], endpoints[n, arm]
            value = float(row["test_iou"])
            if (record["parent"] != previous or record["checkpoint"] != row["checkpoint_sha256"]
                    or int(row["new_labels"]) != n*budget or not 0 <= value <= 1):
                raise ValueError(f"Cumulative lineage or result mismatch for {arm} stage {n}")
            if n == 1:
                if (record["checkpoint"] != first_round[arm]["checkpoint_sha256"]
                        or not math.isclose(value, stages[n, arm][0], abs_tol=1e-12, rel_tol=0)):
                    raise ValueError("The first cumulative stage must match the independent checkpoint")
            else:
                stages[n, arm] = (value, "verified")
            previous = record["checkpoint"]
    return stages


def build(site, table, save_svg):
    folder = site / FILES
    spec = json.loads((folder / "study.json").read_text())
    for name, digest in spec["files_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source digest mismatch: {name}")
    review = {(r["round"], r["arm"]): r for r in load_rows(folder / "selection.csv")}
    measurements = load_rows(folder / "perception.csv")
    model = {(r["round"], r["arm"]): r for r in measurements if r["step"] == str(spec["steps"])}
    parent = next(r for r in measurements if r["round"] == "parent" and r["arm"] == "m-v6")
    pairs = {(k, a) for k in ROUNDS for a in ARMS}
    if set(model) != pairs or set(review) != pairs:
        raise ValueError("Expected all twelve independent endpoints")
    pools = [spec["counts"][r] for r in ROUNDS]
    budget = spec["new_frames_per_round"]
    for (k, _), row in review.items():
        if int(row["admitted"]) != budget or int(row["eligible_candidates"]) != spec["counts"][k]:
            raise ValueError(f"Budget or pool mismatch in {k}")
    totals = {a:sum(int(review[k,a]["critical_found"]) for k in ROUNDS) for a in ARMS}
    total_budget = budget * len(ROUNDS)
    scores = {key:float(v["confirmation_cell_macro"]) for key,v in model.items()}
    avg = {a:mean(scores[k,a] for k in ROUNDS) for a in ARMS}
    mae = {a:mean(float(review[k,a]["quality_MAE"]) for k in ROUNDS) for a in ARMS[1:]}
    delta = {a:100*(avg[a]-avg["Random"]) for a in ARMS}
    min_gain, max_gain = min(delta[a] for a in ARMS[1:]), max(delta.values())
    precision = {a:totals[a]/total_budget for a in ARMS}
    plot_study(folder, totals, scores, total_budget, save_svg)
    qualify = sum(int(review[k,"GP"]["critical_total"]) for k in ROUNDS)
    diagnostics = {(r["collection"], r["method"]):r for r in load_rows(folder / "quality-diagnostics.csv")}
    fresh = diagnostics["new_sessions", "GP"]
    new_count = int(fresh["defined_frames"])
    new_mae = float(fresh["mae"])
    within = int(fresh["within_0_10"]) / new_count
    quality_figure(folder, new_count, save_svg)
    overview = f"""<p class="hero-result">The Gaussian process found <strong>{totals['GP']/totals['Random']:.2f}×</strong> as many important lane errors as random sampling.<small>{total_budget:,} frames reviewed per method across three collections.</small></p>"""
    yield_table = table("Counts after revealing the corrected labels", ("Collection", "Eligible frames", "All error frames", *ARMS),
                       [(f"{i} · {'development' if i==1 else 'new drive'}", f"{spec['counts'][k]:,}", f"{int(review[k,'GP']['critical_total']):,}", *(f"{int(review[k,a]['critical_found']):,}" for a in ARMS)) for i,k in enumerate(ROUNDS,1)])
    review_block = f"""<p>Each method selected {budget:,} frames from each of three collections. Across {total_budget:,} review slots per method, about <strong>97 of every 100</strong> frames chosen by a learned selector contained a confirmed lane error. Random sampling found about <strong>39 in 100</strong>.</p>
<figure class="study-chart"><a href="{FILES}review-yield.svg"><img src="{FILES}review-yield.svg" width="560" height="265" loading="lazy" alt="Out of 100 reviewed frames, about 39 random frames and 97 GP-selected frames contain a confirmed error."></a><figcaption>Each square is one review slot per 100, rounded to whole frames. Filled squares contain confirmed errors. OLS ({totals['OLS']/total_budget:.1%}), RF ({totals['RF']/total_budget:.1%}) and GP ({totals['GP']/total_budget:.1%}) had similar yields.</figcaption></figure>
<details class="result-detail" id="round-1-review"><summary>Counts and recall for all three collections</summary>
{yield_table}
<p>Across {sum(pools):,} candidates, {qualify:,} had a confirmed error. The three learned methods each recovered {min(totals[a]/qualify*100 for a in ARMS[1:]):.1f}–{max(totals[a]/qualify*100 for a in ARMS[1:]):.1f}% of them, using about one fifth of the pool. Random sampling recovered {totals['Random']/qualify:.1%}.</p></details>"""
    stratum_rows = load_rows(folder / "stratum-review.csv")
    subgroup_rows = []
    for cohort in ("Pool", *ARMS):
        values = []
        for stratum in ("transition", "night"):
            records = [r for r in stratum_rows if r["collection"] in ROUNDS[1:]
                       and r["cohort"] == cohort and r["collection_stratum"] == stratum]
            selected = sum(int(r["frames"]) for r in records)
            hits = sum(int(r["confirmed_errors"]) for r in records)
            values.append(f"{hits:,} / {selected:,} ({hits/selected:.1%})")
        subgroup_rows.append(("All candidates" if cohort == "Pool" else cohort, *values))
    subgroup_table = table("Confirmed error frames / frames in each time band, collections 2 and 3",
                           ("Frames examined", "Dawn / dusk", "Night"), subgroup_rows)
    review_block += f"""<details class="result-detail" id="within-time"><summary>Error rates within the same time of day</summary>
<p>On the two new drives, nearly every night frame already contained an error. Dawn and dusk gave a more informative comparison. About 56% of all twilight candidates contained an error, compared with 98–99% of the twilight frames each learned selector chose.</p>
{subgroup_table}
<p>These counts compare frames within the same broad time band. The selectors used image and model features. Time labels were joined afterward for this breakdown.</p>
<p class="source"><a href="{FILES}stratum-review.csv" download>Counts for all five collection conditions (CSV)</a></p></details>"""
    metric_table = table("Final lane IoU (%) on the same 2,160 held-out frames", ("Selector", "Round 1", "Round 2", "Round 3", "Mean"),
                         [(a, *(f"{scores[k,a]*100:.2f}" for k in ROUNDS), f"{avg[a]*100:.2f}") for a in ARMS])
    periods = load_rows(folder / "confirmation_dayparts.csv")
    time_table = table("Mean lane IoU (%) by time of day across the three runs", ("Selector", "Day", "Dawn / dusk", "Night"),
                       [(a, *(f"{100*mean(float(v['cell_macro_lane_iou']) for v in periods if v['arm']==a and v['daypart']==part):.2f}" for part in ("day","transition","night"))) for a in ARMS])
    cov = load_rows(folder / "coverage.csv")
    night_day_fractions = [(int(v['transition'])+int(v['night']))/budget for v in cov if v['arm'] in ARMS[1:]]
    night_delta = mean(float(v["delta_vs_paired_random"]) for v in periods if v["arm"]=="GP" and v["daypart"]=="night")*100
    day_delta = mean(float(v["delta_vs_paired_random"]) for v in periods if v["arm"]=="GP" and v["daypart"]=="day")*100
    retraining = f"""<p>We retrained one copy of m-v6 per selector and collection. All nine learned selections beat their matched random baseline. RF led in collection 1, GP in collection 2 and OLS in collection 3.</p>
<figure class="study-chart"><a href="{FILES}retraining-gain.svg"><img src="{FILES}retraining-gain.svg" width="580" height="265" loading="lazy" alt="Lane IoU gains over random selection, in percentage points. {'; '.join(k.replace('round','Collection ')+' '+', '.join(a+' '+format(100*(scores[k,a]-scores[k,'Random']),'.2f') for a in ARMS[1:]) for k in ROUNDS)}."></a><figcaption>Each row shows the smallest to largest gain among OLS, RF and GP. The three dots are the observed results. Nearby scores can overlap. Zero is that collection’s random baseline.</figcaption></figure>
{metric_table}
<details class="result-detail" id="round-1-retraining"><summary>Gains by time of day</summary>
<p>Night and twilight made up at least {min(night_day_fractions)*100:.1f}% of every learned selection. In the held-out night scenes, the GP-trained model gained {night_delta:.2f} points over random on average. Its daytime difference was {day_delta:+.2f} points.</p>
{time_table}</details>"""
    retraining += f'<p>Across the three independent collections, RF had the highest mean held-out IoU ({avg["RF"]:.2%}). This application used one lane model and one training seed. A different perception model produces different features and needs its own calibration and evaluation.</p>'
    groups = {(r["round"], r["arm"], r["group"], r["value"]):float(r["lane_iou"])
              for r in load_rows(folder / "subgroups.csv") if r["panel"] == "confirmation" and r["step"] == str(spec["steps"])}
    counts = {}
    for dim in ("site", "weather", "hour"):
        matches = [value > groups[k,"Random",dim,label] for (k,a,g,label),value in groups.items() if a != "Random" and g == dim]
        counts[dim] = (sum(matches), len(matches))
    retraining += f"""<details class="result-detail"><summary>Results on each held-out road</summary>
<p>Grouping by test road, learned selection beat matched random selection in {counts['site'][0]} of {counts['site'][1]} comparisons (three roads × three selectors × three collections). Grouping by weather, it did so in {counts['weather'][0]} of {counts['weather'][1]}. Grouping by hour gave a more mixed picture ({counts['hour'][0]} of {counts['hour'][1]}). Each grouping reuses the same 2,160 test frames.</p>
<p class="source"><a href="{FILES}subgroups.csv" download>Scores by road, weather and hour (CSV)</a> · <a href="{FILES}confirmation_dayparts.csv" download>Day, twilight and night scores (CSV)</a></p></details>"""
    heatmaps = weather_hour_figure(folder, save_svg)
    retraining += f"""<details class="result-detail" id="weather-hour"><summary>Explore lane IoU by weather and hour</summary>
<p>Each tile averages the paired difference over the three test roads and three independent collections. Teal means a gain over random sampling, orange a loss. All three figures share the same scale.</p>
{heatmaps}
<p class="source"><a href="{FILES}weather-hour.csv" download>Download all 432 weather–hour differences (CSV)</a></p></details>"""
    error_rates = {a:mean(float(model[k,a]['confirmation_critical_rate']) for k in ROUNDS) for a in ARMS}
    quality_table = table("Mean absolute estimation error in IoU units (lower is better)",
                          ("Estimator", "1 · development", "2 · new", "3 · new", "3-round mean"),
                          [(a, *(f"{float(diagnostics[k,a]['mae']):.4f}" for k in ROUNDS),
                            f"{mean(float(diagnostics[k,a]['mae']) for k in ROUNDS):.4f}")
                           for a in ("Fold median","OLS","RF","GP")])
    quality = f"""<p>The Gaussian process (GP) had the smallest frame-level mean absolute error in all three collections. On the two new drives the score was within 0.10 IoU of the measured overlap on <strong>{int(fresh['within_0_10']):,} of {new_count:,} frames ({within:.1%})</strong>. Mean absolute error was {new_mae:.4f}. For 90% of frames, the estimate was within {float(fresh['p90_absolute_error']):.3f} of measured IoU.</p>
<figure class="study-chart"><a href="{FILES}estimated-vs-measured.svg"><img src="{FILES}estimated-vs-measured.svg" width="560" height="365" loading="lazy" alt="Density plot of predicted and measured lane IoU for the two new drives. Frames concentrate near the agreement diagonal. GP mean absolute error {new_mae:.4f}."></a><figcaption>One square groups frames with similar predicted and measured IoU. Darker squares contain more frames. On the dashed diagonal the estimate equals the later measurement. The two dotted lines mark estimates within 0.10 of the measured IoU.</figcaption></figure>
<p>On the two new drives, mean absolute error was <strong>GP {new_mae:.4f}</strong>, RF {float(diagnostics['new_sessions','RF']['mae']):.4f} and OLS {float(diagnostics['new_sessions','OLS']['mae']):.4f}.</p>
<details class="result-detail"><summary>Scores by collection, including a simple median estimate</summary>
{quality_table}
<p>We split the data by road. For each split, all three models trained on the same 1,400 earlier labeled frames and used the same 28 features. For a simple comparison after the experiment, we also used the median training IoU as the estimate for every frame in that split. We tested the trained models on collections 2 and 3, two new drives on the same 69 road links.</p></details>
<p class="source"><a href="{FILES}quality-diagnostics.csv" download>Estimation metrics (CSV)</a> · <a href="{FILES}quality-density.csv" download>Figure counts (CSV)</a> · <a href="https://github.com/ahnsh03/2026-2-ML/releases/tag/curve-independent-20261208">Fitted models and frame-level evidence</a></p>"""
    bin_source = [r for r in load_rows(folder / "quality-bins.csv") if r["selector"] == "GP"]
    bins = []
    for band in range(5):
        parts = [r for r in bin_source if int(r["bin"]) == band]
        count = sum(int(r["frames"]) for r in parts)
        means = [sum(float(r[key]) for r in parts)/count for key in ("estimated_iou_sum","measured_iou_sum","absolute_error_sum")]
        bins.append((f"{band/5:.1f}–{(band+1)/5:.1f}", f"{count:,}", *(f"{v:.3f}" for v in means)))
    calibration = table("Frame-level GP estimates on the two new collections",
                        ("Estimated range", "Frames", "Mean estimate", "Mean measured", "Mean absolute error"), bins)
    quality += f"""<details class="result-detail" id="quality-bands"><summary>Prediction error by estimated quality</summary>
<p>We grouped all {sum(pools[1:]):,} frames in collections 2 and 3 by their estimated IoU, then opened the reference labels. The average individual error was {bins[2][-1]} in the middle band and {bins[-1][-1]} in the highest band. The display estimates mask overlap for one frame.</p>
{calibration}<p class="source"><a href="{FILES}quality-bins.csv" download>Counts and sums for OLS, RF and GP (CSV)</a></p></details>"""
    roads = [v for v in load_rows(folder / 'quality-by-road.csv') if v['collection'] == 'new_sessions']
    if len({v['road'] for v in roads}) != 69 or sum(int(v['frames']) for v in roads) != new_count:
        raise ValueError("Incomplete road-level quality audit")
    gp_beats_rf = sum(float(v['GP_mae']) < float(v['RF_mae']) for v in roads)
    gp_beats_ols = sum(float(v['GP_mae']) < float(v['OLS_mae']) for v in roads)
    quality += f"""<details class="result-detail" id="quality-roads"><summary>GP accuracy by road</summary>
<p>Pooling the two new drives within each of their {len(roads)} road links, GP had lower mean absolute error than RF on {gp_beats_rf} links and lower error than OLS on {gp_beats_ols}. Giving each road equal weight yielded MAE {mean(float(v["GP_mae"]) for v in roads):.4f} for GP, {mean(float(v["RF_mae"]) for v in roads):.4f} for RF and {mean(float(v["OLS_mae"]) for v in roads):.4f} for OLS.</p>
<p class="source"><a href="{FILES}quality-by-road.csv" download>Paired road-level errors and frame counts (CSV)</a></p></details>"""
    stages = cumulative_endpoints(folder, {a:model["round1",a] for a in ARMS}, parent, budget)
    has_final = all((3, arm) in stages for arm in ARMS)
    estimate_label = "IoU estimation error ↓"
    review_label = "Important errors found ↑"
    independent_label = "Independent test IoU ↑"
    new_errors = {arm: float(diagnostics["new_sessions", arm]["mae"]) for arm in ARMS[1:]}
    leaders = {
        estimate_label: min(new_errors, key=new_errors.get),
        review_label: max(totals, key=totals.get),
        independent_label: max(avg, key=avg.get),
    }
    comparison_rows = [
        (estimate_label, "—", *(f"{new_errors[arm]:.4f}" for arm in ARMS[1:])),
        (review_label, *(f"{totals[arm]:,}" for arm in ARMS)),
        (independent_label, *(f"{avg[arm]:.2%}" for arm in ARMS)),
    ]
    comparison = (f"<p>We use the <strong>Gaussian process (GP)</strong> in the live monitor because it estimated lane IoU "
                  f"most accurately on {new_count:,} new frames. Ordinary least squares (OLS) and random forest (RF) "
                  "used the same 28 inputs. Random sampling chose frames without a quality estimate.</p>"
                  + table("Four selectors under the same budget. Bold marks the best observed value in each row.",
                          ("Measure", *ARMS), comparison_rows, leaders=leaders)
                  + f"<p>Across {total_budget:,} reviews per method, GP found <strong>{totals['GP']:,}</strong> important error frames "
                  f"and random sampling found <strong>{totals['Random']:,}</strong>. RF found the most errors and had the highest "
                  "mean test IoU when all three rounds restarted from the same lane model.</p>")
    comparison += '<p><a href="#rd20">Explore the separate RD20 random-sampling follow-up</a>.</p>'
    csv_stages = []
    for n in range(4):
        for a in ARMS:
            value, status = stages.get((n, a), (None, "pending"))
            csv_stages.append((n, n*budget, a, status, value))
    # Preserve the original study's published chart downloads alongside its CSV.
    if has_final:
        cumulative_trajectories(folder, stages, budget, save_svg)
        cumulative_trajectories(folder, stages, budget, save_svg, relative=True)
        cumulative_gains(folder, stages, budget, save_svg)
    rd20_rounds, rd20_iou, gp_endpoint = read_follow_up(site / "results")
    rd20_table = table("Random-only follow-up · 4,096 new frames reviewed each round",
                       ("Round", "Error share in remaining pool", "Errors found", "Test lane IoU"),
                       [(row["round"], f"{int(row['pool_errors']) / int(row['available']):.1%}",
                         f"{int(row['errors_found']):,}", f"{score:.2f}%")
                        for row, score in zip(rd20_rounds[1:], rd20_iou[1:])])
    parent_quality = load_rows(folder / "cumulative-parent-quality.csv")
    transfer = {r["round"]: r for r in parent_quality if r["method"] == "GP"}
    last_gp = transfer["round3"]
    last_random = next(r for r in parent_quality if r["round"] == "round3" and r["method"] == "Random")
    twilight_delta = 100 * mean(float(v["delta_vs_paired_random"]) for v in periods
                                if v["arm"] == "GP" and v["daypart"] == "transition")
    displayed_gap = round(gp_endpoint, 2) - round(rd20_iou[-1], 2)
    replay = json.loads((site / "results/rd20-selection-replay.json").read_text())
    replay_gp = replay["methods"]["GP"]
    replay_rd = replay["methods"]["Random"]
    first_rd = rd20_rounds[1]
    if (replay["parent_sha256"] != spec["starting_checkpoint_sha256"]
            or replay["candidates"] != int(first_rd["available"])
            or replay["important_error_frames"] != int(first_rd["pool_errors"])
            or replay_rd["errors_found"] != int(first_rd["errors_found"])
            or replay_rd["reviewed"] != replay_gp["reviewed"] or replay_gp["reviewed"] != budget):
        raise ValueError("RD20 replay does not match the original first-round control")
    replay_ratio = replay_gp["errors_found"] / replay_rd["errors_found"]
    cumulative = f"""<p>In a separate random-only run, night and twilight made up 20% of one pool of 20,480 frames. Each round used new frames from that pool and 10,000 training steps. As errors became rarer, the same review budget found fewer of them, and test IoU leveled off.</p>
{rd20_table}
<p><strong>On the same first-round pool, GP found {replay_ratio:.2f}× as many important errors as random sampling.</strong> The follow-up pool (RD20) contains frames from the three original collections. Before retraining, we used their existing GP scores to select {budget:,} frames. Both methods started with the same lane model. Of {replay['important_error_frames']:,} error frames, GP recovered {replay_gp['errors_found']:,} ({replay_gp['recall']:.1%}) and the original random draw recovered {replay_rd['errors_found']:,} ({replay_rd['recall']:.1%}). This comparison measures which frames reach review. The training results in the table are from the random runs.</p>
<details class="result-detail"><summary>Retraining gains and remaining errors in the original study</summary>
<p>In three matched experiments, GP selection improved lane IoU over random sampling by <strong>{delta['GP']:+.2f} percentage points overall</strong>. The gain was largest at night ({night_delta:+.2f} points), followed by dawn and dusk ({twilight_delta:+.2f}). In daylight the difference was {day_delta:+.2f} points.</p>
<p>CURVE can still direct reviewers to errors after the lane model improves. In the original cumulative study’s third round, GP found <strong>{int(last_gp['confirmed_errors']):,} of {int(last_gp['all_parent_errors']):,} remaining errors ({float(last_gp['recall']):.1%})</strong>. Random sampling found {int(last_random['confirmed_errors']):,} of {int(last_random['all_parent_errors']):,} ({float(last_random['recall']):.1%}) at the same review budget. Each count is relative to that method’s own updated lane model.</p></details>
<details class="result-detail"><summary>Final scores across the two training setups</summary>
<p>On the same 2,160 test frames, the original GPr3 scored {gp_endpoint:.2f}% and RD20-r3 scored {rd20_iou[-1]:.2f}%. The two reported scores differ by {displayed_gap:.2f} percentage points ({gp_endpoint - rd20_iou[-1]:.5f} before rounding). GPr3 used a fresh pool each round, about 50% night and twilight, and 18,000 steps per round. Pool composition, reuse and training time all affect this comparison.</p></details>
<p class="source"><a href="results/rd20-rounds.csv" download>Random-only rounds (CSV)</a> · <a href="results/rd20-selection-replay.json" download>First-round selection replay (JSON)</a> · <a href="{FILES}confirmation_dayparts.csv" download>Matched time-of-day results (CSV)</a> · <a href="{FILES}cumulative-parent-quality.csv" download>Remaining errors by model (CSV)</a> · <a href="results/cumulative-rd-follow-up.csv" download>Training setups (CSV)</a></p>"""
    transfer_rows = [(k[-1], f"{int(v['defined_frames']):,}", f"{float(v['mae']):.4f}",
                      f"{float(v['mean_estimated']):.3f}", f"{float(v['mean_measured']):.3f}")
                     for k,v in sorted(transfer.items())]
    transfer_table = table("Recalibrated GP on its own preceding lane model", ("Stage", "Scored frames", "IoU MAE", "Mean estimate", "Mean measured"), transfer_rows)
    quality += f"""<details class="result-detail" id="quality-transfer"><summary>GP accuracy after each lane-model update</summary>
<p>The GP’s mean absolute error was {float(transfer['round2']['mae']):.4f} after the first retraining and {float(transfer['round3']['mae']):.4f} after the second. At each stage, we used the updated lane predictions to calculate the features and trained the GP again on frames previously reviewed by that method. We compared its estimates with the measured IoU for the same lane model.</p>
{transfer_table}
<p>After retraining, each lane model can make different mistakes on the same frames. In the independent comparison above, we tested all three estimators on predictions from the same lane model. <a href="{FILES}cumulative-parent-quality.csv" download>Scores and model versions by round (CSV)</a></p></details>"""
    protocol = table("Eligible frames in each independent collection", ("Collection","Day","Dawn / dusk","Night","Total"),
               [(str(i),f"{sum(v for n,v in spec['collection_strata'][k].items() if n.startswith('day_')):,}", f"{spec['collection_strata'][k]['transition']:,}", f"{spec['collection_strata'][k]['night']:,}",f"{spec['counts'][k]:,}") for i,k in enumerate(ROUNDS,1)])
    summary_rows = [(a,total_budget,totals[a],precision[a],totals[a]/qualify,mae.get(a),avg[a],delta[a],error_rates[a],mean(float(model[k,a]['retention_1404_pooled']) for k in ROUNDS)) for a in ARMS]
    write_csv(folder/'summary.csv', ("selector","reviewed","confirmed_error_frames","review_precision","pooled_recall","mean_quality_mae","mean_test_macro_iou","gain_vs_random_pp","mean_test_critical_rate","mean_retention_iou"),summary_rows)
    write_csv(folder/'cumulative.csv', ("stage","labels_to_date","selector","status","test_macro_iou"), csv_stages)
    korean_summary = table("세 회차를 합친 검수 결과와 회차별 시험 IoU의 평균", ("선별 방식", "중요 오류 발견", "검수 정밀도", "시험 IoU", "무작위 대비"),
                           [("무작위" if a == "Random" else a, f"{totals[a]:,}장", f"{precision[a]:.2%}", f"{avg[a]:.2%}", "기준" if a == "Random" else f"+{delta[a]:.2f}%p") for a in ARMS])
    korean_rounds = table("같은 도로·날씨·시간대에 같은 비중을 준 시험 IoU", ("수집 묶음", "후보 장수", "무작위", "OLS", "RF", "GP"),
                          [(str(i), f"{pools[i-1]:,}", *(f"{scores[k,a]:.2%}" for a in ARMS)) for i,k in enumerate(ROUNDS,1)])
    rd20_scores = ", ".join(f"{float(row['fixed_lane_iou_pct']):.2f}%" for row in rd20_rounds if row["round"] != "0")
    brief = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CURVE · 독립 실험 결과</title><link rel="stylesheet" href="../../style.css"></head>
<body><main class="paper brief"><nav class="contents"><a href="../../index.html">CURVE 프로젝트 페이지</a> · <a href="#files">수치 내려받기</a></nav>
<p class="study-dateline">CURVE · 교정 GT 독립 실험 12건 · <time datetime="{spec['date']}">{spec['date']}</time></p>
<h1>정답을 열기 전에 차선 인지 품질을 추정할 수 있을까?</h1>
<p>새 주행 {new_count:,}프레임에서 GP의 차선 IoU 평균 절대오차는 {new_mae:.4f}이었다. 실측 IoU와 0.10 이내로 맞은 프레임은 {int(fresh['within_0_10']):,}장({within:.1%})이다. RF는 {float(diagnostics['new_sessions','RF']['mae']):.4f}, OLS는 {float(diagnostics['new_sessions','OLS']['mae']):.4f}였다. 세 방식의 입력과 학습 라벨은 같았다. <a href="../../index.html#quality">추정값과 실측값 밀도 그림</a></p>
<section><h2>같은 검수 예산의 효과</h2>
<p>각 방식은 회차당 {budget:,}장, 총 {total_budget:,}장을 골랐다. 정답은 목록 확정 뒤에 연결했다. 중요 오류는 근거리 차선을 놓치거나 잘못 그린 경우, 또는 화면 상부·보닛에 차선을 잘못 그린 경우다. 한 프레임은 한 번만 센다.</p>{korean_summary}
<p>분모가 다르다. 검수 정밀도는 선택한 {total_budget:,}장 중 중요 오류의 비율이고, 회수율은 후보 전체에서 확인한 중요 오류 {qualify:,}장 중 선택한 비율이다. GP의 회수율은 {totals['GP']/qualify:.2%}, 무작위는 {totals['Random']/qualify:.2%}였다. 사람의 라벨링 시간과 비용은 별도로 측정해야 한다. <a href="../../index.html#within-time">같은 시간대 안에서의 오류 발견율</a></p></section>
<section><h2>다른 도로에서도 차선을 더 잘 그렸나?</h2>{korean_rounds}
<p>모든 회차를 같은 m-v6에서 시작했다. 3개 도로 × 6개 날씨 × 24시간 × 5장으로 구성한 같은 시험 2,160장을 썼다. 세 방식은 매 회차 무작위보다 높았다. 1회차에는 RF, 2회차에는 GP, 3회차에는 OLS가 가장 높았다. 1회차는 선별 정책 개발에 썼고 2·3회차는 같은 69개 도로 링크에서 다른 세션으로 촬영했다. 학습 시드는 하나다.</p>
<p>시간대 효과도 달랐다. GP의 무작위 대비 차이는 야간 평균 +{night_delta:.2f}%p, 주간 평균 {day_delta:+.2f}%p였다.</p></section>
<section><h2>기존 라벨의 오류를 찾아 교정했다</h2><p>교차로 점선의 GP 예상 IoU는 0.503, 기존 라벨로 계산한 값은 0.124였다. 점선 10개의 분류를 고치자 같은 예측의 실측값이 0.655가 됐다. 이처럼 GP 예상 IoU와 기존 라벨로 계산한 IoU가 크게 어긋난 장면을 우선 검수하면 잘못 붙은 라벨을 찾을 수 있다. 비슷한 장면끼리 대조해 같은 종류의 도로 표시가 서로 다른 클래스로 기록됐는지도 확인할 수 있다. <a href="../../index.html#label-audit">원래 라벨과 검수본 비교</a></p></section>
<section><h2>누적 실험</h2><p>야간·전환 시간대가 20%인 후보 묶음에서 무작위로 매회 4,096장을 선별하고 직전 모델부터 10,000스텝 학습했다. 고정 시험셋 2,160장에서 1~3회차의 차선 IoU는 각각 {rd20_scores}였다. <a href="../../index.html#rd20">RD20 회차별 오류 발견 수와 시험 결과</a></p>
<p>같은 m-v6와 첫 회차 후보 {replay['candidates']:,}장으로 선별만 재현했다. 후보의 중요 오류 {replay['important_error_frames']:,}장 중 GP는 {replay_gp['errors_found']:,}장({replay_gp['recall']:.1%}), 원래 무작위 추출은 {replay_rd['errors_found']:,}장({replay_rd['recall']:.1%})을 회수했다. 두 방식 모두 검수량은 {budget:,}장이다.</p></section>
<section id="files"><h2>실험 결과 내려받기</h2><p><a href="summary.csv" download>요약 CSV</a> · <a href="selection.csv" download>선별 원장</a> · <a href="perception.csv" download>체크포인트 점수</a> · <a href="review-yield.svg">검수 수율 그림</a> · <a href="retraining-gain.svg">재학습 비교 그림</a> · <a href="../../index.html#weather-hour">날씨·시각별 차이</a></p></section>
</main></body></html>"""
    (folder / "brief-ko.html").write_text(brief + "\n")
    evidence = json.loads((folder / "scene-decisions.json").read_text())
    scenes = {scene["case"]: scene for scene in evidence["cases"]}
    scene_scores = {name: {key: row[key] for key in ("estimated_iou", "measured_iou")}
                    for name, row in scenes.items() if "selected_for_review" in row and row.get("section") != "discussion"}
    case = f'<script type="application/json" id="frame-score-data">{json.dumps(scene_scores)}</script>'
    missed = scenes["covered-road"]
    missed_case = (f"<p>On this covered roadway, the baseline marked part of the crosswalk on the right as a lane. "
                   f"The GP estimated an IoU of {missed['estimated_iou']:.3f}. The ground truth gave {missed['measured_iou']:.3f}. "
                   f"This error fell outside the {missed['review_budget']:,} frames selected for review in the first collection.</p>")
    abstract = (f"<p>On a long drive, checking every video frame by hand for model errors takes too much time. "
                f"We tested CURVE on a model that marks lane pixels. CURVE uses 28 features from each camera image "
                f"and its predicted lane mask to choose which frames to review. "
                f"A Gaussian process (GP) estimates how closely the predicted mask matches the simulator’s label. We measure this overlap using intersection over union (IoU).</p>\n"
                f"<p>On {new_count:,} new simulator frames, the estimates differed from the measured IoU by {new_mae:.4f} on average (mean absolute error). "
                f"Across three offline collections, {qualify:,} of {sum(pools):,} candidates ({qualify/sum(pools):.1%}) "
                f"contained an important lane error. With the labels hidden, the GP selected "
                f"{total_budget:,} frames ({total_budget/sum(pools):.0%}) for review. "
                f"Of those, <strong>{precision['GP']:.1%} ({totals['GP']:,} frames) contained a confirmed error</strong>, "
                f"compared with {precision['Random']:.1%} for random sampling with the same number of frames reviewed. "
                f"In each independent experiment, training on GP-selected frames gave higher lane IoU on roads kept for testing "
                f"than training on randomly selected frames.</p>")
    junction = scenes["Relabel the junction"]
    audit = evidence["label_audit"]
    audit_view = f"""<fieldset class="audit-pair" id="junction-reference">
<legend id="frame-reference">Compare labels for the same prediction</legend>
<input type="radio" name="audit-reference" id="audit-original" checked><label for="audit-original">Original label</label>
<input type="radio" name="audit-reference" id="audit-corrected"><label for="audit-corrected">Corrected label</label>
<div class="audit-figures" id="sunny-junction-frames">
  <figure id="sunny-junction"><a href="assets/sunny-junction/m-v6.png"><img loading="lazy" src="assets/sunny-junction/m-v6.png" width="640" height="360" alt="The baseline prediction traces two rows of guide dashes at a junction."></a><figcaption>Baseline prediction · Pilot GP estimate <strong>{junction['estimated_iou']:.3f} IoU</strong></figcaption></figure>
  <figure class="original-mask"><a href="assets/sunny-junction/GT_lane_overlay.png"><img loading="lazy" src="assets/sunny-junction/GT_lane_overlay.png" width="640" height="360" alt="The original lane mask omits the guide dashes ahead of the car."></a><figcaption>Original label · Measured <strong>{junction['original_measured_iou']:.3f} IoU</strong></figcaption></figure>
  <figure class="corrected-mask"><a href="assets/sunny-junction/reviewed-lanes.png"><img loading="lazy" src="assets/sunny-junction/reviewed-lanes.png" width="640" height="360" alt="The corrected lane mask includes both rows of guide dashes."></a><figcaption>Corrected label · Measured <strong>{junction['reviewed_measured_iou']:.3f} IoU</strong></figcaption></figure>
</div></fieldset>
<p class="source"><a href="assets/sunny-junction/RGB.png">Inspect the original camera image</a></p>
<details class="result-detail"><summary>How we chose labels to check</summary>
<p>We later checked the first collection again. We ranked frames by how far the pilot GP’s estimate was above the IoU measured with the original label. The first {audit['budget']:,} frames included {audit['by_estimated_minus_original']:,} of {audit['confirmed_junction_dash_corrections']:,} confirmed labeling errors. Choosing the frames with the lowest measured IoU found {audit['by_lowest_original_iou']:,}. A reviewer still has to inspect the image to tell a labeling mistake from a prediction error.</p></details>"""
    blocks={"overview":overview,"abstract":abstract,"comparison":comparison,"case":case,"missed-case":missed_case,"audit":audit_view,"review":review_block,"retraining":retraining,"quality":quality,"cumulative":cumulative,"protocol":protocol}
    index=site/'index.html'
    page=index.read_text()
    for name, content in blocks.items():
        start,end=[f"<!-- {edge} {name} results -->" for edge in ("BEGIN","END")]
        before, rest = page.split(start)
        _, after = rest.split(end)
        indentation = before.rsplit("\n", 1)[-1]
        separator = "\n" + indentation
        page = before + start + separator + content.replace("\n", separator) + separator + end + after
    index.write_text(page)
