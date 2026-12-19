"""Render the Paper edition's 15,000-frame study from its published CSVs."""
import csv
from statistics import mean

from matplotlib.figure import Figure

FILES = "results/range30/"
WEATHER = ("Sunny", "Cloudy", "Foggy", "Rainy", "Storm", "Snowy")
DAYPARTS = ("day", "transition", "night")


def read_csv(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def signed(points):
    return f"{points:+.2f}".replace("-", "−")


def trajectory(folder, models, metric, save_svg):
    fig = Figure(figsize=(3.7, 2.15))
    ax = fig.subplots()
    fig.subplots_adjust(left=.12, right=.84, bottom=.18, top=.94)
    for arm, name, ink, marker, style, offset in [
        ("RD", "Random", "#586872", "s", "--", -8),
        ("GP", "CURVE", "#126453", "o", "-", 4),
    ]:
        checkpoints = ["B0"] + [f"{arm}{n}" for n in range(1, 4)]
        scores = [100 * float(models[m][metric]) for m in checkpoints]
        ax.plot(range(4), scores, color=ink, marker=marker, linestyle=style, lw=2,
                markersize=4.5, label=name, clip_on=False)
        ax.annotate(f"{scores[-1]:.2f}", (3, scores[-1]), xytext=(6, offset),
                    textcoords="offset points", color=ink, va="center", fontsize=9, fontweight="bold")
    ax.set(xlim=(-.07, 3.04), ylim=(20, 70), yticks=[20, 30, 40, 50, 60, 70])
    ax.set_xticks(range(4), ["Baseline", "3k", "6k", "9k"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3df", linewidth=.65)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor="#44534e", labelsize=9, pad=4)
    save_svg(fig, folder / f"{metric}.svg")


def heatmap(environments):
    def gain(weather, part):
        return 100 * (environments["GP3", weather, part] - environments["RD3", weather, part])

    def cell(value):
        # Fixed bins in percentage points, using warm tones for losses and teal for gains.
        band = ("loss" if value < 0 else "neutral" if value < 1 else "low" if value < 3
                else "mid" if value < 5 else "high")
        return f'<td class="heat-{band}">{signed(value)}</td>'

    rows = []
    for weather in WEATHER:
        values = [gain(weather, part) for part in DAYPARTS]
        rows.append(f'<tr><th scope="row">{weather}</th>' + "".join(map(cell, values))
                    + f'<td class="heat-average">{signed(mean(values))}</td></tr>')
    dayparts = [mean(gain(w, part) for w in WEATHER) for part in DAYPARTS]
    footer = "".join(f"<td>{signed(v)}</td>" for v in [*dayparts, mean(dayparts)])
    return f"""<figure class="range-figure weather-figure">
<table class="weather-matrix"><caption>Lane IoU difference after round 3 <span>CURVE minus random, percentage points</span></caption>
<thead><tr><th scope="col">Weather</th><th scope="col">Day</th><th scope="col">Twilight</th><th scope="col">Night</th><th scope="col">Mean</th></tr></thead>
<tbody>{''.join(rows)}</tbody><tfoot><tr><th scope="row">Mean</th>{footer}</tr></tfoot></table>
<figcaption>Each cell compares the two models on the same frames. Positive values favor CURVE. The mean gives each weather and time band equal weight.</figcaption>
</figure>"""


def build_blocks(site, table, save_svg):
    folder = site / FILES
    selection = read_csv(folder, "independent_selection.csv")
    stages = ("R1", "R2", "R3")
    by_pool = {(r["pool"], r["arm"]): r for r in selection}
    expected = {(stage, arm) for stage in stages for arm in ("RD", "GP")}
    if set(by_pool) != expected or len(selection) != len(expected):
        raise ValueError("Expected one GP and one random review list for each of the three pools")
    gp_hits = rd_hits = total = errors = budget = 0
    round_rows = []
    for stage in stages:
        gp, rd = by_pool[stage, "GP"], by_pool[stage, "RD"]
        if any(gp[k] != rd[k] for k in ("candidates", "selected", "actual_errors")):
            raise ValueError(f"Mismatched independent review populations in {stage}")
        hits, random_hits = int(gp["found"]), int(rd["found"])
        count, selected, eligible = (int(gp[k]) for k in ("candidates", "selected", "actual_errors"))
        gp_hits += hits
        rd_hits += random_hits
        errors += eligible
        total += count
        budget += selected
        round_rows.append((stage, f"{eligible:,}", f"{hits:,}", f"{random_hits:,}"))

    models = {r["model"]: r for r in read_csv(folder, "fixed_test_models.csv")}
    environments = {}
    for r in read_csv(folder, "fixed_test_18_environments.csv"):
        w, part = r["weather_daypart"].split("_")
        environments[r["model"], w, part] = float(r["iou"])
    for model, row in models.items():
        values = sorted(environments[model, w, p] for w in WEATHER for p in DAYPARTS)
        if abs(mean(values) - float(row["primary_mean18"])) > 1e-10 or abs(mean(values[:4]) - float(row["secondary_mean_worst4"])) > 1e-10:
            raise ValueError(f"Environment scores disagree with the checkpoint summary for {model}")
    gp3, rd3 = models["GP3"], models["RD3"]

    def difference(metric):
        return 100 * (float(gp3[metric]) - float(rd3[metric]))

    mean_gain = difference("primary_mean18")
    conditions = [(w, p) for w in WEATHER for p in DAYPARTS]
    baseline_order = sorted(conditions, key=lambda condition: environments[("B0", *condition)])
    weakest_four_gain = 100 * mean(environments["GP3", w, p] - environments["RD3", w, p]
                                   for w, p in baseline_order[:4])
    cumulative_review = read_csv(folder, "selection_audit.csv")
    audits = sorted((r for r in cumulative_review if r["arm"] == "GP"), key=lambda r: int(r["round"]))
    rd_budgets = {r["round"]: int(r["budget"]) for r in cumulative_review if r["arm"] == "RD"}
    added_images = [0]
    for r in audits:
        count = int(r["budget"])
        if rd_budgets.get(r["round"]) != count:
            raise ValueError(f"Unequal retraining budgets in round {r['round']}")
        added_images.append(added_images[-1] + count)
    ratio = gp_hits / rd_hits
    overview = f'<p class="hero-result">In the separate 30 m study, CURVE found <strong>{ratio:.2f}×</strong> as many frames with critical lane errors as random sampling.<small>Each method reviewed {budget:,} of {total:,} MORAI frames.</small></p>'
    abstract = f"""<p>Road video is easy to collect. Finding the frames where a lane model made a mistake usually requires someone to inspect its predictions. CURVE uses 28 measurements from the camera image and the predicted lane mask. A Gaussian process (GP) estimates lane quality and ranks unlabeled frames for review.</p>
<p>In the 30 m study, reviewing {budget / total:.0%} of the candidates recovered <strong>{gp_hits / errors:.2%} of all critical lane-error frames</strong>, compared with {rd_hits / errors:.2%} for random sampling. In three retraining rounds, both methods started from the same lane model and each added {added_images[-1]:,} training images. On {int(gp3['frames']):,} fixed test frames, CURVE led by <strong>{mean_gain:.2f} percentage points</strong> across 18 environments. On the four conditions with the lowest baseline IoU, the gap reached <strong>{weakest_four_gain:.2f} points</strong>.</p>"""

    bars = []
    for label, hits, css in [("CURVE (GP)", gp_hits, "gp"), ("Random", rd_hits, "rd")]:
        bars.append(f'<div class="yield-row"><span>{label}</span><span class="yield-track" aria-hidden="true"><i class="{css}" style="width:{100*hits/budget:.4f}%"></i></span><strong>{hits/budget:.2%}</strong></div>')
    counts = table("Confirmed errors per collection · 3,000 reviews per method", ["Collection", "All errors", "GP found", "Random found"], round_rows)
    review = f"""<p>Both methods chose {budget:,} frames across three collections. After the lists were fixed, we opened the labels. CURVE found <strong>{gp_hits:,} frames with an important error</strong>. Random sampling found {rd_hits:,}.</p>
<figure class="range-figure yield-figure"><figcaption>How often did a review uncover an error?</figcaption>
{''.join(bars)}
<p class="figure-note">Filled length shows the share of reviewed frames with a confirmed error (precision).</p></figure>
<p>Of the {errors:,} error frames in the entire pool, CURVE recovered {gp_hits/errors:.2%} and random sampling recovered {rd_hits/errors:.2%}. Each frame counted once if the lane model missed or invented a marking near the car, or marked a lane above the road or on the hood.</p>
<details class="result-detail"><summary>Independent review counts by collection</summary>{counts}
<p class="source"><a href="{FILES}independent_selection.csv" download>Download counts, precision and recall (CSV)</a></p></details>"""

    panels = []
    for metric, label in [("primary_mean18", "18-environment mean"), ("secondary_mean_worst4", "Lowest four environments")]:
        trajectory(folder, models, metric, save_svg)
        delta = signed(difference(metric))
        panels.append(f'<div class="trajectory-panel"><p class="trajectory-label">{label}</p><span class="trajectory-gain">{delta} pp</span> <small>at round 3</small>'
                      f'<a href="{FILES}{metric}.svg"><img loading="lazy" width="370" height="215" src="{FILES}{metric}.svg" alt="{label} lane IoU after three rounds: CURVE {float(gp3[metric]):.2%}, random {float(rd3[metric]):.2%}."></a></div>')
    endpoint_rows = []
    for n in range(4):
        gp = models[f"GP{n}" if n else "B0"]
        rd = models[f"RD{n}" if n else "B0"]
        endpoint_rows.append((f"R{n} · {added_images[n]:,}" if n else "Baseline · 0",
                              *(f'{float(row[metric]):.2%}' for metric in ("primary_mean18", "secondary_mean_worst4") for row in (gp, rd))))
    endpoints = table("Lane IoU after each update", ["Round · new labels to date", "GP mean", "Random mean", "GP lowest four", "Random lowest four"], endpoint_rows)
    matched_rows = []
    for r in audits:
        eligible, slots = int(r["critical"]), int(r["budget"])
        use_precision = eligible >= slots
        divisor = slots if use_precision else eligible
        parent = "Baseline" if r["round"] == "1" else f'GP{int(r["round"])-1}'
        matched_rows.append((f'R{r["round"]} · {parent}', f'{eligible:,}', "Precision" if use_precision else "Recall",
                             *(f'{int(r[k]):,} ({int(r[k])/divisor:.2%})' if divisor else '0 (undefined)' for k in ("found", "same_parent_random_found"))))
    matched = table("Review lists scored against errors from the same lane model · 3,000 slots each",
                    ["Round · model", "All errors", "Metric", "GP", "Random"], matched_rows)
    estimates = read_csv(folder, "quality_prediction.csv")
    calibration = table("GP predictions before each update · lower mean absolute error (MAE) is better",
                        ["Lane model", "Collection", "Frames with defined IoU", "IoU MAE"],
                        [("Baseline" if r["parent"] == "B0" else r["parent"], r["candidate"],f'{int(r["defined"]):,}', f'{float(r["MAE"]):.4f}') for r in estimates])
    timing = read_csv(folder, "retraining_time.csv")
    seconds = {r["model"]: float(r["training_loop_seconds"]) for r in timing}
    if set(seconds) != set(models) - {"B0"} or len(timing) != len(seconds):
        raise ValueError("Expected a training time for each retrained checkpoint")
    if {(r["optimizer_steps"], r["batch_size"]) for r in timing} != {("10000", "8")}:
        raise ValueError("Both selection methods must use the reported 10,000 steps and batch size of eight")
    minutes = {arm: sum(seconds[f"{arm}{n}"] for n in range(1, 4)) / 60 for arm in ("GP", "RD")}
    retraining = f"""<p>Across three rounds, each method added {added_images[-1]:,} training images and fine-tuned its lane model for 30,000 steps. Mean lane IoU across 18 environments rose from {float(models['B0']['primary_mean18']):.2%} at baseline to <strong>{float(gp3['primary_mean18']):.2%} with GP selection</strong> and {float(rd3['primary_mean18']):.2%} with random selection.</p>
<p>Lane-model fine-tuning took <strong>{minutes['GP']:.1f} minutes</strong> across all three GP-selected rounds and {minutes['RD']:.1f} minutes with random selection. These times cover the training loops after the frames were selected.</p>
<figure class="range-figure trajectory-figure"><figcaption>30 m lane IoU by cumulative labeling budget</figcaption>
<div class="trajectory-key"><span>● CURVE (GP)</span><span>■ Random</span></div>
<div class="trajectory-grid">{''.join(panels)}</div>
<p class="figure-note">Both panels show lane IoU (%) against the number of new labels, on a shared vertical scale. The lowest four are ranked separately for each model.</p></figure>
<details class="result-detail"><summary>Checkpoint scores and cumulative review counts</summary>{endpoints}
<p>As the lane model improves, the number of remaining errors changes. We report precision when there are at least as many errors as review slots. When errors are scarcer, we report the fraction of all errors recovered (recall). Both lists below are checked against the same parent’s errors.</p>{matched}
<p class="source"><a href="{FILES}fixed_test_models.csv" download>Checkpoint IoU (CSV)</a> · <a href="{FILES}selection_audit.csv" download>Cumulative review counts (CSV)</a></p></details>
<details class="result-detail"><summary>How closely did the GP estimate 30 m lane IoU?</summary>{calibration}
<p>We refitted the GP for each updated lane model. Frames where neither mask contained a valid lane pixel had undefined IoU and were excluded from this error measure.</p><p class="source"><a href="{FILES}quality_prediction.csv" download>Quality estimation metrics (CSV)</a></p></details>"""

    means = {m: [mean(environments[m, w, p] for w in WEATHER) for p in DAYPARTS] for m in ("B0", "GP3", "RD3")}
    day_changes = [100*(g-r) for g,r in zip(means["GP3"], means["RD3"])]
    absolute_time = table("Absolute 30 m lane IoU by time band", ["Time band", "Baseline", "Random R3", "GP R3"],
                          [(label, *(f"{means[m][i]:.2%}" for m in ("B0", "RD3", "GP3")))
                           for i, label in enumerate(("Day", "Twilight", "Night"))])
    gains = {(w, p): environments["GP3", w, p] - environments["RD3", w, p]
             for w in WEATHER for p in DAYPARTS}
    twilight_night = [delta for (w, p), delta in gains.items() if p != "day"]
    positive = sum(delta > 0 for delta in twilight_night)
    best_w, best_p = max(gains, key=gains.get)
    largest_day = max(abs(gains[w, "day"]) for w in WEATHER)
    weather = f"""<p>The starting model scored {means['B0'][0]:.2%} in daylight, {means['B0'][1]:.2%} at twilight and {means['B0'][2]:.2%} at night. After three rounds, the GP-selected model scored close to the random-selection model in daylight ({signed(day_changes[0])} pp) and higher at twilight ({signed(day_changes[1])} pp) and at night ({signed(day_changes[2])} pp).</p>
{heatmap(environments)}
<p>GP selection led in {positive} of {len(twilight_night)} twilight and night comparisons. The largest gap occurred in the {best_w.lower()} {best_p} condition. Lane IoU was {environments['RD3',best_w,best_p]:.2%} with random selection and <strong>{environments['GP3',best_w,best_p]:.2%} with CURVE</strong>. Across all six weather conditions, the largest daylight difference was {100*largest_day:.2f} percentage points.</p>
<details class="result-detail"><summary>See the starting and final IoU by time band</summary>{absolute_time}</details>
<p class="source"><a href="{FILES}fixed_test_18_environments.csv" download>Absolute IoU for every weather and time band (CSV)</a></p>"""
    return {"overview": overview, "abstract": abstract, "gp-review": review,
            "gp-training": retraining, "gp-weather": weather}
