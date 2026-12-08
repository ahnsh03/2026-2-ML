"""Build the static CURVE figures and result tables from the public round summaries."""
import csv
import json
import math
import re
from html import escape
from io import StringIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter


SITE = Path(__file__).resolve().parent / "dist"
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "curve"})


def save_svg(figure, output, **options):
    document = StringIO()
    figure.savefig(document, format="svg", metadata={"Date": None}, **options)
    output.write_text("\n".join(line.rstrip() for line in document.getvalue().splitlines()) + "\n")


def review_chart(report, output):
    budget = report["budget"]
    methods = list(report["review"])
    figure = Figure(figsize=(4.5, .55 + .7 * len(methods)))
    ax = figure.subplots()
    figure.subplots_adjust(left=.045, right=.945, bottom=.21, top=.97)
    for i, method in enumerate(methods):
        hits = report["review"][method]["errors_found"]
        ink = "#12685b" if method == "CURVE (GP)" else "#536773"
        ax.text(0, i - .35, method, va="center", color="#20262a", fontsize=12)
        ax.text(budget, i - .35, f"{hits:,}", va="center", ha="right",
                color="#20262a", fontsize=12, weight="bold")
        ax.barh(i, budget, height=.28, color="#edf1f0")
        ax.barh(i, hits, height=.28, color=ink)
    ax.set(xlim=(0, budget), ylim=(len(methods) - .6, -.59), yticks=[])
    ax.set_xticks([0, budget / 2, budget])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#b9c3c3")
    ax.tick_params(axis="x", length=3, color="#b9c3c3", labelcolor="#475153", labelsize=10)
    save_svg(figure, output)


def table(caption, columns, rows, *, leaders=None):
    header = "".join(f'<th scope="col">{escape(col)}</th>' for col in columns)
    body = []
    for label, *cells in rows:
        values = []
        for column, value in zip(columns[1:], cells):
            content = escape(value)
            if leaders and column == leaders.get(label):
                content = f"<strong>{content}</strong>"
            values.append(f"<td>{content}</td>")
        values = "".join(values)
        body.append(f'<tr><th scope="row">{escape(label)}</th>{values}</tr>')
    return "\n".join([
        '<div class="table-wrap"><table>',
        f"  <caption>{escape(caption)}</caption>",
        f"  <thead><tr>{header}</tr></thead>",
        "  <tbody>",
        *(f"    {row}" for row in body),
        "  </tbody>",
        "</table></div>",
    ])


def overview_block(report, prefix):
    review = report["review"]
    budget = report["budget"]
    gp = review["CURVE (GP)"]["errors_found"] / budget
    random = review["Uniform random"]["errors_found"] / budget
    return f'''<aside class="overview" aria-label="Measured result">
  <p><strong>{escape(report['title'])}</strong> · {budget:,} review slots per method.</p>
  <p>Of every 100 frames selected, about {gp * 100:.0f} matched the error criteria with CURVE and {random * 100:.0f} with random sampling. <a href="#{prefix}-review">Review counts</a> · <a href="#{prefix}-retraining">Retraining results</a></p>
</aside>'''


def selected_example(report):
    scene = report["selected_example"]
    images = {name: escape(path) for name, path in scene["images"].items()}
    total = scene["tp"] + scene["fp"] + scene["fn"]
    measured = scene["tp"] / total
    return f'''<figure class="selection-photo">
  <figcaption><strong>{escape(scene["scene"])} at {scene["hour"]:02}:00.</strong> A frame from the GP review list ({escape(report["title"])}).</figcaption>
  <label class="audit-toggle"><input type="checkbox" aria-controls="selected-prediction region-key"> Show the nine monitor regions</label>
  <div class="selection-pair">
    <figure id="selected-prediction"><figcaption>m-v6 prediction</figcaption>
      <a class="without-regions" href="{images["prediction"]}"><img src="{images["prediction"]}" width="640" height="360" alt="Green lane markings predicted by the starting model." loading="lazy"></a>
      <a class="with-regions" href="{images["regions"]}"><img src="{images["regions"]}" width="640" height="360" alt="The same prediction with white boundaries around the nine fixed camera regions." loading="lazy"></a>
    </figure>
    <figure><figcaption>Simulator label</figcaption>
      <a href="{images["label"]}"><img src="{images["label"]}" width="640" height="360" alt="Reference lane markings in green on the same frame." loading="lazy"></a>
    </figure>
  </div>
  <p class="region-key" id="region-key">Four regions cover the upper image. The far and near road each have a left and right region. The ninth covers the hood.</p>
  <p>{escape(scene["observation"])}</p>
  <p><strong>Before labeling</strong> the GP estimated lane IoU at {scene["estimated_iou"]:.3f}. <strong>After selection</strong> the mask gave a measured <a href="#iou-definition">frame IoU</a> of {measured:.3f}.</p>
</figure>'''


def mix_figure(report):
    groups = {"Candidate pool": report["candidate_mix"]}
    groups.update({name: data["selected_mix"] for name, data in report["review"].items()})
    labels = list(report["candidate_mix"])
    lines = []
    for name, counts in groups.items():
        total = sum(counts.values())
        shares = [counts[label] / total for label in labels]
        bars = "".join(f'<span style="width:{share:.6%}"></span>' for share in shares)
        description = ", ".join(f"{label} {share:.1%}" for label, share in zip(labels, shares))
        lines.append(f'<li><span>{escape(name)}</span><span class="mix-bar" role="img" aria-label="{escape(description)}">{bars}</span></li>')
    legend = "".join(f"<li>{escape(label)}</li>" for label in labels)
    return f'''<figure class="mix-figure">
  <ul class="mix-legend" aria-label="Time of day">{legend}</ul>
  <ul class="mix-rows">{''.join(lines)}</ul>
  <figcaption>Percentages use the total for each group. See exact counts in the table below.</figcaption>
</figure>'''


def hourly_figure(data, output):
    scores = data["scores"]
    figure = Figure(figsize=(5, 3.2))
    ax = figure.subplots()
    figure.subplots_adjust(left=.12, right=.96, top=.78, bottom=.18)
    styles = {
        "Starting m-v6": ("#414c55", ":", "s"),
        "Uniform random": ("#8d4e26", "--", "^"),
        "CURVE (GP)": ("#116858", "-", "o"),
    }
    for method, hourly in scores.items():
        if len(hourly) != 24:
            raise ValueError(f"Expected 24 hourly measurements for {method}")
        color, style, marker = styles.get(method, (None, "-.", "D"))
        ax.plot(range(24), hourly, label=method, color=color, linestyle=style,
                linewidth=1.7, marker=marker, markevery=3, markersize=4)
    ax.set(xlim=(-.3, 23.3), ylim=(0, 1), xlabel="Simulator hour",
           xticks=[0, 6, 12, 18, 23], yticks=[0, .25, .5, .75, 1])
    ax.set_xticklabels(["00", "06", "12", "18", "23"])
    ax.set_title("Lane IoU", loc="left", fontsize=11)
    ax.grid(axis="y", color="#dce1e1", linewidth=.6)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.15), frameon=False,
              ncol=3, fontsize=9, columnspacing=.9, handlelength=2)
    save_svg(figure, output, bbox_inches="tight", pad_inches=.12)
    baseline, gp = scores["Starting m-v6"], scores["CURVE (GP)"]
    return f'''<details class="result-detail"><summary>How did lane IoU change across 24 hours on one road?</summary>
<figure class="review-figure">
  <a href="results/{output.name}"><img src="results/{output.name}" loading="lazy" alt="Hourly lane IoU for all models on the 24-hour road. At midnight the starting model scores {baseline[0]:.3f} and GP scores {gp[0]:.3f}. At noon they score {baseline[12]:.3f} and {gp[12]:.3f}."></a>
  <figcaption>Each hour covers {data['frames_per_hour']} images across six weather conditions on the same road. At midnight, lane IoU was {baseline[0]:.3f} for the starting model, {scores['Uniform random'][0]:.3f} after random selection and {gp[0]:.3f} after GP selection. At noon all models scored between {min(values[12] for values in scores.values()):.3f} and {max(values[12] for values in scores.values()):.3f}.</figcaption>
</figure>
</details>'''


def retrained_methods(report):
    return [method for method in report["condition_balanced_lane_iou"]
            if method not in ("Starting m-v6", "Uniform random")]


def comparison_rows(report, method):
    scores = report["condition_balanced_lane_iou"]
    rows = []
    for key, panel in report["panels"].items():
        rows.append((panel["name"], scores[method][key] - scores["Uniform random"][key]))
    prior = report["historical_retention"]["pooled_lane_iou"]
    if method in prior:
        rows.append(("Historical cameras · pooled", prior[method] - prior["Uniform random"]))
    return rows


def export_comparison(report, method, rows, scale, output):
    figure = Figure(figsize=(7.2, 1.25 + .43 * len(rows)))
    ax = figure.subplots()
    figure.subplots_adjust(left=.30, right=.85, top=.79, bottom=.23)
    ax.set(xlim=(-scale, scale), ylim=(len(rows) - .5, -.5), xlabel="Change in lane IoU")
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_xticks([-scale, 0, scale], [f"−{scale:.2f}", "0", f"+{scale:.2f}"])
    ax.axvline(0, color="#5d6b6a", linewidth=.8)
    for index, (label, value) in enumerate(rows):
        ax.barh(index, value, height=.32, color="#176c5e" if value >= 0 else "#8e5737")
        ax.text(1.04, index, f"{value:+.4f}".replace("-", "−"), va="center", transform=ax.get_yaxis_transform())
        if label == "Historical cameras · pooled":
            ax.axhline(index - .5, color="#9aa6a8", linestyle="--", linewidth=.65)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#8d9999")
    ax.tick_params(axis="y", length=0, pad=8, labelsize=10)
    figure.suptitle(f"{report['title']}  ·  {method} vs. uniform random", fontsize=13)
    save_svg(figure, output, bbox_inches="tight", pad_inches=.17)


def paired_figure(report, method, scale, source):
    slug = re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")
    output = source.with_name(f"{source.stem}-{slug}-vs-random.svg")
    values = comparison_rows(report, method)
    export_comparison(report, method, values, scale, output)
    rows = []
    for name, difference in values:
        share = abs(difference) / (2 * scale)
        left = .5 - share if difference < 0 else .5
        direction = "negative" if difference < 0 else "positive"
        value = f"{difference:+.4f}".replace("-", "−") if difference else "0.0000"
        row_class = ' class="historical"' if name == "Historical cameras · pooled" else ""
        rows.append(f'''<li{row_class}><span>{escape(name)}</span>
    <span class="delta-track" aria-hidden="true"><i class="{direction}" style="left:{left:.6%};width:{share:.6%}"></i></span>
    <strong>{value}</strong></li>''')
    marks = f'<span>−{scale:.2f}</span><span>0</span><span>+{scale:.2f}</span>'
    return f'''<figure class="paired-figure">
  <figcaption><strong>Change in lane IoU for {escape(method)} compared with random selection</strong></figcaption>
  <ul>{''.join(rows)}</ul>
  <div class="delta-axis" aria-hidden="true">{marks}</div>
  <p>Zero means both retrained models scored equally. <a href="results/{output.name}" download>Download figure (SVG)</a></p>
</figure>'''


def paired_views(report, source, scale):
    methods = retrained_methods(report)
    if len(methods) == 1:
        return paired_figure(report, methods[0], scale, source)
    prefix = source.stem
    views = []
    for index, method in enumerate(methods):
        key = f"{prefix}-delta-{index}"
        checked = " checked" if method == "CURVE (GP)" else ""
        views.append(f'''<input type="radio" class="visually-hidden" name="{prefix}-delta" id="{key}"{checked}>
  <label for="{key}">{escape(method)}</label>
  <div class="delta-panel">{paired_figure(report, method, scale, source)}</div>''')
    return '<fieldset class="delta-views"><legend>Compare a selector with random sampling</legend>\n' + "\n".join(views) + "\n</fieldset>"


def write_validation_csv(report, output):
    """Export measured scores with the evaluation unit and denominator attached."""
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("round", "validation_set", "hour", "aggregation", "frames", "model", "lane_iou"))
        title = report["title"]
        for key, panel in report["panels"].items():
            for model, scores in report["condition_balanced_lane_iou"].items():
                writer.writerow((title, panel["name"], "", "equal road-weather-hour cells", panel["frames"], model, scores[key]))
        prior = report["historical_retention"]
        for model, score in prior["pooled_lane_iou"].items():
            writer.writerow((title, "Historical cameras", "", "pooled pixels", prior["frames"], model, score))
        if "clock_hourly_lane_iou" in report:
            clock = report["clock_hourly_lane_iou"]
            for model, scores in clock["scores"].items():
                for hour, score in enumerate(scores):
                    writer.writerow((title, report["panels"]["clock"]["name"], hour, "equal weather cells at this hour",
                                     clock["frames_per_hour"], model, score))


def frame_comparison(examples, prefix):
    frames = examples["frames"]
    methods = [*examples["checkpoint_sha256"], "Simulator label"]
    choices = []
    for index, method in enumerate(methods):
        pictures = []
        for frame in frames:
            description = f"{frame['hour']:02}:00 · {frame['weather'].lower()} weather"
            if method == "Simulator label":
                path = frame["simulator_label"]
                score = "Reference mask"
            else:
                result = frame["predictions"][method]
                path = result["overlay"]
                total = sum(result[key] for key in ("tp", "fp", "fn"))
                score = f"Frame IoU {result['tp'] / total:.3f}" if total else "No lane pixels"
            text = f"{method} overlay on the validation road at {frame['hour']:02}:00. {score}."
            pictures.append(f'''<figure>
      <a href="{escape(path)}"><img src="{escape(path)}" width="640" height="360" alt="{escape(text)}" loading="lazy"></a>
      <figcaption>{escape(description)} <strong>{score}</strong></figcaption>
    </figure>''')
        key = f"{prefix}-frame-{index}"
        checked = " checked" if index == 0 else ""
        choices.append(f'''<input type="radio" class="visually-hidden" name="{prefix}-frame-layer" id="{key}"{checked}>
    <label for="{key}">{escape(method)}</label>
    <div class="frame-pair">{''.join(pictures)}</div>''')
    observation = escape(examples.get("observation", ""))
    note = f'<p class="source">{observation}</p>' if observation else ""
    return f'''<details class="result-detail frame-examples" id="{prefix}-examples">
  <summary>{escape(examples["title"])}</summary>
  <p>Switch the green overlay to see what each model marked as lane. {escape(examples["selection"])}</p>
  <fieldset><legend class="visually-hidden">Lane overlay for both frames</legend>
    {''.join(choices)}
  </fieldset>
  {note}
</details>'''


def review_block(report, source):
    review = report["review"]
    mix = report["candidate_mix"]
    n, budget, errors = sum(mix.values()), report["budget"], report["qualifying_in_pool"]
    title = escape(report["title"])
    chart = source.with_suffix(".svg")
    rows = []
    for method, data in review.items():
        hits, unknown = data["errors_found"], data["undetermined"]
        if sum(data["selected_mix"].values()) != budget or not (0 <= hits <= min(errors, budget - unknown)):
            raise ValueError(f"Inconsistent review counts for {method} in {source.name}")
        recall = f"{hits / errors:.1%}" if errors else "N/A"
        rows.append([method, f"{hits:,}", f"{hits / budget:.1%}", recall, f"{unknown:,}"])
    review_chart(report, chart)
    alt = "Frames with a qualifying error. " + ". ".join(f"{k}, {v['errors_found']:,}" for k, v in review.items()) + "."
    gp_mix = review["CURVE (GP)"]["selected_mix"]
    gp_per_100 = round(100 * review["CURVE (GP)"]["errors_found"] / budget)
    random_per_100 = round(100 * review["Uniform random"]["errors_found"] / budget)
    mix_rows = [["Candidate pool", *[f"{n:,}" for n in mix.values()]]]
    for method, data in review.items():
        mix_rows.append([method, *[f"{data['selected_mix'][key]:,}" for key in mix]])
    yields = table("Error retrieval at the same review budget",
                   ["Selector", "Found", "Yield", "Recall", "Unresolved"], rows)
    coverage = table("Frames by simulator time of day", ["Group", *mix], mix_rows)
    prefix = source.stem
    return f'''<h3 id="{prefix}-review">{title}</h3>
<p>Each method selected <strong>{budget:,} of {n:,} frames</strong> for review ({budget / n:.0%}). The simulator masks identified {errors:,} qualifying frames in the full pool.</p>
<fieldset class="review-views">
  <legend class="visually-hidden">Choose a view of the {escape(report['title'])} selection</legend>
  <input type="radio" name="{prefix}-view" id="{prefix}-yield" class="view-yield visually-hidden" checked><label for="{prefix}-yield">Errors found</label>
  <input type="radio" name="{prefix}-view" id="{prefix}-mix" class="view-mix visually-hidden"><label for="{prefix}-mix">Time of day</label>
  <div class="yield-panel">
<figure class="review-figure">
  <a href="results/{chart.name}"><img src="results/{chart.name}" alt="{escape(alt, quote=True)}"></a>
  <figcaption>Frames with a qualifying error among {budget:,} review slots. About {gp_per_100} of every 100 GP selections and {random_per_100} of every 100 random selections contained a qualifying error.</figcaption>
</figure>
  </div>
  <div class="mix-panel">{mix_figure(report)}</div>
</fieldset>
<p>Daylight made up {mix['Daylight'] / n:.0%} of the pool. The GP selected {gp_mix['Daylight']:,} daylight frames and {gp_mix['Night']:,} night frames. This shift in coverage matters when the same selection becomes training data.</p>
<details class="result-detail"><summary>Review counts and scene coverage</summary>
{yields}
<p>Yield is the share of all selected frames with a qualifying error. Recall is the share of the pool’s qualifying frames recovered. Unresolved frames had insufficient evidence for an error decision and still occupied a review slot.</p>
{coverage}
</details>'''


def retraining_block(report, source, scale):
    scores = report["condition_balanced_lane_iou"]
    panels = report["panels"]
    train = report["training"]
    retention = report["historical_retention"]
    rows = []
    for key, panel in panels.items():
        values = [f"{scores[method][key]:.4f}" for method in scores]
        rows.append([f"{panel['name']} ({panel['frames']:,})", *values])
    summary = table("Condition-balanced lane IoU on the fixed validation frames",
                    ["Roads (frames)", *scores], rows)
    original = retention["pooled_lane_iou"]
    retrained = [f"{iou:.4f} for {escape(method)}" for method, iou in original.items()
                 if method != "Starting m-v6"]
    retention_scores = " and ".join([", ".join(retrained[:-1]), retrained[-1]]) if len(retrained) > 1 else retrained[0]
    hourly = ""
    if "clock_hourly_lane_iou" in report:
        hourly = hourly_figure(report["clock_hourly_lane_iou"], source.with_name(f"{source.stem}-hours.svg"))
    examples = frame_comparison(report["frame_examples"], source.stem) if "frame_examples" in report else ""
    csv_path = source.with_name(f"{source.stem}-validation.csv")
    write_validation_csv(report, csv_path)
    return f'''<h3 id="{source.stem}-retraining">{escape(report["title"])}</h3>
<p>The retrained models each used {train['new_frames']:,} selected images, the same {train['replay_pool']:,}-image replay pool and {train['optimizer_steps']:,} optimizer steps with one training seed.</p>
{paired_views(report, source, scale)}
<p>{escape(report["interpretation"])}</p>
<details class="result-detail"><summary>Lane IoU for each model and road group</summary>
{summary}
<p>For each road, weather and hour, we pool the lane pixels in five frames before calculating IoU. Each combination has equal weight within its panel. The 24-hour road is reported separately so its many observations do not dominate the comparison.</p>
<p><strong>Did earlier performance hold up?</strong> On {retention['frames']:,} historical front, left and right camera images, the starting model scored {original['Starting m-v6']:.4f} pooled lane IoU. After retraining the scores were {retention_scores}.</p>
</details>
{examples}
{hourly}
<p class="source"><a href="results/{csv_path.name}" download>Validation scores (CSV)</a> · <a href="results/{source.name}">Round summary and source hashes (JSON)</a></p>'''


def main():
    if (SITE / "results/independent/study.json").is_file():
        from render_study import build
        build(SITE, table, save_svg)
        return
    sources = sorted((SITE / "results").glob("round-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    if not sources:
        raise ValueError("No round summaries found")
    reports = [json.loads(source.read_text()) for source in sources]
    largest = max(abs(value) for report in reports for method in retrained_methods(report)
                  for _, value in comparison_rows(report, method))
    scale = max(1, math.ceil(largest * 100)) / 100
    blocks = {"overview": [overview_block(reports[-1], sources[-1].stem)], "example": [], "review": [], "retraining": []}
    example = next((report for report in reversed(reports) if "selected_example" in report), None)
    if example is not None:
        blocks["example"].append(selected_example(example))
    if len(sources) > 1:
        for section in ("review", "retraining"):
            links = [f'<a href="#{source.stem}-{section}">{escape(report["title"])}</a>'
                     for source, report in zip(sources, reports)]
            blocks[section].append(f'<nav class="round-nav" aria-label="{section.title()} rounds">' + " · ".join(links) + "</nav>")
    for source, report in zip(sources, reports):
        blocks["review"].append(review_block(report, source))
        blocks["retraining"].append(retraining_block(report, source, scale))
    index = SITE / "index.html"
    page = index.read_text()
    for name, parts in blocks.items():
        start, end = (f"<!-- {edge} {name} results -->" for edge in ("BEGIN", "END"))
        before, rest = page.split(start)
        _, after = rest.split(end)
        content = "\n".join(parts)
        page = before + start + "\n        " + content.replace("\n", "\n        ") + "\n        " + end + after
    index.write_text(page)


if __name__ == "__main__":
    main()
