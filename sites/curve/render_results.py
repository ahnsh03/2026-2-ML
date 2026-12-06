"""Build the static CURVE figures and result tables from the public round summaries."""
import json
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


def table(caption, columns, rows):
    header = "".join(f'<th scope="col">{escape(col)}</th>' for col in columns)
    body = []
    for label, *cells in rows:
        values = "".join(f"<td>{escape(value)}</td>" for value in cells)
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
        rows.append([method, f"{hits:,}", f"{hits / budget:.1%}", f"{hits / errors:.1%}", f"{unknown:,}"])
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
    return f'''<h3>{title}</h3>
<p>Each method selected <strong>{budget:,} of {n:,} frames</strong> for review ({budget / n:.0%}). The simulator masks identified {errors:,} qualifying frames in the full pool.</p>
<figure class="review-figure">
  <a href="results/{chart.name}"><img src="results/{chart.name}" alt="{escape(alt, quote=True)}"></a>
  <figcaption>Frames with a qualifying error among {budget:,} review slots. About {gp_per_100} of every 100 GP selections and {random_per_100} of every 100 random selections contained a qualifying error.</figcaption>
</figure>
<p>Daylight made up {mix['Daylight'] / n:.0%} of the pool. The GP selected {gp_mix['Daylight']:,} daylight frames and {gp_mix['Night']:,} night frames. This shift in coverage matters when the same selection becomes training data.</p>
<details class="result-detail"><summary>Review counts and scene coverage</summary>
{yields}
<p>Yield is the share of all selected frames with a qualifying error. Recall is the share of the pool’s qualifying frames recovered. Unresolved frames had insufficient evidence for an error decision and still occupied a review slot.</p>
{coverage}
</details>'''


def retraining_block(report, source):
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
    return f'''<h3>{escape(report["title"])}</h3>
<p>The retrained models each used {train['new_frames']:,} selected images, the same {train['replay_pool']:,}-image replay pool and {train['optimizer_steps']:,} optimizer steps with one training seed.</p>
{summary}
<p>{escape(report["interpretation"])}</p>
<p>For each road, weather and hour, we pool the lane pixels in five frames before calculating IoU. Each combination has equal weight within its panel. The 24-hour road is reported separately so its many observations do not dominate the comparison.</p>
{hourly}
<p><strong>Did earlier performance hold up?</strong> On {retention['frames']:,} historical front, left and right camera images, the starting model scored {original['Starting m-v6']:.4f} pooled lane IoU. After retraining the scores were {retention_scores}.</p>
<p class="source"><a href="results/{source.name}">Download the round summary and source hashes (JSON)</a></p>'''


def main():
    sources = sorted((SITE / "results").glob("round-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    if not sources:
        raise ValueError("No round summaries found")
    blocks = {"review": [], "retraining": []}
    for source in sources:
        report = json.loads(source.read_text())
        blocks["review"].append(review_block(report, source))
        blocks["retraining"].append(retraining_block(report, source))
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
