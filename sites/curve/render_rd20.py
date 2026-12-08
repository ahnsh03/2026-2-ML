"""Render the RD-only follow-up from its released scores for either CURVE edition."""
import csv
from decimal import Decimal
from pathlib import Path

from matplotlib.figure import Figure


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_follow_up(results):
    rounds = sorted(read_csv(results / "rd20-rounds.csv"), key=lambda r: int(r["round"]))
    if [r["model"] for r in rounds] != ["baseline", "RD20-r1", "RD20-r2", "RD20-r3"]:
        raise ValueError("Expected baseline and three cumulative RD20 checkpoints")
    ledger = {r["model"]: r for r in read_csv(results / "cumulative-rd-follow-up.csv")}
    labels = [int(r["new_labels"]) for r in rounds]
    scores = [Decimal(r["fixed_lane_iou_pct"]) for r in rounds]
    if labels != [0, 4096, 8192, 12288]:
        raise ValueError("Unexpected RD20 labeling budget")
    for row, score in zip(rounds[1:], scores[1:]):
        entry = ledger[row["model"]]
        if (entry["study"] != "random_only_follow_up" or entry["training_steps_per_round"] != "10000"
                or entry["fixed_test_frames"] != "2160" or Decimal(entry["fixed_test_lane_iou_pct"]) != score):
            raise ValueError(f"RD20 result differs between releases for {row['model']}")
    reference = ledger["GPr3"]
    if (reference["study"], reference["training_steps_per_round"], reference["fixed_test_frames"]) != (
            "matched_four_selector", "18000", "2160"):
        raise ValueError("Unexpected GPr3 reference protocol")
    gp = Decimal(reference["fixed_test_lane_iou_pct"])
    return rounds, scores, gp


def render(results, table, save_svg):
    rounds, scores, gp = read_follow_up(results)
    labels = [int(r["new_labels"]) for r in rounds]
    precision = Decimal(".01")
    gap = gp.quantize(precision) - scores[-1].quantize(precision)

    fig = Figure(figsize=(5.8, 3.05))
    ax = fig.subplots()
    fig.subplots_adjust(left=.12, right=.955, bottom=.20, top=.83)
    color = "#12665f"
    ax.plot(range(4), list(map(float, scores)), color=color, marker="o", lw=2.5, ms=7,
            label="RD20 follow-up")
    ax.scatter(3, float(gp), marker="D", s=56, facecolor="white", edgecolor="#86501e",
               lw=1.8, label="GPr3 (original study)", zorder=4)
    ax.annotate(f"{gp:.2f}%", (3, float(gp)), xytext=(0, 8), textcoords="offset points",
                ha="center", color="#734315", weight="bold")
    for i, score in enumerate(scores):
        ax.annotate(f"{score:.2f}%", (i, float(score)), xytext=(0, -13 if i in (0, 3) else 8),
                    ha="center", textcoords="offset points", color=color, weight="bold")
    ax.set(xticks=range(4), xticklabels=[f"{v:,}" for v in labels], xlim=(-.25, 3.26), ylim=(35, 74),
           ylabel="Lane IoU (%)", xlabel="Cumulative new labels")
    ax.set_yticks([40, 50, 60, 70])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3e2", lw=.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.04))
    save_svg(fig, results / "rd20-trajectory.svg")

    figure = ('<figure class="study-chart"><a href="results/rd20-trajectory.svg">'
              '<img src="results/rd20-trajectory.svg" width="580" height="305" loading="lazy" '
              'alt="RD20 rises from baseline to round two and levels off in round three. '
              'The diamond marks the original study’s final GP score."></a>'
              '<figcaption>Same 2,160 test frames. The line follows RD20. The diamond marks GPr3 from a separate experiment.</figcaption></figure>')
    keys = ("fixed_lane_iou_pct", "day_iou_pct", "transition_iou_pct", "night_iou_pct")
    body = [("Baseline" if r["round"]=="0" else r["model"], *(f"{Decimal(r[k]):.2f}%" for k in keys)) for r in rounds]
    score_table = table("RD20 lane IoU by round and time of day", ("Model","Overall","Day","Twilight","Night"), body)
    conditions = ("RD20 sampled 4,096 unused frames per round from one pool of 20,480 frames. "
                  "Night and twilight together made up 20% of the pool. Each round trained for 10,000 steps.")
    comparison = (f"At 12,288 labels, RD20-r3 scored <strong>{scores[-1]:.2f}%</strong>. "
                  f"The original GPr3 scored <strong>{gp:.2f}%</strong> using fresh candidate pools with about "
                  "50% night and twilight and 18,000 steps per round. The displayed scores differ by "
                  f"<strong>{gap:.2f} percentage points across experiments</strong> ({gp-scores[-1]:.5f} before rounding). "
                  "The selector, candidate pools and training schedule all changed.")
    links = ('<p class="source"><a href="results/rd20-rounds.csv" download>RD20 results by round (CSV)</a> · '
             '<a href="results/cumulative-rd-follow-up.csv" download>Study conditions and checkpoints (CSV)</a></p>')
    return figure, score_table, conditions, comparison, links


def render_showcase():
    from render_results import save_svg, table
    site = Path(__file__).resolve().parents[1] / "lanes-in-focus/dist"
    figure, score_table, conditions, comparison, links = render(site / "results", table, save_svg)
    index = site / "index.html"
    start, end = "<!-- BEGIN RD20 results -->", "<!-- END RD20 results -->"
    before, block = index.read_text().split(start)
    _, after = block.split(end)
    content = (f'<div class="result-text"><h3>How did random sampling perform with fewer dark scenes?</h3>'
               f'<p>{conditions}</p><p>{comparison}</p>{links}</div>\n'
               f'<div class="chart">{figure}{score_table}</div>')
    index.write_text(before + start + "\n" + content + "\n" + end + after)


if __name__ == "__main__":
    render_showcase()
