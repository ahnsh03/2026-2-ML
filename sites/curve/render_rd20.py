"""Read the RD20 follow-up scores and render their archived trajectory chart."""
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


def render(results, save_svg):
    rounds, scores, gp = read_follow_up(results)
    labels = [int(r["new_labels"]) for r in rounds]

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


if __name__ == "__main__":
    from render_results import save_svg

    render(Path(__file__).resolve().parents[1] / "lanes-in-focus/dist/results", save_svg)
