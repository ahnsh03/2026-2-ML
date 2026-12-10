"""Render the Paper gallery from matched, 30 m lane-pixel counts."""
import json
from html import escape
from pathlib import Path


def gallery_blocks():
    evidence = json.loads(Path(__file__).with_name("retraining-scenes.json").read_text())
    buttons, details, links = [], [], []
    for i, scene in enumerate(evidence["scenes"]):
        slug, title = scene["slug"], escape(scene["title"])
        folder = f"assets/retraining/{slug}"
        panel = f"prediction-{slug}"
        buttons.append(
            f'<button type="button" aria-pressed="{str(i == 0).lower()}" aria-controls="{panel}">'
            f'<img src="{folder}/thumb.webp" width="192" height="108" loading="lazy" alt="">'
            f'<span>{title}</span></button>'
        )
        baseline, retrained = (
            counts["tp"] / (counts["tp"] + counts["fp"] + counts["fn"])
            for counts in (scene["baseline_counts"], scene["retrained_counts"])
        )
        details.append(f'''<div id="{panel}"{'' if i == 0 else ' hidden'}>
<h4>{title}</h4>
<p>{escape(scene["note"])}</p>
<dl class="frame-metrics"><div><dt>Baseline lane IoU</dt><dd>{baseline:.2%}</dd></div>
<div><dt>Retrained lane IoU</dt><dd>{retrained:.2%}</dd></div></dl>
<p class="frame-gain"><strong>+{100 * (retrained - baseline):.2f} percentage points</strong> on this frame.</p>
</div>''')
        links.append(
            f'<li>{title} · <a href="{folder}/baseline.webp">Baseline ({baseline:.2%})</a> · '
            f'<a href="{folder}/retrained.webp">CURVE retrained ({retrained:.2%})</a> · '
            f'<a href="{folder}/reference.webp">Ground truth</a></li>'
        )
    return {"prediction-scenes": "\n".join(buttons), "prediction-scores": "\n".join(details),
            "prediction-links": "<ul>\n" + "\n".join(links) + "\n</ul>"}
