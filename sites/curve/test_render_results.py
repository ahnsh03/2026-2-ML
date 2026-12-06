"""Regression checks for publishing the next CURVE study round."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import render_results


class RoundPublicationTests(unittest.TestCase):
    def test_add_replication_with_more_selectors_and_no_frame_examples(self):
        template = render_results.SITE
        with TemporaryDirectory() as directory:
            site = Path(directory)
            results = site / "results"
            results.mkdir()
            (site / "index.html").write_text((template / "index.html").read_text())
            report = json.loads((template / "results/round-1.json").read_text())
            controls = ("Starting m-v6", "Uniform random", "CURVE (GP)")
            report["condition_balanced_lane_iou"] = {m: report["condition_balanced_lane_iou"][m] for m in controls}
            report["review"] = {m: report["review"][m] for m in controls[1:]}
            (results / "round-1.json").write_text(json.dumps(report))
            report["title"] = "Round 2 · replication"
            report.pop("selected_example", None)
            report.pop("frame_examples", None)
            report.pop("clock_hourly_lane_iou", None)
            scores = report["condition_balanced_lane_iou"]
            scores["Random forest"] = {panel: value - .12 for panel, value in scores["Uniform random"].items()}
            report["review"]["Random forest"] = dict(report["review"]["Uniform random"])
            report["qualifying_in_pool"] = 0
            for method in report["review"].values():
                method["errors_found"] = 0
            (results / "round-2.json").write_text(json.dumps(report))
            with patch.object(render_results, "SITE", site):
                render_results.main()
                first = {f: f.read_bytes() for f in site.rglob("*") if f.is_file()}
                render_results.main()
            self.assertEqual(first, {f: f.read_bytes() for f in site.rglob("*") if f.is_file()})
            page = (site / "index.html").read_text()
            start = page.index("<!-- BEGIN overview results -->")
            end = page.index("<!-- END overview results -->")
            overview = page[start:end]
            self.assertIn('href="#round-2-review"', overview)
            self.assertIn('href="#round-2-retraining"', overview)
            self.assertIn("Round 2 · replication", overview)
            self.assertNotIn("Round 1", overview)
            example = page.split("<!-- BEGIN example results -->")[1].split("<!-- END example results -->")[0]
            self.assertNotIn("Round 2", example)
            self.assertEqual(page.count('id="round-2-retraining"'), 1)
            self.assertEqual('id="round-1-examples"' in page, "frame_examples" in json.loads((results / "round-1.json").read_text()))
            self.assertNotIn('id="round-2-examples"', page)
            self.assertFalse((results / "round-2-hours.svg").exists())
            self.assertIn("<td>N/A</td>", page)
            self.assertIn(">−0.1200</strong>", page)
            self.assertIn("Change in lane IoU for Random forest", page)
            exported = results / "round-2-random-forest-vs-random.svg"
            self.assertIn(f'href="results/{exported.name}"', page)
            self.assertIn("−0.1200", exported.read_text())
            self.assertEqual(page.count('name="round-2-delta"'), 2)
            axes = [line.strip() for line in page.splitlines() if 'class="delta-axis"' in line]
            self.assertEqual(len(axes), 3)
            self.assertEqual(len(set(axes)), 1)
            with (results / "round-2-validation.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["round"] == report["title"] and not row["hour"] for row in rows))
            panel = report["panels"]["development"]
            score = next(row for row in rows if row["model"] == "Random forest" and row["validation_set"] == panel["name"])
            self.assertEqual(int(score["frames"]), panel["frames"])
            self.assertEqual(float(score["lane_iou"]), scores["Random forest"]["development"])


if __name__ == "__main__":
    unittest.main()
