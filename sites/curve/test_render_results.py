"""Regression checks for publishing the next CURVE study round."""
import csv
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import render_results
from render_study import ARMS, cumulative_endpoints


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


class CorrectedStudyPublicationTests(unittest.TestCase):
    def test_final_cumulative_table_requires_the_correct_parent(self):
        parent = {"checkpoint_sha256": "m-v6", "confirmation_cell_macro": .42}
        first = {a:{"checkpoint_sha256": a + "1", "confirmation_cell_macro": .64} for a in ARMS}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            records = []
            with (folder / "cumulative-endpoints.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("round","arm","new_labels","test_iou","checkpoint_sha256"))
                for arm in ARMS:
                    previous = "m-v6"
                    for n in (1, 2, 3):
                        current = arm + str(n)
                        value = .64 if n == 1 else .60
                        records.append({"round":f"round{n}", "arm":arm, "parent":previous, "checkpoint":current})
                        writer.writerow((n,arm,4096*n,value,current))
                        previous = current
            audit = {"verified_cumulative":12, "additional_training":8, "records":records}
            path = folder / "cumulative-final-audit.json"
            path.write_text(json.dumps(audit))
            actual = cumulative_endpoints(folder,first,parent,4096)
            self.assertEqual(actual[3, "GP"], (.60, "verified"))
            records[-1]["parent"] = "RF2"
            path.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError,"lineage"):
                cumulative_endpoints(folder,first,parent,4096)

    def test_verified_summary_and_missing_cumulative_stages(self):
        original = render_results.SITE
        with TemporaryDirectory() as directory:
            site = Path(directory)
            folder = site / "results/independent"
            shutil.copytree(original / "results/independent", folder)
            shutil.copyfile(original / "index.html", site / "index.html")
            for name in ("rd20-rounds.csv", "cumulative-rd-follow-up.csv", "rd20-selection-replay.json"):
                shutil.copyfile(original / "results" / name, folder.parent / name)
            with patch.object(render_results, "SITE", site):
                render_results.main()
                first = {p:p.read_bytes() for p in site.rglob("*") if p.is_file()}
                render_results.main()
            self.assertEqual(first, {p:p.read_bytes() for p in site.rglob("*") if p.is_file()})
            with (folder / "summary.csv").open() as stream:
                summary = {r["selector"]:r for r in csv.DictReader(stream)}
            self.assertEqual(int(summary["GP"]["confirmed_error_frames"]), 11907)
            self.assertEqual(int(summary["Random"]["reviewed"]), 12288)
            self.assertAlmostEqual(float(summary["RF"]["mean_test_macro_iou"]), .6707340576379066)
            with (folder / "cumulative.csv").open() as stream:
                stages = list(csv.DictReader(stream))
            self.assertEqual(len(stages), 16)
            self.assertTrue(all(r["test_macro_iou"] for r in stages if r["status"] == "shared"))
            self.assertTrue(all(not r["test_macro_iou"] for r in stages if r["status"] == "pending"))
            self.assertIn("11,907", (folder / "brief-ko.html").read_text())
            page = (site / "index.html").read_text()
            score_data = re.search(r'<script type="application/json" id="frame-score-data">(.*?)</script>', page)
            self.assertIsNotNone(score_data)
            scores = json.loads(score_data.group(1))
            decisions = json.loads((folder / "scene-decisions.json").read_text())["cases"]
            self.assertEqual(set(scores), {row["case"] for row in decisions
                                           if "selected_for_review" in row and row.get("section") != "discussion"})
            abstract = page.split("<!-- BEGIN abstract results -->")[1].split("<!-- END abstract results -->")[0]
            for metric in ("23,803 of 61,417", "38.8%", "12,288 frames (20%)", "96.9%", "11,907", "39.3%"):
                self.assertIn(metric, abstract)
            intro = page.split('id="scene-comparison"', 1)[1].split('</section>', 1)[0]
            self.assertNotIn("junction", intro)
            self.assertNotIn("covered-road", intro)
            self.assertIn('aria-controls="cloudy-dusk-frames"', intro)
            self.assertEqual(set(re.findall(r'data-record="([^"]+)"', intro)), set(scores))
            self.assertEqual(len(re.findall(r'aria-pressed="(?:true|false)"', intro)), len(scores))
            self.assertEqual(len(scores), 6)
            offline = page.split('id="results"', 1)[1].split('</section>', 1)[0]
            self.assertIn('id="label-audit"', offline)
            audit = offline.split("<!-- BEGIN audit results -->")[1].split("<!-- END audit results -->")[0]
            discussion = page.split('id="discussion"', 1)[1].split('</section>', 1)[0]
            for case in decisions:
                if case["case"] in scores:
                    rendered = scores[case["case"]]
                    self.assertEqual(rendered["estimated_iou"], case["estimated_iou"])
                    counts = case["pixel_counts"]
                    self.assertAlmostEqual(rendered["measured_iou"], counts[0] / sum(counts))
                elif case.get("section") == "discussion":
                    self.assertIn(f'id="{case["case"]}-frames"', discussion)
                    self.assertFalse(case["selected_for_review"])
                    self.assertTrue(case["important_error"])
                    self.assertIn(f"{case['estimated_iou']:.3f}", discussion)
                    self.assertIn(f"{case['measured_iou']:.3f}", discussion)
                else:
                    self.assertIn(f"{case['estimated_iou']:.3f} IoU", audit)
                    for key in ("original_pixel_counts", "reviewed_pixel_counts"):
                        counts = case[key]
                        self.assertIn(f"{counts[0] / sum(counts):.3f} IoU", audit)
            self.assertNotIn("3,812", page)
            comparison = page.split("<!-- BEGIN comparison results -->")[1].split("<!-- END comparison results -->")[0]
            for value in ("0.0623", "11,957", "67.07%"):
                self.assertIn(value, comparison)
            self.assertEqual(re.findall(r"<td><strong>([^<]+)</strong></td>", comparison),
                             ["0.0623", "11,957", "67.07%"])
            cumulative = page.split("<!-- BEGIN cumulative results -->")[1].split("<!-- END cumulative results -->")[0]
            self.assertNotIn("<img", cumulative)
            self.assertEqual(cumulative.count("<table>"), 1)
            for value in ("60.80%", "64.91%", "64.83%", "695", "265", "190", "4.26", "4.25476",
                          "original GPr3", "+2.11", "+3.88", "+2.18", "-0.16", "639 of 907", "248 of 1,228"):
                self.assertIn(value, cumulative)
            for value in ("4.11×", "2,856 (80.5%)", "695 (19.6%)"):
                self.assertIn(value, cumulative)
            self.assertIn("Which driving scenes would you review first?", intro)
            self.assertIn("How does CURVE work?", page)
            self.assertIn("Random sampling finds fewer errors as failures become rare", page)
            self.assertIn("random-only", cumulative)
            self.assertNotIn("0.45", cumulative)
            self.assertNotIn("68.64%", cumulative)
            for name in ("brief-ko.pdf", "handout.ko.md"):
                self.assertFalse((folder / name).exists())
            with (folder / "selection.csv").open("a") as stream:
                stream.write("unexpected input")
            with patch.object(render_results, "SITE", site), self.assertRaisesRegex(ValueError, "digest mismatch"):
                render_results.main()


if __name__ == "__main__":
    unittest.main()
