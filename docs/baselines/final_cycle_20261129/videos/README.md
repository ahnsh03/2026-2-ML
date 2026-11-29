# Actual ROS recording previews

These are H.264, yuv420p, faststart derivatives of actual recorded RGB clips.
Original JPEG/MP4 files and hash receipts remain unchanged. No GT labels are
available for these clips; they demonstrate observer recording, not accuracy.
The driving previews have a trigger within a logged steady-drive interval;
their pre/post windows can include weather changes and original-pose restoration.
In particular, driving episode 00002 is not a single-weather clip. These
transitions remain visible rather than being presented as driving failures.
The three-family clips are
parked integration examples, not a balanced weather test.

The accompanying QA receipt checks original JPEG hashes and all 19 source
videos, then verifies codec, dimensions and frame counts for these five
derivatives. Playback in a web browser remains to be checked when building
the project page. No audio or graphical overlays were added.

| Asset | Interpretation |
|---|---|
| [Driving episode 00002](driving_episode_00002.mp4) | Steady-drive trigger; visible weather/pose transitions in its recording window |
| [Driving episode 00003](driving_episode_00003.mp4) | Steady-drive trigger during the snowy/night route; full pre/post window retained |
| [Driving episode 00004](driving_episode_00004.mp4) | Steady-drive trigger during the cloudy/dawn route; dark RGB is preserved |
| [Three-family episode 00001](three_families_episode_00001.mp4) | Parked optional-family ROS integration example |
| [Three-family episode 00002](three_families_episode_00002.mp4) | Parked optional-family ROS integration example |

See the [QA receipt](../reports/online_video_qa.json) and
[source-video contact sheets](../figures/online_video_qa) before choosing a
public-page example. A trigger score is predicted review utility, not an
IoU value or a probability. All clips remain GT-pending.
