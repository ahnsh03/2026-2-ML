"""Build the public monitor edits from the preserved film and its English end cue."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg with drawtext, H.264 and VP9")
    args = parser.parse_args()
    sites = Path(__file__).resolve().parents[1]
    paper, showcase = (sites / edition / "dist/assets/monitor"
                       for edition in ("curve", "lanes-in-focus"))
    master = paper / "straight-drive.mp4"
    report = json.loads((paper / "straight-drive.json").read_text())
    if hashlib.sha256(master.read_bytes()).hexdigest() != report["movie_sha256"]:
        raise ValueError("The source movie does not match the recording report")

    def last_cue(folder):
        return (folder / "straight-drive.vtt").read_text().strip().split("\n\n")[-1].splitlines()

    timing, caption = last_cue(paper)
    start = report["live_seconds"]
    if last_cue(showcase) != [timing, caption] or not timing.startswith(f"00:00:{start:06.3f} --> "):
        raise ValueError("Both caption tracks must start their final cue at the recorded end card")

    # The original end card has a single count below its title, above the three recorded images.
    # Cover just that line; timestamps, the live HUD and all three images stay in place.
    on_card = f"enable='gte(t,{start})'"
    overlay = (f"drawbox=x=0:y=140:w=iw:h=64:color=0x142525:t=fill:{on_card},"
               f"drawtext=font='DejaVu Sans':textfile=ending.txt:fontcolor=0xc7e7dc:"
               f"fontsize=33:x=63:y=154:{on_card}")
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        (temp / "ending.txt").write_text(caption, encoding="utf-8")
        mp4 = temp / "straight-drive-review.mp4"
        webm = temp / "straight-drive-review.webm"
        base = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(master), "-an",
                "-vf", overlay, "-pix_fmt", "yuv420p", "-threads", "4"]
        subprocess.run([*base, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-movflags", "+faststart", str(mp4)], cwd=temp, check=True)
        subprocess.run([*base, "-c:v", "libvpx-vp9", "-row-mt", "1", "-crf", "30",
                        "-b:v", "0", str(webm)], cwd=temp, check=True)
        for folder in (paper, showcase):
            shutil.copyfile(mp4, folder / mp4.name)
        shutil.copyfile(webm, showcase / webm.name)


if __name__ == "__main__":
    main()
