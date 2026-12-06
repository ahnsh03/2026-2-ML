"""Encode each opening scene once and preserve the exact pixels of its overlays."""
from pathlib import Path

from PIL import Image, ImageChops

ASSETS = Path(__file__).resolve().parent / "dist" / "assets"
SCENES = ("sunny-junction", "sunny-approach", "storm-approach")


def main():
    for scene in SCENES:
        directory = ASSETS / scene
        camera = Image.open(directory / "RGB.png").convert("RGB")
        base = directory / "camera.webp"
        camera.save(base, lossless=True, method=6)
        with Image.open(base) as decoded:
            if ImageChops.difference(camera, decoded.convert("RGB")).getbbox():
                raise ValueError(f"Camera preview differs from its source in {scene}")
        overlays = {"m-v6.png": "prediction", "GT_lane_overlay.png": "simulator"}
        if scene == "sunny-junction":
            overlays["reviewed-lanes.png"] = "reviewed"
        for source, name in overlays.items():
            annotated = Image.open(directory / source).convert("RGB")
            diff = ImageChops.difference(camera, annotated)
            red, green, blue = diff.split()
            alpha = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda value: 255 if value else 0)
            layer = Image.new("RGBA", camera.size)
            layer.paste(annotated.convert("RGBA"), mask=alpha)
            path = directory / f"{name}.webp"
            layer.save(path, lossless=True, method=6)
            with Image.open(path) as saved:
                restored = Image.alpha_composite(camera.convert("RGBA"), saved.convert("RGBA")).convert("RGB")
            if ImageChops.difference(annotated, restored).getbbox():
                raise ValueError(f"Composite differs from {scene}/{source}")


if __name__ == "__main__":
    main()
