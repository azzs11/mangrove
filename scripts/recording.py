"""Turn the pictures of ``record_site.mjs`` into the README's images (``make recording``)."""

from pathlib import Path

from PIL import Image

SOURCE = Path("runs/recording")
TARGET = Path("docs/images/readme")
REELS = {"hero": 900, "story": 900, "film": 900}  # name: width
STILLS = {"landscape": 1000, "lab": 1000}
FRAME_MS = 90


def load(path: Path, width: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    size = (width, round(image.height * width / image.width))
    return image.resize(size, Image.Resampling.LANCZOS)


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, width in REELS.items():
        first, *rest = (load(p, width) for p in sorted((SOURCE / name).glob("*.png")))
        first.save(
            TARGET / f"{name}.webp",
            save_all=True,
            append_images=rest,
            duration=FRAME_MS,
            loop=0,
            quality=62,
            method=4,
        )
    for name, width in STILLS.items():
        load(SOURCE / "stills" / f"{name}.png", width).save(TARGET / f"{name}.webp", quality=85)
    for path in sorted(TARGET.iterdir()):
        print(f"{path}: {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
