"""The palette of decision 007, in light and dark modes.

Every categorical set here passed the palette validator (CVD and normal-vision separation,
lightness band, chroma, contrast) in the order given; reordering or extending a set voids that.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["DARK", "LIGHT", "Mode", "oklab_lightness"]

# Below this encoded value the sRGB transfer curve is linear (IEC 61966-2-1).
SRGB_LINEAR_KNEE = 0.04045


@dataclass(frozen=True)
class Mode:
    surface: str
    ink: str
    ink_secondary: str
    hairline: str
    baseline: str
    # Layers 1 to 3: every pair appears side by side, so at most three (all-pairs validated).
    layers: tuple[str, str, str]
    # Conformance classes D, G, N, F, U, oracle-limit: stacked, so only neighbours touch.
    classes: tuple[str, str, str, str, str, str]
    # "agree" is context, not a series: a recessive grey.
    agree: str
    # Diverging output fill: negative pole, neutral midpoint, positive pole.
    diverging: tuple[str, str, str]
    # Ink for labels drawn inside a fill: white, except on yellow.
    on_fill: str
    on_yellow: str
    # Page chrome (007, "Look and feel"): never used for data.
    accent: str
    accent_text: str
    tint: str
    card: str


LIGHT = Mode(
    surface="#fffdf8",
    ink="#191919",
    ink_secondary="#6e6e6e",
    hairline="#e8e6e2",
    baseline="#d2d0cc",
    layers=("#257de0", "#f47230", "#00b894"),
    classes=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"),
    agree="#bbb9b6",
    diverging=("#257de0", "#efefef", "#ec4647"),
    on_fill="#ffffff",
    on_yellow="#0b0b0b",
    accent="#ab9ff2",
    accent_text="#5b4bc4",
    tint="#e2dffe",
    card="#f6f3ee",
)

DARK = Mode(
    surface="#0d0621",
    ink="#f4f2fb",
    ink_secondary="#a39fb8",
    hairline="#241a3d",
    baseline="#3c315b",
    layers=("#338ced", "#e76624", "#00a888"),
    classes=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef"),
    agree="#3c315b",
    diverging=("#338ced", "#383838", "#eb6263"),
    on_fill="#ffffff",
    on_yellow="#0b0b0b",
    accent="#ab9ff2",
    accent_text="#ab9ff2",
    tint="#2a2148",
    card="#1a1230",
)


def oklab_lightness(hex_colour: str) -> float:
    """OKLab lightness L of an sRGB colour (Ottosson 2020), used to check monotone ramps."""
    rgb = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= SRGB_LINEAR_KNEE else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    lms = (
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
    )
    l_, m_, s_ = (v ** (1 / 3) for v in lms)
    return float(0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_)
