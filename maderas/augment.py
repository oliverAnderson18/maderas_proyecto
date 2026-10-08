"""Configurable DINOv2 image transformations for controlled experiments."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


DEFAULTS = {
    "mode": [], "flip_types": ["horizontal", "vertical", "both"],
    "scale_range": [0.7, 0.9],
    "brightness": 0.2, "contrast": 0.2, "saturation": 0.2,
    "channel_gain": 0.1, "clahe_clip_limit": 2.0, "clahe_tile_grid": 8,
}
MODES = {"none", "flip", "scale", "color", "equalize", "grayscale"}
RANDOM_MODES = {"flip", "scale", "color"}
MODE_ORDER = ("scale", "flip", "color", "equalize", "grayscale")
FLIP_TYPES = {"horizontal", "vertical", "both"}


def augment_settings(cfg, *, legacy=False):
    supplied = cfg.get("augment") or {}
    if not isinstance(supplied, dict):
        raise ValueError("augment must be a mapping.")
    supplied = supplied.copy()
    if legacy:
        # Old saved schemas included copies; it does not affect inference.
        supplied.pop("copies", None)
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown augment settings: {sorted(unknown)}")
    settings = {**DEFAULTS, **supplied}
    modes = settings["mode"]
    if isinstance(modes, str):
        modes = [] if modes == "none" else [modes]
    if not isinstance(modes, list) or any(not isinstance(mode, str) for mode in modes):
        raise ValueError("augment.mode must be a mode name or a list of mode names.")
    if "none" in modes or set(modes) - (MODES - {"none"}) or len(modes) != len(set(modes)):
        raise ValueError("augment.mode must list distinct transforms; use [] for none.")
    settings["mode"] = [mode for mode in MODE_ORDER if mode in modes]
    flip_types = settings["flip_types"]
    if (not isinstance(flip_types, list) or not flip_types or
            any(not isinstance(kind, str) or kind not in FLIP_TYPES for kind in flip_types) or
            len(flip_types) != len(set(flip_types))):
        raise ValueError("augment.flip_types must be a non-empty list of distinct horizontal, vertical or both.")
    scale = settings["scale_range"]
    if not isinstance(scale, list) or len(scale) != 2 or not 0 < scale[0] <= scale[1] < 1:
        raise ValueError("augment.scale_range must be [min, max] with 0 < min <= max < 1.")
    for key in ("brightness", "contrast", "saturation", "channel_gain"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"augment.{key} must be between 0 and 1.")
    if settings["clahe_clip_limit"] <= 0:
        raise ValueError("augment.clahe_clip_limit must be positive.")
    grid = settings["clahe_tile_grid"]
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 2:
        raise ValueError("augment.clahe_tile_grid must be an integer >= 2.")
    return settings


def deterministic_image(image, settings):
    """Apply the same transform to train, validation, test and external DINO inputs."""
    image = image.convert("RGB")
    if "equalize" in settings["mode"]:
        import cv2
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        grid = settings["clahe_tile_grid"]
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=float(settings["clahe_clip_limit"]), tileGridSize=(grid, grid)
        ).apply(lab[:, :, 0])
        image = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    if "grayscale" in settings["mode"]:
        image = image.convert("L").convert("RGB")
    return image


def augmented_image(image, rng, settings):
    """Create one training-only view; never called for validation or test."""
    image = image.convert("RGB")
    modes = settings["mode"]
    if not RANDOM_MODES.intersection(modes):
        raise ValueError("Training copies require flip, scale or color.")
    if "scale" in modes:
        fraction = float(rng.uniform(*settings["scale_range"]))
        width, height = image.size
        crop_w, crop_h = max(1, round(width * fraction)), max(1, round(height * fraction))
        left = int(rng.integers(0, width - crop_w + 1))
        top = int(rng.integers(0, height - crop_h + 1))
        image = image.crop((left, top, left + crop_w, top + crop_h))
    if "flip" in modes:
        kind = settings["flip_types"][int(rng.integers(0, len(settings["flip_types"])))]
        if kind in ("horizontal", "both"):
            image = ImageOps.mirror(image)
        if kind in ("vertical", "both"):
            image = ImageOps.flip(image)
    if "color" in modes:
        for enhancer, key in ((ImageEnhance.Brightness, "brightness"),
                              (ImageEnhance.Contrast, "contrast"),
                              (ImageEnhance.Color, "saturation")):
            strength = settings[key]
            if strength:
                image = enhancer(image).enhance(1 + float(rng.uniform(-strength, strength)))
        gain = settings["channel_gain"]
        if gain:
            gains = 1 + rng.uniform(-gain, gain, size=3)
            image = Image.fromarray(np.clip(np.asarray(image, dtype=np.float32) * gains, 0, 255).astype(np.uint8))
    return image


def same_augmentation(saved, cfg):
    """Compare old scalar-mode schemas and new list-mode configs canonically."""
    return augment_settings({"augment": saved or {}}, legacy=True) == augment_settings(cfg)


def copy_rng(seed, image_id):
    # Stable independent of manifest ordering or batch size.
    import hashlib
    digest = hashlib.sha256(f"{seed}:{image_id}:0".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))
