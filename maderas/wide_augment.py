"""wan-change (2026-10-23): wide, generic augmentation of the training photos (user decision).

The photos of the training set, FOTOS GO and EUTR_x100 show the same wood pieces (one per species), but the model
did not recognise them across devices: magnification, rotation, light, colour and sharpness differ. Instead of
copying the partner devices (device_sim, measured on EUTR_x100 pairs), every train photo gets copies drawn from
wide ranges that are common for photos of wood cross-sections taken with other microscopes / cameras / phones.
No parameter is fitted on a test photo; the measured partner values (artifacts/device_gap/device_model.json, zoom
1.39 / 1.93 / 2.16) were only checked to lie inside the ranges.

One copy = wide_plan (random choices) + apply_wide (the image). The output is a square of OUT_PX pixels, the field
DINOv2 sees with its 4 x 4 grid of 224-px tiles. Steps, in order:

  geometry  field of view z times the training field (log-uniform, z > 1 = wider field = smaller structures, as the
            partner photos), any rotation angle, flips, slight shear / aspect change. Where the field runs past the
            photo (z > 1 or a rotated square), the photo is mirrored (continuous texture, no empty corners).
  optics    defocus blur, lower resolution (down + up sampling), phone-style sharpening, sensor noise (Gaussian +
            signal-dependent), JPEG compression.
  light     tone curve (gain, gamma per channel, offset), contrast, white balance, saturation (down to grey),
            radial vignetting, linear illumination gradient.

Sizes of the optics (blur sigma, noise) are given in output pixels (= DINOv2 pixels, OUT_PX across the field).
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

OUT_PX = 896  # 4 tiles x 224 px

DEFAULTS = {
    "copies": 0,
    "with_augment": False,         # also keep the copies of the augment section (that section still drives YOLO)
    "val_zooms": [0.67, 1.5, 2.5], # degraded validation: one copy of every val photo per zoom (model selection)
    "zoom": [0.5, 3.0],            # field of view / training field, log-uniform
    "rotate": True,                # any angle in [0, 360)
    "flip": True,
    "shear": 0.08,                 # max shear and max relative aspect change
    "light_probability": 0.9,      # share of the copies with the light changes
    "gain": [0.6, 1.5],
    "gamma": [0.4, 2.2],           # log-uniform, common to the 3 channels
    "gamma_channel": 0.15,         # extra per-channel gamma (multiplicative, +-)
    "offset": [-30.0, 20.0],       # added after the tone curve (0-255 scale)
    "contrast": [0.6, 1.3],
    "white_balance": 0.25,         # red / blue gains in 1 +- w
    "saturation": [0.0, 1.3],
    "vignetting": [0.0, 0.5],      # gain loss at the corners
    "gradient": [0.0, 0.25],       # linear gain change across the field
    "optics_probability": 0.9,
    "blur_sigma": [0.0, 2.5],      # Gaussian defocus, output pixels
    "resolution": [0.3, 1.0],      # down-sampling factor (then up-sampled back)
    "resolution_probability": 0.4,
    "sharpen": [0.3, 1.5],         # unsharp-mask amount
    "sharpen_probability": 0.25,
    "noise_sigma": [0.0, 6.0],     # Gaussian noise, 0-255 scale
    "shot_noise": [0.0, 0.6],      # signal-dependent noise: sigma = k * sqrt(value)
    "jpeg_quality": [30, 95],
    "jpeg_probability": 0.7,
}
RANGES = [key for key, value in DEFAULTS.items() if isinstance(value, list) and key != "val_zooms"]


def wide_settings(cfg):
    """The wide_augment section with defaults (None when absent or copies = 0)."""
    given = cfg.get("wide_augment")
    if not given:
        return None
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown wide_augment options: {sorted(unknown)}")
    settings = {**DEFAULTS, **given}
    for key in ('rotate', 'flip', 'with_augment'):
        if type(settings[key]) is not bool:
            raise ValueError(f'wide_augment.{key} must be boolean.')
    for key in ('light_probability', 'optics_probability', 'resolution_probability',
                'sharpen_probability', 'jpeg_probability'):
        if not np.isfinite(settings[key]) or not 0 <= settings[key] <= 1:
            raise ValueError(f'wide_augment.{key} must be in [0, 1].')
    copies = settings["copies"]
    if not isinstance(copies, int) or isinstance(copies, bool) or copies < 0:
        raise ValueError("wide_augment.copies must be an integer >= 0.")
    for key in RANGES:
        low, high = (float(v) for v in settings[key])
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError(f"wide_augment.{key} must be [min, max] with min <= max.")
    if not all(float(z) > 0 for z in settings["val_zooms"]):
        raise ValueError("wide_augment.val_zooms must be positive.")
    if not 0 < float(settings["zoom"][0]):
        raise ValueError("wide_augment.zoom must be positive.")
    if settings['gamma'][0] <= 0 or not 1 <= settings['jpeg_quality'][0] <= settings['jpeg_quality'][1] <= 100:
        raise ValueError('Gamma must be positive and JPEG quality must be in [1, 100].')
    for key in ('blur_sigma', 'noise_sigma', 'shot_noise', 'sharpen'):
        if settings[key][0] < 0:
            raise ValueError(f'wide_augment.{key} must be nonnegative.')
    if not 0 < float(settings["resolution"][0]) <= float(settings["resolution"][1]) <= 1:
        raise ValueError("wide_augment.resolution must be in (0, 1].")
    return settings if copies else None


def wide_plan(rng, settings, zoom=None):
    """Random choices of one copy (JSON-safe). `zoom` fixes the field of view (degraded validation copies)."""
    uniform = lambda key: float(rng.uniform(*settings[key]))
    log_uniform = lambda key: float(np.exp(rng.uniform(*np.log(settings[key]))))
    plan = {"zoom": float(zoom) if zoom else log_uniform("zoom"),
            "angle": float(rng.uniform(0, 360)) if settings["rotate"] else 0.0,
            "mirror": bool(settings["flip"] and rng.random() < 0.5),
            "shear": float(rng.uniform(-1, 1) * settings["shear"]),
            "aspect": float(np.exp(rng.uniform(-1, 1) * settings["shear"])),
            "centre": [float(rng.random()), float(rng.random())],
            "light": None, "optics": None}
    if rng.random() < settings["light_probability"]:
        w, c = float(settings["white_balance"]), float(settings["gamma_channel"])
        plan["light"] = {"gain": uniform("gain"), "gamma": log_uniform("gamma"),
                         "gamma_rgb": [float(np.exp(rng.uniform(-c, c))) for _ in range(3)],
                         "offset": uniform("offset"), "contrast": uniform("contrast"),
                         "gain_r": float(rng.uniform(1 - w, 1 + w)), "gain_b": float(rng.uniform(1 - w, 1 + w)),
                         "saturation": uniform("saturation"), "vignetting": uniform("vignetting"),
                         "gradient": uniform("gradient"), "gradient_angle": float(rng.uniform(0, 2 * np.pi))}
    if rng.random() < settings["optics_probability"]:
        plan["optics"] = {
            "blur": uniform("blur_sigma"),
            "resolution": uniform("resolution") if rng.random() < settings["resolution_probability"] else 1.0,
            "sharpen": uniform("sharpen") if rng.random() < settings["sharpen_probability"] else 0.0,
            "noise": uniform("noise_sigma"), "shot": uniform("shot_noise"),
            "jpeg": int(round(uniform("jpeg_quality"))) if rng.random() < settings["jpeg_probability"] else None}
    return plan


def describe(plan):
    parts = [f"zoom{plan['zoom']:.2f}", f"rot{plan['angle']:.0f}"] + (["flipH"] if plan["mirror"] else [])
    if plan["light"]:
        l = plan["light"]
        parts.append(f"light(g{l['gain']:.2f},gam{l['gamma']:.2f},c{l['contrast']:.2f},s{l['saturation']:.2f})")
    if plan["optics"]:
        o = plan["optics"]
        parts.append(f"optics(blur{o['blur']:.2f},res{o['resolution']:.2f},n{o['noise']:.1f},jpeg{o['jpeg']})")
    return " ".join(parts)


def geometry(rgb, plan, out=OUT_PX):
    """Field of view `zoom` x the (square) photo, rotated / sheared / flipped, as an out x out array. The photo is
    first resized so that one output pixel is about one source pixel; outside the photo it is mirrored."""
    import cv2
    side = min(rgb.shape[:2])
    top, left = (rgb.shape[0] - side) // 2, (rgb.shape[1] - side) // 2
    square = rgb[top:top + side, left:left + side]
    source = max(8, int(round(out / plan["zoom"])))  # the photo in output pixels
    square = cv2.resize(square, (source, source), interpolation=cv2.INTER_AREA if source < side else cv2.INTER_CUBIC)
    if plan["mirror"]:
        square = square[:, ::-1]
    angle = np.radians(plan["angle"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shape = np.array([[plan["aspect"], plan["shear"]], [0.0, 1.0 / plan["aspect"]]])
    matrix = rotation @ shape  # output offset -> source offset (source pixels)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * out / 2
    reach = np.abs(corners @ matrix.T).max(axis=0)  # half extent of the field in the source
    centre = []
    for axis in range(2):  # inside the photo when it fits, else anywhere (mirrored edges)
        room = source / 2 - reach[axis]
        centre.append(source / 2 + (plan["centre"][axis] * 2 - 1) * max(room, 0))
    affine = np.zeros((2, 3))
    affine[:, :2] = matrix
    affine[:, 2] = np.array(centre) - matrix @ np.array([out / 2, out / 2])
    return cv2.warpAffine(np.ascontiguousarray(square), affine, (out, out), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def light(rgb, l):
    """Tone curve per channel, white balance, saturation, contrast, vignetting and illumination gradient."""
    x = rgb.astype(np.float32) / 255
    gamma = l["gamma"] * np.array(l["gamma_rgb"], np.float32)
    x = l["gain"] * np.power(np.clip(x, 0, 1), gamma) * 255 + l["offset"]
    x = x * np.array([l["gain_r"], 1.0, l["gain_b"]], np.float32)
    grey = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = grey[..., None] + (x - grey[..., None]) * l["saturation"]
    mean = float(grey.mean())
    x = (x - mean) * l["contrast"] + mean
    side = x.shape[0]
    u = (np.arange(side, dtype=np.float32) - side / 2) / (side / 2)
    yy, xx = np.meshgrid(u, u, indexing="ij")
    field = 1 - l["vignetting"] * (xx ** 2 + yy ** 2) / 2
    field = field * (1 + l["gradient"] / 2 * (np.cos(l["gradient_angle"]) * xx + np.sin(l["gradient_angle"]) * yy))
    return x * field[..., None]


def optics(rgb, o, rng):
    """Defocus, resolution loss, sharpening, noise (float array 0-255); JPEG is applied by apply_wide."""
    import cv2
    x = rgb.astype(np.float32)
    side = x.shape[0]
    if o["blur"] > 0:
        x = cv2.GaussianBlur(x, (0, 0), o["blur"])
    if o["resolution"] < 1:
        small = max(8, int(round(side * o["resolution"])))
        x = cv2.resize(cv2.resize(x, (small, small), interpolation=cv2.INTER_AREA), (side, side), interpolation=cv2.INTER_CUBIC)
    if o["sharpen"] > 0:
        x = x + o["sharpen"] * (x - cv2.GaussianBlur(x, (0, 0), 1.5))
    noise = o["noise"] + o["shot"] * np.sqrt(np.clip(x, 0, 255))
    return x + rng.standard_normal(x.shape).astype(np.float32) * noise


def apply_wide(image, plan, rng, out=OUT_PX):
    """One augmented copy (PIL RGB, out x out). `rng` draws only the noise pixels."""
    rgb = geometry(np.asarray(image.convert("RGB")), plan, out)
    x = rgb.astype(np.float32)
    if plan["light"]:
        x = light(x, plan["light"])
    if plan["optics"]:
        x = optics(np.clip(x, 0, 255), plan["optics"], rng)
    result = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if plan["optics"] and plan["optics"]["jpeg"]:
        buffer = io.BytesIO()
        result.save(buffer, "JPEG", quality=plan["optics"]["jpeg"])
        buffer.seek(0)
        result = Image.open(buffer).convert("RGB")
    return result


def wide_copy(image, seed, position, copy, settings, zoom=None):
    """Copy number `copy` of the photo at `position`: reproducible from (seed, position, copy)."""
    rng = np.random.default_rng([int(seed), int(position), int(copy), 7])
    plan = wide_plan(rng, settings, zoom)
    return apply_wide(image, plan, rng), plan


def coverage(model_path, settings):
    """Measured partner values (device_gap) against the ranges: share of measured draws inside each range."""
    import json
    model = json.loads(open(model_path, encoding="utf-8").read())
    report = {}
    for group, device in model["groups"].items():
        draws = device["draws"]
        tone = np.array([d["tone"] for d in draws])  # draws x channel x (gain, gamma, offset)
        inside = lambda values, key: float(((values >= settings[key][0]) & (values <= settings[key][1])).mean())
        report[group] = {"draws": len(draws),
                         "blur_sigma": inside(np.array([d["sigma"] for d in draws]), "blur_sigma"),
                         "noise_sigma": inside(np.array([d["noise"] for d in draws]), "noise_sigma"),
                         "gain": inside(tone[..., 0], "gain"), "gamma": inside(tone[..., 1], "gamma"),
                         "offset": inside(tone[..., 2], "offset"),
                         "vignetting_corner": float(1 - min(device["vignetting"]["gain"]))}
    return report


def examples(cfg, output, photos=4, copies=7):
    """Grid of augmented copies of a few train photos (local file, not uploaded)."""
    import pandas as pd
    from PIL import ImageOps
    from .common import run_path
    settings = wide_settings(cfg)
    manifest = pd.read_csv(run_path(cfg, "dataset", "manifest.csv"))
    train = manifest[manifest.split == "train"].drop_duplicates("species_id").head(photos)
    cell = 256
    canvas = Image.new("RGB", (cell * (copies + 1), cell * len(train)), "white")
    for row, (_, source) in enumerate(train.iterrows()):
        with Image.open(source.image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            canvas.paste(image.resize((cell, cell)), (0, row * cell))
            for copy in range(copies):
                augmented, _ = wide_copy(image, cfg["seed"], row, copy, settings)
                canvas.paste(augmented.resize((cell, cell)), ((copy + 1) * cell, row * cell))
    canvas.save(output, quality=90)
    return output
