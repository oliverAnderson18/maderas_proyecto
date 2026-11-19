from __future__ import annotations

import io

import numpy as np
from PIL import Image

OUT_PX = 896  # 4 tiles x 224 px

DEFAULTS = {
    "preset": "legacy",
    "simple_quality_probability": 0.0,
    "copies": 0,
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
    if settings['preset'] not in ('legacy', 'simple'):
        raise ValueError('wide_augment.preset must be legacy or simple.')
    for key in ('rotate', 'flip'):
        if type(settings[key]) is not bool:
            raise ValueError(f'wide_augment.{key} must be boolean.')
    for key in ('simple_quality_probability', 'light_probability', 'optics_probability', 'resolution_probability',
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
    """Random choices of one copy (JSON-safe). zoom fixes the field of view (degraded validation copies)."""
    uniform = lambda key: float(rng.uniform(*settings[key]))
    log_uniform = lambda key: float(np.exp(rng.uniform(*np.log(settings[key]))))
    if settings.get('preset') == 'simple':
        # At most ONE geometric operation and ONE photometric operation.
        # Quarter turns avoid reflected corners; zoom <= 1 crops real tissue.
        plan = dict(zoom=1.0, angle=0.0, mirror=False, shear=0.0, aspect=1.0,
                    centre=[float(rng.random()), float(rng.random())], light=None, optics=None)
        choices = ['zoom'] + (['rotate'] if settings['rotate'] else []) + (['flip'] if settings['flip'] else [])
        operation = str(rng.choice(choices)) if zoom is None else 'zoom'
        if operation == 'zoom':
            plan['zoom'] = float(zoom) if zoom is not None else log_uniform('zoom')
        elif operation == 'rotate':
            plan['angle'] = float(rng.choice([90, 180, 270]))
        else:
            plan['mirror'] = True
        if rng.random() < settings['light_probability']:
            l = dict(gain=1.0, gamma=1.0, gamma_rgb=[1.0]*3, offset=0.0,
                     contrast=1.0, gain_r=1.0, gain_b=1.0, saturation=1.0,
                     vignetting=0.0, gradient=0.0, gradient_angle=0.0)
            key = str(rng.choice(['gain', 'contrast']))
            l[key] = uniform(key)
            plan['light'] = l
        if rng.random() < settings['simple_quality_probability']:
            # Exactly one quality degradation; no sharpening, noise or resizing.
            o = dict(blur=0.0, resolution=1.0, sharpen=0.0, noise=0.0, shot=0.0, jpeg=None)
            if rng.random() < 0.5:
                o['blur'] = uniform('blur_sigma')
            else:
                o['jpeg'] = int(round(uniform('jpeg_quality')))
            plan['optics'] = o
        return plan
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
    """One augmented copy (PIL RGB, out x out). rng draws only the noise pixels."""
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
    """Copy number copy of the photo at position: reproducible from (seed, position, copy)."""
    rng = np.random.default_rng([int(seed), int(position), int(copy), 7])
    plan = wide_plan(rng, settings, zoom)
    return apply_wide(image, plan, rng), plan


def coverage(model_path, settings):
    """Measured values (device_gap) against the ranges: share of measured draws inside each range."""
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
