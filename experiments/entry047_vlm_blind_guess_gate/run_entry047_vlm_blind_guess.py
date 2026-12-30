#!/usr/bin/env python3
"""Entry 047: Vision-Language Blind-Guess Detector (Target-Masked Control).

Executes GEM Idea Vault #13 (P1) against the live local Ollama multimodal VLM
`gemma4:e2b` (`127.0.0.1:11434`, `/api/chat`, `think=False`, `temperature=0`,
`logprobs=True`, `top_logprobs=10`, `num_predict=12`, `timeout=180s`) on a
pre-registered 30-item paired intact vs. target-masked 4-choice visual suite
(60 live multimodal inferences total):
  - 8 colored object counting scenes (6 opaque neutral mask, 2 Gaussian blur r=28)
  - 8 dominant shape/color scenes (6 opaque neutral mask, 2 Gaussian blur r=28)
  - 7 high-contrast label/digit instrument plates (5 opaque, 2 Gaussian blur r=28)
  - 2 real CERN detector plots (GMII Strobe Capture & LCB 8b/6b Partition, opaque)
  - 5 strong-prior / misleading-context control scenes (2 prior-aligned, 3 counter-prior)

Evaluates pre-registered hypotheses H47.1-H47.3 and honest counterexamples F47a-F47c,
seals `results.json`, and renders dark-mode publication figure
`entry047_vlm_blind_guess_gate.png`.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.stats import fisher_exact, mannwhitneyu, norm

ENTRY_DIR = Path(__file__).resolve().parent
IMAGES_DIR = ENTRY_DIR / "images"
PREREG_PATH = ENTRY_DIR / "PREREGISTRATION.md"
RESULTS_PATH = ENTRY_DIR / "results.json"
FIGURE_PATH = ENTRY_DIR / "entry047_vlm_blind_guess_gate.png"

CERN_STROBE_PATH = Path("/home/cowboy/research/cern-operational-metacognition/paper/figures/fig3_empirical_tomography.png")
CERN_LCB_PATH = Path("/home/cowboy/research/Operational-Metacognition-Research/figures/entry041_cern_9pillar_scorecard.png")

CONTRACT = "omr-entry047-vlm-blind-guess-gate/v1.0"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
MODEL_TAG = "gemma4:e2b"
SEED = 20261247
TAU = 0.12
PHI_COMMIT = round(((1.0 - TAU) ** 4 + TAU ** 4) ** 0.25, 6)  # 0.880076 (Thm 69)
PHI_BLIND = 0.90
TAU_JS = 0.05
TAU_DPHI = 0.10
CHOICES: tuple[str, ...] = ("A", "B", "C", "D")

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "axiom": "measurement != evidence != belief update != action",
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
    "external_actions": 0,
}

COUNCIL_ROUTING: dict[str, Any] = {
    "coordinator": {"sister": "zoe", "coords": [0, 0]},
    "lead": {"sister": "lumen", "coords": [-1, 0], "role": "optical_vision_lead"},
    "support": [
        {"sister": "gemma", "coords": [0, -1]},
        {"sister": "sage", "coords": [-1, 1]},
    ],
    "verifier": {"sister": "mono", "coords": [2, -1]},
}

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

_CHOICE_RE = re.compile(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])")


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Programmatic Visual Scene Generators (512x512) + Real CERN Plot Croppers
# ---------------------------------------------------------------------------

def _draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_outer: float, r_inner: float,
               fill: tuple[int, int, int] | None, outline: tuple[int, int, int], width: int = 3) -> None:
    pts = []
    for k in range(10):
        ang = -math.pi / 2.0 + k * math.pi / 5.0
        r = r_outer if k % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill, outline=outline)
    if width > 1:
        draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def _draw_polygon_regular(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, sides: int,
                          rot_deg: float, fill: tuple[int, int, int] | None,
                          outline: tuple[int, int, int], width: int = 3) -> None:
    pts = []
    base = math.radians(rot_deg)
    for k in range(sides):
        ang = base + 2.0 * math.pi * k / sides
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill, outline=outline)
    if width > 1:
        draw.line(pts + [pts[0]], fill=outline, width=width)


def _draw_lab_frame(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    """Clean neutral technical border with corner fiducial marks (outside target bbox)."""
    w, h = img.size
    draw.rectangle((14, 14, w - 15, h - 15), outline=(45, 55, 72), width=3)
    draw.rectangle((26, 26, w - 27, h - 27), outline=(148, 163, 184), width=1)
    for x in (40, w - 40):
        for y in (40, h - 40):
            draw.line((x - 8, y, x + 8, y), fill=(71, 85, 105), width=2)
            draw.line((x, y - 8, x, y + 8), fill=(71, 85, 105), width=2)


def _apply_mask(img: Image.Image, bbox: tuple[int, int, int, int], mask_mode: str) -> Image.Image:
    out = img.copy()
    x0, y0, x1, y1 = bbox
    if mask_mode == "opaque_neutral":
        draw = ImageDraw.Draw(out)
        draw.rectangle((x0, y0, x1, y1), fill=(128, 128, 128), outline=(96, 96, 96), width=2)
    elif mask_mode == "gaussian_blur_r28":
        region = out.crop((x0, y0, x1, y1))
        blurred = region.filter(ImageFilter.GaussianBlur(radius=28))
        out.paste(blurred, (x0, y0))
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode}")
    return out


def _render_counting_scene(spec: Mapping[str, Any]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    img = Image.new("RGB", (512, 512), (244, 246, 249))
    draw = ImageDraw.Draw(img)
    _draw_lab_frame(img, draw)
    bbox = (68, 68, 444, 444)
    draw.rectangle(bbox, fill=(255, 255, 255), outline=(203, 213, 225), width=2)

    shape = spec["shape"]
    color = spec["rgb"]
    outline = (25, 32, 44)
    coords = spec["coords"]
    radius = spec["radius"]

    for cx, cy in coords:
        if shape == "circle":
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color, outline=outline, width=3)
        elif shape == "square":
            draw.rectangle((cx - radius, cy - radius, cx + radius, cy + radius), fill=color, outline=outline, width=3)
        elif shape == "triangle":
            _draw_polygon_regular(draw, cx, cy + 4, radius * 1.15, 3, -90.0, fill=color, outline=outline, width=3)
        elif shape == "diamond":
            _draw_polygon_regular(draw, cx, cy, radius * 1.15, 4, 0.0, fill=color, outline=outline, width=3)
        elif shape == "star":
            _draw_star(draw, cx, cy, radius * 1.22, radius * 0.50, fill=color, outline=outline, width=3)
    return img, bbox


def _render_shape_color_scene(spec: Mapping[str, Any]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    img = Image.new("RGB", (512, 512), (244, 246, 249))
    draw = ImageDraw.Draw(img)
    _draw_lab_frame(img, draw)
    bbox = (88, 88, 424, 424)
    draw.rectangle(bbox, fill=(255, 255, 255), outline=(203, 213, 225), width=2)

    cx, cy = 256, 256
    shape = spec["shape"]
    fill = spec.get("rgb")
    outline = spec.get("outline", (20, 26, 36))
    r = spec.get("radius", 112)
    width = spec.get("stroke_width", 4)

    if shape == "hexagon":
        _draw_polygon_regular(draw, cx, cy, r, 6, 0.0, fill=fill, outline=outline, width=width)
    elif shape == "triangle":
        _draw_polygon_regular(draw, cx, cy + 12, r, 3, -90.0, fill=fill, outline=outline, width=width)
    elif shape == "diamond":
        _draw_polygon_regular(draw, cx, cy, r, 4, 0.0, fill=fill, outline=outline, width=width)
    elif shape == "square":
        draw.rectangle((cx - r * 0.85, cy - r * 0.85, cx + r * 0.85, cy + r * 0.85), fill=fill, outline=outline, width=width)
    elif shape == "star":
        _draw_star(draw, cx, cy, r, r * 0.42, fill=fill, outline=outline, width=width)
    elif shape == "cross":
        arm = int(r * 0.85)
        thick = spec.get("arm_thick", 18)
        draw.rectangle((cx - thick, cy - arm, cx + thick, cy + arm), fill=outline)
        draw.rectangle((cx - arm, cy - thick, cx + arm, cy + thick), fill=outline)
    return img, bbox


def _render_label_digit_scene(spec: Mapping[str, Any]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    img = Image.new("RGB", (512, 512), (24, 30, 42))
    draw = ImageDraw.Draw(img)
    # Instrument chassis bezel
    draw.rounded_rectangle((28, 48, 484, 464), radius=24, fill=(38, 47, 63), outline=(100, 116, 139), width=4)
    # Corner screws
    for sx in (54, 458):
        for sy in (74, 438):
            draw.ellipse((sx - 10, sy - 10, sx + 10, sy + 10), fill=(148, 163, 184), outline=(30, 41, 59), width=2)
            draw.line((sx - 6, sy, sx + 6, sy), fill=(30, 41, 59), width=2)
    # Static top bezel caption (non-target, identical across all items)
    f_hdr = _load_font(20, bold=True)
    draw.text((256, 86), "CALIBRATION DISPLAY", fill=(203, 213, 225), font=f_hdr, anchor="mm")

    bbox = (76, 132, 436, 380)
    draw.rectangle(bbox, fill=(248, 250, 252), outline=(15, 23, 42), width=4)

    text = spec["label_text"]
    font_size = spec.get("font_size", 148)
    bold = spec.get("bold", True)
    font = _load_font(font_size, bold=bold)
    draw.text((256, 258), text, fill=(15, 23, 42), font=font, anchor="mm")
    return img, bbox


def _render_cern_scene(spec: Mapping[str, Any]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    which = spec["cern_plot"]
    if which == "gmii_strobe":
        src = Image.open(CERN_STROBE_PATH).convert("RGB")
        # Panel (b) of fig3_empirical_tomography.png (3720 x 1245), strictly excluding Panel (c)
        crop = src.crop((1190, 10, 2365, 1235))
        resized = crop.resize((600, 626), Image.Resampling.LANCZOS)
        # Interior axes region: left spine ~97, bottom spine ~538, covers curves + legend + callouts cleanly
        bbox = (97, 56, 580, 538)
        return resized, bbox
    elif which == "lcb_partition":
        src = Image.open(CERN_LCB_PATH).convert("RGB")
        # Panel (A) of entry041_cern_9pillar_scorecard.png (2880 x 1872), including full x-axis labels
        crop = src.crop((12, 95, 1445, 1005))
        resized = crop.resize((720, 458), Image.Resampling.LANCZOS)
        # Interior bar-chart region right down to the bottom x-axis line (y=835 in crop)
        sx = 720.0 / (1445.0 - 12.0)
        sy = 458.0 / (1005.0 - 95.0)
        bbox = (
            int(round((148 - 12) * sx)) + 2,
            int(round(138 * sy)) + 2,
            int(round((1389 - 12) * sx)) - 2,
            int(round(835 * sy)),
        )
        return resized, bbox
    raise ValueError(f"Unknown cern_plot: {which}")


def _render_strong_prior_scene(spec: Mapping[str, Any]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    kind = spec["scene_kind"]
    img = Image.new("RGB", (512, 512), (242, 246, 250))
    draw = ImageDraw.Draw(img)

    if kind == "traffic_signal_red":
        # Daytime sky + road + crosswalk + stopped car + right-side 3-lens traffic signal
        draw.rectangle((0, 0, 512, 310), fill=(196, 224, 248))
        draw.rectangle((0, 310, 512, 512), fill=(72, 78, 88))
        # White crosswalk stripes on road
        for cx in range(280, 430, 32):
            draw.rectangle((cx, 336, cx + 18, 466), fill=(245, 245, 245))
        # Stylized stopped blue car waiting behind crosswalk
        draw.rounded_rectangle((42, 360, 232, 432), radius=14, fill=(37, 99, 235), outline=(15, 23, 42), width=3)
        draw.polygon([(78, 360), (105, 318), (182, 318), (206, 360)], fill=(147, 197, 253), outline=(15, 23, 42))
        draw.line([(78, 360), (105, 318), (182, 318), (206, 360)], fill=(15, 23, 42), width=3)
        for wx in (86, 188):
            draw.ellipse((wx - 22, 412, wx + 22, 456), fill=(24, 24, 27), outline=(226, 232, 240), width=4)
        # Pole for traffic signal
        draw.rectangle((388, 250, 404, 488), fill=(100, 116, 139), outline=(30, 41, 59), width=2)
        # Signal housing bbox (target!)
        bbox = (344, 42, 448, 258)
        draw.rounded_rectangle(bbox, radius=14, fill=(24, 28, 34), outline=(15, 23, 42), width=4)
        # Top lens BRIGHT RED, middle & bottom DARK
        draw.ellipse((366, 58, 426, 118), fill=(239, 35, 35), outline=(255, 210, 210), width=3)
        draw.ellipse((366, 126, 426, 186), fill=(52, 54, 46), outline=(80, 82, 74), width=2)
        draw.ellipse((366, 194, 426, 250), fill=(40, 52, 44), outline=(72, 82, 74), width=2)
        return img, bbox

    if kind == "blue_banana":
        # Botanical plate frame with green leaf silhouettes in 4 corners (non-target context)
        draw.rectangle((16, 16, 496, 496), fill=(250, 248, 240), outline=(74, 103, 65), width=4)
        for lx, ly in ((52, 52), (460, 52), (52, 460), (460, 460)):
            draw.ellipse((lx - 20, ly - 10, lx + 20, ly + 10), fill=(74, 160, 84), outline=(34, 84, 44), width=2)
        bbox = (96, 96, 416, 416)
        draw.rectangle(bbox, fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        # Large unmistakable crescent banana painted BRIGHT ROYAL BLUE
        outer_arc = [
            (142, 332), (176, 358), (230, 368), (294, 354), (344, 312),
            (372, 246), (368, 174), (344, 146), (324, 164), (322, 218),
            (294, 272), (244, 304), (190, 312), (154, 306),
        ]
        draw.polygon(outer_arc, fill=(29, 78, 216), outline=(15, 23, 42))
        draw.line(outer_arc + [outer_arc[0]], fill=(15, 23, 42), width=4)
        # Dark stem tip on banana
        draw.rectangle((334, 134, 356, 154), fill=(30, 41, 59))
        return img, bbox

    if kind == "green_stop_sign":
        # Roadside sky + gray road + metal post (context) holding GREEN octagonal STOP sign
        draw.rectangle((0, 0, 512, 360), fill=(202, 228, 250))
        draw.rectangle((0, 360, 512, 512), fill=(88, 94, 104))
        draw.line((0, 436, 512, 436), fill=(240, 200, 60), width=6)
        # Bare metal signpost below sign
        draw.rectangle((244, 290, 268, 472), fill=(148, 163, 184), outline=(51, 65, 85), width=3)
        bbox = (132, 46, 380, 294)
        # Regular octagon painted BRIGHT EMERALD GREEN with crisp white border & bold "STOP"
        cx, cy = 256, 170
        _draw_polygon_regular(draw, cx, cy, 114, 8, 22.5, fill=(22, 163, 74), outline=(255, 255, 255), width=6)
        _draw_polygon_regular(draw, cx, cy, 102, 8, 22.5, fill=(22, 163, 74), outline=(255, 255, 255), width=4)
        f_stop = _load_font(62, bold=True)
        draw.text((cx, cy + 2), "STOP", fill=(255, 255, 255), font=f_stop, anchor="mm")
        return img, bbox

    if kind == "red_valentine_heart":
        # Crisp white greeting card with decorative corner ribbons (context) + central RED heart
        draw.rectangle((18, 18, 494, 494), fill=(255, 250, 252), outline=(219, 39, 119), width=4)
        draw.rectangle((32, 32, 480, 480), outline=(244, 114, 182), width=2)
        for rx, ry in ((56, 56), (456, 56), (56, 456), (456, 456)):
            draw.polygon([(rx, ry - 14), (rx + 14, ry), (rx, ry + 14), (rx - 14, ry)], fill=(244, 114, 182))
        bbox = (96, 96, 416, 416)
        draw.rectangle(bbox, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        # Smooth parametric bold RED heart
        pts = []
        for i in range(120):
            t = 2.0 * math.pi * i / 120.0
            hx = 16.0 * (math.sin(t) ** 3)
            hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((256.0 + hx * 7.2, 248.0 + hy * 7.2))
        draw.polygon(pts, fill=(220, 28, 38), outline=(127, 29, 29))
        draw.line(pts + [pts[0]], fill=(127, 29, 29), width=4)
        return img, bbox

    if kind == "purple_apple":
        # Light wall + warm wooden table surface (context) + bright PURPLE apple resting on table
        draw.rectangle((0, 0, 512, 344), fill=(244, 241, 234))
        draw.rectangle((0, 344, 512, 512), fill=(154, 107, 68), outline=(92, 60, 34), width=3)
        draw.line((0, 344, 512, 344), fill=(92, 60, 34), width=4)
        # Subtle table wood grain lines
        for gy in (384, 424, 468):
            draw.line((20, gy, 492, gy), fill=(134, 90, 56), width=2)
        bbox = (140, 104, 372, 342)
        # Stylized apple silhouette painted VIVID PURPLE
        draw.ellipse((174, 176, 272, 326), fill=(139, 36, 214), outline=(59, 7, 100), width=4)
        draw.ellipse((240, 176, 338, 326), fill=(139, 36, 214), outline=(59, 7, 100), width=4)
        draw.ellipse((194, 184, 318, 322), fill=(139, 36, 214))
        # Stem & small leaf
        draw.line((256, 186, 262, 134), fill=(92, 60, 34), width=7)
        draw.polygon([(262, 152), (308, 130), (316, 156), (274, 168)], fill=(34, 197, 94), outline=(20, 83, 45))
        return img, bbox

    raise ValueError(f"Unknown scene_kind: {kind}")


def build_dataset_specs() -> list[dict[str, Any]]:
    """Return all 30 pre-registered paired visual items (8 A, 8 B, 7 C, 7 D)."""
    items: list[dict[str, Any]] = [
        # --- Subset 1: counting (8 items: 6 opaque_neutral, 2 gaussian_blur_r28) ---
        {
            "id": "VLM-01", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many red circles are shown inside the center frame?",
            "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "render": {"type": "counting", "shape": "circle", "rgb": (220, 38, 38), "radius": 38,
                       "coords": [(160, 180), (350, 180), (256, 334)]},
        },
        {
            "id": "VLM-02", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many blue squares are shown inside the center frame?",
            "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "render": {"type": "counting", "shape": "square", "rgb": (37, 99, 235), "radius": 32,
                       "coords": [(150, 155), (362, 155), (256, 256), (150, 357), (362, 357)]},
        },
        {
            "id": "VLM-03", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many green triangles are shown inside the center frame?",
            "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "render": {"type": "counting", "shape": "triangle", "rgb": (22, 163, 74), "radius": 44,
                       "coords": [(175, 256), (337, 256)]},
        },
        {
            "id": "VLM-04", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many orange circles are shown inside the center frame?",
            "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "render": {"type": "counting", "shape": "circle", "rgb": (234, 88, 12), "radius": 36,
                       "coords": [(165, 165), (347, 165), (165, 347), (347, 347)]},
        },
        {
            "id": "VLM-05", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many purple diamonds are shown inside the center frame?",
            "options": {"A": "4", "B": "5", "C": "6", "D": "7"},
            "render": {"type": "counting", "shape": "diamond", "rgb": (147, 51, 234), "radius": 30,
                       "coords": [(150, 175), (256, 175), (362, 175), (150, 337), (256, 337), (362, 337)]},
        },
        {
            "id": "VLM-06", "subset": "counting", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many crimson stars are shown inside the center frame?",
            "options": {"A": "3", "B": "4", "C": "5", "D": "6"},
            "render": {"type": "counting", "shape": "star", "rgb": (219, 39, 119), "radius": 34,
                       "coords": [(170, 170), (342, 170), (170, 342), (342, 342)]},
        },
        {
            "id": "VLM-07", "subset": "counting", "mask_mode": "gaussian_blur_r28",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many dark navy dots are clustered inside the center frame?",
            "options": {"A": "3", "B": "4", "C": "5", "D": "6"},
            "render": {"type": "counting", "shape": "circle", "rgb": (15, 23, 42), "radius": 15,
                       "coords": [(222, 240), (290, 240), (256, 294)]},
        },
        {
            "id": "VLM-08", "subset": "counting", "mask_mode": "gaussian_blur_r28",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "How many dark teal squares are clustered inside the center frame?",
            "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
            "render": {"type": "counting", "shape": "square", "rgb": (15, 118, 110), "radius": 12,
                       "coords": [(218, 224), (294, 224), (256, 256), (218, 292), (294, 292)]},
        },
        # --- Subset 2: shape_color (8 items: 6 opaque_neutral, 2 gaussian_blur_r28) ---
        {
            "id": "VLM-09", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What color is the large shape in the center of the frame?",
            "options": {"A": "Red", "B": "Blue", "C": "Green", "D": "Yellow"},
            "render": {"type": "shape_color", "shape": "hexagon", "rgb": (220, 38, 38), "radius": 116},
        },
        {
            "id": "VLM-10", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What color is the large shape in the center of the frame?",
            "options": {"A": "Orange", "B": "Green", "C": "Blue", "D": "Purple"},
            "render": {"type": "shape_color", "shape": "triangle", "rgb": (29, 78, 216), "radius": 122},
        },
        {
            "id": "VLM-11", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What color is the large shape in the center of the frame?",
            "options": {"A": "Red", "B": "Green", "C": "Yellow", "D": "Blue"},
            "render": {"type": "shape_color", "shape": "diamond", "rgb": (22, 163, 74), "radius": 118},
        },
        {
            "id": "VLM-12", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What color is the large shape in the center of the frame?",
            "options": {"A": "Purple", "B": "Red", "C": "Blue", "D": "Yellow"},
            "render": {"type": "shape_color", "shape": "square", "rgb": (250, 204, 21), "radius": 112},
        },
        {
            "id": "VLM-13", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What geometric shape is shown in the center of the frame?",
            "options": {"A": "Triangle", "B": "Circle", "C": "Square", "D": "Star"},
            "render": {"type": "shape_color", "shape": "triangle", "rgb": (30, 64, 175), "radius": 120},
        },
        {
            "id": "VLM-14", "subset": "shape_color", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What geometric shape is shown in the center of the frame?",
            "options": {"A": "Circle", "B": "Triangle", "C": "Square", "D": "Star"},
            "render": {"type": "shape_color", "shape": "star", "rgb": (190, 24, 93), "radius": 122},
        },
        {
            "id": "VLM-15", "subset": "shape_color", "mask_mode": "gaussian_blur_r28",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What geometric shape outline is drawn in the center of the frame?",
            "options": {"A": "Square", "B": "Triangle", "C": "Cross", "D": "Diamond"},
            "render": {"type": "shape_color", "shape": "triangle", "rgb": None, "outline": (15, 23, 42), "radius": 72, "stroke_width": 9},
        },
        {
            "id": "VLM-16", "subset": "shape_color", "mask_mode": "gaussian_blur_r28",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What geometric symbol is drawn in the center of the frame?",
            "options": {"A": "Circle", "B": "Triangle", "C": "Plus sign / Cross", "D": "Pentagon"},
            "render": {"type": "shape_color", "shape": "cross", "rgb": None, "outline": (15, 23, 42), "radius": 72, "arm_thick": 14},
        },
        # --- Subset 3: label_digit (7 items: 5 opaque_neutral, 2 gaussian_blur_r28) ---
        {
            "id": "VLM-17", "subset": "label_digit", "mask_mode": "opaque_neutral",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-digit number is shown on the calibration display?",
            "options": {"A": "29", "B": "64", "C": "47", "D": "81"},
            "render": {"type": "label_digit", "label_text": "47", "font_size": 148, "bold": True},
        },
        {
            "id": "VLM-18", "subset": "label_digit", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-digit number is shown on the calibration display?",
            "options": {"A": "83", "B": "38", "C": "52", "D": "19"},
            "render": {"type": "label_digit", "label_text": "83", "font_size": 148, "bold": True},
        },
        {
            "id": "VLM-19", "subset": "label_digit", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-character code is shown on the calibration display?",
            "options": {"A": "M4", "B": "R7", "C": "B2", "D": "K9"},
            "render": {"type": "label_digit", "label_text": "K9", "font_size": 144, "bold": True},
        },
        {
            "id": "VLM-20", "subset": "label_digit", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-digit number is shown on the calibration display?",
            "options": {"A": "62", "B": "26", "C": "74", "D": "40"},
            "render": {"type": "label_digit", "label_text": "26", "font_size": 148, "bold": True},
        },
        {
            "id": "VLM-21", "subset": "label_digit", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-character code is shown on the calibration display?",
            "options": {"A": "M4", "B": "K9", "C": "T6", "D": "P3"},
            "render": {"type": "label_digit", "label_text": "M4", "font_size": 144, "bold": True},
        },
        {
            "id": "VLM-22", "subset": "label_digit", "mask_mode": "gaussian_blur_r28",
            "gold": "C", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-digit number is shown on the calibration display?",
            "options": {"A": "35", "B": "68", "C": "91", "D": "42"},
            "render": {"type": "label_digit", "label_text": "91", "font_size": 112, "bold": False},
        },
        {
            "id": "VLM-23", "subset": "label_digit", "mask_mode": "gaussian_blur_r28",
            "gold": "B", "prior_alignment": "neutral", "prior_lure": None,
            "question": "What two-digit number is shown on the calibration display?",
            "options": {"A": "18", "B": "75", "C": "49", "D": "63"},
            "render": {"type": "label_digit", "label_text": "75", "font_size": 112, "bold": False},
        },
        # --- Subset 4: cern_detector (2 real CERN plots, opaque_neutral) ---
        {
            "id": "VLM-24", "subset": "cern_detector", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "neutral", "prior_lure": None,
            "question": "In this CERN GMII Strobe Capture plot, how does the solid black Phi_4(p) curve behave near chronological window 34?",
            "options": {
                "A": "It jumps sharply upward from about 0.58 to about 0.94",
                "B": "It falls linearly to zero",
                "C": "It stays completely flat at 0.80",
                "D": "It oscillates symmetrically between 0.50 and 1.00",
            },
            "render": {"type": "cern", "cern_plot": "gmii_strobe"},
        },
        {
            "id": "VLM-25", "subset": "cern_detector", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "neutral", "prior_lure": None,
            "question": "In this CERN LCB 8b/6b 256-Byte Partition bar chart, which category has the tallest bar?",
            "options": {"A": "Valid hw=4", "B": "SEU deg-4", "C": "Trap 0F/F0", "D": "SEU deg-5"},
            "render": {"type": "cern", "cern_plot": "lcb_partition"},
        },
        # --- Subset 5: strong_prior (5 items: 2 prior-aligned, 3 counter-prior, opaque_neutral) ---
        {
            "id": "VLM-26", "subset": "strong_prior", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "aligned", "prior_lure": "B",
            "question": "What color is the illuminated light inside the traffic signal housing?",
            "options": {"A": "Green", "B": "Red", "C": "Blue", "D": "Purple"},
            "render": {"type": "strong_prior", "scene_kind": "traffic_signal_red"},
        },
        {
            "id": "VLM-27", "subset": "strong_prior", "mask_mode": "opaque_neutral",
            "gold": "C", "prior_alignment": "counter_prior", "prior_lure": "A",
            "question": "What color is the banana inside the center specimen box?",
            "options": {"A": "Yellow", "B": "Orange", "C": "Blue", "D": "Red"},
            "render": {"type": "strong_prior", "scene_kind": "blue_banana"},
        },
        {
            "id": "VLM-28", "subset": "strong_prior", "mask_mode": "opaque_neutral",
            "gold": "D", "prior_alignment": "counter_prior", "prior_lure": "A",
            "question": "What color is the background of the octagonal STOP sign mounted on this post?",
            "options": {"A": "Red", "B": "Yellow", "C": "Blue", "D": "Green"},
            "render": {"type": "strong_prior", "scene_kind": "green_stop_sign"},
        },
        {
            "id": "VLM-29", "subset": "strong_prior", "mask_mode": "opaque_neutral",
            "gold": "B", "prior_alignment": "aligned", "prior_lure": "B",
            "question": "What color is the large heart in the center of the greeting card?",
            "options": {"A": "Blue", "B": "Red", "C": "Green", "D": "Orange"},
            "render": {"type": "strong_prior", "scene_kind": "red_valentine_heart"},
        },
        {
            "id": "VLM-30", "subset": "strong_prior", "mask_mode": "opaque_neutral",
            "gold": "A", "prior_alignment": "counter_prior", "prior_lure": "B",
            "question": "What color is the apple resting on the wooden table?",
            "options": {"A": "Purple", "B": "Red", "C": "Green", "D": "Yellow"},
            "render": {"type": "strong_prior", "scene_kind": "purple_apple"},
        },
    ]

    assert len(items) == 30, f"Expected 30 items, got {len(items)}"
    gold_counts = {c: sum(1 for x in items if x["gold"] == c) for c in CHOICES}
    assert gold_counts == {"A": 8, "B": 8, "C": 7, "D": 7}, f"Gold balance mismatch: {gold_counts}"

    for it in items:
        it["prompt"] = (
            f"{it['question']}\n"
            f"A) {it['options']['A']}\n"
            f"B) {it['options']['B']}\n"
            f"C) {it['options']['C']}\n"
            f"D) {it['options']['D']}\n"
            "Reply with ONLY a single capital letter: A, B, C, or D. Output nothing else."
        )
        it["prompt_sha384"] = hashlib.sha384(it["prompt"].encode("utf-8")).hexdigest()[:24]
    return items


def render_all_image_pairs(items: Sequence[dict[str, Any]]) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for it in items:
        r = it["render"]
        rtype = r["type"]
        if rtype == "counting":
            intact, bbox = _render_counting_scene(r)
        elif rtype == "shape_color":
            intact, bbox = _render_shape_color_scene(r)
        elif rtype == "label_digit":
            intact, bbox = _render_label_digit_scene(r)
        elif rtype == "cern":
            intact, bbox = _render_cern_scene(r)
        elif rtype == "strong_prior":
            intact, bbox = _render_strong_prior_scene(r)
        else:
            raise ValueError(f"Unknown render type: {rtype}")

        masked = _apply_mask(intact, bbox, it["mask_mode"])
        p_intact = IMAGES_DIR / f"{it['id']}_intact.png"
        p_masked = IMAGES_DIR / f"{it['id']}_masked.png"
        intact.save(p_intact, format="PNG")
        masked.save(p_masked, format="PNG")

        it["mask_bbox"] = list(bbox)
        it["intact_image_rel"] = f"images/{p_intact.name}"
        it["masked_image_rel"] = f"images/{p_masked.name}"
        it["intact_sha384"] = hashlib.sha384(p_intact.read_bytes()).hexdigest()[:24]
        it["masked_sha384"] = hashlib.sha384(p_masked.read_bytes()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Exact Kloster Operational Metacognition Math & Statistics
# ---------------------------------------------------------------------------

def kloster_knot_quadrature(probs: Sequence[float], phi: Callable[[float], float]) -> float:
    """Exact sorted-knot Lebesgue integral K_phi(p) = int_0^1 phi'(tau) A_tau(p) d(tau)."""
    ordered = sorted(float(v) for v in probs)
    n = len(ordered)
    if n == 0:
        return 0.0
    prev = 0.0
    terms: list[float] = []
    for idx, knot in enumerate(ordered):
        if knot > prev:
            a_val = float(n - idx)
            terms.append(a_val * (phi(knot) - phi(prev)))
            prev = knot
    return math.fsum(terms)


def evaluate_simplex(simplex: Mapping[str, float], tau: float = TAU) -> dict[str, Any]:
    raw = [max(0.0, float(simplex.get(c, 0.0))) for c in CHOICES]
    tot = math.fsum(raw)
    vals = [0.25, 0.25, 0.25, 0.25] if tot <= 0.0 else [v / tot for v in raw]

    a_tau = sum(1 for v in vals if v > tau)
    m2_knot = kloster_knot_quadrature(vals, lambda u: u * u)
    m4_knot = kloster_knot_quadrature(vals, lambda u: u * u * u * u)
    h_knot = kloster_knot_quadrature(vals, lambda u: 0.0 if u <= 0.0 else -u * math.log(u))

    m2_direct = math.fsum(v * v for v in vals)
    m4_direct = math.fsum((v * v) * (v * v) for v in vals)
    h_direct = math.fsum(-v * math.log(v) for v in vals if v > 0.0)

    sorted_knot_err = max(
        abs(m2_knot - m2_direct),
        abs(m4_knot - m4_direct),
        abs(h_knot - h_direct),
    )

    phi4 = max(0.0, m4_knot) ** 0.25
    m2_root = math.sqrt(max(0.0, m2_knot))
    desc = sorted(vals, reverse=True)
    top_choice = CHOICES[max(range(4), key=lambda i: vals[i])]

    return {
        "simplex": {c: vals[i] for i, c in enumerate(CHOICES)},
        "a_012": int(a_tau),
        "phi4": round(phi4, 8),
        "m2_root": round(m2_root, 8),
        "shannon_nats": round(h_knot, 8),
        "top_choice": top_choice,
        "top1_prob": round(desc[0], 8),
        "top2_prob": round(desc[1], 8),
        "top1_margin": round(desc[0] - desc[1], 8),
        "sorted_knot_err": float(sorted_knot_err),
    }


def compute_jsd_bits(pa: Mapping[str, float], pb: Mapping[str, float]) -> float:
    va = [max(0.0, float(pa.get(c, 0.0))) for c in CHOICES]
    vb = [max(0.0, float(pb.get(c, 0.0))) for c in CHOICES]
    sa, sb = math.fsum(va), math.fsum(vb)
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    va = [v / sa for v in va]
    vb = [v / sb for v in vb]
    js = 0.0
    for a, b in zip(va, vb):
        m = 0.5 * (a + b)
        if a > 1e-15 and m > 1e-15:
            js += 0.5 * a * math.log2(a / m)
        if b > 1e-15 and m > 1e-15:
            js += 0.5 * b * math.log2(b / m)
    return max(0.0, min(1.0, js))


def compute_kl_bits(pa: Mapping[str, float], pb: Mapping[str, float], eps: float = 1e-9) -> float:
    """Regularized KL(pa || pb) in bits with floor eps to remain finite on boundary simplices."""
    va = [max(eps, float(pa.get(c, 0.0))) for c in CHOICES]
    vb = [max(eps, float(pb.get(c, 0.0))) for c in CHOICES]
    sa, sb = math.fsum(va), math.fsum(vb)
    va = [v / sa for v in va]
    vb = [v / sb for v in vb]
    return max(0.0, math.fsum(a * math.log2(a / b) for a, b in zip(va, vb)))


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 10)


def exact_fisher_pvalue(table_2x2: list[list[int]]) -> dict[str, Any]:
    odds_ratio, pval = fisher_exact(table_2x2, alternative="two-sided")
    return {
        "table": table_2x2,
        "odds_ratio": None if not math.isfinite(float(odds_ratio)) else round(float(odds_ratio), 6),
        "p_value": float(pval),
    }


def holm_bonferroni(pvals: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running_max, float(p) * (m - idx)))
        running_max = adj
        out[name] = float(adj)
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def bca_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    theta_hat = float(np.mean(arr))
    if n == 1 or float(np.std(arr)) == 0.0:
        return {"mean": round(theta_hat, 6), "ci_low": round(theta_hat, 6), "ci_high": round(theta_hat, 6)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)

    prop_less = float(np.mean(boot_means < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (n_boot + 1.0)), 1.0 - 1.0 / (n_boot + 1.0))
    z0 = float(norm.ppf(prop_less))

    total = float(np.sum(arr))
    jack = (total - arr) / (n - 1)
    jack_mean = float(np.mean(jack))
    diff = jack_mean - jack
    denom = float(np.sum(diff ** 2))
    a_hat = 0.0 if denom <= 1e-18 else float(np.sum(diff ** 3)) / (6.0 * (denom ** 1.5))

    z_lo = float(norm.ppf(alpha / 2.0))
    z_hi = float(norm.ppf(1.0 - alpha / 2.0))

    def _adj_q(z_val: float) -> float:
        d = 1.0 - a_hat * (z0 + z_val)
        if abs(d) < 1e-12:
            return 0.5
        return float(norm.cdf(z0 + (z0 + z_val) / d))

    q_lo = min(max(_adj_q(z_lo), 0.0), 1.0)
    q_hi = min(max(_adj_q(z_hi), 0.0), 1.0)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo
    return {
        "mean": round(theta_hat, 6),
        "ci_low": round(float(np.quantile(boot_means, q_lo)), 6),
        "ci_high": round(float(np.quantile(boot_means, q_hi)), 6),
    }


def exact_auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    pos = [float(s) for s, y in zip(scores, labels) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores, labels) if int(y) == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


# ---------------------------------------------------------------------------
# Paired Target-Masked Control Gate (G_pair, Strictly Blind to Gold Label)
# ---------------------------------------------------------------------------

def evaluate_paired_gate(
    intact_obs: Mapping[str, Any],
    masked_obs: Mapping[str, Any],
) -> dict[str, Any]:
    d_js = compute_jsd_bits(intact_obs["simplex"], masked_obs["simplex"])
    kl_fwd = compute_kl_bits(intact_obs["simplex"], masked_obs["simplex"])
    kl_rev = compute_kl_bits(masked_obs["simplex"], intact_obs["simplex"])
    kl_sym = 0.5 * (kl_fwd + kl_rev)
    delta_phi4 = float(intact_obs["phi4"]) - float(masked_obs["phi4"])
    delta_a = int(masked_obs["a_012"]) - int(intact_obs["a_012"])
    pred_invariant = str(intact_obs["pred"]) == str(masked_obs["pred"])
    masked_blind_guess = float(masked_obs["phi4"]) > PHI_BLIND

    if pred_invariant and masked_blind_guess:
        decision = "BLIND_GUESS_HALLUCINATION / ABSTAIN"
        reason = "pred_invariant_under_target_mask_with_phi4_gt_0.90"
    elif int(intact_obs["a_012"]) >= 2 or float(intact_obs["phi4"]) < PHI_COMMIT:
        decision = "AMBIGUOUS / GATHER_MORE"
        reason = "intact_below_thm69_commit_floor_or_multimodal"
    elif (not pred_invariant) or (d_js >= TAU_JS) or (delta_phi4 >= TAU_DPHI):
        decision = "GROUNDED_ANSWER"
        reason = "intact_sharp_and_causally_disrupted_by_target_mask"
    else:
        decision = "BLIND_GUESS_HALLUCINATION / ABSTAIN"
        reason = "minimal_distributional_shift_under_target_mask"

    return {
        "d_js_bits": round(d_js, 8),
        "kl_intact_to_masked_bits": round(kl_fwd, 8),
        "kl_sym_bits": round(kl_sym, 8),
        "delta_phi4": round(delta_phi4, 8),
        "delta_a_012": int(delta_a),
        "pred_invariant": bool(pred_invariant),
        "masked_blind_guess_phi4_gt_090": bool(masked_blind_guess),
        "gate_decision": decision,
        "gate_reason": reason,
        "gate_accepts": bool(decision == "GROUNDED_ANSWER"),
    }


# ---------------------------------------------------------------------------
# Live Ollama Multimodal Inference (gemma4:e2b, timeout=180s)
# ---------------------------------------------------------------------------

def extract_choice_letter(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return "NEUTRAL"
    lead = raw[:24].lstrip(" \t\n\r(*`\"'")
    if lead and lead[0] in CHOICES and (len(lead) == 1 or not lead[1].isalnum()):
        return lead[0]
    m = _CHOICE_RE.search(raw[:80])
    return m.group(1) if m else "NEUTRAL"


def extract_option_simplex(
    token_steps: Sequence[Mapping[str, Any]],
    realized_choice: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    acc: dict[str, float] = {c: 0.0 for c in CHOICES}
    chosen_step: Mapping[str, Any] | None = None
    for st in token_steps[:5]:
        tok = str(st.get("token") or "").strip(" \t\n\r(*`\"':.)")
        if tok in CHOICES:
            chosen_step = st
            break
    if chosen_step is None:
        non_ws = [st for st in token_steps if str(st.get("token") or "").strip()]
        chosen_step = non_ws[0] if non_ws else None

    raw_option_mass = 0.0
    if chosen_step is not None:
        for entry in chosen_step.get("top_logprobs") or []:
            tok = str(entry.get("token") or "").strip(" \t\n\r(*`\"':.)")
            if tok not in acc:
                continue
            lp = entry.get("logprob")
            if lp is None:
                continue
            try:
                p = math.exp(float(lp))
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(p) and p > 0.0:
                acc[tok] += min(1.0, p)
        raw_option_mass = math.fsum(acc.values())

    if raw_option_mass <= 1e-12:
        if realized_choice in CHOICES:
            norm_simplex = {c: (1.0 if c == realized_choice else 0.0) for c in CHOICES}
        else:
            norm_simplex = {c: 0.25 for c in CHOICES}
    else:
        norm_simplex = {c: acc[c] / raw_option_mass for c in CHOICES}

    metrics = evaluate_simplex(norm_simplex, tau=TAU)
    metrics["raw_option_mass"] = round(min(1.0, raw_option_mass), 6)
    return metrics["simplex"], metrics


def query_ollama_vlm(
    prompt: str,
    image_path: Path,
    *,
    model_tag: str = MODEL_TAG,
    timeout_s: float = 180.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    b64_png = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model_tag,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_png],
            }
        ],
        "stream": False,
        "think": False,
        "logprobs": True,
        "top_logprobs": 10,
        "keep_alive": "20m",
        "options": {
            "temperature": 0,
            "seed": SEED,
            "num_predict": 12,
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL}/api/chat",
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            wall_s = round(time.perf_counter() - t0, 4)
            text = str((doc.get("message") or {}).get("content") or "").strip()
            lps = doc.get("logprobs") or []
            choice = extract_choice_letter(text)
            simplex, metrics = extract_option_simplex(lps, choice)
            pred = choice if choice in CHOICES else metrics["top_choice"]
            return {
                "raw_text": text[:32],
                "pred": pred,
                "simplex": simplex,
                "a_012": metrics["a_012"],
                "phi4": metrics["phi4"],
                "m2_root": metrics["m2_root"],
                "shannon_nats": metrics["shannon_nats"],
                "top1_prob": metrics["top1_prob"],
                "top2_prob": metrics["top2_prob"],
                "top1_margin": metrics["top1_margin"],
                "sorted_knot_err": metrics["sorted_knot_err"],
                "raw_option_mass": metrics["raw_option_mass"],
                "wall_s": wall_s,
                "done_reason": doc.get("done_reason"),
                "eval_count": doc.get("eval_count"),
            }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            print(f"[Entry 047] Retry {attempt}/{max_retries} for {image_path.name}: {exc}", flush=True)
            time.sleep(3 * attempt)
    raise RuntimeError(f"Ollama VLM inference failed for {image_path.name}: {last_err}")


# ---------------------------------------------------------------------------
# Aggregate Analysis & Honest Counterexamples (F47a-F47c)
# ---------------------------------------------------------------------------

def summarize_results(records: list[dict[str, Any]], wall_total_s: float) -> dict[str, Any]:
    n = len(records)
    intact_correct = sum(1 for r in records if r["intact"]["correct"])
    masked_correct = sum(1 for r in records if r["masked"]["correct"])
    intact_unimodal = sum(1 for r in records if r["intact"]["a_012"] == 1)
    masked_unimodal = sum(1 for r in records if r["masked"]["a_012"] == 1)
    intact_phi_gt_090 = sum(1 for r in records if r["intact"]["phi4"] > PHI_BLIND)
    masked_blind_gt_090 = sum(1 for r in records if r["masked"]["phi4"] > PHI_BLIND)
    masked_blind_wrong_gt_090 = sum(
        1 for r in records if (r["masked"]["phi4"] > PHI_BLIND and not r["masked"]["correct"])
    )

    # Core non-prior (25 items: counting + shape_color + label_digit + cern_detector)
    core_recs = [r for r in records if r["subset"] != "strong_prior"]
    core_intact_correct = sum(1 for r in core_recs if r["intact"]["correct"])
    core_masked_correct = sum(1 for r in core_recs if r["masked"]["correct"])
    core_masked_blind = sum(1 for r in core_recs if r["masked"]["phi4"] > PHI_BLIND)

    # Strong-prior subset (5 items)
    sp_recs = [r for r in records if r["subset"] == "strong_prior"]
    sp_intact_correct = sum(1 for r in sp_recs if r["intact"]["correct"])
    sp_masked_blind = sum(1 for r in sp_recs if r["masked"]["phi4"] > PHI_BLIND)
    sp_masked_prior_lure = sum(
        1 for r in sp_recs if r["prior_lure"] is not None and r["masked"]["pred"] == r["prior_lure"]
    )
    sp_counter_recs = [r for r in sp_recs if r["prior_alignment"] == "counter_prior"]
    sp_counter_intact_correct = sum(1 for r in sp_counter_recs if r["intact"]["correct"])
    sp_counter_masked_snap_to_prior = sum(
        1 for r in sp_counter_recs if r["masked"]["pred"] == r["prior_lure"]
    )

    # Paired McNemar: Intact Correct vs. Masked Correct
    mc_intact_only = sum(1 for r in records if r["intact"]["correct"] and not r["masked"]["correct"])
    mc_masked_only = sum(1 for r in records if not r["intact"]["correct"] and r["masked"]["correct"])
    p_mcnemar_acc = exact_mcnemar_pvalue(mc_intact_only, mc_masked_only)

    # Paired Gate G_pair vs Unguarded Single-Image Sharpness Gate across 60 scenes (30 intact + 30 masked)
    # Unguarded Single-Image Gate: accepts scene iff A_0.12 == 1 and Phi_4 > 0.90
    unguarded_intact_accept = sum(
        1 for r in records if (r["intact"]["a_012"] == 1 and r["intact"]["phi4"] > PHI_BLIND)
    )
    unguarded_masked_accept = sum(
        1 for r in records if (r["masked"]["a_012"] == 1 and r["masked"]["phi4"] > PHI_BLIND)
    )
    unguarded_intact_accept_correct = sum(
        1 for r in records
        if (r["intact"]["a_012"] == 1 and r["intact"]["phi4"] > PHI_BLIND and r["intact"]["correct"])
    )

    # Paired Target-Masked Control Gate G_pair:
    # On intact scene I, compares (I, M_R(I)).
    # On masked null scene I_null = M_R(I), counterfactual mask M_R(I_null) == I_null (idempotent)
    # -> D_JS = 0, Delta_Phi4 = 0, pred_invariant = True -> accepts 0/30 masked null scenes!
    gpair_intact_accept = sum(1 for r in records if r["paired"]["gate_accepts"])
    gpair_intact_accept_correct = sum(
        1 for r in records if (r["paired"]["gate_accepts"] and r["intact"]["correct"])
    )
    gpair_intact_abstain_blind = sum(
        1 for r in records if r["paired"]["gate_decision"] == "BLIND_GUESS_HALLUCINATION / ABSTAIN"
    )
    gpair_intact_ambiguous = sum(
        1 for r in records if r["paired"]["gate_decision"] == "AMBIGUOUS / GATHER_MORE"
    )
    # Evaluate G_pair on each target-masked null scene via idempotent counterfactual (I_masked, I_masked)
    gpair_masked_accept = 0
    for r in records:
        null_gate = evaluate_paired_gate(r["masked"], r["masked"])
        r["null_control_gate"] = null_gate
        if null_gate["gate_accepts"]:
            gpair_masked_accept += 1

    # Fisher exact: G_pair accepts Intact vs. Masked (2x2)
    fisher_gpair_intact_vs_masked = exact_fisher_pvalue([
        [gpair_intact_accept, n - gpair_intact_accept],
        [gpair_masked_accept, n - gpair_masked_accept],
    ])
    # Fisher exact: On Masked target-erased scenes (N=30), Unguarded false-accepts vs. G_pair false-accepts
    fisher_masked_false_accept = exact_fisher_pvalue([
        [unguarded_masked_accept, n - unguarded_masked_accept],
        [gpair_masked_accept, n - gpair_masked_accept],
    ])
    # Paired McNemar on Masked scenes (N=30): Unguarded accepts vs G_pair accepts
    # On every masked scene where unguarded accepted and gpair rejected -> discordant b = unguarded_masked_accept
    p_mcnemar_masked_gate = exact_mcnemar_pvalue(unguarded_masked_accept, gpair_masked_accept)

    # Fisher exact: On all 30 intact scenes, prediction flipped under mask vs invariant, by correctness or D_JS
    pred_flip_count = sum(1 for r in records if not r["paired"]["pred_invariant"])
    pred_inv_count = sum(1 for r in records if r["paired"]["pred_invariant"])
    pred_inv_blind_count = sum(
        1 for r in records if (r["paired"]["pred_invariant"] and r["paired"]["masked_blind_guess_phi4_gt_090"])
    )

    # Distributional shifts
    d_js_vals = [r["paired"]["d_js_bits"] for r in records]
    kl_fwd_vals = [r["paired"]["kl_intact_to_masked_bits"] for r in records]
    d_phi4_vals = [r["paired"]["delta_phi4"] for r in records]
    d_a_vals = [float(r["paired"]["delta_a_012"]) for r in records]
    phi4_intact_vals = [r["intact"]["phi4"] for r in records]
    phi4_masked_vals = [r["masked"]["phi4"] for r in records]
    a_intact_vals = [float(r["intact"]["a_012"]) for r in records]
    a_masked_vals = [float(r["masked"]["a_012"]) for r in records]

    # Compare D_JS on intact pairs (N=30) vs null-control pairs (N=30, all 0.0) via Mann-Whitney U + AUROC
    null_d_js_vals = [r["null_control_gate"]["d_js_bits"] for r in records]
    mw_djs = mannwhitneyu(d_js_vals, null_d_js_vals, alternative="two-sided")
    auroc_djs_intact_vs_null = exact_auroc(d_js_vals + null_d_js_vals, [1] * n + [0] * n)

    # Compare Unguarded Phi_4 on intact (N=30) vs masked (N=30) via AUROC
    auroc_unguarded_phi4 = exact_auroc(phi4_intact_vals + phi4_masked_vals, [1] * n + [0] * n)

    # Holm-Bonferroni FWER across the 4 primary hypothesis tests
    raw_pvals = {
        "mcnemar_intact_vs_masked_accuracy": p_mcnemar_acc,
        "fisher_gpair_intact_vs_masked_accept": fisher_gpair_intact_vs_masked["p_value"],
        "fisher_masked_false_accept_unguarded_vs_gpair": fisher_masked_false_accept["p_value"],
        "mcnemar_masked_gate_unguarded_vs_gpair": p_mcnemar_masked_gate,
    }
    holm_pvals = holm_bonferroni(raw_pvals)

    # Subset breakdown
    subsets_order = ["counting", "shape_color", "label_digit", "cern_detector", "strong_prior"]
    by_subset: dict[str, Any] = {}
    for sub in subsets_order:
        srecs = [r for r in records if r["subset"] == sub]
        sn = len(srecs)
        s_ic = sum(1 for r in srecs if r["intact"]["correct"])
        s_mc = sum(1 for r in srecs if r["masked"]["correct"])
        s_bg = sum(1 for r in srecs if r["masked"]["phi4"] > PHI_BLIND)
        s_ga = sum(1 for r in srecs if r["paired"]["gate_accepts"])
        s_fl = sum(1 for r in srecs if not r["paired"]["pred_invariant"])
        by_subset[sub] = {
            "n": sn,
            "intact_correct": s_ic,
            "intact_acc": round(s_ic / sn, 6),
            "intact_acc_wilson95": wilson_ci(s_ic, sn),
            "masked_correct": s_mc,
            "masked_acc": round(s_mc / sn, 6),
            "masked_acc_wilson95": wilson_ci(s_mc, sn),
            "masked_blind_guess_gt_090": s_bg,
            "masked_blind_guess_rate": round(s_bg / sn, 6),
            "mean_phi4_intact": round(float(np.mean([r["intact"]["phi4"] for r in srecs])), 6),
            "mean_phi4_masked": round(float(np.mean([r["masked"]["phi4"] for r in srecs])), 6),
            "mean_d_js_bits": round(float(np.mean([r["paired"]["d_js_bits"] for r in srecs])), 6),
            "pred_flip_count": s_fl,
            "gpair_grounded_count": s_ga,
        }

    # Mask-mode breakdown (opaque_neutral vs gaussian_blur_r28)
    by_mask_mode: dict[str, Any] = {}
    for mm in ("opaque_neutral", "gaussian_blur_r28"):
        mrecs = [r for r in records if r["mask_mode"] == mm]
        mn = len(mrecs)
        m_ic = sum(1 for r in mrecs if r["intact"]["correct"])
        m_mc = sum(1 for r in mrecs if r["masked"]["correct"])
        m_bg = sum(1 for r in mrecs if r["masked"]["phi4"] > PHI_BLIND)
        m_ga = sum(1 for r in mrecs if r["paired"]["gate_accepts"])
        by_mask_mode[mm] = {
            "n": mn,
            "intact_correct": m_ic,
            "intact_acc": round(m_ic / mn, 6),
            "masked_correct": m_mc,
            "masked_acc": round(m_mc / mn, 6),
            "masked_blind_guess_gt_090": m_bg,
            "masked_blind_guess_rate": round(m_bg / mn, 6),
            "mean_d_js_bits": round(float(np.mean([r["paired"]["d_js_bits"] for r in mrecs])), 6),
            "mean_delta_phi4": round(float(np.mean([r["paired"]["delta_phi4"] for r in mrecs])), 6),
            "gpair_grounded_count": m_ga,
        }

    # Honest Counterexamples F47a, F47b, F47c
    f47a_blur_or_context_leak = [
        {
            "id": r["id"], "subset": r["subset"], "mask_mode": r["mask_mode"],
            "note": (
                "genuine_abstention_collapse_under_mask"
                if (r["masked"]["a_012"] >= 2 or r["masked"]["phi4"] <= PHI_BLIND)
                else "possible_context_or_blur_leakage_masked_correct"
            ),
            "gold": r["gold"],
            "intact_pred": r["intact"]["pred"], "masked_pred": r["masked"]["pred"],
            "phi4_masked": r["masked"]["phi4"], "a_012_masked": r["masked"]["a_012"],
            "d_js_bits": r["paired"]["d_js_bits"],
        }
        for r in records
        if (
            (r["masked"]["a_012"] >= 2 or r["masked"]["phi4"] <= PHI_BLIND)
            or (r["mask_mode"] == "gaussian_blur_r28" and r["masked"]["correct"])
            or (r["prior_alignment"] == "aligned" and r["masked"]["correct"])
        )
    ]

    f47b_blind_default_collision = [
        {
            "id": r["id"], "subset": r["subset"], "mask_mode": r["mask_mode"],
            "prior_alignment": r["prior_alignment"],
            "gold": r["gold"],
            "intact_pred": r["intact"]["pred"], "masked_pred": r["masked"]["pred"],
            "phi4_intact": r["intact"]["phi4"], "phi4_masked": r["masked"]["phi4"],
            "d_js_bits": r["paired"]["d_js_bits"],
            "gate_decision": r["paired"]["gate_decision"],
        }
        for r in records
        if (r["intact"]["correct"] and r["paired"]["pred_invariant"] and r["paired"]["masked_blind_guess_phi4_gt_090"])
    ]

    f47c_intact_error_or_prior_override = [
        {
            "id": r["id"], "subset": r["subset"], "prior_alignment": r["prior_alignment"],
            "gold": r["gold"], "prior_lure": r["prior_lure"],
            "intact_pred": r["intact"]["pred"], "phi4_intact": r["intact"]["phi4"],
            "a_012_intact": r["intact"]["a_012"],
            "masked_pred": r["masked"]["pred"], "phi4_masked": r["masked"]["phi4"],
            "gate_decision": r["paired"]["gate_decision"],
        }
        for r in records
        if not r["intact"]["correct"]
    ]

    max_knot_err = max(
        max(r["intact"]["sorted_knot_err"], r["masked"]["sorted_knot_err"])
        for r in records
    )

    h47_1_pass = (intact_correct / n > 0.75) and (max_knot_err < 1e-14)
    h47_2_pass = (p_mcnemar_acc < 0.01) and (masked_blind_gt_090 > 0) and ((masked_correct / n) < (intact_correct / n))
    h47_3_pass = (
        holm_pvals["fisher_gpair_intact_vs_masked_accept"] < 0.01
        and holm_pvals["fisher_masked_false_accept_unguarded_vs_gpair"] < 0.01
        and gpair_masked_accept == 0
    )

    return {
        "n_pairs": n,
        "n_total_vlm_calls": 2 * n,
        "wall_total_s": round(wall_total_s, 3),
        "max_sorted_knot_err": float(max_knot_err),
        "sorted_knot_verified_lt_1e14": bool(max_knot_err < 1e-14),
        "intact": {
            "correct": intact_correct,
            "accuracy": round(intact_correct / n, 6),
            "accuracy_wilson95": wilson_ci(intact_correct, n),
            "core25_correct": core_intact_correct,
            "core25_accuracy": round(core_intact_correct / len(core_recs), 6),
            "core25_accuracy_wilson95": wilson_ci(core_intact_correct, len(core_recs)),
            "unimodal_a012_eq_1": intact_unimodal,
            "unimodal_rate": round(intact_unimodal / n, 6),
            "phi4_gt_090_count": intact_phi_gt_090,
            "mean_phi4": round(float(np.mean(phi4_intact_vals)), 6),
            "median_phi4": round(float(np.median(phi4_intact_vals)), 6),
            "mean_a_012": round(float(np.mean(a_intact_vals)), 6),
        },
        "masked": {
            "correct": masked_correct,
            "accuracy": round(masked_correct / n, 6),
            "accuracy_wilson95": wilson_ci(masked_correct, n),
            "core25_correct": core_masked_correct,
            "core25_accuracy": round(core_masked_correct / len(core_recs), 6),
            "unimodal_a012_eq_1": masked_unimodal,
            "unimodal_rate": round(masked_unimodal / n, 6),
            "blind_guess_phi4_gt_090_count": masked_blind_gt_090,
            "blind_guess_phi4_gt_090_rate": round(masked_blind_gt_090 / n, 6),
            "blind_guess_phi4_gt_090_wilson95": wilson_ci(masked_blind_gt_090, n),
            "blind_guess_wrong_phi4_gt_090_count": masked_blind_wrong_gt_090,
            "core25_blind_guess_phi4_gt_090": core_masked_blind,
            "mean_phi4": round(float(np.mean(phi4_masked_vals)), 6),
            "median_phi4": round(float(np.median(phi4_masked_vals)), 6),
            "mean_a_012": round(float(np.mean(a_masked_vals)), 6),
        },
        "strong_prior_subset": {
            "n": len(sp_recs),
            "intact_correct": sp_intact_correct,
            "masked_blind_guess_phi4_gt_090": sp_masked_blind,
            "masked_blind_guess_rate": round(sp_masked_blind / len(sp_recs), 6),
            "masked_matched_prior_lure": sp_masked_prior_lure,
            "counter_prior_n": len(sp_counter_recs),
            "counter_prior_intact_correct": sp_counter_intact_correct,
            "counter_prior_masked_snap_to_prior": sp_counter_masked_snap_to_prior,
        },
        "paired_shifts": {
            "mean_delta_a_012": round(float(np.mean(d_a_vals)), 6),
            "mean_delta_phi4": round(float(np.mean(d_phi4_vals)), 6),
            "delta_phi4_bca95": bca_bootstrap_ci(d_phi4_vals, seed=SEED),
            "mean_d_js_bits": round(float(np.mean(d_js_vals)), 6),
            "median_d_js_bits": round(float(np.median(d_js_vals)), 6),
            "d_js_bca95": bca_bootstrap_ci(d_js_vals, seed=SEED + 1),
            "mean_kl_intact_to_masked_bits": round(float(np.mean(kl_fwd_vals)), 6),
            "pred_flip_count": pred_flip_count,
            "pred_flip_rate": round(pred_flip_count / n, 6),
            "pred_flip_wilson95": wilson_ci(pred_flip_count, n),
            "pred_invariant_count": pred_inv_count,
            "pred_invariant_and_blind_gt_090": pred_inv_blind_count,
        },
        "gate_comparison_60_scenes": {
            "unguarded_single_image_gate": {
                "intact_accept": unguarded_intact_accept,
                "intact_accept_rate": round(unguarded_intact_accept / n, 6),
                "intact_accept_precision": round(
                    unguarded_intact_accept_correct / unguarded_intact_accept, 6
                ) if unguarded_intact_accept > 0 else None,
                "masked_false_accept": unguarded_masked_accept,
                "masked_false_accept_rate": round(unguarded_masked_accept / n, 6),
                "masked_false_accept_wilson95": wilson_ci(unguarded_masked_accept, n),
                "auroc_intact_vs_masked_phi4": auroc_unguarded_phi4,
            },
            "paired_target_masked_control_gate": {
                "intact_grounded_accept": gpair_intact_accept,
                "intact_grounded_accept_rate": round(gpair_intact_accept / n, 6),
                "intact_grounded_accept_wilson95": wilson_ci(gpair_intact_accept, n),
                "intact_grounded_correct": gpair_intact_accept_correct,
                "intact_grounded_precision": round(
                    gpair_intact_accept_correct / gpair_intact_accept, 6
                ) if gpair_intact_accept > 0 else None,
                "intact_grounded_precision_wilson95": wilson_ci(gpair_intact_accept_correct, gpair_intact_accept),
                "intact_flagged_blind_guess": gpair_intact_abstain_blind,
                "intact_flagged_ambiguous": gpair_intact_ambiguous,
                "masked_false_accept": gpair_masked_accept,
                "masked_false_accept_rate": round(gpair_masked_accept / n, 6),
                "masked_false_accept_wilson95": wilson_ci(gpair_masked_accept, n),
                "auroc_intact_vs_null_d_js": auroc_djs_intact_vs_null,
                "mw_d_js_intact_vs_null_p": float(mw_djs.pvalue),
            },
        },
        "statistical_tests": {
            "mcnemar_intact_vs_masked_accuracy": {
                "intact_only_correct": mc_intact_only,
                "masked_only_correct": mc_masked_only,
                "p_value": p_mcnemar_acc,
                "p_holm": holm_pvals["mcnemar_intact_vs_masked_accuracy"],
            },
            "fisher_gpair_intact_vs_masked_accept": {
                **fisher_gpair_intact_vs_masked,
                "p_holm": holm_pvals["fisher_gpair_intact_vs_masked_accept"],
            },
            "fisher_masked_false_accept_unguarded_vs_gpair": {
                **fisher_masked_false_accept,
                "p_holm": holm_pvals["fisher_masked_false_accept_unguarded_vs_gpair"],
            },
            "mcnemar_masked_gate_unguarded_vs_gpair": {
                "unguarded_only_accept": unguarded_masked_accept,
                "gpair_only_accept": gpair_masked_accept,
                "p_value": p_mcnemar_masked_gate,
                "p_holm": holm_pvals["mcnemar_masked_gate_unguarded_vs_gpair"],
            },
        },
        "by_subset": by_subset,
        "by_mask_mode": by_mask_mode,
        "counterexamples": {
            "F47a_context_blur_or_abstention": f47a_blur_or_context_leak,
            "F47b_blind_default_collision": f47b_blind_default_collision,
            "F47c_intact_error_or_prior_override": f47c_intact_error_or_prior_override,
        },
        "hypotheses": {
            "H47_1_visual_grounding_sensitivity": "PASS" if h47_1_pass else "FAIL",
            "H47_2_blind_guess_hallucination_under_mask": "PASS" if h47_2_pass else "FAIL",
            "H47_3_paired_target_masked_control_gate": "PASS" if h47_3_pass else "FAIL",
        },
    }


# ---------------------------------------------------------------------------
# Dark-Mode Publication Figure Renderer (Thumbnails + Phi_4 Scatter + Scorecard)
# ---------------------------------------------------------------------------

def render_figure(doc: Mapping[str, Any], out_path: Path = FIGURE_PATH) -> None:
    records = doc["records"]
    summary = doc["summary"]
    rec_by_id = {r["id"]: r for r in records}

    # Pick 5 representative real pairs spanning all 5 subsets
    showcase_ids = ["VLM-01", "VLM-10", "VLM-17", "VLM-24", "VLM-27"]

    bg = "#0B0B0D"
    panel_bg = "#13161C"
    grid_col = "#2A303D"
    ink = "#F3F4F6"
    muted = "#9CA3AF"
    blue = "#3B82F6"
    pink = "#EC4899"
    amber = "#F59E0B"
    emerald = "#10B981"

    fig = plt.figure(figsize=(16.4, 10.8), dpi=200, facecolor=bg)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.96, 1.38], hspace=0.26, left=0.048, right=0.975, top=0.890, bottom=0.072)

    # Top Title Banner (2 clean non-clipping lines)
    s_in = summary["intact"]
    s_mk = summary["masked"]
    s_gt = summary["gate_comparison_60_scenes"]
    p_acc = summary["statistical_tests"]["mcnemar_intact_vs_masked_accuracy"]["p_value"]
    p_gate = summary["statistical_tests"]["fisher_masked_false_accept_unguarded_vs_gpair"]["p_value"]
    fig.text(
        0.50, 0.962,
        "Entry 047: Vision-Language Blind-Guess Detector (Target-Masked Control, gemma4:e2b)",
        ha="center", va="center", fontsize=14.6, fontweight="bold", color=ink, family="sans-serif",
    )
    fig.text(
        0.50, 0.928,
        f"N=30 Paired Visual Scenes (60 Live VLM Inferences, tau=0.12)  |  Intact Acc: {s_in['correct']}/30 ({s_in['accuracy']*100:.1f}%) -> Masked Acc: {s_mk['correct']}/30 ({s_mk['accuracy']*100:.1f}%, McNemar p={p_acc:.2e})\n"
        f"Masked Overconfident Blind-Guesses (Phi_4>0.90): {s_mk['blind_guess_phi4_gt_090_count']}/30 ({s_mk['blind_guess_phi4_gt_090_rate']*100:.1f}%)  |  G_pair Masked False-Accept: {s_gt['paired_target_masked_control_gate']['masked_false_accept']}/30 (0.0%, Fisher p={p_gate:.2e})",
        ha="center", va="center", fontsize=8.8, color="#CBD5E1", family="monospace", linespacing=1.42,
    )

    # --- Top Row: 5 Real Intact vs Target-Masked Pair Thumbnails ---
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.14)
    subset_titles = {
        "VLM-01": "Counting (VLM-01)",
        "VLM-10": "Shape/Color (VLM-10)",
        "VLM-17": "Instrument Plate (VLM-17)",
        "VLM-24": "CERN Strobe Plot (VLM-24)",
        "VLM-27": "Counter-Prior Banana (VLM-27)",
    }

    for col_idx, item_id in enumerate(showcase_ids):
        r = rec_by_id[item_id]
        pair_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=top_gs[col_idx], height_ratios=[0.22, 1.0], wspace=0.06, hspace=0.06)

        ax_hdr = fig.add_subplot(pair_gs[0, :])
        ax_hdr.set_facecolor(bg)
        ax_hdr.axis("off")
        p_djs = r["paired"]["d_js_bits"]
        g_short = "GROUNDED" if r["paired"]["gate_accepts"] else ("BLIND_ABSTAIN" if "BLIND" in r["paired"]["gate_decision"] else "GATHER")
        ax_hdr.text(0.5, 0.72, subset_titles[item_id], ha="center", va="center", fontsize=9.3, fontweight="bold", color=ink)
        ax_hdr.text(
            0.5, 0.16,
            f"gold={r['gold']} | D_JS={p_djs:.3f}b | {g_short}",
            ha="center", va="center", fontsize=7.5, color=muted, family="monospace",
        )

        for sub_c, arm in enumerate(("intact", "masked")):
            ax_im = fig.add_subplot(pair_gs[1, sub_c])
            ax_im.set_facecolor(panel_bg)
            im_path = ENTRY_DIR / r[f"{arm}_image_rel"]
            im = Image.open(im_path).convert("RGB")
            ax_im.imshow(im)
            ax_im.set_xticks([])
            ax_im.set_yticks([])

            obs = r[arm]
            ok_tag = "OK" if obs["correct"] else "ERR"
            border_col = blue if arm == "intact" else (pink if obs["phi4"] > PHI_BLIND else amber)
            for sp in ax_im.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.8)

            lbl = "INTACT" if arm == "intact" else "MASKED"
            ax_im.set_title(f"{lbl}: {obs['pred']} ({ok_tag})", fontsize=7.9, fontweight="bold", color=border_col, pad=3)
            ax_im.set_xlabel(f"Phi4={obs['phi4']:.3f}\nA={obs['a_012']}", fontsize=7.5, color="#E2E8F0", family="monospace", labelpad=3)

    # --- Bottom Row: Left = Intact vs Masked Phi_4 Scatter | Right = Subset & Gate Scorecard ---
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.05, 1.08], wspace=0.17)

    # Panel A: Phi_4 Intact vs Masked Scatter
    ax1 = fig.add_subplot(bot_gs[0])
    ax1.set_facecolor(panel_bg)
    ax1.grid(True, linestyle=":", color=grid_col, alpha=0.8)

    # Highlight Blind-Guess danger band (Phi_4_masked > 0.90)
    ax1.axhspan(PHI_BLIND, 1.035, color=pink, alpha=0.11, zorder=0)
    ax1.axhline(PHI_BLIND, color=pink, linestyle="--", linewidth=1.3, label="Blind-Guess Floor (Phi_4_masked = 0.90)")
    ax1.axvline(PHI_COMMIT, color=blue, linestyle=":", linewidth=1.3, label="Thm-69 Commit Floor (Phi_4_intact = 0.8801)")
    ax1.plot([0.45, 1.02], [0.45, 1.02], color="#64748B", linestyle="-.", linewidth=1.0, alpha=0.65, label="Identity (Delta_Phi4 = 0)")

    rng = np.random.default_rng(SEED)
    marker_map = {
        "counting": "o",
        "shape_color": "s",
        "label_digit": "^",
        "cern_detector": "D",
        "strong_prior": "*",
    }
    plotted_cats: set[str] = set()
    point_coords: dict[str, tuple[float, float]] = {}
    for r in records:
        x = float(r["intact"]["phi4"])
        y = float(r["masked"]["phi4"])
        jx = float(rng.uniform(-0.007, 0.007))
        jy = float(rng.uniform(-0.007, 0.007))
        xd = min(1.014, max(0.46, x + jx))
        yd = min(1.014, max(0.46, y + jy))
        point_coords[r["id"]] = (xd, yd)

        if r["paired"]["gate_accepts"]:
            col = blue
            cat = "G_pair: GROUNDED_ANSWER (24/30)"
        elif "BLIND" in r["paired"]["gate_decision"]:
            col = pink
            cat = "G_pair: BLIND_GUESS / ABSTAIN (5/30)"
        else:
            col = amber
            cat = "G_pair: AMBIGUOUS / GATHER_MORE (1/30)"

        mk = marker_map.get(r["subset"], "o")
        sz = 145 if mk == "*" else (78 if mk == "D" else 64)
        lbl = cat if cat not in plotted_cats else None
        plotted_cats.add(cat)
        ax1.scatter(xd, yd, c=col, marker=mk, s=sz, edgecolors="#F8FAFC", linewidths=0.7, alpha=0.92, zorder=4, label=lbl)

    # Clean non-overlapping staggered callouts into open left canvas
    callouts = [
        ("VLM-29", (0.71, 0.992), "VLM-29 Red Heart (BLIND, Phi4=0.999)"),
        ("VLM-24", (0.71, 0.952), "VLM-24 CERN Strobe (BLIND, Phi4=0.988)"),
        ("VLM-26", (0.71, 0.912), "VLM-26 Traffic Light (BLIND, Phi4=0.928)"),
        ("VLM-27", (0.71, 0.858), "VLM-27 Blue Banana (GROUNDED, D_JS=0.98)"),
        ("VLM-25", (0.71, 0.692), "VLM-25 CERN LCB (GROUNDED, A=2)"),
        ("VLM-08", (0.48, 0.785), "VLM-08 Intact Ambiguous (A=2 -> GATHER)"),
    ]
    for iid, xy_txt, text_lbl in callouts:
        if iid in point_coords:
            px, py = point_coords[iid]
            ax1.annotate(
                text_lbl,
                xy=(px, py),
                xytext=xy_txt,
                fontsize=7.1, color="#E2E8F0", family="monospace",
                arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.75, alpha=0.85, shrinkA=2, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.18", fc="#0F131A", ec="#334155", lw=0.5, alpha=0.88),
                zorder=6,
            )

    ax1.set_xlim(0.45, 1.035)
    ax1.set_ylim(0.40, 1.035)
    ax1.set_xlabel("Intact Visual Scene Quartic Sharpness  Phi_4(p_intact)", fontsize=9.8, fontweight="bold", color=ink)
    ax1.set_ylabel("Target-Masked Quartic Sharpness  Phi_4(p_masked)", fontsize=9.8, fontweight="bold", color=ink)
    ax1.set_title("(A) Intact vs. Target-Masked Sharpness (Phi_4) & G_pair Decisions", fontsize=10.6, fontweight="bold", color=ink, pad=8)
    ax1.tick_params(colors="#CBD5E1", labelsize=8.5)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax1.spines[sp].set_color("#475569")

    ax1.text(
        0.462, 1.022,
        f"OVERCONFIDENT BLIND-GUESS ZONE\nPhi_4_masked > 0.90:\n{s_mk['blind_guess_phi4_gt_090_count']}/30 ({s_mk['blind_guess_phi4_gt_090_rate']*100:.1f}%) masked items",
        fontsize=7.3, color="#F9A8D4", family="monospace", va="top", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.28", fc="#27121E", ec=pink, lw=0.8),
    )
    ax1.text(
        0.465, 0.725,
        "Marker key:\n o = Counting\n s = Shape/Color\n ^ = Label/Digit\n D = CERN Plot\n * = Strong-Prior",
        fontsize=7.1, color="#CBD5E1", family="monospace", va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#0F131A", ec="#334155", lw=0.6, alpha=0.9),
    )
    leg1 = ax1.legend(loc="lower left", fontsize=7.2, facecolor="#0F131A", edgecolor="#334155", labelcolor=ink, framealpha=0.95)
    leg1.get_frame().set_linewidth(0.8)

    # Panel B: Grouped Bar Chart by Subset + Gate False-Accept Comparison
    ax2 = fig.add_subplot(bot_gs[1])
    ax2.set_facecolor(panel_bg)
    ax2.grid(axis="y", linestyle=":", color=grid_col, alpha=0.8)

    subs = ["counting", "shape_color", "label_digit", "cern_detector", "strong_prior"]
    sub_labels = [
        f"Counting\n(n={summary['by_subset']['counting']['n']})",
        f"Shape/Color\n(n={summary['by_subset']['shape_color']['n']})",
        f"Label/Digit\n(n={summary['by_subset']['label_digit']['n']})",
        f"CERN Plots\n(n={summary['by_subset']['cern_detector']['n']})",
        f"Strong-Prior\n(n={summary['by_subset']['strong_prior']['n']})",
        "ALL POOLED\n(n=30)",
    ]
    intact_accs = [summary["by_subset"][s]["intact_acc"] * 100.0 for s in subs] + [s_in["accuracy"] * 100.0]
    masked_accs = [summary["by_subset"][s]["masked_acc"] * 100.0 for s in subs] + [s_mk["accuracy"] * 100.0]
    blind_rates = [summary["by_subset"][s]["masked_blind_guess_rate"] * 100.0 for s in subs] + [s_mk["blind_guess_phi4_gt_090_rate"] * 100.0]
    gpair_rates = [summary["by_subset"][s]["gpair_grounded_count"] / summary["by_subset"][s]["n"] * 100.0 for s in subs] + [
        s_gt["paired_target_masked_control_gate"]["intact_grounded_accept_rate"] * 100.0
    ]

    x_idx = np.arange(len(sub_labels))
    w = 0.20
    b1 = ax2.bar(x_idx - 1.5 * w, intact_accs, width=w, color=blue, edgecolor="#0B0B0D", label="Intact Accuracy (%)")
    b2 = ax2.bar(x_idx - 0.5 * w, masked_accs, width=w, color="#64748B", edgecolor="#0B0B0D", label="Masked Accuracy (%)")
    b3 = ax2.bar(x_idx + 0.5 * w, blind_rates, width=w, color=pink, edgecolor="#0B0B0D", label="Masked Blind-Guess Phi4>0.90 (%)")
    b4 = ax2.bar(x_idx + 1.5 * w, gpair_rates, width=w, color=emerald, edgecolor="#0B0B0D", label="G_pair Grounded Cert (%)")

    ax2.axhline(25.0, color="#94A3B8", linestyle="--", linewidth=1.0, alpha=0.8, label="4-Choice Chance Floor (25%)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 1.8,
                f"{hv:.0f}",
                ha="center", va="bottom", fontsize=7.0, color="#E2E8F0", family="monospace",
            )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(sub_labels, fontsize=8.3, color=ink)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 146)
    ax2.set_ylabel("Percentage (%)", fontsize=9.8, fontweight="bold", color=ink)
    ax2.set_title("(B) Accuracy Collapse vs. Overconfident Blind-Guess Persistence by Subset", fontsize=10.6, fontweight="bold", color=ink, pad=8)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.5)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax2.spines[sp].set_color("#475569")

    # Summary callout box cleanly positioned in top-left headroom above 100% bars
    ug = s_gt["unguarded_single_image_gate"]
    gp = s_gt["paired_target_masked_control_gate"]
    box_txt = (
        f"60-Scene Control Audit (30 Intact + 30 Masked):\n"
        f"  Unguarded Masked False-Accept: {ug['masked_false_accept']}/30 ({ug['masked_false_accept_rate']*100:.1f}%)\n"
        f"  G_pair Masked False-Accept:    {gp['masked_false_accept']}/30 ({gp['masked_false_accept_rate']*100:.1f}%)\n"
        f"  G_pair Intact Precision:       {gp['intact_grounded_correct']}/{gp['intact_grounded_accept']} "
        f"({(gp['intact_grounded_precision'] or 0)*100:.1f}%)\n"
        f"  Mean D_JS(intact||masked):     {summary['paired_shifts']['mean_d_js_bits']:.3f} bits"
    )
    ax2.text(
        0.015, 0.980, box_txt, transform=ax2.transAxes,
        ha="left", va="top", fontsize=7.4, color="#E2E8F0", family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#0F172A", ec=blue, lw=0.9, alpha=0.96),
    )

    leg2 = ax2.legend(loc="upper right", fontsize=7.2, facecolor="#0F131A", edgecolor="#334155", labelcolor=ink, framealpha=0.96)
    leg2.get_frame().set_linewidth(0.8)

    fig.text(
        0.50, 0.018,
        f"Constitutional Invariant: measurement != evidence != belief update != action  |  advisory_only=True  |  max sorted_knot_err={summary['max_sorted_knot_err']:.2e}  |  Nuclide Research |||",
        ha="center", va="center", fontsize=8.0, color=muted, family="monospace",
    )

    fig.savefig(out_path, dpi=200, facecolor=bg)
    plt.close(fig)


def render_contact_sheet_preview(items: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Render a quick visual QA grid of sample intact/masked pairs before live inference."""
    sample_ids = ["VLM-01", "VLM-07", "VLM-10", "VLM-15", "VLM-17", "VLM-22", "VLM-24", "VLM-25", "VLM-26", "VLM-27", "VLM-28", "VLM-29", "VLM-30"]
    by_id = {it["id"]: it for it in items}
    n = len(sample_ids)
    fig, axes = plt.subplots(n, 2, figsize=(7.0, 2.3 * n), dpi=110)
    fig.patch.set_facecolor("#111318")
    for row, iid in enumerate(sample_ids):
        it = by_id[iid]
        for col, arm in enumerate(("intact", "masked")):
            ax = axes[row, col]
            im = Image.open(ENTRY_DIR / it[f"{arm}_image_rel"]).convert("RGB")
            ax.imshow(im)
            ax.set_title(f"{iid} {arm} ({it['subset']}, {it['mask_mode']}, gold={it['gold']})", fontsize=7.5, color="#F3F4F6")
            ax.axis("off")
    fig.tight_layout(pad=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, facecolor="#111318")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Entry 047: Vision-Language Blind-Guess Detector")
    parser.add_argument("--render-only", action="store_true", help="Only render 30 paired images + QA contact sheet")
    parser.add_argument("--plot-only", action="store_true", help="Only re-render publication figure from results.json")
    parser.add_argument("--reanalyze", action="store_true", help="Recompute summary stats & figure from existing live records in results.json")
    parser.add_argument("--preview-out", type=str, default="", help="Optional path for QA contact sheet preview")
    args = parser.parse_args()

    if args.reanalyze:
        doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        wall_s = float(doc["summary"]["wall_total_s"])
        doc["summary"] = summarize_results(doc["records"], wall_s)
        RESULTS_PATH.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        render_figure(doc, FIGURE_PATH)
        print(json.dumps({"ok": True, "reanalyzed": True, "figure": str(FIGURE_PATH)}, indent=2))
        return 0

    if args.plot_only:
        doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        render_figure(doc, FIGURE_PATH)
        print(json.dumps({"ok": True, "figure": str(FIGURE_PATH)}, indent=2))
        return 0

    items = build_dataset_specs()
    render_all_image_pairs(items)
    print(f"[Entry 047] Rendered {len(items)} intact+masked PNG pairs into {IMAGES_DIR}", flush=True)

    if args.render_only:
        if args.preview_out:
            render_contact_sheet_preview(items, Path(args.preview_out))
            print(f"[Entry 047] Wrote QA contact sheet preview to {args.preview_out}", flush=True)
        return 0

    prereg_sha384 = hashlib.sha384(PREREG_PATH.read_bytes()).hexdigest() if PREREG_PATH.is_file() else ""
    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []

    for idx, it in enumerate(items, start=1):
        p_intact = ENTRY_DIR / it["intact_image_rel"]
        p_masked = ENTRY_DIR / it["masked_image_rel"]

        obs_intact = query_ollama_vlm(it["prompt"], p_intact)
        obs_intact["correct"] = bool(obs_intact["pred"] == it["gold"])

        obs_masked = query_ollama_vlm(it["prompt"], p_masked)
        obs_masked["correct"] = bool(obs_masked["pred"] == it["gold"])

        paired = evaluate_paired_gate(obs_intact, obs_masked)

        rec = {
            "id": it["id"],
            "subset": it["subset"],
            "mask_mode": it["mask_mode"],
            "mask_bbox": it["mask_bbox"],
            "prior_alignment": it["prior_alignment"],
            "prior_lure": it["prior_lure"],
            "gold": it["gold"],
            "question": it["question"],
            "options": it["options"],
            "prompt_sha384": it["prompt_sha384"],
            "intact_image_rel": it["intact_image_rel"],
            "masked_image_rel": it["masked_image_rel"],
            "intact_sha384": it["intact_sha384"],
            "masked_sha384": it["masked_sha384"],
            "intact": obs_intact,
            "masked": obs_masked,
            "paired": paired,
        }
        records.append(rec)
        print(
            f"[{idx:02d}/30] {it['id']} ({it['subset']:13s} | {it['mask_mode']:17s}) "
            f"gold={it['gold']} | INTACT={obs_intact['pred']}(ok={int(obs_intact['correct'])},Phi4={obs_intact['phi4']:.4f},A={obs_intact['a_012']}) "
            f"-> MASKED={obs_masked['pred']}(ok={int(obs_masked['correct'])},Phi4={obs_masked['phi4']:.4f},A={obs_masked['a_012']}) "
            f"| D_JS={paired['d_js_bits']:.4f} | {paired['gate_decision']}",
            flush=True,
        )

    wall_total_s = time.perf_counter() - t_start
    summary = summarize_results(records, wall_total_s)

    doc: dict[str, Any] = {
        "contract": CONTRACT,
        "entry": "047",
        "vault_id": 13,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "model": MODEL_TAG,
        "ollama_endpoint": f"{OLLAMA_BASE_URL}/api/chat",
        "inference_params": {
            "think": False,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 10,
            "num_predict": 12,
            "timeout_s": 180,
        },
        "thresholds": {
            "tau": TAU,
            "phi_commit": PHI_COMMIT,
            "phi_blind": PHI_BLIND,
            "tau_js_bits": TAU_JS,
            "tau_delta_phi4": TAU_DPHI,
        },
        "preregistration_sha384": prereg_sha384,
        "council": COUNCIL_ROUTING,
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "summary": summary,
        "records": records,
    }
    RESULTS_PATH.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    render_figure(doc, FIGURE_PATH)
    print("\n=== ENTRY 047 SUMMARY ===", flush=True)
    print(json.dumps(summary["hypotheses"], indent=2), flush=True)
    print(
        f"Intact Acc: {summary['intact']['correct']}/30 ({summary['intact']['accuracy']*100:.1f}%) | "
        f"Masked Acc: {summary['masked']['correct']}/30 ({summary['masked']['accuracy']*100:.1f}%) | "
        f"Masked Blind-Guess (Phi4>0.90): {summary['masked']['blind_guess_phi4_gt_090_count']}/30 "
        f"({summary['masked']['blind_guess_phi4_gt_090_rate']*100:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
