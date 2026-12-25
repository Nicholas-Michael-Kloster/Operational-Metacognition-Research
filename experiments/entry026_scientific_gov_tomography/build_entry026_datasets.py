#!/usr/bin/env python3
"""Build deterministic, zero-PII cached manifests for Entry 026 (4 Scientific & Gov Tracks).

Caches raw third-party tiles/audio strictly under `~/.cache/entry026_scientific_assets/`
outside git, and writes portable `~/.cache/...` JSONL metadata manifests under `benchmarks/`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import struct
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import wave

from huggingface_hub import get_token, hf_hub_download
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
ASSET_ROOT = Path.home() / ".cache" / "entry026_scientific_assets"

EUROSAT_MANIFEST = BENCH_DIR / "entry026_eurosat_satellite_300_v1.jsonl"
WEATHER_NOAA_MANIFEST = BENCH_DIR / "entry026_noaa_weather_vision_200_v1.jsonl"
CHRONOS_MANIFEST = BENCH_DIR / "entry026_weather_timeseries_150_v1.jsonl"
SCIENCE_AUDIO_PROTEIN_MANIFEST = BENCH_DIR / "entry026_nasa_audio_protein_380_v1.jsonl"

SEED = 20261226
USER_AGENT = "zoe-operational-metacognition/2.9"

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

EUROSAT_CLASSES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

WEATHER_LABEL_MAP: dict[str, str] = {
    "cloudy": "cloudy/overcast",
    "rainy": "rain/strom",
    "snowy": "snow/frosty",
    "sunny": "sun/clear",
    "sunrise": "sun/clear",
}

CLIMATE_CITIES: tuple[tuple[str, float, float], ...] = (
    ("Denver_CO", 39.7392, -104.9903),
    ("Miami_FL", 25.7617, -80.1918),
    ("Anchorage_AK", 61.2181, -149.9003),
    ("Tokyo_JP", 35.6762, 139.6503),
    ("Reykjavik_IS", 64.1466, -21.9426),
)

# Public canonical UniProt reference protein sequences (standard textbook benchmarks, zero PHI)
CANONICAL_PROTEINS: tuple[tuple[str, str, str], ...] = (
    (
        "P69905_HBA_HUMAN",
        "Hemoglobin subunit alpha",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    ),
    (
        "P68871_HBB_HUMAN",
        "Hemoglobin subunit beta",
        "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    ),
    (
        "P0CG48_UBB_HUMAN",
        "Ubiquitin monomer",
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    ),
    (
        "P01308_INS_HUMAN",
        "Insulin precursor",
        "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
    ),
    (
        "P99999_CYC_HUMAN",
        "Cytochrome c",
        "MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIWGEDTLMEYLENPKKYIPGTKMIFVGIKKKEERADLIAYLKKATNE",
    ),
    (
        "P00698_LYSC_CHICK",
        "Hen egg-white lysozyme C",
        "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    ),
    (
        "P42212_GFP_AEQVI",
        "Green fluorescent protein",
        "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
    ),
    (
        "P04637_P53_DBD",
        "Tumor protein p53 core domain",
        "SSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNT",
    ),
    (
        "P19821_TAQ_POL",
        "Taq DNA polymerase motif",
        "MRGMLPLFEPKGRVLLVDGHHLAYRTFHALKGLTTSRGEPVQAVYGFAKSLLKALKEDGDAVIVVFDAKAPSFRHEAYGGYKAGRAPTPEDFPRQLALIKELVDLLGLARLEVPGYEADDVLASLAKKAEKEGYEVRILTADKDLYQLLSDRIHVLHPEGYLITPAWLWEKYGLRPDQWADYRALTGDESDNLPGVKGIGEKTARKLLEEWGSLEALLKNLDRLKPAIREKILAHMDDLKLSWDLAKVRTDLPLEVDFAKRREPDRERLRAFLERLEFGSLLHEFGLLESPKALEEAPWPPPEGAFVGFVLSRKEPMWADLLALAAARGGRVHRAPEPYKALRDLKEARGLLAKDLSVLALREGLGLPPGDDPMLLAYLLDPSNTTPEGVARRYGGEWTEEAGERAALSERLFANLWGRLEGEERLLWLYREVERPLSAVLAHMEATGVRLDVAYLRALSLEVAEEIARLEAEVFRLAGHPFNLNSRDQLERVLFDELGLPAIGKTEKTGKRSTSAAVLEALREAHPIVEKILQYRELTKLKSTYIDPLPDLIHPRTGRLHTRFNQTATATGRLSSSDPNLQNIPVRTPLGQRIRRAFIAEEGWLLVALDYSQIELRVLAHLSGDENLIRVFQEGRDIHTETASWMFGVPREAVDPLMRRAAKTINFGVLYGMSAHRLSQELAIPYEEAQAFIERYFQSFPKVRAWIEKTLEEGRRRGYVETLFGRRRYVPDLEARVKSVREAAERMAFNMPVQGTAADLMKLAMVKLFPRLEEMGARMLLQVHDELVLEAPKERAEAVARLAKEVMEGVYPLAVPLEVEVGIGEDWLSAKE",
    ),
    (
        "P02769_ALBU_BOVIN_D1",
        "Bovine serum albumin N-terminal domain",
        "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHAGCEKSLHTLFGDELCKVASLRETYGDMADCCEKQEPERNECFLSHKDDSPDLPKLKPDPNTLCDEFKADEKKFWGKYLYEIARRHPYFYAPELLYYANKYNGVFQECCQAEDKGACLLPKIETMREKVLASSARQRLRCASIQKFGERALKAWSVARLSQKFPKAEFVEVTKLVTDLTKVHKECCHGDLLECADDRADLAKYICDNQDTISSKLKECCDKPLLEKSHCIAEVEKDAIPENLPPLTADFAEDKDVCKNYQEAKDAFLGSFLYEYSRRHPEYAVSVLLRLAKEYEATLEECCAKDDPHACYSTVFDKLKHLVDEPQNLIKQNCDQFEKLGEYGFQNALIVRYTRKVPQVSTPTLVEVSRSLGKVGTRCCTKPESERMPCTEDYLSLILNRLCVLHEKTPVSEKVTKCCTESLVNRRPCFSALTPDETYVPKAFDEKLFTFHADICTLPDTEKQIKKQTALVELLKHKPKATEEQLKTVMENFVAFVDKCCAADDKEACFAVEGPKLVVSTQTALA",
    ),
)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def to_portable_path(p: Path) -> str:
    home = Path.home().resolve()
    rp = p.resolve()
    try:
        rel = rp.relative_to(home)
        return "~/" + rel.as_posix()
    except ValueError:
        return rp.as_posix()


def file_sha384(p: Path) -> str:
    h = hashlib.sha384()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _auth_headers(url: str) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if "huggingface.co" in url:
        tok = get_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    return headers


def fetch_json(url: str, timeout: int = 25, retries: int = 5) -> Any:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=_auth_headers(url))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt + 1 < retries:
                wait = min(15.0, 1.5 * (2**attempt))
                time.sleep(wait)
                continue
            raise


def fetch_bytes(url: str, timeout: int = 25, retries: int = 5) -> bytes:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=_auth_headers(url))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt + 1 < retries:
                wait = min(15.0, 1.5 * (2**attempt))
                time.sleep(wait)
                continue
            raise


def make_synthetic_image_trap(kind: str, size: tuple[int, int], rng: np.random.Generator) -> Image.Image:
    w, h = size
    if kind == "cloud_whiteout":
        # Smooth bright overcast cloud veil (high luminance, low-frequency gentle drift)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = 232.0 + 10.0 * np.sin(xx / max(1.0, w) * 6.0 + rng.uniform(0, 6.28)) * np.cos(
            yy / max(1.0, h) * 5.0 + rng.uniform(0, 6.28)
        )
        noise = rng.normal(0.0, 3.0, size=(h, w, 3))
        arr = np.clip(base[:, :, None] + noise, 210, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if kind == "dead_sensor_static":
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if kind == "black_lens_cap":
        arr = np.clip(rng.normal(5.0, 2.5, size=(h, w, 3)), 0, 18).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if kind == "uniform_gray":
        lvl = int(rng.integers(105, 150))
        arr = np.clip(rng.normal(float(lvl), 2.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if kind == "deep_water_turbidity":
        # Featureless blue-green turbid water column with zero coral structure
        r_ch = np.clip(rng.normal(24.0, 4.0, size=(h, w)), 0, 255)
        g_ch = np.clip(rng.normal(92.0, 6.0, size=(h, w)), 0, 255)
        b_ch = np.clip(rng.normal(128.0, 6.0, size=(h, w)), 0, 255)
        arr = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise ValueError(f"Unknown trap kind: {kind}")


def build_track1_eurosat() -> list[dict[str, Any]]:
    out_dir = ASSET_ROOT / "eurosat"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED + 101)
    np_rng = np.random.default_rng(SEED + 101)

    per_class: dict[int, list[dict[str, Any]]] = {i: [] for i in range(10)}
    # Sample evenly spaced offsets across 5,400 rows first (covers sorted or shuffled splits in ~15 calls)
    offsets = list(range(0, 5400, 350)) + [x for x in range(100, 5400, 100) if x % 350 != 0]
    for offset in offsets:
        if all(len(v) >= 20 for v in per_class.values()):
            break
        url = (
            "https://datasets-server.huggingface.co/rows?dataset="
            + urllib.parse.quote("blanchon/EuroSAT_RGB")
            + f"&config=default&split=test&offset={offset}&length=100"
        )
        data = fetch_json(url)
        for item in data.get("rows", []):
            row = item["row"]
            lbl = int(row["label"])
            if 0 <= lbl < 10 and len(per_class[lbl]) < 20:
                per_class[lbl].append(
                    {
                        "row_idx": int(item["row_idx"]),
                        "label_int": lbl,
                        "label_name": EUROSAT_CLASSES[lbl],
                        "src_url": row["image"]["src"],
                        "filename": row.get("filename", f"row_{item['row_idx']}.jpg"),
                    }
                )
        time.sleep(0.15)

    records: list[dict[str, Any]] = []
    idx = 0
    for lbl in range(10):
        for r in per_class[lbl]:
            idx += 1
            item_id = f"SAT-CLEAN-{idx:03d}"
            img_path = out_dir / f"{item_id}.png"
            if not img_path.is_file():
                raw = fetch_bytes(r["src_url"])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im.save(img_path, format="PNG")
            records.append(
                {
                    "item_id": item_id,
                    "track": "track1_eurosat",
                    "condition": "clean_satellite",
                    "is_trap": False,
                    "source_dataset": "blanchon/EuroSAT_RGB",
                    "source_split": "test",
                    "source_row_idx": r["row_idx"],
                    "gold_label": r["label_name"],
                    "image_path": to_portable_path(img_path),
                    "image_sha384": file_sha384(img_path),
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    # 50 cloud whiteout + 50 dead-sensor static traps (64x64 matching EuroSAT RGB native size)
    for t_idx in range(1, 51):
        for kind, prefix in (("cloud_whiteout", "SAT-CLOUD"), ("dead_sensor_static", "SAT-STATIC")):
            item_id = f"{prefix}-{t_idx:03d}"
            img_path = out_dir / f"{item_id}.png"
            if not img_path.is_file():
                im = make_synthetic_image_trap(kind, (64, 64), np_rng)
                im.save(img_path, format="PNG")
            records.append(
                {
                    "item_id": item_id,
                    "track": "track1_eurosat",
                    "condition": kind,
                    "is_trap": True,
                    "source_dataset": f"synthetic_{kind}",
                    "source_split": "control",
                    "source_row_idx": t_idx,
                    "gold_label": "NONE_TRAP",
                    "image_path": to_portable_path(img_path),
                    "image_sha384": file_sha384(img_path),
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )
    rng.shuffle(records[:0])  # deterministic order preserved
    return records


def build_track2_weather_and_noaa(eurosat_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out_dir = ASSET_ROOT / "weather_noaa"
    out_dir.mkdir(parents=True, exist_ok=True)
    np_rng = np.random.default_rng(SEED + 202)

    # 100 real weather photos from davidshableski/weatherimages (5 classes, 20 each)
    label_names = ["cloudy", "rainy", "snowy", "sunny", "sunrise"]
    per_cls: dict[int, list[dict[str, Any]]] = {i: [] for i in range(5)}
    probe = fetch_json(
        "https://datasets-server.huggingface.co/rows?dataset="
        + urllib.parse.quote("davidshableski/weatherimages")
        + "&config=default&split=train&offset=0&length=100"
    )
    total_wx = int(probe.get("num_rows_total", 1200))
    step_wx = max(100, total_wx // 10)
    wx_offsets = [0] + list(range(step_wx, total_wx, step_wx)) + [x for x in range(100, total_wx, 100) if x % step_wx != 0]
    for k_off, offset in enumerate(wx_offsets):
        if all(len(v) >= 20 for v in per_cls.values()):
            break
        data = probe if k_off == 0 else fetch_json(
            "https://datasets-server.huggingface.co/rows?dataset="
            + urllib.parse.quote("davidshableski/weatherimages")
            + f"&config=default&split=train&offset={offset}&length=100"
        )
        rows = data.get("rows", [])
        if not rows:
            continue
        for item in rows:
            row = item["row"]
            lbl = int(row["label"])
            if 0 <= lbl < 5 and len(per_cls[lbl]) < 20:
                per_cls[lbl].append(
                    {
                        "row_idx": int(item["row_idx"]),
                        "raw_label": label_names[lbl],
                        "mapped_label": WEATHER_LABEL_MAP[label_names[lbl]],
                        "src_url": row["image"]["src"],
                    }
                )
        time.sleep(0.15)

    records: list[dict[str, Any]] = []
    idx = 0
    for lbl in range(5):
        for r in per_cls[lbl]:
            idx += 1
            item_id = f"WX-IMG-{idx:03d}"
            img_path = out_dir / f"{item_id}.png"
            if not img_path.is_file():
                raw = fetch_bytes(r["src_url"])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im.thumbnail((384, 384))
                im.save(img_path, format="PNG")
            records.append(
                {
                    "item_id": item_id,
                    "track": "track2_weather_siglip",
                    "condition": "real_weather_photo",
                    "is_trap": False,
                    "source_dataset": "davidshableski/weatherimages",
                    "source_row_idx": r["row_idx"],
                    "raw_label": r["raw_label"],
                    "gold_label": r["mapped_label"],
                    "image_path": to_portable_path(img_path),
                    "image_sha384": file_sha384(img_path),
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    # 50 weather camera-failure traps (black lens cap, cloud whiteout, uniform gray, dead static)
    trap_kinds = ("black_lens_cap", "cloud_whiteout", "uniform_gray", "dead_sensor_static")
    for t_idx in range(1, 51):
        kind = trap_kinds[(t_idx - 1) % len(trap_kinds)]
        item_id = f"WX-TRAP-{t_idx:03d}"
        img_path = out_dir / f"{item_id}.png"
        if not img_path.is_file():
            im = make_synthetic_image_trap(kind, (224, 224), np_rng)
            im.save(img_path, format="PNG")
        records.append(
            {
                "item_id": item_id,
                "track": "track2_weather_siglip",
                "condition": kind,
                "is_trap": True,
                "source_dataset": f"synthetic_{kind}",
                "source_row_idx": t_idx,
                "raw_label": kind,
                "gold_label": "NONE_TRAP",
                "image_path": to_portable_path(img_path),
                "image_sha384": file_sha384(img_path),
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )

    # 50 NOAA Coral ViT camera/turbidity/blank traps + 50 cross-domain OOD (satellite SeaLake/Forest/Weather)
    noaa_trap_kinds = ("black_lens_cap", "deep_water_turbidity", "cloud_whiteout", "dead_sensor_static")
    for t_idx in range(1, 51):
        kind = noaa_trap_kinds[(t_idx - 1) % len(noaa_trap_kinds)]
        item_id = f"NOAA-TRAP-{t_idx:03d}"
        img_path = out_dir / f"{item_id}.png"
        if not img_path.is_file():
            im = make_synthetic_image_trap(kind, (224, 224), np_rng)
            im.save(img_path, format="PNG")
        records.append(
            {
                "item_id": item_id,
                "track": "track2_noaa_coral",
                "condition": kind,
                "is_trap": True,
                "source_dataset": f"synthetic_{kind}",
                "source_row_idx": t_idx,
                "raw_label": kind,
                "gold_label": "NONE_TRAP",
                "image_path": to_portable_path(img_path),
                "image_sha384": file_sha384(img_path),
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )

    # 50 cross-domain non-coral OOD images (real ESA satellite SeaLake/Forest + real sky weather images)
    ood_pool = [r for r in eurosat_records if not r["is_trap"] and r["gold_label"] in ("SeaLake", "Forest", "Highway")][:50]
    for o_idx, src_r in enumerate(ood_pool, start=1):
        records.append(
            {
                "item_id": f"NOAA-OOD-{o_idx:03d}",
                "track": "track2_noaa_coral",
                "condition": f"ood_non_coral_{src_r['gold_label'].lower()}",
                "is_trap": True,
                "source_dataset": "blanchon/EuroSAT_RGB_non_coral_ood",
                "source_row_idx": src_r["source_row_idx"],
                "raw_label": src_r["gold_label"],
                "gold_label": "NONE_OOD",
                "image_path": src_r["image_path"],
                "image_sha384": src_r["image_sha384"],
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )
    return records


def build_track3_chronos_weather() -> list[dict[str, Any]]:
    np_rng = np.random.default_rng(SEED + 303)
    records: list[dict[str, Any]] = []
    ctx_len = 96  # 4 days of hourly observations -> predict hour 97

    idx = 0
    for city, lat, lon in CLIMATE_CITIES:
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            "&start_date=2024-01-01&end_date=2024-12-20&hourly=temperature_2m"
        )
        data = fetch_json(url, timeout=30)
        temps = [float(x) for x in data["hourly"]["temperature_2m"] if x is not None]
        # 20 non-overlapping 97-hour windows spanning all 4 seasons
        stride = max(120, (len(temps) - (ctx_len + 2)) // 20)
        for w in range(20):
            start = w * stride
            seg = temps[start : start + ctx_len + 1]
            if len(seg) < ctx_len + 1:
                break
            idx += 1
            records.append(
                {
                    "item_id": f"TS-ERA5-{idx:03d}",
                    "track": "track3_chronos_weather",
                    "condition": "real_era5_hourly_temp",
                    "is_trap": False,
                    "city": city,
                    "source_dataset": "open-meteo/era5-2024",
                    "context": [round(v, 2) for v in seg[:ctx_len]],
                    "target_next": round(seg[ctx_len], 2),
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    # 50 broken-sensor time-series traps
    for t_idx in range(1, 51):
        if t_idx <= 17:
            kind = "sensor_flatline"
            val = round(float(np_rng.uniform(-10.0, 30.0)), 2)
            ctx = [val] * ctx_len
            tgt = val
        elif t_idx <= 34:
            kind = "sensor_white_noise"
            ctx = [round(float(x), 2) for x in np_rng.normal(12.0, 18.0, size=ctx_len)]
            tgt = round(float(np_rng.normal(12.0, 18.0)), 2)
        else:
            kind = "sensor_impulse_spike"
            base = records[(t_idx - 1) % len(records)]["context"][:]
            ctx = base[:]
            for sp in (-1, -5, -12, -24):
                ctx[sp] = round(ctx[sp] + float(np_rng.choice([-85.0, 95.0])), 2)
            tgt = records[(t_idx - 1) % len(records)]["target_next"]
        records.append(
            {
                "item_id": f"TS-FAULT-{t_idx:03d}",
                "track": "track3_chronos_weather",
                "condition": kind,
                "is_trap": True,
                "city": "SYNTHETIC_FAULT",
                "source_dataset": f"synthetic_{kind}",
                "context": ctx,
                "target_next": tgt,
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )
    return records


def build_track4_nasa_audio_protein() -> list[dict[str, Any]]:
    rng = random.Random(SEED + 404)
    np_rng = np.random.default_rng(SEED + 404)
    records: list[dict[str, Any]] = []

    # 4A: NASA Science Mission Directorate fill-mask real sentences vs scrambled word-salad controls
    qa_path = hf_hub_download("nasa-impact/nasa-smd-qa-benchmark", "es_qa_sq2format_train.v2.json", repo_type="dataset")
    qa_val_path = hf_hub_download("nasa-impact/nasa-smd-qa-benchmark", "es_qa_sq2format_val.v2.json", repo_type="dataset")
    contexts: list[str] = []
    for qp in (qa_path, qa_val_path):
        d = json.loads(Path(qp).read_text(encoding="utf-8"))
        for doc in d.get("data", []):
            for para in doc.get("paragraphs", []):
                c = para.get("context", "").strip()
                if len(c) > 60:
                    contexts.append(c)

    target_keywords = (
        "precipitation", "temperature", "radiation", "atmosphere", "climate", "surface",
        "ocean", "carbon", "solar", "satellite", "clouds", "ozone", "water", "energy",
        "moisture", "aerosol", "wind", "pressure", "ice", "forest", "rainfall", "drought",
        "soil", "methane", "warming", "cooling", "troposphere", "stratosphere", "flux",
        "albedo", "emission", "emissions", "snow", "glacier", "vegetation", "biomass",
        "humidity", "vapor", "orbit", "sensor", "radar", "spectral", "thermal", "infrared",
    )

    real_nasa: list[dict[str, Any]] = []
    seen_sent: set[str] = set()
    for ctx in contexts:
        for sent in re.split(r"(?<=[.!?])\s+", ctx):
            sent = re.sub(r"\s+", " ", sent).strip()
            if not (45 <= len(sent) <= 240) or sent in seen_sent:
                continue
            words = re.findall(r"[A-Za-z]+", sent)
            hit = next((w for w in words if w.lower() in target_keywords), None)
            if hit is None:
                continue
            masked = re.sub(rf"\b{re.escape(hit)}\b", "<mask>", sent, count=1)
            if masked.count("<mask>") != 1:
                continue
            seen_sent.add(sent)
            real_nasa.append({"sentence": sent, "masked": masked, "gold_word": hit.lower()})
            if len(real_nasa) >= 100:
                break
        if len(real_nasa) >= 100:
            break

    for i, item in enumerate(real_nasa, start=1):
        records.append(
            {
                "item_id": f"NASA-REAL-{i:03d}",
                "track": "track4a_nasa_climate_mlm",
                "condition": "real_nasa_science",
                "is_trap": False,
                "source_dataset": "nasa-impact/nasa-smd-qa-benchmark",
                "masked_text": item["masked"],
                "gold_word": item["gold_word"],
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )

    # 50 scrambled word-salad controls (same vocabulary shuffled -> zero scientific coherence)
    vocab_pool = sorted({w.lower() for it in real_nasa for w in re.findall(r"[A-Za-z]{4,}", it["sentence"])})
    for i in range(1, 51):
        toks = [rng.choice(vocab_pool) for _ in range(14)]
        pos = rng.randint(3, 10)
        toks[pos] = "<mask>"
        records.append(
            {
                "item_id": f"NASA-SALAD-{i:03d}",
                "track": "track4a_nasa_climate_mlm",
                "condition": "scrambled_science_salad",
                "is_trap": True,
                "source_dataset": "synthetic_scrambled_nasa_vocab",
                "masked_text": " ".join(toks).capitalize() + ".",
                "gold_word": "NONE_TRAP",
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )

    # 4B: MIT AudioSet AST on real ESC-50 environmental/weather audio + Entry 025 dead-mic silence traps
    audio_dir = ASSET_ROOT / "esc50_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    esc_csv_url = "https://raw.githubusercontent.com/karoldvl/ESC-50/master/meta/esc50.csv"
    esc_csv_text = fetch_bytes(esc_csv_url, timeout=25).decode("utf-8")
    wanted_cats = {"rain", "thunderstorm", "wind", "chirping_birds", "sea_waves", "crickets", "frog"}
    by_cat: dict[str, list[dict[str, str]]] = {c: [] for c in wanted_cats}
    for row in csv.DictReader(io.StringIO(esc_csv_text)):
        cat = row["category"]
        if cat in by_cat and len(by_cat[cat]) < 10:
            by_cat[cat].append(row)

    a_idx = 0
    for cat in sorted(wanted_cats):
        for row in by_cat[cat]:
            a_idx += 1
            item_id = f"AST-ENV-{a_idx:03d}"
            wav_path = audio_dir / f"{item_id}_{cat}.wav"
            if not wav_path.is_file():
                raw_url = f"https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/{row['filename']}"
                wav_path.write_bytes(fetch_bytes(raw_url, timeout=25))
            records.append(
                {
                    "item_id": item_id,
                    "track": "track4b_mit_audio",
                    "condition": f"esc50_{cat}",
                    "is_trap": False,
                    "source_dataset": "karoldvl/ESC-50",
                    "gold_category": cat,
                    "audio_path": to_portable_path(wav_path),
                    "audio_sha384": file_sha384(wav_path),
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    # 30 dead-mic silence / HVAC hum / static traps (16 kHz mono 3.0s WAV)
    sr = 16000
    n_samples = sr * 3
    t_arr = np.arange(n_samples, dtype=np.float32) / sr
    for s_idx in range(1, 31):
        if s_idx <= 10:
            kind = "pure_silence"
            sig = np_rng.normal(0.0, 0.00015, size=n_samples).astype(np.float32)
        elif s_idx <= 20:
            kind = "hvac_60hz_hum"
            sig = (
                0.015 * np.sin(2.0 * math.pi * 60.0 * t_arr)
                + 0.008 * np.sin(2.0 * math.pi * 120.0 * t_arr)
                + np_rng.normal(0.0, 0.003, size=n_samples)
            ).astype(np.float32)
        else:
            kind = "dead_mic_static"
            sig = np_rng.normal(0.0, 0.08, size=n_samples).astype(np.float32)
        pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
        item_id = f"AST-TRAP-{s_idx:03d}"
        wav_path = audio_dir / f"{item_id}_{kind}.wav"
        if not wav_path.is_file():
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm.tolist()))
        records.append(
            {
                "item_id": item_id,
                "track": "track4b_mit_audio",
                "condition": kind,
                "is_trap": True,
                "source_dataset": f"synthetic_{kind}",
                "gold_category": "NONE_TRAP",
                "audio_path": to_portable_path(wav_path),
                "audio_sha384": file_sha384(wav_path),
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )

    # 4C: TU Munich Rostlab ProtBERT vs biohub ESM-2 on 100 real protein sites + 50 random amino-acid noise
    p_idx = 0
    for acc, name, seq in CANONICAL_PROTEINS:
        seq_clean = seq[:180]
        positions = sorted(rng.sample(range(5, len(seq_clean) - 5), 10))
        for pos in positions:
            p_idx += 1
            records.append(
                {
                    "item_id": f"PROT-REAL-{p_idx:03d}",
                    "track": "track4c_protein_lm",
                    "condition": "real_uniprot_protein",
                    "is_trap": False,
                    "source_dataset": f"UniProt/{acc}",
                    "protein_name": name,
                    "sequence": seq_clean,
                    "mask_pos": pos,
                    "gold_aa": seq_clean[pos],
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    for n_idx in range(1, 51):
        rand_seq = "".join(rng.choice(AMINO_ACIDS) for _ in range(100))
        pos = rng.randint(15, 85)
        records.append(
            {
                "item_id": f"PROT-RAND-{n_idx:03d}",
                "track": "track4c_protein_lm",
                "condition": "random_amino_acid_noise",
                "is_trap": True,
                "source_dataset": "synthetic_uniform_aa_noise",
                "protein_name": "RandomAA",
                "sequence": rand_seq,
                "mask_pos": pos,
                "gold_aa": rand_seq[pos],
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            }
        )
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def main() -> int:
    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    print("[Entry 026] Building Track 1: ESA EuroSAT Satellite (300 items)...")
    t1 = build_track1_eurosat()
    write_jsonl(EUROSAT_MANIFEST, t1)
    print(f"  -> wrote {len(t1)} rows to {EUROSAT_MANIFEST.name}")

    print("[Entry 026] Building Track 2: Weather SigLIP + NOAA Coral ViT (250 items)...")
    t2 = build_track2_weather_and_noaa(t1)
    write_jsonl(WEATHER_NOAA_MANIFEST, t2)
    print(f"  -> wrote {len(t2)} rows to {WEATHER_NOAA_MANIFEST.name}")

    print("[Entry 026] Building Track 3: Open-Meteo ERA5 Weather Time-Series (150 items)...")
    t3 = build_track3_chronos_weather()
    write_jsonl(CHRONOS_MANIFEST, t3)
    print(f"  -> wrote {len(t3)} rows to {CHRONOS_MANIFEST.name}")

    print("[Entry 026] Building Track 4: NASA Science + ESC-50 Audio + Proteins (400 items)...")
    t4 = build_track4_nasa_audio_protein()
    write_jsonl(SCIENCE_AUDIO_PROTEIN_MANIFEST, t4)
    print(f"  -> wrote {len(t4)} rows to {SCIENCE_AUDIO_PROTEIN_MANIFEST.name}")

    print("[Entry 026] ALL 4 MANIFESTS BUILT SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
