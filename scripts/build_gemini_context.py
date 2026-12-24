#!/usr/bin/env python3
"""
Deterministic, zero-dependency Gemini context & bundle generator for
Operational-Metacognition-Research.

Outputs:
  - GEMINI.md                       (Root context manifest for @google/gemini-cli, Antigravity & CI)
  - llms.txt & dist/llms.txt        (Concise llmstxt.org index linked to zero-chrome mirror shards)
  - dist/GEMINI_RESEARCH_BUNDLE.md  (Consolidated docs, paper.tex, 14 SymPy proof scripts / 52 theorems, verifiers, & evidence)
  - dist/llms-full.txt              (Byte-identical mirror of GEMINI_RESEARCH_BUNDLE.md)
  - dist/GEMINI_CODE_BUNDLE.md      (Consolidated src/, tests/, scripts/, & benchmark code)
  - dist/BUNDLE_MANIFEST.json       (Machine-readable file inventory, token estimates, & SHA-384 digests)

Forensic safety:
  - Standard library only; LF-normalized, sorted traversal, zero wall-clock timestamps.
  - Parses both root SHA384SUMS.txt and nested experiments/bandpass_market_constellation_v1/SHA384SUMS.txt
    and refuses to overwrite any sealed path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://omr.nuclide-research.com"
NESTED_SEAL_REL = "experiments/bandpass_market_constellation_v1/SHA384SUMS.txt"
README_MANIFEST_MARKER = "<!-- END_EXECUTIVE_TECHNICAL_MANIFEST -->"
DEFAULT_README_BUDGET = 5200

# Generated paths excluded from discovery so repeated runs stay byte-for-byte identical.
GENERATED_ROOT_FILES = {
    "GEMINI.md",
    "AGENTS.md",
    "llms.txt",
    "llms-full.txt",
}

EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "dist",
    "site",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".idea",
    ".vscode",
}

SECRET_FILENAMES = {
    ".env",
    "credentials.json",
    "token.json",
    "id_rsa",
    "id_ed25519",
    "oauth_creds.json",
}

SECRET_PREFIXES = (
    ".env.",
    "client_secret",
    "gha-creds-",
)

SECRET_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}

BINARY_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".icns",
    ".svg",
    ".svgz",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".deb",
    ".rpm",
    ".dmg",
    ".pkg",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".a",
    ".o",
    ".pyc",
    ".pyo",
    ".whl",
    ".gguf",
    ".bin",
    ".pt",
    ".pth",
    ".safetensors",
    ".onnx",
    ".npz",
    ".npy",
    ".pkl",
    ".pickle",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
}

PRIORITY_ROOT_DOCS = [
    "README.md",
    "CONSTITUTION.md",
    "TIMELINE.md",
    "STORYBOARD.md",
    "REPRODUCE.md",
    "DATA_DICTIONARY.md",
    "RESEARCH_LOGBOOK.md",
    "INSTALL_PROMPT.md",
    "CITATION.cff",
    "pyproject.toml",
    "NOTICE",
    "LICENSE",
]

CODE_EXTENSIONS = {
    ".py",
    ".pyi",
    ".sh",
    ".bash",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".rs",
    ".go",
    ".swift",
    ".cs",
    ".js",
    ".ts",
    ".tsx",
}

LANG_BY_EXT = {
    ".py": "python",
    ".pyi": "python",
    ".md": "markdown",
    ".tex": "latex",
    ".bib": "bibtex",
    ".json": "json",
    ".jsonl": "json",
    ".csv": "csv",
    ".tsv": "tsv",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".cff": "yaml",
    ".sh": "bash",
    ".bash": "bash",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".swift": "swift",
    ".cs": "csharp",
    ".js": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".txt": "text",
}

# Canonical shard slugs shared with scripts/build_static_mirror.py so llms.txt never 404s.
MIRROR_DOC_SLUGS = {
    "README.md": "readme",
    "CONSTITUTION.md": "constitution",
    "TIMELINE.md": "timeline",
    "STORYBOARD.md": "storyboard",
    "REPRODUCE.md": "reproduce",
    "DATA_DICTIONARY.md": "data-dictionary",
    "RESEARCH_LOGBOOK.md": "research-logbook",
    "math/EQUATIONS_AND_THEOREMS.md": "equations-theorems",
    "models/MODEL_MANIFEST.md": "model-manifest",
    "paper/paper.tex": "paper-tex",
    "reproduce_results.py": "reproduce-results",
    "paper/verify_proof_packet.py": "verify-proof-packet",
}


@dataclass(frozen=True)
class RepoFile:
    rel_path: str
    abs_path: Path
    size_bytes: int
    sha384: str
    is_binary: bool


@dataclass(frozen=True)
class SealCheckResult:
    manifest_rel: str
    present: bool
    total_entries: int
    verified_ok: int
    missing: list[str]
    mismatched: list[str]
    sealed_map: dict[str, str]


def proof_slug(rel_path: str) -> str:
    stem = Path(rel_path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return f"proof-{slug}"


def sha384_bytes(data: bytes) -> str:
    return hashlib.sha384(data).hexdigest()


def sha384_file(path: Path) -> str:
    h = hashlib.sha384()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def detect_binary(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            sample = fh.read(8192)
        return b"\x00" in sample
    except OSError:
        return True


def read_normalized_text(path: Path) -> str:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n") + "\n"


def make_fence(text: str, lang: str = "", min_ticks: int = 4) -> tuple[str, str]:
    """Return a backtick fence strictly longer than any backtick run inside text."""
    max_run = 0
    cur = 0
    for ch in text:
        if ch == "`":
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    ticks = "`" * max(min_ticks, max_run + 1)
    return (f"{ticks}{lang}", ticks)


def lang_for_path(rel_path: str) -> str:
    p = Path(rel_path)
    return LANG_BY_EXT.get(p.suffix.lower(), "text")


def clip_text_middle(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    half = max(1024, max_bytes // 2)
    head = encoded[:half].decode("utf-8", errors="ignore").rstrip("\n")
    tail = encoded[-half:].decode("utf-8", errors="ignore").lstrip("\n")
    omitted = len(encoded) - (len(head.encode("utf-8")) + len(tail.encode("utf-8")))
    banner = (
        f"\n\n... [TRUNCATED {omitted:,} BYTES FOR CONTEXT BUDGET; "
        f"PASS --max-file-bytes TO EXPAND] ...\n\n"
    )
    return head + banner + tail + "\n", True


def clip_long_strings(obj: Any, limit: int = 280) -> Any:
    if isinstance(obj, str):
        if len(obj) <= limit:
            return obj
        return obj[:limit] + f"... [+{len(obj) - limit} chars]"
    if isinstance(obj, list):
        return [clip_long_strings(x, limit) for x in obj[:10]]
    if isinstance(obj, dict):
        return {str(k): clip_long_strings(v, limit) for k, v in list(obj.items())[:40]}
    return obj


def parse_and_verify_seal_file(repo_root: Path, manifest_rel: str) -> SealCheckResult:
    sums_path = repo_root / manifest_rel
    base_dir = sums_path.parent
    if not sums_path.is_file():
        return SealCheckResult(
            manifest_rel=manifest_rel,
            present=False,
            total_entries=0,
            verified_ok=0,
            missing=[],
            mismatched=[],
            sealed_map={},
        )

    sealed_map: dict[str, str] = {}
    raw_lines = read_normalized_text(sums_path).splitlines()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 96:
            continue
        digest = parts[0].lower()
        target = parts[1].strip()
        if target.startswith("*"):
            target = target[1:].strip()
        while target.startswith("./"):
            target = target[2:]
        abs_target = (base_dir / target).resolve()
        try:
            norm_rel = abs_target.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            norm_rel = Path(target).as_posix()
        sealed_map[norm_rel] = digest

    missing: list[str] = []
    mismatched: list[str] = []
    verified_ok = 0

    for rel_path in sorted(sealed_map):
        expected = sealed_map[rel_path]
        candidate = repo_root / rel_path
        if not candidate.is_file():
            missing.append(rel_path)
            continue
        actual = sha384_file(candidate)
        if actual == expected:
            verified_ok += 1
        else:
            mismatched.append(rel_path)

    return SealCheckResult(
        manifest_rel=manifest_rel,
        present=True,
        total_entries=len(sealed_map),
        verified_ok=verified_ok,
        missing=missing,
        mismatched=mismatched,
        sealed_map=sealed_map,
    )


def parse_and_verify_all_seals(repo_root: Path) -> tuple[SealCheckResult, SealCheckResult, dict[str, str]]:
    root_seal = parse_and_verify_seal_file(repo_root, "SHA384SUMS.txt")
    nested_seal = parse_and_verify_seal_file(repo_root, NESTED_SEAL_REL)
    combined_map = dict(root_seal.sealed_map)
    combined_map.update(nested_seal.sealed_map)
    return root_seal, nested_seal, combined_map


def check_readme_manifest_budget(repo_root: Path, budget_chars: int = DEFAULT_README_BUDGET) -> dict[str, Any]:
    readme_path = repo_root / "README.md"
    if not readme_path.is_file():
        return {"present": False, "ok": False, "reason": "README.md missing"}
    text = read_normalized_text(readme_path)
    em_dashes = text.count("\u2014")
    idx = text.find(README_MANIFEST_MARKER)
    if idx < 0:
        return {
            "present": True,
            "marker_found": False,
            "manifest_end_chars": -1,
            "budget_chars": budget_chars,
            "em_dash_count": em_dashes,
            "ok": False,
            "reason": f"Missing {README_MANIFEST_MARKER}",
        }
    end_pos = idx + len(README_MANIFEST_MARKER)
    ok = end_pos <= budget_chars and em_dashes == 0
    return {
        "present": True,
        "marker_found": True,
        "manifest_end_chars": end_pos,
        "budget_chars": budget_chars,
        "em_dash_count": em_dashes,
        "ok": ok,
    }


def should_exclude_rel_path(rel_posix: str, dynamic_out_rel: str | None) -> bool:
    if rel_posix in GENERATED_ROOT_FILES:
        return True
    if dynamic_out_rel and (
        rel_posix == dynamic_out_rel or rel_posix.startswith(dynamic_out_rel + "/")
    ):
        return True

    parts = rel_posix.split("/")
    for part in parts[:-1]:
        if part in EXCLUDED_DIRS or part.endswith(".egg-info"):
            return True

    filename = parts[-1]
    lower_name = filename.lower()
    if filename == ".DS_Store" or lower_name in SECRET_FILENAMES:
        return True
    if any(lower_name.startswith(pref) for pref in SECRET_PREFIXES):
        return True
    if Path(lower_name).suffix in SECRET_EXTENSIONS:
        return True
    return False


def list_candidate_rel_paths(repo_root: Path, dynamic_out_rel: str | None) -> list[str]:
    rel_paths: set[str] = set()
    used_git = False

    if (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                ],
                capture_output=True,
                check=True,
            )
            for raw_entry in proc.stdout.split(b"\x00"):
                if not raw_entry:
                    continue
                rel = raw_entry.decode("utf-8", errors="replace")
                norm = Path(rel).as_posix()
                if not should_exclude_rel_path(norm, dynamic_out_rel):
                    candidate = repo_root / norm
                    if candidate.is_file() and not candidate.is_symlink():
                        rel_paths.add(norm)
            used_git = True
        except (OSError, subprocess.CalledProcessError):
            used_git = False

    if not used_git:
        for root, dirs, files in os.walk(repo_root):
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")
            )
            root_path = Path(root)
            for fname in sorted(files):
                abs_p = root_path / fname
                if abs_p.is_symlink() or not abs_p.is_file():
                    continue
                norm = abs_p.relative_to(repo_root).as_posix()
                if not should_exclude_rel_path(norm, dynamic_out_rel):
                    rel_paths.add(norm)

    return sorted(rel_paths)


def discover_repo_files(repo_root: Path, dynamic_out_rel: str | None) -> list[RepoFile]:
    files: list[RepoFile] = []
    for rel in list_candidate_rel_paths(repo_root, dynamic_out_rel):
        abs_p = repo_root / rel
        size_b = abs_p.stat().st_size
        digest = sha384_file(abs_p)
        is_bin = detect_binary(abs_p)
        files.append(
            RepoFile(
                rel_path=rel,
                abs_path=abs_p,
                size_bytes=size_b,
                sha384=digest,
                is_binary=is_bin,
            )
        )
    return files


def render_file_block(
    rf: RepoFile,
    max_file_bytes: int,
    sealed_map: dict[str, str],
) -> tuple[str, bool]:
    text = read_normalized_text(rf.abs_path)
    line_count = text.count("\n")
    clipped_text, was_clipped = clip_text_middle(text, max_file_bytes)
    lang = lang_for_path(rf.rel_path)
    open_fence, close_fence = make_fence(clipped_text, lang=lang)
    seal_badge = "SEALED (SHA384SUMS.txt)" if rf.rel_path in sealed_map else "unsealed"
    header = (
        f"### File: `{rf.rel_path}`\n"
        f"- **Bytes:** `{rf.size_bytes:,}` | **Lines:** `{line_count:,}` | "
        f"**SHA-384:** `{rf.sha384[:24]}...` | **Status:** {seal_badge}\n\n"
    )
    body = f"{open_fence}\n{clipped_text}{close_fence}\n\n"
    return header + body, was_clipped


def summarize_structured_data(rf: RepoFile) -> str:
    ext = rf.abs_path.suffix.lower()
    text = read_normalized_text(rf.abs_path)

    if ext == ".jsonl":
        non_empty = [ln for ln in text.splitlines() if ln.strip()]
        count = len(non_empty)
        key_types: dict[str, set[str]] = {}
        previews: list[Any] = []
        parse_errors = 0
        for idx, ln in enumerate(non_empty[:200]):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        key_types.setdefault(str(k), set()).add(type(v).__name__)
                if idx < 2:
                    previews.append(clip_long_strings(obj))
            except json.JSONDecodeError:
                parse_errors += 1
        last_preview: Any = None
        if count > 2:
            try:
                last_preview = clip_long_strings(json.loads(non_empty[-1]))
            except json.JSONDecodeError:
                last_preview = non_empty[-1][:280]

        schema_obj = {
            "format": "jsonl",
            "total_records": count,
            "sampled_parse_errors": parse_errors,
            "field_types_union_first_200": {
                k: sorted(v) for k, v in sorted(key_types.items())
            },
            "first_records_sample": previews,
            "last_record_sample": last_preview,
        }
        payload = json.dumps(schema_obj, indent=2, ensure_ascii=False) + "\n"
        open_f, close_f = make_fence(payload, "json")
        return (
            f"### Structured Data Digest: `{rf.rel_path}`\n"
            f"- **Bytes:** `{rf.size_bytes:,}` | **Records:** `{count:,}` | "
            f"**SHA-384:** `{rf.sha384[:24]}...` *(summarized; pass `--full-evidence` to inline)*\n\n"
            f"{open_f}\n{payload}{close_f}\n\n"
        )

    if ext == ".json":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                scalars = {
                    k: clip_long_strings(v)
                    for k, v in obj.items()
                    if not isinstance(v, (dict, list))
                }
                containers = {
                    k: f"{type(v).__name__}(len={len(v)})"
                    for k, v in obj.items()
                    if isinstance(v, (dict, list))
                }
                preview_children = {}
                for k, v in list(obj.items())[:8]:
                    if isinstance(v, list) and v:
                        preview_children[k] = clip_long_strings(v[:2])
                    elif isinstance(v, dict):
                        preview_children[k] = clip_long_strings(
                            dict(list(v.items())[:10])
                        )
                summary = {
                    "format": "json_object",
                    "top_level_key_count": len(obj),
                    "scalar_fields": scalars,
                    "container_fields": containers,
                    "container_samples": preview_children,
                }
            elif isinstance(obj, list):
                key_types = {}
                for item in obj[:100]:
                    if isinstance(item, dict):
                        for k, v in item.items():
                            key_types.setdefault(str(k), set()).add(type(v).__name__)
                summary = {
                    "format": "json_array",
                    "item_count": len(obj),
                    "item_field_types": {
                        k: sorted(v) for k, v in sorted(key_types.items())
                    },
                    "first_items_sample": clip_long_strings(obj[:2]),
                    "last_item_sample": clip_long_strings(obj[-1]) if len(obj) > 2 else None,
                }
            else:
                summary = {"format": "json_scalar", "value": clip_long_strings(obj)}
            payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
            open_f, close_f = make_fence(payload, "json")
            return (
                f"### Structured Data Digest: `{rf.rel_path}`\n"
                f"- **Bytes:** `{rf.size_bytes:,}` | **SHA-384:** `{rf.sha384[:24]}...` "
                f"*(summarized; pass `--full-evidence` to inline)*\n\n"
                f"{open_f}\n{payload}{close_f}\n\n"
            )
        except json.JSONDecodeError:
            pass

    if ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            rows = list(reader)
            header = rows[0] if rows else []
            data_rows = rows[1:] if len(rows) > 1 else []
            head_rows = [
                [cell[:140] + ("..." if len(cell) > 140 else "") for cell in r]
                for r in data_rows[:5]
            ]
            tail_rows = (
                [
                    [cell[:140] + ("..." if len(cell) > 140 else "") for cell in r]
                    for r in data_rows[-2:]
                ]
                if len(data_rows) > 5
                else []
            )
            summary = {
                "format": ext.lstrip("."),
                "column_count": len(header),
                "columns": header,
                "data_row_count": len(data_rows),
                "first_5_rows": head_rows,
                "last_2_rows": tail_rows,
            }
            payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
            open_f, close_f = make_fence(payload, "json")
            return (
                f"### Structured Data Digest: `{rf.rel_path}`\n"
                f"- **Bytes:** `{rf.size_bytes:,}` | **Rows:** `{len(data_rows):,}` | "
                f"**SHA-384:** `{rf.sha384[:24]}...` *(summarized; pass `--full-evidence` to inline)*\n\n"
                f"{open_f}\n{payload}{close_f}\n\n"
            )
        except csv.Error:
            pass

    clipped, _ = clip_text_middle(text, 8192)
    open_f, close_f = make_fence(clipped, lang_for_path(rf.rel_path))
    return (
        f"### Data Preview: `{rf.rel_path}`\n"
        f"- **Bytes:** `{rf.size_bytes:,}` | **SHA-384:** `{rf.sha384[:24]}...`\n\n"
        f"{open_f}\n{clipped}{close_f}\n\n"
    )


def render_repo_tree_table(files: list[RepoFile], sealed_map: dict[str, str]) -> str:
    lines = [
        "| Path | Type | Bytes | Sealed | SHA-384 Prefix |",
        "|---|---|---:|---|---|",
    ]
    for rf in files:
        kind = "binary" if rf.is_binary else lang_for_path(rf.rel_path)
        sealed = "yes" if rf.rel_path in sealed_map else "no"
        lines.append(
            f"| `{rf.rel_path}` | `{kind}` | {rf.size_bytes:,} | {sealed} | `{rf.sha384[:16]}` |"
        )
    return "\n".join(lines) + "\n\n"


def build_gemini_md(
    files: list[RepoFile],
    root_seal: SealCheckResult,
    nested_seal: SealCheckResult,
) -> str:
    proof_count = sum(
        1 for f in files if f.rel_path.startswith("proofs/") and f.rel_path.endswith(".py")
    )
    test_count = sum(
        1 for f in files if f.rel_path.startswith("tests/") and f.rel_path.endswith(".py")
    )
    nested_note = (
        f" Nested Entry 013 archive `{NESTED_SEAL_REL}` seals `{nested_seal.total_entries}` files."
        if nested_seal.present
        else ""
    )
    return (
        "---\n"
        'description: "Operational-Metacognition-Research architecture, dual SHA-384 forensic immutability invariants, and offline verification commands."\n'
        "---\n\n"
        "# Operational-Metacognition-Research (`zoe-mode`)\n\n"
        "Context routing manifest for `@google/gemini-cli`, Google Antigravity, Google AI Studio, and CI.\n\n"
        "## Core Architectural Invariant\n\n"
        "```text\n"
        "measurement != evidence != belief update != action\n"
        "```\n\n"
        "Inference-time routing gates and `ABLATION` program-analysis passes measure uncertainty and emit advisory recommendations without modifying target weights or taking autonomous external actions (`advisory_only=True`, `external_actions=0`).\n\n"
        "## Forensic Immutability Rules (Read Before Editing)\n\n"
        f"1. **Dual Forensic Seal Integrity:** Never edit, reformat, or rename sealed empirical, benchmark, log, model, or proof artifacts tracked in root `SHA384SUMS.txt` (`{root_seal.total_entries}` entries).{nested_note}\n"
        "2. **Dependency Hygiene:** `reproduce_results.py`, `src/zoe_mode/`, `scripts/build_gemini_context.py`, and `scripts/build_static_mirror.py` must run on Python 3 standard library only. Symbolic proof scripts (`proofs/verify_*.py` and `paper/verify_proof_packet.py`) isolate `sympy` under the optional `[science]` extra.\n"
        "3. **Mandatory Verification Gate:** Run and confirm zero failures after any code or documentation change:\n"
        "   - `sha384sum -c SHA384SUMS.txt`\n"
        "   - `(cd experiments/bandpass_market_constellation_v1 && sha384sum -c SHA384SUMS.txt)`\n"
        "   - `python3 reproduce_results.py`\n"
        "   - `python3 paper/verify_proof_packet.py`\n"
        '   - `PYTHONPATH=src QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -p "test_*.py"`\n'
        "4. **Constitutional & Copy Hygiene:** Preserve all seven invariants in `CONSTITUTION.md`, keep failed arms (`H14.2`, `F1`-`F9`) intact, and emit zero `U+2014` em dashes.\n\n"
        "## Directory Routing Map\n\n"
        "- `README.md` (first 5,200 chars = Executive Technical Manifest), `TIMELINE.md`, `STORYBOARD.md`, `REPRODUCE.md`, `DATA_DICTIONARY.md`, `RESEARCH_LOGBOOK.md`, `CONSTITUTION.md`.\n"
        "- `paper/paper.tex`, `paper/paper.pdf`, `paper/verify_proof_packet.py`: Formal manuscript (`v1.4.0`) and 19-result SymPy proof packet verifier.\n"
        f"- `math/EQUATIONS_AND_THEOREMS.md` & `proofs/`: Formal equations and `{proof_count}` SymPy proof scripts covering `52` machine-checked theorems.\n"
        "- `evidence/`, `benchmarks/`, `experiments/`: Raw empirical receipts, 60-task (`598`-assertion) Python synthesis benchmark, and frozen Entry 013 replay bundle.\n"
        "- **Module Provenance Note (`zoe_bandpass_market_router_v1.py`):** `experiments/bandpass_market_constellation_v1/zoe_bandpass_market_router_v1.py` (`58,257` B) is the frozen Entry 013 archive; `src/zoe_mode/zoe_bandpass_market_router_v1.py` (`60,007` B) extends it with `fit_cross_family_competence_weights()` (`v2.3` Counterexample `F8` fix).\n"
        f"- `src/` & `tests/`: `zoe-mode` core library, `caustic` (`GEM`) optical bench, and `{test_count}` test modules.\n"
        "- `logs/` & `models/`: Pre-registration audit (`logs/PRE_REGISTRATION_AUDIT.md`) and exact Ollama SHA-256 digests (`models/MODEL_MANIFEST.md`).\n\n"
        "## Consolidated Long-Context Bundles & Static Mirror\n\n"
        "- Regenerate deterministic bundles into gitignored `dist/`: `python3 scripts/build_gemini_context.py --strict-seals --check-readme-budget`\n"
        "- Attach `dist/GEMINI_RESEARCH_BUNDLE.md` (identical to `dist/llms-full.txt`) + `paper/paper.pdf` (plus `dist/GEMINI_CODE_BUNDLE.md` for line-by-line `src/`/`tests/` audits) to Gemini Web or Google AI Studio.\n"
        "- Rebuild the zero-chrome `<= 6,000`-byte/page HTML mirror into gitignored `site/`: `python3 scripts/build_static_mirror.py --verify`\n"
    )


def build_llms_txt(files: list[RepoFile], base_url: str) -> str:
    base = base_url.rstrip("/")
    file_set = {f.rel_path for f in files}
    proof_files = [
        f.rel_path
        for f in files
        if f.rel_path.startswith("proofs/") and f.rel_path.endswith(".py") and not f.is_binary
    ]

    def shard_link(rel: str, label: str, desc: str) -> str:
        slug = MIRROR_DOC_SLUGS[rel]
        return f"- [{label}]({base}/{slug}-01.html): {desc}"

    lines = [
        "# Operational Metacognition Research",
        "",
        "> Black-box LLM interpretability, behavioral tomography, conformal `NO_TRADE` routing, cross-architecture external upward steering (`58:7` on `gemma4:26b`, `81:0` across 5 rival architectures including Mamba-2 SSM, `32:2` live closed-cloud lift exposing counterexample `F9`), and `ABLATION` compiled-binary reverse-engineering graph passes (`zoe-mode`), backed by `52` zero-residual SymPy proofs and zero-dependency forensic verifiers.",
        "",
        "Core invariant: `measurement != evidence != belief update != action`. Every HTML shard below is <= 6,000 bytes for untruncated single-fetch browsing. Reproduce all tables and statistical tests offline via `python3 reproduce_results.py` and `python3 paper/verify_proof_packet.py`.",
        "",
        "## Full Context Bundles & Mirror Indexes",
        "",
        f"- [Zero-Chrome Sharded HTML Index]({base}/index.html): Master entry hub (<= 6,000 bytes) linking all section indexes and document shards.",
        f"- [Complete Research & Proof Bundle (llms-full.txt)]({base}/llms-full.txt): Single-file consolidation of all documentation, `paper.tex`, verifiers, SymPy proofs, audit manifests, and structured evidence summaries.",
        f"- [Complete Source & Test Bundle]({base}/GEMINI_CODE_BUNDLE.md): Consolidated `src/`, `tests/`, `scripts/`, and benchmark runners.",
        f"- [Plain-Text Sitemap]({base}/sitemap.txt): Complete list of every sharded HTML page and bundle URL.",
        f"- [Documentation Shard Index]({base}/idx-docs.html): Every shard of README, Constitution, Timeline, Storyboard, Reproduce, Data Dictionary, Equations, and Model Manifest.",
        f"- [Research Logbook Shard Index]({base}/idx-logbook.html): Complete sharded index of `RESEARCH_LOGBOOK.md`.",
        f"- [Paper & Verifiers Shard Index]({base}/idx-paper.html): Complete sharded index of `paper/paper.tex`, `reproduce_results.py`, and `paper/verify_proof_packet.py`.",
        f"- [SymPy Proofs Shard Index]({base}/idx-proofs.html): Complete sharded index of all `{len(proof_files)}` SymPy proof scripts (`52` machine-checked theorems).",
        "",
        "## Core Documentation (Part 1 Entry Shards)",
        "",
    ]

    doc_entries = [
        ("README.md", "README", "Executive Technical Manifest, major discoveries, negative controls, limitations, and quickstart."),
        ("CONSTITUTION.md", "Research Constitution", "Core axiom, seven constitutional invariants, and reproducibility guarantees."),
        ("TIMELINE.md", "Timeline", "Chronological log of all 19 research milestones, datasets, proofs, and runners."),
        ("STORYBOARD.md", "Storyboard", "Visual and mathematical walkthrough covering F8, F9, 81:0 local transfer, and Halbwachs verification."),
        ("REPRODUCE.md", "Reproduction Playbook", "Step-by-step offline and live verification playbook."),
        ("DATA_DICTIONARY.md", "Data Dictionary", "Schemas, column definitions, and statistical metrics across evidence files."),
        ("RESEARCH_LOGBOOK.md", "Research Logbook", "Pre-registered hypotheses and results for every entry including failed arms."),
        ("models/MODEL_MANIFEST.md", "Model Manifest", "Exact Ollama SHA-256 digests and closed-cloud endpoint identifiers."),
    ]
    for rel, title, desc in doc_entries:
        if rel in file_set and rel in MIRROR_DOC_SLUGS:
            lines.append(shard_link(rel, title, desc))

    lines.extend(["", "## Paper, Equations & Verifiers (Part 1 Entry Shards)", ""])
    paper_entries = [
        ("math/EQUATIONS_AND_THEOREMS.md", "Equations & Theorems", "Unified mathematical operators, assumptions A1-A4, and theorem index."),
        ("paper/paper.tex", "Formal Manuscript (LaTeX)", "Full LaTeX source of the v1.4.0 research paper."),
        ("reproduce_results.py", "Master Results Reproducer", "Zero-dependency recomputation of tables, McNemar/Fisher p-values, and 60/60 Python synthesis tests."),
        ("paper/verify_proof_packet.py", "Proof Packet Verifier", "Executable 19-result SymPy verifier for manuscript theorems."),
    ]
    for rel, title, desc in paper_entries:
        if rel in file_set and rel in MIRROR_DOC_SLUGS:
            lines.append(shard_link(rel, title, desc))

    if proof_files:
        lines.extend(["", f"## Machine-Checked SymPy Proofs ({len(proof_files)} scripts, 52 theorems)", ""])
        for pf in proof_files:
            lines.append(f"- [`{pf}`]({base}/{proof_slug(pf)}-01.html)")

    lines.extend([
        "",
        "## Source & Companion Repositories",
        "",
        "- [Operational-Metacognition-Research (GitHub)](https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research): Canonical git repository with `paper/paper.pdf` and raw `evidence/` receipts.",
        "- [conformal-llm-routing (GitHub)](https://github.com/Nicholas-Michael-Kloster/conformal-llm-routing): Standalone LaTeX manuscript and 19-result SymPy proof packet.",
        "- [LLM-Research-Dashboard (GitHub)](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard): Native Linux GTK3, macOS Swift, and Windows WPF GEM v2.0.0 desktop workbench.",
        "- [Nuclide Research Portal](https://www.nuclide-research.com/): Public research index and capability catalog.",
    ])

    return "\n".join(lines) + "\n"


def build_research_bundle(
    files: list[RepoFile],
    root_seal: SealCheckResult,
    nested_seal: SealCheckResult,
    combined_sealed_map: dict[str, str],
    inline_data_bytes: int,
    max_file_bytes: int,
    full_evidence: bool,
) -> tuple[str, dict[str, Any]]:
    by_path = {f.rel_path: f for f in files}
    consumed: set[str] = set()
    clipped_files: list[str] = []
    summarized_data_files: list[str] = []
    inlined_files: list[str] = []

    chunks: list[str] = []

    chunks.append(
        "# Operational-Metacognition-Research: Complete Gemini Research & Proof Bundle\n\n"
        "> Consolidated deterministic research archive generated by `scripts/build_gemini_context.py`. "
        "Contains full repository documentation, formal LaTeX manuscript (`paper/paper.tex`), "
        "statistical and proof verifiers (`reproduce_results.py`, `paper/verify_proof_packet.py`), "
        "all 14 machine-checked SymPy scripts in `proofs/` (52 theorems), pre-registration & model manifests, "
        "and empirical `evidence/` / `benchmarks/` records.\n\n"
    )

    chunks.append("## 0. Forensic Seal Verification & Complete Repository Inventory\n\n")
    for label, seal in (("Root `SHA384SUMS.txt`", root_seal), (f"Nested `{NESTED_SEAL_REL}`", nested_seal)):
        if seal.present:
            chunks.append(
                f"- **{label}:** `{seal.verified_ok} / {seal.total_entries}` verified intact "
                f"(missing: `{len(seal.missing)}`, mismatched: `{len(seal.mismatched)}`)\n"
            )
            if seal.missing:
                chunks.append(f"  - Missing: `{', '.join(seal.missing)}`\n")
            if seal.mismatched:
                chunks.append(f"  - Mismatched: `{', '.join(seal.mismatched)}`\n")
        else:
            chunks.append(f"- **{label}:** Not present\n")
    chunks.append("\n")

    chunks.append(render_repo_tree_table(files, combined_sealed_map))

    def emit_file(rf: RepoFile) -> None:
        consumed.add(rf.rel_path)
        if rf.is_binary:
            return
        block, clipped = render_file_block(rf, max_file_bytes, combined_sealed_map)
        chunks.append(block)
        inlined_files.append(rf.rel_path)
        if clipped:
            clipped_files.append(rf.rel_path)

    # Section 1: Core Root Docs
    chunks.append("## 1. Core Research Narrative, Playbooks & Governance\n\n")
    for rel in PRIORITY_ROOT_DOCS:
        if rel in by_path and not by_path[rel].is_binary:
            emit_file(by_path[rel])

    for rf in files:
        if (
            "/" not in rf.rel_path
            and rf.rel_path not in consumed
            and rf.rel_path not in {"reproduce_results.py", "SHA384SUMS.txt"}
            and not rf.is_binary
        ):
            emit_file(rf)

    # Section 2: Manuscript, Equations & Reports
    chunks.append("## 2. Formal Manuscript (`paper/`), Equations (`math/`) & Reports (`report/`)\n\n")
    if "math/EQUATIONS_AND_THEOREMS.md" in by_path:
        emit_file(by_path["math/EQUATIONS_AND_THEOREMS.md"])
    for rf in files:
        if rf.rel_path.startswith("math/") and rf.rel_path not in consumed and not rf.is_binary:
            emit_file(rf)

    if "paper/paper.pdf" in by_path:
        pdf_rf = by_path["paper/paper.pdf"]
        consumed.add(pdf_rf.rel_path)
        chunks.append(
            f"> **Binary Companion Artifact:** `paper/paper.pdf` (`{pdf_rf.size_bytes:,}` bytes, "
            f"SHA-384 `{pdf_rf.sha384[:24]}...`). Full LaTeX source follows directly below; "
            f"attach `paper/paper.pdf` alongside this bundle when inspecting rendered figures or pagination.\n\n"
        )
    if "paper/paper.tex" in by_path:
        emit_file(by_path["paper/paper.tex"])
    for rf in files:
        if (
            rf.rel_path.startswith(("paper/", "report/"))
            and rf.rel_path != "paper/verify_proof_packet.py"
            and rf.rel_path not in consumed
            and not rf.is_binary
        ):
            emit_file(rf)

    # Section 3: Master Executable Verifiers
    chunks.append("## 3. Statistical & Proof Verifiers\n\n")
    for verifier_rel in ("reproduce_results.py", "paper/verify_proof_packet.py"):
        if verifier_rel in by_path and not by_path[verifier_rel].is_binary:
            emit_file(by_path[verifier_rel])

    # Section 4: Machine-Checked SymPy Proofs
    chunks.append("## 4. Machine-Checked SymPy Proofs (`proofs/`)\n\n")
    for rf in files:
        if rf.rel_path.startswith("proofs/") and rf.rel_path not in consumed and not rf.is_binary:
            emit_file(rf)

    # Section 5: Audit Dossier (models/, logs/, media/, SHA384SUMS.txt)
    chunks.append("## 5. Forensic Audit Dossier (`models/`, `logs/`, `media/`, `SHA384SUMS.txt`)\n\n")
    if "SHA384SUMS.txt" in by_path:
        emit_file(by_path["SHA384SUMS.txt"])
    for prefix in ("models/", "logs/", "media/"):
        for rf in files:
            if rf.rel_path.startswith(prefix) and rf.rel_path not in consumed:
                if rf.is_binary:
                    consumed.add(rf.rel_path)
                else:
                    emit_file(rf)

    media_binaries = [f for f in files if f.rel_path.startswith("media/") and f.is_binary]
    if media_binaries:
        chunks.append("### Binary Media Capture Inventory (`media/`)\n\n")
        chunks.append("| Capture Path | Bytes | SHA-384 Prefix |\n|---|---:|---|\n")
        for mf in media_binaries:
            chunks.append(f"| `{mf.rel_path}` | {mf.size_bytes:,} | `{mf.sha384[:16]}` |\n")
        chunks.append("\n")

    # Section 6: Empirical Evidence, Benchmarks & Experiments
    chunks.append("## 6. Empirical Evidence (`evidence/`), Benchmarks (`benchmarks/`) & Experiments (`experiments/`)\n\n")
    data_prefixes = ("evidence/", "benchmarks/", "experiments/")
    structured_exts = {".json", ".jsonl", ".csv", ".tsv"}
    for rf in files:
        if rf.rel_path.startswith(data_prefixes) and rf.rel_path not in consumed:
            consumed.add(rf.rel_path)
            if rf.is_binary:
                continue
            ext = rf.abs_path.suffix.lower()
            if ext in structured_exts and not full_evidence and rf.size_bytes > inline_data_bytes:
                chunks.append(summarize_structured_data(rf))
                summarized_data_files.append(rf.rel_path)
            else:
                block, clipped = render_file_block(rf, max_file_bytes, combined_sealed_map)
                chunks.append(block)
                inlined_files.append(rf.rel_path)
                if clipped:
                    clipped_files.append(rf.rel_path)

    # Section 7: Catch-all for any remaining non-code-tree text docs
    code_tree_prefixes = ("src/", "tests/", "scripts/", ".github/", ".gemini/", ".agents/")
    extra_docs = [
        rf
        for rf in files
        if rf.rel_path not in consumed
        and not rf.is_binary
        and not rf.rel_path.startswith(code_tree_prefixes)
    ]
    if extra_docs:
        chunks.append("## 7. Additional Repository Artifacts\n\n")
        for rf in extra_docs:
            emit_file(rf)

    bundle_text = "".join(chunks)
    stats = {
        "inlined_file_count": len(inlined_files),
        "summarized_data_file_count": len(summarized_data_files),
        "clipped_file_count": len(clipped_files),
        "inlined_files": inlined_files,
        "summarized_data_files": summarized_data_files,
        "clipped_files": clipped_files,
    }
    return bundle_text, stats


def build_code_bundle(
    files: list[RepoFile],
    combined_sealed_map: dict[str, str],
    max_file_bytes: int,
) -> tuple[str, dict[str, Any]]:
    by_path = {f.rel_path: f for f in files}
    included: list[str] = []
    clipped_files: list[str] = []
    chunks: list[str] = [
        "# Operational-Metacognition-Research: Complete Source & Test Bundle\n\n"
        "> Consolidated deterministic codebase bundle (`src/`, `tests/`, `scripts/`, verifiers, and benchmark code; "
        "`.svg`/`.icns` binary icons excluded) generated by `scripts/build_gemini_context.py`.\n\n"
    ]

    def emit(rf: RepoFile) -> None:
        if rf.is_binary or rf.rel_path in included:
            return
        block, clipped = render_file_block(rf, max_file_bytes, combined_sealed_map)
        chunks.append(block)
        included.append(rf.rel_path)
        if clipped:
            clipped_files.append(rf.rel_path)

    chunks.append("## 1. Packaging & Top-Level Verifiers\n\n")
    for rel in ("pyproject.toml", "reproduce_results.py", "paper/verify_proof_packet.py"):
        if rel in by_path:
            emit(by_path[rel])

    chunks.append("## 2. Core Library Source (`src/`)\n\n")
    for rf in files:
        if rf.rel_path.startswith("src/"):
            emit(rf)

    chunks.append("## 3. Test Suite (`tests/`)\n\n")
    for rf in files:
        if rf.rel_path.startswith("tests/"):
            emit(rf)

    chunks.append("## 4. Runner, Agent Config & Automation Scripts (`scripts/`, `.github/`, `.gemini/`, `.agents/`)\n\n")
    for rf in files:
        if rf.rel_path.startswith(("scripts/", ".github/", ".gemini/", ".agents/")):
            emit(rf)

    bench_code = [
        rf
        for rf in files
        if rf.rel_path.startswith(("benchmarks/", "experiments/"))
        and rf.abs_path.suffix.lower() in CODE_EXTENSIONS
    ]
    if bench_code:
        chunks.append("## 5. Benchmark & Experiment Code (`benchmarks/`, `experiments/`)\n\n")
        for rf in bench_code:
            emit(rf)

    bundle_text = "".join(chunks)
    return bundle_text, {
        "included_file_count": len(included),
        "clipped_file_count": len(clipped_files),
        "included_files": included,
        "clipped_files": clipped_files,
    }


def safe_write_text(
    target: Path,
    content: str,
    repo_root: Path,
    sealed_map: dict[str, str],
    dry_run: bool,
) -> dict[str, Any]:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.endswith("\n"):
        normalized += "\n"
    raw = normalized.encode("utf-8")
    digest = sha384_bytes(raw)

    rel_display = target.name
    try:
        rel_posix = target.resolve().relative_to(repo_root.resolve()).as_posix()
        rel_display = rel_posix
        if rel_posix in sealed_map:
            raise RuntimeError(
                f"Refusing to overwrite forensic-sealed path listed in SHA384SUMS.txt: {rel_posix}"
            )
    except ValueError:
        pass

    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)

    chars = len(normalized)
    return {
        "path": rel_display,
        "bytes": len(raw),
        "chars": chars,
        "approx_tokens": (chars + 3) // 4,
        "sha384": digest,
        "written": not dry_run,
    }


def default_repo_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if script_dir.name == "scripts" and (script_dir.parent / "README.md").exists():
        return script_dir.parent
    return Path.cwd().resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic Gemini context bundles for Operational-Metacognition-Research."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Path to repository root (auto-detected from scripts/ parent).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist"),
        help="Output directory for generated bundles (default: dist).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SITE_BASE_URL", DEFAULT_BASE_URL),
        help=f"Base URL used in llms.txt links (default: env SITE_BASE_URL or {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--inline-data-bytes",
        type=int,
        default=32768,
        help="Max size in bytes for verbatim JSON/JSONL/CSV inlining before schema summarization (default: 32768).",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=250000,
        help="Max bytes per single text file before middle-clipping (default: 250000).",
    )
    parser.add_argument(
        "--full-evidence",
        action="store_true",
        help="Inline structured data files in evidence/, benchmarks/, and experiments/ up to --max-file-bytes.",
    )
    parser.add_argument(
        "--skip-root-files",
        action="store_true",
        help="Only write into --out-dir (do not write root GEMINI.md or root llms.txt).",
    )
    parser.add_argument(
        "--strict-seals",
        action="store_true",
        help="Exit non-zero if root or nested SHA384SUMS.txt has any missing or mismatched files.",
    )
    parser.add_argument(
        "--check-readme-budget",
        action="store_true",
        help=f"Exit non-zero if README.md Executive Technical Manifest exceeds {DEFAULT_README_BUDGET} chars or contains U+2014.",
    )
    parser.add_argument(
        "--readme-budget",
        type=int,
        default=DEFAULT_README_BUDGET,
        help=f"Character budget for README.md Executive Technical Manifest (default: {DEFAULT_README_BUDGET}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify seals and compute exact bundle sizes/hashes without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    if not repo_root.is_dir():
        print(f"ERROR: Repository root does not exist: {repo_root}", file=sys.stderr)
        return 2

    out_dir = (
        args.out_dir.resolve()
        if args.out_dir.is_absolute()
        else (repo_root / args.out_dir).resolve()
    )
    dynamic_out_rel: str | None = None
    try:
        dynamic_out_rel = out_dir.relative_to(repo_root).as_posix()
    except ValueError:
        dynamic_out_rel = None

    root_seal, nested_seal, combined_sealed_map = parse_and_verify_all_seals(repo_root)
    if args.strict_seals:
        for seal in (root_seal, nested_seal):
            if seal.present and (seal.missing or seal.mismatched):
                print(
                    f"ERROR: {seal.manifest_rel} check failed "
                    f"(missing={len(seal.missing)}, mismatched={len(seal.mismatched)}).",
                    file=sys.stderr,
                )
                return 1

    readme_budget_info = check_readme_manifest_budget(repo_root, args.readme_budget)
    if args.check_readme_budget and not readme_budget_info.get("ok"):
        print(
            f"ERROR: README Executive Technical Manifest check failed: {readme_budget_info}",
            file=sys.stderr,
        )
        return 1

    files = discover_repo_files(repo_root, dynamic_out_rel)
    if not files:
        print(f"ERROR: No repository files discovered in {repo_root}", file=sys.stderr)
        return 2

    gemini_md = build_gemini_md(files, root_seal, nested_seal)
    llms_txt = build_llms_txt(files, args.base_url)
    research_bundle, research_stats = build_research_bundle(
        files=files,
        root_seal=root_seal,
        nested_seal=nested_seal,
        combined_sealed_map=combined_sealed_map,
        inline_data_bytes=args.inline_data_bytes,
        max_file_bytes=args.max_file_bytes,
        full_evidence=args.full_evidence,
    )
    code_bundle, code_stats = build_code_bundle(
        files=files,
        combined_sealed_map=combined_sealed_map,
        max_file_bytes=args.max_file_bytes,
    )

    outputs: list[dict[str, Any]] = []

    if not args.skip_root_files:
        for fname, payload in (("GEMINI.md", gemini_md), ("llms.txt", llms_txt)):
            if fname in combined_sealed_map:
                print(
                    f"NOTE: Skipping root {fname} because it appears in SHA384SUMS.txt; "
                    f"writing copy inside {out_dir} instead."
                )
            else:
                outputs.append(
                    safe_write_text(
                        repo_root / fname, payload, repo_root, combined_sealed_map, args.dry_run
                    )
                )

    outputs.append(
        safe_write_text(out_dir / "GEMINI.md", gemini_md, repo_root, combined_sealed_map, args.dry_run)
    )
    outputs.append(
        safe_write_text(out_dir / "llms.txt", llms_txt, repo_root, combined_sealed_map, args.dry_run)
    )
    outputs.append(
        safe_write_text(
            out_dir / "GEMINI_RESEARCH_BUNDLE.md",
            research_bundle,
            repo_root,
            combined_sealed_map,
            args.dry_run,
        )
    )
    outputs.append(
        safe_write_text(
            out_dir / "llms-full.txt",
            research_bundle,
            repo_root,
            combined_sealed_map,
            args.dry_run,
        )
    )
    outputs.append(
        safe_write_text(
            out_dir / "GEMINI_CODE_BUNDLE.md",
            code_bundle,
            repo_root,
            combined_sealed_map,
            args.dry_run,
        )
    )

    manifest_obj = {
        "repository": repo_root.name,
        "base_url": args.base_url.rstrip("/"),
        "discovered_file_count": len(files),
        "readme_manifest_budget": readme_budget_info,
        "sha384sums_present": root_seal.present,
        "sha384sums_verified_ok": root_seal.verified_ok,
        "sha384sums_total": root_seal.total_entries,
        "sha384sums_missing": root_seal.missing,
        "sha384sums_mismatched": root_seal.mismatched,
        "nested_entry013_seal": {
            "manifest": nested_seal.manifest_rel,
            "present": nested_seal.present,
            "verified_ok": nested_seal.verified_ok,
            "total": nested_seal.total_entries,
            "missing": nested_seal.missing,
            "mismatched": nested_seal.mismatched,
        },
        "research_bundle_stats": research_stats,
        "code_bundle_stats": code_stats,
        "generated_outputs": outputs,
    }
    manifest_json = json.dumps(manifest_obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    outputs.append(
        safe_write_text(
            out_dir / "BUNDLE_MANIFEST.json",
            manifest_json,
            repo_root,
            combined_sealed_map,
            args.dry_run,
        )
    )

    mode_str = "DRY RUN (no files written)" if args.dry_run else "BUILD COMPLETE"
    print(f"=== {mode_str}: {repo_root.name} ===")
    for label, seal in (("Root SHA384SUMS.txt", root_seal), ("Nested Entry013 SHA384SUMS.txt", nested_seal)):
        if seal.present:
            print(
                f"{label}: {seal.verified_ok}/{seal.total_entries} intact "
                f"(missing={len(seal.missing)}, mismatched={len(seal.mismatched)})"
            )
    if readme_budget_info.get("marker_found"):
        print(
            f"README Executive Manifest: {readme_budget_info['manifest_end_chars']}/"
            f"{readme_budget_info['budget_chars']} chars (em_dashes={readme_budget_info['em_dash_count']}, "
            f"ok={readme_budget_info['ok']})"
        )
    print(
        f"Discovered repo files: {len(files)} | "
        f"Research inlined: {research_stats['inlined_file_count']}, "
        f"data summarized: {research_stats['summarized_data_file_count']} | "
        f"Code inlined: {code_stats['included_file_count']}"
    )
    print("-" * 86)
    print(f"{'Artifact':<36} {'Bytes':>11} {'~Tokens':>11}  {'SHA-384 (first 16)'}")
    print("-" * 86)
    for item in outputs:
        print(
            f"{item['path']:<36} {item['bytes']:>11,} {item['approx_tokens']:>11,}  {item['sha384'][:16]}"
        )
    print("-" * 86)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
