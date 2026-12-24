#!/usr/bin/env python3
"""
Deterministic, zero-dependency static HTML mirror builder for Operational-Metacognition-Research.

Compiles repository documentation, LaTeX manuscript, verifiers, and SymPy proof scripts into
zero-chrome semantic HTML shards strictly <= 6,000 UTF-8 bytes each (including all HTML tags,
headers, canonical links, and 1-line breadcrumb navigation) so live web fetchers capture every
page in a single request without truncation.

Also emits:
  - site/index.html        (<= 6,000-byte entry hub linking core docs, bundles, and section indexes)
  - site/idx-*.html        (<= 6,000-byte auto-sharded section indexes for every shard)
  - site/llms.txt          (Synced from dist/llms.txt or root llms.txt)
  - site/llms-full.txt     (Synced from dist/llms-full.txt / dist/GEMINI_RESEARCH_BUNDLE.md)
  - site/GEMINI_CODE_BUNDLE.md (Synced from dist/GEMINI_CODE_BUNDLE.md when present)
  - site/robots.txt        (Allow: / + Sitemap: <base_url>/sitemap.txt)
  - site/sitemap.txt       (Plain-text HTTPS URL list, one URL per line)
  - site/CNAME             (Optional; emitted only when --cname or SITE_CNAME is set)
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://omr.nuclide-research.com"
MAX_HTML_BYTES = 6000
SOFT_HTML_TARGET = 5880

# Exact document specs matching MIRROR_DOC_SLUGS in scripts/build_gemini_context.py.
CORE_DOC_SPECS: list[tuple[str, str, str, str]] = [
    ("README.md", "readme", "README", "docs"),
    ("CONSTITUTION.md", "constitution", "Research Constitution", "docs"),
    ("TIMELINE.md", "timeline", "Chronological Timeline", "docs"),
    ("STORYBOARD.md", "storyboard", "Visual & Math Storyboard", "docs"),
    ("REPRODUCE.md", "reproduce", "Reproduction Playbook", "docs"),
    ("DATA_DICTIONARY.md", "data-dictionary", "Data Dictionary", "docs"),
    ("math/EQUATIONS_AND_THEOREMS.md", "equations-theorems", "Equations & Theorems", "docs"),
    ("models/MODEL_MANIFEST.md", "model-manifest", "Model Manifest", "docs"),
    ("RESEARCH_LOGBOOK.md", "research-logbook", "Research Logbook", "logbook"),
    ("paper/paper.tex", "paper-tex", "Formal Manuscript (paper.tex)", "paper"),
    ("reproduce_results.py", "reproduce-results", "Master Results Reproducer", "paper"),
    ("paper/verify_proof_packet.py", "verify-proof-packet", "Proof Packet Verifier", "paper"),
]

SECTION_LABELS = {
    "docs": "Core Documentation Shards",
    "logbook": "Research Logbook Shards",
    "paper": "Manuscript & Verifier Shards",
    "proofs": "SymPy Proof Script Shards",
}


@dataclass(frozen=True)
class ShardRecord:
    filename: str
    title: str
    source_rel: str
    group: str
    part_num: int
    total_parts: int
    byte_len: int


def proof_slug(rel_path: str) -> str:
    stem = Path(rel_path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return f"proof-{slug}"


def read_normalized_text(path: Path) -> str:
    text = path.read_bytes().decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def wrap_html_page(
    *,
    title: str,
    canonical_url: str,
    nav_html: str,
    body_html: str,
) -> str:
    esc_title = html.escape(title, quote=True)
    esc_canon = html.escape(canonical_url, quote=True)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc_title}</title>"
        f'<link rel="canonical" href="{esc_canon}">'
        "</head>\n"
        "<body>\n"
        f"<nav>{nav_html}</nav>\n"
        f"<main>{body_html}</main>\n"
        "</body>\n"
        "</html>\n"
    )


def format_nav(prev_href: str | None, next_href: str | None, extra_href: tuple[str, str] | None = None) -> str:
    parts = ['<a href="index.html">Index</a>']
    if extra_href:
        parts.append(f'<a href="{html.escape(extra_href[0], quote=True)}">{html.escape(extra_href[1])}</a>')
    if prev_href:
        parts.append(f'<a href="{html.escape(prev_href, quote=True)}">Prev</a>')
    else:
        parts.append("Prev")
    if next_href:
        parts.append(f'<a href="{html.escape(next_href, quote=True)}">Next</a>')
    else:
        parts.append("Next")
    return " | ".join(parts)


def render_inline_md(text: str) -> str:
    """Minimal safe inline Markdown to HTML converter (code spans, bold, links)."""
    # Protect inline code spans first
    tokens: list[str] = []

    def stash_code(m: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    work = re.sub(r"`([^`]+)`", stash_code, text)
    work = html.escape(work)
    # Convert external http(s) links; keep relative links as escaped text/code so mirror has zero broken hrefs.
    def repl_link(m: re.Match[str]) -> str:
        label, url = m.group(1), m.group(2)
        if url.startswith(("https://", "http://")):
            return f'<a href="{url}">{label}</a>'
        return f"{label} ({url})"

    work = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", repl_link, work)
    work = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", work)

    for idx, tok in enumerate(tokens):
        work = work.replace(f"\x00CODE{idx}\x00", tok)
    return work


def markdown_to_blocks(text: str) -> list[str]:
    """Convert Markdown into compact, lossless semantic HTML blocks."""
    lines = text.splitlines()
    blocks: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if not stripped or stripped.startswith("<!--"):
            i += 1
            continue

        # Fenced code block
        fence_m = re.match(r"^(`{3,})(.*)$", stripped)
        if fence_m:
            ticks = fence_m.group(1)
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith(ticks):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            # Emit code lines in chunks so huge code blocks can shard cleanly
            if not code_lines:
                blocks.append("<pre><code></code></pre>")
            else:
                chunk: list[str] = []
                chunk_bytes = 0
                for cl in code_lines:
                    b = len(html.escape(cl).encode("utf-8")) + 1
                    if chunk and chunk_bytes + b > 1800:
                        blocks.append(f"<pre><code>{html.escape(chr(10).join(chunk))}</code></pre>")
                        chunk = [cl]
                        chunk_bytes = b
                    else:
                        chunk.append(cl)
                        chunk_bytes += b
                if chunk:
                    blocks.append(f"<pre><code>{html.escape(chr(10).join(chunk))}</code></pre>")
            continue

        # Heading
        h_m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if h_m:
            level = min(4, max(2, len(h_m.group(1))))
            blocks.append(f"<h{level}>{render_inline_md(h_m.group(2).strip())}</h{level}>")
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^([-*_])\1{2,}$", stripped):
            i += 1
            continue

        # Table block: keep each row compact inside a <pre> or <table> chunk
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            tbl_lines = [ln]
            i += 1
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            header_cells = [c.strip() for c in tbl_lines[0].strip().strip("|").split("|")]
            data_rows = tbl_lines[2:]
            row_buf: list[str] = []
            row_bytes = 0

            def flush_table(rows_slice: list[str]) -> None:
                th = "".join(f"<th>{render_inline_md(c)}</th>" for c in header_cells)
                trs: list[str] = []
                for r in rows_slice:
                    cells = [c.strip() for c in r.strip().strip("|").split("|")]
                    tds = "".join(f"<td>{render_inline_md(c)}</td>" for c in cells)
                    trs.append(f"<tr>{tds}</tr>")
                blocks.append(f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>")

            for r in data_rows:
                rb = len(r.encode("utf-8")) + 48
                if row_buf and row_bytes + rb > 2200:
                    flush_table(row_buf)
                    row_buf = [r]
                    row_bytes = rb
                else:
                    row_buf.append(r)
                    row_bytes += rb
            if row_buf or not data_rows:
                flush_table(row_buf)
            continue

        # Unordered / ordered list item (emit per-item so long lists shard smoothly)
        li_m = re.match(r"^(?:[-*+]|\d+\.)\s+(.*)$", stripped)
        if li_m:
            items: list[str] = []
            items_bytes = 0
            while i < n:
                s = lines[i].strip()
                m2 = re.match(r"^(?:[-*+]|\d+\.)\s+(.*)$", s)
                if not m2:
                    break
                rendered = f"<li>{render_inline_md(m2.group(1))}</li>"
                rb = len(rendered.encode("utf-8"))
                if items and items_bytes + rb > 1800:
                    blocks.append(f"<ul>{''.join(items)}</ul>")
                    items = [rendered]
                    items_bytes = rb
                else:
                    items.append(rendered)
                    items_bytes += rb
                i += 1
            if items:
                blocks.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Blockquote line(s)
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_text = " ".join(x for x in q_lines if x)
            if q_text:
                blocks.append(f"<blockquote><p>{render_inline_md(q_text)}</p></blockquote>")
            continue

        # Regular paragraph
        p_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "```", ">", "|", "<!--"))
                or re.match(r"^(?:[-*+]|\d+\.)\s+", nxt)
            ):
                break
            p_lines.append(nxt)
            i += 1
        blocks.append(f"<p>{render_inline_md(' '.join(p_lines))}</p>")

    return blocks


def split_oversized_block(block: str, max_bytes: int) -> list[str]:
    """Safely split any single HTML block larger than max_bytes into plain escaped <pre> chunks."""
    if len(block.encode("utf-8")) <= max_bytes:
        return [block]
    # Strip tags to plain text and re-wrap cleanly in <pre> chunks under max_bytes
    plain = html.unescape(re.sub(r"<[^>]+>", "", block))
    parts: list[str] = []
    cur: list[str] = []
    cur_b = 0
    limit = max(512, max_bytes - 48)
    for word in plain.split(" "):
        piece = html.escape(word)
        pb = len(piece.encode("utf-8")) + 1
        if pb > limit:
            if cur:
                parts.append(f"<p>{' '.join(cur)}</p>")
                cur = []
                cur_b = 0
            # Hard-slice very long contiguous token on UTF-8 boundaries
            raw_w = word.encode("utf-8")
            step = max(256, limit // 2)
            for off in range(0, len(raw_w), step):
                seg = raw_w[off : off + step].decode("utf-8", errors="ignore")
                parts.append(f"<pre>{html.escape(seg)}</pre>")
            continue
        if cur and cur_b + pb > limit:
            parts.append(f"<p>{' '.join(cur)}</p>")
            cur = [piece]
            cur_b = pb
        else:
            cur.append(piece)
            cur_b += pb
    if cur:
        parts.append(f"<p>{' '.join(cur)}</p>")
    return parts


def code_lines_to_shards(
    text: str,
    *,
    slug: str,
    doc_title: str,
    source_rel: str,
    group: str,
    base_url: str,
) -> list[tuple[str, str, ShardRecord]]:
    """Shard raw LaTeX/Python source losslessly into <pre><code> pages strictly <= 6,000 bytes."""
    lines = text.splitlines()
    raw_chunks: list[list[str]] = []

    # Reserve generous envelope for worst-case header + canonical + nav + title + <pre><code>
    sample_nav = format_nav(f"{slug}-99.html", f"{slug}-99.html", (f"idx-{group}.html", "Section"))
    sample_page = wrap_html_page(
        title=f"{doc_title} (Part 99/99) - OMR",
        canonical_url=f"{base_url}/{slug}-99.html",
        nav_html=sample_nav,
        body_html=f"<h1>{html.escape(doc_title)} (99/99)</h1><p>Source: <code>{html.escape(source_rel)}</code></p><pre><code></code></pre>",
    )
    overhead = len(sample_page.encode("utf-8")) + 64
    payload_budget = SOFT_HTML_TARGET - overhead

    cur: list[str] = []
    cur_b = 0
    for ln in lines:
        esc_ln = html.escape(ln)
        b = len(esc_ln.encode("utf-8")) + 1
        if b > payload_budget:
            if cur:
                raw_chunks.append(cur)
                cur = []
                cur_b = 0
            # Split extra-long source line safely
            raw_b = ln.encode("utf-8")
            step = max(256, payload_budget // 3)
            for off in range(0, len(raw_b), step):
                raw_chunks.append([raw_b[off : off + step].decode("utf-8", errors="ignore")])
            continue
        if cur and cur_b + b > payload_budget:
            raw_chunks.append(cur)
            cur = [ln]
            cur_b = b
        else:
            cur.append(ln)
            cur_b += b
    if cur or not raw_chunks:
        raw_chunks.append(cur)

    total = len(raw_chunks)
    emitted: list[tuple[str, str, ShardRecord]] = []
    for idx, chunk_lines in enumerate(raw_chunks, 1):
        fname = f"{slug}-{idx:02d}.html"
        prev_href = f"{slug}-{idx - 1:02d}.html" if idx > 1 else None
        next_href = f"{slug}-{idx + 1:02d}.html" if idx < total else None
        nav = format_nav(prev_href, next_href, (f"idx-{group}.html", "Section"))
        part_title = f"{doc_title} ({idx}/{total})"
        code_html = html.escape("\n".join(chunk_lines))
        body = (
            f"<h1>{html.escape(part_title)}</h1>"
            f"<p>Source: <code>{html.escape(source_rel)}</code></p>"
            f"<pre><code>{code_html}</code></pre>"
        )
        page_html = wrap_html_page(
            title=f"{part_title} - OMR",
            canonical_url=f"{base_url}/{fname}",
            nav_html=nav,
            body_html=body,
        )
        byte_len = len(page_html.encode("utf-8"))
        assert byte_len <= MAX_HTML_BYTES, f"{fname} exceeded {MAX_HTML_BYTES} bytes ({byte_len})"
        emitted.append(
            (
                fname,
                page_html,
                ShardRecord(
                    filename=fname,
                    title=part_title,
                    source_rel=source_rel,
                    group=group,
                    part_num=idx,
                    total_parts=total,
                    byte_len=byte_len,
                ),
            )
        )
    return emitted


def markdown_to_shards(
    text: str,
    *,
    slug: str,
    doc_title: str,
    source_rel: str,
    group: str,
    base_url: str,
) -> list[tuple[str, str, ShardRecord]]:
    """Shard Markdown into semantic HTML pages strictly <= 6,000 bytes."""
    sample_nav = format_nav(f"{slug}-99.html", f"{slug}-99.html", (f"idx-{group}.html", "Section"))
    sample_page = wrap_html_page(
        title=f"{doc_title} (99/99) - OMR",
        canonical_url=f"{base_url}/{slug}-99.html",
        nav_html=sample_nav,
        body_html=f"<h1>{html.escape(doc_title)} (99/99)</h1><p>Source: <code>{html.escape(source_rel)}</code></p>",
    )
    overhead = len(sample_page.encode("utf-8")) + 64
    payload_budget = SOFT_HTML_TARGET - overhead

    raw_blocks = markdown_to_blocks(text)
    blocks: list[str] = []
    for blk in raw_blocks:
        blocks.extend(split_oversized_block(blk, payload_budget))

    grouped: list[list[str]] = []
    cur: list[str] = []
    cur_b = 0
    for blk in blocks:
        b = len(blk.encode("utf-8")) + 1
        if cur and cur_b + b > payload_budget:
            grouped.append(cur)
            cur = [blk]
            cur_b = b
        else:
            cur.append(blk)
            cur_b += b
    if cur or not grouped:
        grouped.append(cur)

    total = len(grouped)
    emitted: list[tuple[str, str, ShardRecord]] = []
    for idx, blk_list in enumerate(grouped, 1):
        fname = f"{slug}-{idx:02d}.html"
        prev_href = f"{slug}-{idx - 1:02d}.html" if idx > 1 else None
        next_href = f"{slug}-{idx + 1:02d}.html" if idx < total else None
        nav = format_nav(prev_href, next_href, (f"idx-{group}.html", "Section"))
        part_title = f"{doc_title} ({idx}/{total})"
        body = (
            f"<h1>{html.escape(part_title)}</h1>"
            f"<p>Source: <code>{html.escape(source_rel)}</code></p>\n"
            + "\n".join(blk_list)
        )
        page_html = wrap_html_page(
            title=f"{part_title} - OMR",
            canonical_url=f"{base_url}/{fname}",
            nav_html=nav,
            body_html=body,
        )
        byte_len = len(page_html.encode("utf-8"))
        assert byte_len <= MAX_HTML_BYTES, f"{fname} exceeded {MAX_HTML_BYTES} bytes ({byte_len})"
        emitted.append(
            (
                fname,
                page_html,
                ShardRecord(
                    filename=fname,
                    title=part_title,
                    source_rel=source_rel,
                    group=group,
                    part_num=idx,
                    total_parts=total,
                    byte_len=byte_len,
                ),
            )
        )
    return emitted


def build_section_indexes(
    group: str,
    shards: list[ShardRecord],
    base_url: str,
) -> list[tuple[str, str]]:
    """Build one or more <= 6,000-byte section index pages (idx-<group>.html, idx-<group>-02.html, ...)."""
    section_title = SECTION_LABELS.get(group, group.title())
    items = [
        f'<li><a href="{html.escape(s.filename, quote=True)}">{html.escape(s.title)}</a> ({s.byte_len} B)</li>'
        for s in shards
    ]
    sample_nav = format_nav(f"idx-{group}-99.html", f"idx-{group}-99.html")
    sample_page = wrap_html_page(
        title=f"{section_title} (99/99) - OMR",
        canonical_url=f"{base_url}/idx-{group}-99.html",
        nav_html=sample_nav,
        body_html=f"<h1>{html.escape(section_title)} (99/99)</h1><ul></ul>",
    )
    budget = SOFT_HTML_TARGET - len(sample_page.encode("utf-8")) - 64

    pages_items: list[list[str]] = []
    cur: list[str] = []
    cur_b = 0
    for li in items:
        b = len(li.encode("utf-8")) + 1
        if cur and cur_b + b > budget:
            pages_items.append(cur)
            cur = [li]
            cur_b = b
        else:
            cur.append(li)
            cur_b += b
    if cur or not pages_items:
        pages_items.append(cur)

    total = len(pages_items)
    out: list[tuple[str, str]] = []
    for idx, li_list in enumerate(pages_items, 1):
        fname = f"idx-{group}.html" if idx == 1 else f"idx-{group}-{idx:02d}.html"
        prev_href = (f"idx-{group}.html" if idx == 2 else f"idx-{group}-{idx - 1:02d}.html") if idx > 1 else None
        next_href = f"idx-{group}-{idx + 1:02d}.html" if idx < total else None
        nav = format_nav(prev_href, next_href)
        heading = section_title if total == 1 else f"{section_title} ({idx}/{total})"
        body = f"<h1>{html.escape(heading)}</h1><ul>\n" + "\n".join(li_list) + "\n</ul>"
        page_html = wrap_html_page(
            title=f"{heading} - OMR",
            canonical_url=f"{base_url}/{fname}",
            nav_html=nav,
            body_html=body,
        )
        assert len(page_html.encode("utf-8")) <= MAX_HTML_BYTES, f"{fname} exceeded {MAX_HTML_BYTES} B"
        out.append((fname, page_html))
    return out


def build_root_index(
    all_shards: list[ShardRecord],
    section_counts: dict[str, int],
    base_url: str,
    has_code_bundle: bool,
) -> str:
    first_by_source: dict[str, ShardRecord] = {}
    for s in all_shards:
        if s.part_num == 1 and s.source_rel not in first_by_source:
            first_by_source[s.source_rel] = s

    doc_lis: list[str] = []
    for rel, _slug, title, _grp in CORE_DOC_SPECS:
        rec = first_by_source.get(rel)
        if rec:
            doc_lis.append(
                f'<li><a href="{html.escape(rec.filename, quote=True)}">{html.escape(title)}</a> '
                f"({rec.total_parts} shards)</li>"
            )

    sec_lis = [
        f'<li><a href="idx-{grp}.html">{html.escape(SECTION_LABELS[grp])}</a> ({section_counts.get(grp, 0)} shards)</li>'
        for grp in ("docs", "logbook", "paper", "proofs")
        if section_counts.get(grp, 0) > 0
    ]

    bundle_links = [
        '<li><a href="llms.txt">llms.txt</a> (llmstxt.org index)</li>',
        '<li><a href="llms-full.txt">llms-full.txt</a> (consolidated research &amp; proof bundle)</li>',
    ]
    if has_code_bundle:
        bundle_links.append('<li><a href="GEMINI_CODE_BUNDLE.md">GEMINI_CODE_BUNDLE.md</a> (consolidated src/tests/scripts)</li>')
    bundle_links.append('<li><a href="sitemap.txt">sitemap.txt</a> (plain-text crawl manifest)</li>')

    body = (
        "<h1>Operational Metacognition Research</h1>"
        "<p>Zero-chrome static HTML mirror of <code>Operational-Metacognition-Research</code> "
        "(<code>zoe-mode v2.6.0</code>). Every HTML page is strictly &lt;= 6,000 bytes for single-fetch reading. "
        "Core invariant: <code>measurement != evidence != belief update != action</code>.</p>"
        "<h2>Full Bundles &amp; Indexes</h2>"
        f"<ul>{''.join(bundle_links)}</ul>"
        "<h2>Section Indexes</h2>"
        f"<ul>{''.join(sec_lis)}</ul>"
        "<h2>Core Documents (Part 1 Entrypoints)</h2>"
        f"<ul>{''.join(doc_lis)}</ul>"
    )
    page_html = wrap_html_page(
        title="Operational Metacognition Research - Static Mirror",
        canonical_url=f"{base_url}/",
        nav_html='<a href="index.html">Index</a> | <a href="llms.txt">llms.txt</a> | <a href="sitemap.txt">sitemap.txt</a>',
        body_html=body,
    )
    assert len(page_html.encode("utf-8")) <= MAX_HTML_BYTES, (
        f"index.html exceeded {MAX_HTML_BYTES} bytes ({len(page_html.encode('utf-8'))})"
    )
    return page_html


def verify_site(out_dir: Path, base_url: str) -> dict[str, int]:
    html_files = sorted(out_dir.glob("*.html"))
    if not html_files:
        raise RuntimeError(f"No HTML files found in {out_dir}")

    max_seen = 0
    max_name = ""
    href_re = re.compile(r'href="([^"]+)"')
    for hf in html_files:
        raw = hf.read_bytes()
        sz = len(raw)
        if sz > max_seen:
            max_seen = sz
            max_name = hf.name
        if sz > MAX_HTML_BYTES:
            raise RuntimeError(f"HTML shard budget exceeded: {hf.name} is {sz} bytes (> {MAX_HTML_BYTES})")
        text = raw.decode("utf-8")
        for href in href_re.findall(text):
            if href.startswith(("https://", "http://", "mailto:", "#")):
                continue
            target = out_dir / href
            if not target.is_file():
                raise RuntimeError(f"Broken relative link in {hf.name}: {href}")

    for required in ("index.html", "robots.txt", "sitemap.txt", "llms.txt", "llms-full.txt"):
        if not (out_dir / required).is_file():
            raise RuntimeError(f"Missing required mirror file: {required}")

    base = base_url.rstrip("/")
    # Verify every base_url link inside site/llms.txt and site/sitemap.txt resolves to a real emitted file
    llms_text = (out_dir / "llms.txt").read_text(encoding="utf-8")
    for url in re.findall(r"\((https?://[^)\s]+)\)", llms_text):
        if url.startswith(base + "/"):
            rel = url[len(base) + 1 :]
            if rel and not (out_dir / rel).is_file():
                raise RuntimeError(f"Broken llms.txt mirror URL (missing in site/): {url}")

    sitemap_lines = [
        ln.strip()
        for ln in (out_dir / "sitemap.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for url in sitemap_lines:
        if not url.startswith(base):
            raise RuntimeError(f"Unexpected sitemap URL prefix: {url}")
        rel = url[len(base) :].lstrip("/")
        if rel and not (out_dir / rel).is_file():
            raise RuntimeError(f"Broken sitemap.txt URL (missing in site/): {url}")

    return {
        "html_count": len(html_files),
        "max_html_bytes": max_seen,
        "max_html_name": max_name,
        "sitemap_urls": len(sitemap_lines),
    }


def default_repo_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if script_dir.name == "scripts" and (script_dir.parent / "README.md").exists():
        return script_dir.parent
    return Path.cwd().resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build zero-chrome <= 6,000-byte sharded static HTML mirror for Operational-Metacognition-Research."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument("--out-dir", type=Path, default=Path("site"))
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SITE_BASE_URL", DEFAULT_BASE_URL),
    )
    parser.add_argument(
        "--cname",
        default=os.environ.get("SITE_CNAME", ""),
        help="Optional custom domain to write into site/CNAME (omitted unless set).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Assert every HTML file <= 6,000 bytes and zero broken internal/llms.txt/sitemap.txt links.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir.is_absolute() else (repo_root / args.out_dir).resolve()
    dist_dir = args.dist_dir.resolve() if args.dist_dir.is_absolute() else (repo_root / args.dist_dir).resolve()
    base_url = args.base_url.rstrip("/")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_shards: list[ShardRecord] = []
    by_group: dict[str, list[ShardRecord]] = {"docs": [], "logbook": [], "paper": [], "proofs": []}
    written_html_names: list[str] = []

    # 1. Core documentation, logbook, paper, and verifiers
    for rel, slug, title, group in CORE_DOC_SPECS:
        src_path = repo_root / rel
        if not src_path.is_file():
            continue
        text = read_normalized_text(src_path)
        if src_path.suffix.lower() == ".md":
            shards = markdown_to_shards(
                text, slug=slug, doc_title=title, source_rel=rel, group=group, base_url=base_url
            )
        else:
            shards = code_lines_to_shards(
                text, slug=slug, doc_title=title, source_rel=rel, group=group, base_url=base_url
            )
        for fname, page_html, rec in shards:
            (out_dir / fname).write_text(page_html, encoding="utf-8", newline="\n")
            all_shards.append(rec)
            by_group[group].append(rec)
            written_html_names.append(fname)

    # 2. All SymPy proof scripts in proofs/
    proofs_dir = repo_root / "proofs"
    if proofs_dir.is_dir():
        for pf in sorted(proofs_dir.glob("*.py")):
            rel = pf.relative_to(repo_root).as_posix()
            slug = proof_slug(rel)
            text = read_normalized_text(pf)
            shards = code_lines_to_shards(
                text, slug=slug, doc_title=pf.name, source_rel=rel, group="proofs", base_url=base_url
            )
            for fname, page_html, rec in shards:
                (out_dir / fname).write_text(page_html, encoding="utf-8", newline="\n")
                all_shards.append(rec)
                by_group["proofs"].append(rec)
                written_html_names.append(fname)

    # 3. Section indexes (each <= 6,000 B)
    section_counts = {g: len(v) for g, v in by_group.items()}
    for grp in ("docs", "logbook", "paper", "proofs"):
        if not by_group[grp]:
            continue
        for fname, page_html in build_section_indexes(grp, by_group[grp], base_url):
            (out_dir / fname).write_text(page_html, encoding="utf-8", newline="\n")
            written_html_names.append(fname)

    # 4. Sync llms.txt, llms-full.txt, and GEMINI_CODE_BUNDLE.md into site/
    llms_src = dist_dir / "llms.txt" if (dist_dir / "llms.txt").is_file() else repo_root / "llms.txt"
    if llms_src.is_file():
        (out_dir / "llms.txt").write_text(
            read_normalized_text(llms_src), encoding="utf-8", newline="\n"
        )
    else:
        (out_dir / "llms.txt").write_text(
            f"# Operational Metacognition Research\n\n- [Index]({base_url}/index.html)\n",
            encoding="utf-8",
            newline="\n",
        )

    full_src = (
        dist_dir / "llms-full.txt"
        if (dist_dir / "llms-full.txt").is_file()
        else dist_dir / "GEMINI_RESEARCH_BUNDLE.md"
    )
    if full_src.is_file():
        (out_dir / "llms-full.txt").write_text(
            read_normalized_text(full_src), encoding="utf-8", newline="\n"
        )
    else:
        (out_dir / "llms-full.txt").write_text(
            read_normalized_text(repo_root / "README.md"), encoding="utf-8", newline="\n"
        )

    code_src = dist_dir / "GEMINI_CODE_BUNDLE.md"
    has_code_bundle = code_src.is_file()
    if has_code_bundle:
        (out_dir / "GEMINI_CODE_BUNDLE.md").write_text(
            read_normalized_text(code_src), encoding="utf-8", newline="\n"
        )

    # 5. Root index.html (<= 6,000 B)
    index_html = build_root_index(all_shards, section_counts, base_url, has_code_bundle)
    (out_dir / "index.html").write_text(index_html, encoding="utf-8", newline="\n")
    written_html_names.append("index.html")

    # 6. robots.txt & plain-text sitemap.txt
    robots = f"User-agent: *\nAllow: /\nSitemap: {base_url}/sitemap.txt\n"
    (out_dir / "robots.txt").write_text(robots, encoding="utf-8", newline="\n")

    sitemap_urls = [f"{base_url}/"]
    for fname in sorted(set(written_html_names)):
        if fname != "index.html":
            sitemap_urls.append(f"{base_url}/{fname}")
    sitemap_urls.append(f"{base_url}/llms.txt")
    sitemap_urls.append(f"{base_url}/llms-full.txt")
    if has_code_bundle:
        sitemap_urls.append(f"{base_url}/GEMINI_CODE_BUNDLE.md")
    (out_dir / "sitemap.txt").write_text("\n".join(sitemap_urls) + "\n", encoding="utf-8", newline="\n")

    if args.cname.strip():
        (out_dir / "CNAME").write_text(args.cname.strip() + "\n", encoding="utf-8", newline="\n")

    summary = verify_site(out_dir, base_url) if args.verify else {
        "html_count": len(set(written_html_names)),
        "max_html_bytes": max((out_dir / n).stat().st_size for n in set(written_html_names)),
        "max_html_name": max(set(written_html_names), key=lambda n: (out_dir / n).stat().st_size),
        "sitemap_urls": len(sitemap_urls),
    }
    print(
        f"=== STATIC MIRROR COMPLETE: {out_dir} ===\n"
        f"HTML pages: {summary['html_count']} | "
        f"Max HTML page: {summary['max_html_bytes']} B ({summary['max_html_name']}, limit={MAX_HTML_BYTES} B) | "
        f"Sitemap URLs: {summary['sitemap_urls']} | Base URL: {base_url}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
