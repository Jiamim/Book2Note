#!/usr/bin/env python3
"""
Merge per-volume PDFs, compute exact global page numbers, re-render TOC with exact page numbers,
wire clickable internal PDF links (TOC + Overview navigation table), stamp clean running headers/footers
(leaving Page 1 Cover 100% full-bleed clean!), inject 3-level PDF bookmarks, and build + validate EPUB 3.3.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import mimetypes
import posixpath
import re
import subprocess
import uuid
import zipfile
from pathlib import Path

import pymupdf as fitz
from lxml import etree

ROOT_DIR = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT_DIR / "读书笔记"
BUILD_DIR = ROOT_DIR / ".build"
PARTS_DIR = BUILD_DIR / "pdf_parts"
OPT_IMG_DIR = BUILD_DIR / "opt_images"
EPUB_STAGE = BUILD_DIR / "epub_stage"
PREVIEW_DIR = BUILD_DIR / "pdf_previews"
FONT_PACKAGES = Path(__file__).resolve().parent / "node_modules" / "@fontsource"

FINAL_PDF = NOTES_DIR / "AI药物发现端到端管线_完整技术笔记合订本.pdf"
FINAL_EPUB = NOTES_DIR / "AI药物发现端到端管线_完整技术笔记合订本.epub"


def finalize_and_audit_pdf(meta: dict) -> dict:
    pdf_headings = meta["pdfHeadings"]
    chapters = meta["epubManifestChapters"]

    # Step 1: Measure draft Cover+TOC page count and read EXACT Chromium link-probe coordinates for every H1/H2/H3!
    draft_cover_doc = fitz.open(str(PARTS_DIR / "part_00_cover_toc.pdf"))
    cover_toc_pages = len(draft_cover_doc)
    draft_cover_doc.close()

    vol_start_page: dict[str, int] = {}
    hid_locations: dict[str, tuple[int, float]] = {}  # hid -> (1-based global_page, y_top_pt)
    running_offset = cover_toc_pages  # 0-based page index where vol-00 starts

    for ch in chapters:
        idx = int(ch["idx"])
        part_path = PARTS_DIR / f"part_{idx + 1:02d}_{ch['id']}.pdf"
        pdoc = fitz.open(str(part_path))
        vol_start_page[ch["id"]] = running_offset + 1  # 1-based global page number
        for local_p in range(len(pdoc)):
            for lk in pdoc[local_p].get_links():
                uri = lk.get("uri", "")
                if uri.startswith("https://internal.monograph/hid/"):
                    hid = uri.split("/hid/", 1)[1]
                    r = lk["from"]
                    # When CSS break-after:avoid pushes a heading to local_p+1, Chromium can leave a ghost box on local_p;
                    # taking the last valid box lands on the actual rendered heading on local_p+1!
                    if r.width > 1.0 and r.height > 2.0:
                        hid_locations[hid] = (running_offset + local_p + 1, max(0.0, float(r.y0) - 8.0))
        running_offset += len(pdoc)
        pdoc.close()

    # Step 2: Build 100% coordinate-exact 3-level PDF Bookmark Tree and TOC metadata!
    toc_entries: list[list] = [
        [1, "封面（Cover）", 1],
        [1, "全书总目录（Table of Contents）", 2],
    ]
    toc_for_html: list[dict] = []
    last_lvl = 1

    for h in pdf_headings:
        cid = h["chapterId"]
        hid = h["id"]
        lvl = int(h["level"])
        title = h["title"].strip()
        if not title:
            continue
        global_page, y_pt = hid_locations.get(hid, (vol_start_page[cid], 0.0))
        safe_lvl = min(lvl, last_lvl + 1)
        toc_entries.append([safe_lvl, title, global_page, {"kind": fitz.LINK_GOTO, "page": global_page - 1, "to": fitz.Point(42.5, y_pt)}])
        last_lvl = safe_lvl
        if lvl <= 2:
            toc_for_html.append({"level": lvl, "id": hid, "title": title, "page": global_page})

    # Step 3: Re-render Cover+TOC HTML -> PDF with exact final page numbers!
    (BUILD_DIR / "toc_pages.json").write_text(json.dumps(toc_for_html, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(
        ["node", str(Path(__file__).with_name("build_pdf_and_epub.js")), "cover"],
        check=True,
    )
    final_cover_doc = fitz.open(str(PARTS_DIR / "part_00_cover_toc.pdf"))
    assert len(final_cover_doc) == cover_toc_pages, (
        f"TOC page count shifted ({cover_toc_pages} -> {len(final_cover_doc)})"
    )

    # Also save crisp Page 1 Cover PNG for EPUB 3.3 bookshelf cover-image!
    cover_png_path = EPUB_STAGE / "images" / "book_cover.png"
    cover_png_path.parent.mkdir(parents=True, exist_ok=True)
    final_cover_doc[0].get_pixmap(dpi=150).save(str(cover_png_path))

    # Step 4: Merge Cover+TOC + all 18 volume PDFs into a single master PDF
    merged = fitz.open()
    merged.insert_pdf(final_cover_doc)
    final_cover_doc.close()

    def clean_running_title(raw_title: str) -> str:
        # Strip trailing English parenthetical like '（Ligand-based Screening: Machine Learning）' only when long, never mid-word!
        if len(raw_title) > 36:
            cleaned = re.sub(r"（[A-Za-z][^）]*）$", "", raw_title).strip()
            if cleaned:
                return cleaned
        return raw_title

    page_vol_title: dict[int, str] = {}
    for p_i in range(1, cover_toc_pages):
        page_vol_title[p_i] = "全书总目录（Table of Contents）"

    cur_p = cover_toc_pages
    for ch in chapters:
        idx = int(ch["idx"])
        part_path = PARTS_DIR / f"part_{idx + 1:02d}_{ch['id']}.pdf"
        pdoc = fitz.open(str(part_path))
        merged.insert_pdf(pdoc)
        rtitle = clean_running_title(ch["title"])
        for k in range(len(pdoc)):
            page_vol_title[cur_p + k] = rtitle
        cur_p += len(pdoc)
        pdoc.close()

    total_pages = len(merged)

    # Step 5: Convert internal URI links into exact (page, y) LINK_GOTO jumps & remove temporary hid/ probe links!
    internal_links_wired = 0
    for pno in range(total_pages):
        page = merged[pno]
        for lk in list(page.get_links()):
            uri = lk.get("uri", "")
            if uri.startswith("https://internal.monograph/hid/"):
                page.delete_link(lk)
            elif uri.startswith("https://internal.monograph/tochid/"):
                hid = uri.split("/tochid/", 1)[1]
                target_pg, target_y = hid_locations.get(hid, (1, 0.0))
                page.delete_link(lk)
                page.insert_link({
                    "kind": fitz.LINK_GOTO,
                    "from": lk["from"],
                    "page": max(0, min(total_pages - 1, target_pg - 1)),
                    "to": fitz.Point(42.5, target_y),
                })
                internal_links_wired += 1
            elif uri.startswith("https://internal.monograph/page/"):
                target_pg = int(uri.rsplit("/", 1)[1])
                page.delete_link(lk)
                page.insert_link({
                    "kind": fitz.LINK_GOTO,
                    "from": lk["from"],
                    "page": max(0, min(total_pages - 1, target_pg - 1)),
                    "to": fitz.Point(0, 0),
                })
                internal_links_wired += 1
            elif uri.startswith("https://internal.monograph/vol-"):
                vol_id = uri.rsplit("/", 1)[1]
                if vol_id in vol_start_page:
                    target_pg = vol_start_page[vol_id]
                    page.delete_link(lk)
                    page.insert_link({
                        "kind": fitz.LINK_GOTO,
                        "from": lk["from"],
                        "page": target_pg - 1,
                        "to": fitz.Point(0, 0),
                    })
                    internal_links_wired += 1

    # Step 6: Stamp clean academic running headers & footers on pages 2..total_pages (auto-sizing font so zero titles ever truncate!)
    def measure_mixed_width(text: str, size: float) -> float:
        w = 0.0
        for run in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+", text):
            if ord(run[0]) < 128:
                w += fitz.get_text_length(run, fontname="helv", fontsize=size)
            else:
                w += len(run) * size
        return w

    def draw_mixed_header(pg, x_start: float, y_pos: float, text: str, max_width: float = 510.0, color=(0.39, 0.45, 0.55)):
        size = 7.5
        raw_w = measure_mixed_width(text, size)
        if raw_w > max_width:
            size = max(5.8, size * (max_width / raw_w))
        cur_x = x_start
        for run in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+", text):
            if ord(run[0]) < 128:
                pg.insert_text(fitz.Point(cur_x, y_pos), run, fontname="helv", fontsize=size, color=color)
                cur_x += fitz.get_text_length(run, fontname="helv", fontsize=size)
            else:
                pg.insert_text(fitz.Point(cur_x, y_pos), run, fontname="china-ss", fontsize=size, color=color)
                cur_x += len(run) * size

    for pno in range(1, total_pages):
        page = merged[pno]
        rect = page.rect  # 595 x 842 pt
        vtitle = page_vol_title.get(pno, "AI 药物发现端到端管线")
        shape = page.new_shape()
        shape.draw_line(fitz.Point(42.5, 34), fitz.Point(rect.width - 42.5, 34))
        shape.draw_line(fitz.Point(42.5, rect.height - 34), fitz.Point(rect.width - 42.5, rect.height - 34))
        shape.finish(color=(0.82, 0.86, 0.90), width=0.5)
        shape.commit()

        draw_mixed_header(page, 42.5, 29, f"AI 药物发现端到端流水线深度专著  |  {vtitle}", max_width=rect.width - 85.0)
        footer_right = f"Page {pno + 1} / {total_pages}"
        page.insert_text(
            fitz.Point(rect.width - 42.5 - fitz.get_text_length(footer_right, fontname="helv", fontsize=7.5), rect.height - 23),
            footer_right,
            fontname="helv",
            fontsize=7.5,
            color=(0.39, 0.45, 0.55),
        )

    merged.set_toc(toc_entries)
    merged.set_metadata({
        "title": "AI 药物发现端到端管线：完整技术笔记合订本",
        "subject": "化学信息学、QSAR、几何深度学习、蛋白质语言模型、三维扩散/流匹配生成与临床转化专著",
        "creator": "Monograph Typesetting Pipeline",
        "producer": "Chromium Paged Media + PyMuPDF",
    })

    # Audit every page before saving
    leaked_tokens = []
    replacement_pages = []
    for pno in range(total_pages):
        txt = merged[pno].get_text("text")
        if "�" in txt:
            replacement_pages.append(pno + 1)
        if "MATHINLINE" in txt or "MATHBLOCK" in txt or "CODESPAN" in txt or "ESCDOLLAR" in txt:
            leaked_tokens.append(pno + 1)

    merged.save(str(FINAL_PDF), garbage=3, deflate=True)

    # Render representative diagnostic PNGs for visual inspection
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in PREVIEW_DIR.glob("*.png"):
        old_png.unlink()

    interesting = {1: "p001_cover", 2: "p002_toc"}
    for pno in range(total_pages):
        txt = merged[pno].get_text("text")
        if "苯二氮" in txt and "ch01_benzodiazepine" not in "|".join(interesting.values()):
            interesting[pno + 1] = f"p{pno+1:03d}_ch01_benzodiazepine"
        if "Biowaiver" in txt and "ch04_bcs" not in "|".join(interesting.values()):
            interesting[pno + 1] = f"p{pno+1:03d}_ch04_bcs"
        if "CHEMBL6149740" in txt and "ch13_11col" not in "|".join(interesting.values()):
            interesting[pno + 1] = f"p{pno+1:03d}_ch13_11col"
        if "CAMEO22" in txt and "RoseTTAFold2" in txt and "ch12_bench" not in "|".join(interesting.values()):
            interesting[pno + 1] = f"p{pno+1:03d}_ch12_bench"

    previews = []
    for pg, tag in sorted(interesting.items()):
        out_p = PREVIEW_DIR / f"{tag}.png"
        merged[pg - 1].get_pixmap(dpi=150).save(str(out_p))
        previews.append(str(out_p))

    merged.close()
    assert not leaked_tokens, f"Leaked placeholder tokens on pages: {leaked_tokens}"
    assert not replacement_pages, f"U+FFFD replacement chars on pages: {replacement_pages}"

    return {
        "pdf_path": str(FINAL_PDF),
        "pdf_size_mb": round(FINAL_PDF.stat().st_size / (1024 * 1024), 2),
        "total_pages": total_pages,
        "bookmarks_count": len(toc_entries),
        "internal_goto_links": internal_links_wired,
        "previews": previews,
    }


def build_and_validate_epub(epub_chapters: list[dict], pdf_headings: list[dict]) -> dict:
    import shutil

    fonts_dir = EPUB_STAGE / "fonts"
    if fonts_dir.exists():
        shutil.rmtree(fonts_dir)
    fonts_dir.mkdir(parents=True, exist_ok=True)
    embedded_fonts: list[tuple[str, Path, str]] = []  # (rel_epub_href, disk_path, media_type)
    embedded_font_css_blocks: list[str] = []

    # 1. Embed STIX Two Math WOFF2 (403 KB, full OpenType MATH table + 4,605 glyphs) for true W3C MathML Core layout!
    stix2_w2 = FONT_PACKAGES / "stix-two-math/files/stix-two-math-latin-400-normal.woff2"
    if stix2_w2.is_file():
        dst_stix2 = fonts_dir / "STIXTwoMath-Regular.woff2"
        shutil.copy2(stix2_w2, dst_stix2)
        embedded_fonts.append(("fonts/STIXTwoMath-Regular.woff2", dst_stix2, "font/woff2"))
        embedded_font_css_blocks.append(
            """@font-face {
  font-family: "STIXTwoMathEmbedded";
  font-style: normal;
  font-weight: 400;
  src: url("../fonts/STIXTwoMath-Regular.woff2") format("woff2");
}"""
        )

    # 2. Embed Noto Sans SC (400 & 700 WOFF2 shards) as self-contained CJK fallback for Linux/container EPUB readers!
    noto_pkg_dir = FONT_PACKAGES / "noto-sans-sc"
    if noto_pkg_dir.is_dir():
        seen_woff2 = set()
        for weight_css in ("400.css", "700.css"):
            raw_css = (noto_pkg_dir / weight_css).read_text(encoding="utf-8")
            # Keep only woff2 src and rewrite ./files/xxx.woff2 -> ../fonts/xxx.woff2
            for m in re.finditer(r"@font-face\s*\{([^}]+)\}", raw_css):
                block = m.group(1)
                w2 = re.search(r"\./files/([a-z0-9\-]+\.woff2)", block)
                ur = re.search(r"unicode-range:\s*([^;]+);", block)
                wt = re.search(r"font-weight:\s*(\d+);", block)
                if not (w2 and ur and wt):
                    continue
                fname = w2.group(1)
                src_file = noto_pkg_dir / "files" / fname
                if not src_file.is_file():
                    continue
                if fname not in seen_woff2:
                    shutil.copy2(src_file, fonts_dir / fname)
                    embedded_fonts.append((f"fonts/{fname}", fonts_dir / fname, "font/woff2"))
                    seen_woff2.add(fname)
                embedded_font_css_blocks.append(
                    f"""@font-face {{
  font-family: "NotoSansSCEmbedded";
  font-style: normal;
  font-weight: {wt.group(1)};
  src: url("../fonts/{fname}") format("woff2");
  unicode-range: {ur.group(1)};
}}"""
                )

    epub_css = "\n".join(embedded_font_css_blocks) + """
/* EPUB 3.3 Adaptive Monograph Stylesheet */
body {
  font-family: "PingFang SC", "Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", "Microsoft YaHei", "NotoSansSCEmbedded", sans-serif;
  line-height: 1.72;
  margin: 0 auto;
  padding: 0.4em 0.6em;
  word-wrap: break-word;
  overflow-wrap: anywhere;
}
math {
  font-family: "STIXTwoMathEmbedded", "STIX Two Math", "Latin Modern Math", "Cambria Math", "NotoSansSCEmbedded", math;
}
[mathvariant="bold"] { font-weight: 700; font-style: normal; }
[mathvariant="monospace"] { font-family: "JetBrains Mono", Consolas, monospace; }
h1, h2, h3, h4 {
  line-height: 1.35;
  page-break-after: avoid;
  break-after: avoid;
  margin-top: 1.3em;
  margin-bottom: 0.5em;
}
h1 { font-size: 1.55em; border-left: 4px solid #0f766e; padding-left: 0.55em; }
h2 { font-size: 1.28em; border-bottom: 1px solid rgba(128, 128, 128, 0.35); padding-bottom: 0.22em; }
h3 { font-size: 1.1em; }
h4 { font-size: 1.0em; }
blockquote {
  margin: 0.9em 0;
  padding: 0.55em 0.9em;
  border-left: 3.5px solid #0284c7;
  background-color: rgba(128, 128, 128, 0.08);
  border-radius: 0 4px 4px 0;
}
code {
  font-family: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 0.88em;
  background-color: rgba(128, 128, 128, 0.12);
  padding: 0.1em 0.3em;
  border-radius: 3px;
}
pre.code-block {
  font-family: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 0.8em;
  line-height: 1.45;
  padding: 0.75em;
  border: 1px solid rgba(128, 128, 128, 0.3);
  background-color: rgba(128, 128, 128, 0.07);
  border-radius: 5px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  word-break: break-word;
}
pre.code-block code { background: transparent; padding: 0; }
pre.ascii-diagram { font-size: 0.68em; line-height: 1.25; white-space: pre; overflow-x: auto; }
.hljs-keyword, .hljs-selector-tag { color: #be123c; font-weight: bold; }
.hljs-string, .hljs-doctag { color: #047857; }
.hljs-title, .hljs-section, .hljs-function { color: #1d4ed8; font-weight: bold; }
.hljs-comment, .hljs-quote { opacity: 0.72; font-style: italic; }
.hljs-number, .hljs-literal { color: #b45309; }
.math-block { margin: 0.85em 0; text-align: center; overflow-x: auto; }
.table-wrap { width: 100%; overflow-x: auto; margin: 0.9em 0; }
table { width: 100%; border-collapse: collapse; font-size: 0.86em; line-height: 1.45; }
table.tbl-ultrawide { font-size: 0.76em; }
th, td { border: 1px solid rgba(128, 128, 128, 0.38); padding: 0.38em 0.48em; vertical-align: top; }
table.tbl-normal th:first-child, table.tbl-normal td:first-child { min-width: 6.2em; word-break: normal; }
table.tbl-wide th:first-child, table.tbl-wide td:first-child { min-width: 4.8em; word-break: normal; }
th { background-color: rgba(128, 128, 128, 0.14); font-weight: bold; }
figure.book-figure { margin: 1.1em auto; text-align: center; page-break-inside: avoid; break-inside: avoid; }
figure.book-figure img { max-width: 100%; height: auto; }
figcaption.fig-caption { margin-top: 0.4em; font-size: 0.85em; opacity: 0.82; }
li.task-item { list-style: none; }
.checkbox { font-weight: bold; color: #0f766e; }
"""
    styles_dir = EPUB_STAGE / "styles"
    styles_dir.mkdir(parents=True, exist_ok=True)
    (styles_dir / "epub.css").write_text(epub_css, encoding="utf-8")

    xml_parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    all_images: dict[str, Path] = {}
    chapter_ids: dict[str, set[str]] = {}
    chapter_links: list[tuple[str, str]] = []

    for ch in epub_chapters:
        xhtml_path = EPUB_STAGE / ch["epubFile"]
        raw_bytes = xhtml_path.read_bytes()
        raw_str = raw_bytes.decode("utf-8")
        assert not any(tok in raw_str for tok in ("MATHINLINE", "MATHBLOCK", "CODESPAN", "ESCDOLLAR")), (
            f"Placeholder leak in {ch['epubFile']}"
        )
        # Ensure zero unparsed Markdown '**' emphasis outside <pre> and <code> and <math>
        prose_only = re.sub(r"<(?:pre|code|math)\b[\s\S]*?</(?:pre|code|math)>", "", raw_str)
        if "**" in prose_only:
            bad_snip = [ln.strip() for ln in prose_only.splitlines() if "**" in ln][:5]
            raise AssertionError(f"Unparsed '**' found in {ch['epubFile']}: {bad_snip}")
        root = etree.fromstring(raw_bytes, parser=xml_parser)

        ids_in_doc = set()
        dup_ids_in_doc = set()
        has_math_el = False
        has_svg_el = False
        for elem in root.iter():
            eid = elem.get("id")
            if eid:
                if eid in ids_in_doc:
                    dup_ids_in_doc.add(eid)
                ids_in_doc.add(eid)
            qn = etree.QName(elem)
            tag_local = qn.localname
            if qn.namespace == "http://www.w3.org/1998/Math/MathML" and tag_local == "math":
                has_math_el = True
            elif qn.namespace == "http://www.w3.org/2000/svg" and tag_local == "svg":
                has_svg_el = True
            elif tag_local == "img":
                src = elem.get("src", "")
                assert src and not src.startswith(("http://", "https://", "file://")), f"Invalid img src: {src}"
                norm_src = posixpath.normpath(src)
                opt_img = (OPT_IMG_DIR / norm_src).resolve()
                disk_img = opt_img if opt_img.exists() else (NOTES_DIR / norm_src).resolve()
                assert disk_img.exists(), f"Missing image {norm_src}"
                all_images[norm_src] = disk_img
            elif tag_local == "a":
                href = elem.get("href", "")
                if href and not href.startswith(("http://", "https://", "mailto:")):
                    chapter_links.append((ch["epubFile"], href))
        assert not dup_ids_in_doc, f"Duplicate XML IDs in {ch['epubFile']}: {dup_ids_in_doc}"
        ch["actualHasMath"] = has_math_el
        ch["actualHasSvg"] = has_svg_el
        chapter_ids[ch["epubFile"]] = ids_in_doc

    nav_items_html = []
    ncx_navpoints = []
    play_order = 1

    for ch in epub_chapters:
        ch_file = ch["epubFile"]
        ch_title = html.escape(ch["title"])
        sub_h2s = [h for h in pdf_headings if h["chapterId"] == ch["id"] and h["level"] == 2]
        if sub_h2s:
            sub_li = "\n".join(
                f'          <li><a href="{ch_file}#{html.escape(h["id"])}">{html.escape(h["title"])}</a></li>'
                for h in sub_h2s
            )
            nav_items_html.append(
                f'      <li>\n        <a href="{ch_file}">{ch_title}</a>\n        <ol>\n{sub_li}\n        </ol>\n      </li>'
            )
        else:
            nav_items_html.append(f'      <li><a href="{ch_file}">{ch_title}</a></li>')

        ncx_children = []
        ch_order = play_order
        play_order += 1
        for h in sub_h2s:
            ncx_children.append(
                f"""      <navPoint id="np-{play_order}" playOrder="{play_order}">
        <navLabel><text>{html.escape(h["title"])}</text></navLabel>
        <content src="{ch_file}#{html.escape(h["id"])}"/>
      </navPoint>"""
            )
            play_order += 1
        children_block = ("\n" + "\n".join(ncx_children) + "\n    ") if ncx_children else ""
        ncx_navpoints.append(
            f"""    <navPoint id="np-{ch_order}" playOrder="{ch_order}">
      <navLabel><text>{ch_title}</text></navLabel>
      <content src="{ch_file}"/>{children_block}</navPoint>"""
        )

    nav_xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="zh-CN" lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>目录 · AI 药物发现端到端管线深度技术专著</title>
  <link rel="stylesheet" type="text/css" href="styles/epub.css"/>
</head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>全书目录</h1>
    <ol>
{chr(10).join(nav_items_html)}
    </ol>
  </nav>
  <nav epub:type="landmarks" hidden="hidden">
    <h2>导览</h2>
    <ol>
      <li><a epub:type="cover" href="cover.xhtml">封面</a></li>
      <li><a epub:type="toc" href="nav.xhtml">全书目录</a></li>
      <li><a epub:type="bodymatter" href="ch00_overview.xhtml">全书导览与架构总图</a></li>
    </ol>
  </nav>
</body>
</html>"""
    (EPUB_STAGE / "nav.xhtml").write_text(nav_xhtml, encoding="utf-8")
    etree.fromstring(nav_xhtml.encode("utf-8"), parser=xml_parser)
    chapter_ids["nav.xhtml"] = {"toc"}

    cover_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="zh-CN" lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>封面 · AI 药物发现端到端管线深度技术专著</title>
  <link rel="stylesheet" type="text/css" href="styles/epub.css"/>
  <style type="text/css">
    body.cover-body { margin: 0; padding: 0; text-align: center; }
    .cover-wrap { margin: 0; padding: 0; height: 98vh; display: flex; align-items: center; justify-content: center; }
    .cover-wrap img { max-width: 100%; max-height: 98vh; width: auto; height: auto; object-fit: contain; }
  </style>
</head>
<body class="cover-body" epub:type="cover">
  <div class="cover-wrap">
    <img src="images/book_cover.png" alt="AI 药物发现端到端管线：完整技术笔记合订本"/>
  </div>
</body>
</html>"""
    (EPUB_STAGE / "cover.xhtml").write_text(cover_xhtml, encoding="utf-8")
    etree.fromstring(cover_xhtml.encode("utf-8"), parser=xml_parser)
    chapter_ids["cover.xhtml"] = set()
    cover_png = EPUB_STAGE / "images" / "book_cover.png"
    assert cover_png.is_file(), "book_cover.png was not generated before EPUB stage!"

    book_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, "https://monograph.local/ai-drug-discovery-pipelines-zh"))
    toc_ncx = f"""<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head>
    <meta name="dtb:uid" content="urn:uuid:{book_uuid}"/>
    <meta name="dtb:depth" content="2"/>
    <meta name="dtb:totalPageCount" content="0"/>
    <meta name="dtb:maxPageNumber" content="0"/>
  </head>
  <docTitle><text>AI 药物发现端到端管线：完整技术笔记合订本</text></docTitle>
  <navMap>
{chr(10).join(ncx_navpoints)}
  </navMap>
</ncx>"""
    (EPUB_STAGE / "toc.ncx").write_text(toc_ncx, encoding="utf-8")
    etree.fromstring(toc_ncx.encode("utf-8"), parser=xml_parser)

    broken_epub_links = []
    for src_doc, href in chapter_links:
        if "#" in href:
            target_doc, frag = href.split("#", 1)
            target_doc = target_doc or src_doc
            if target_doc not in chapter_ids or (frag and frag not in chapter_ids[target_doc]):
                broken_epub_links.append((src_doc, href))
        else:
            if href not in chapter_ids:
                broken_epub_links.append((src_doc, href))
    assert not broken_epub_links, f"Broken internal EPUB links: {broken_epub_links}"

    manifest_lines = [
        '    <item id="cover-page" href="cover.xhtml" media-type="application/xhtml+xml"/>',
        '    <item id="cover-img" href="images/book_cover.png" media-type="image/png" properties="cover-image"/>',
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css-main" href="styles/epub.css" media-type="text/css"/>',
    ]
    spine_lines = [
        '    <itemref idref="cover-page" linear="yes"/>',
        '    <itemref idref="nav" linear="yes"/>',
    ]

    for idx, ch in enumerate(epub_chapters):
        item_id = f"item-ch{idx:02d}"
        prop_list = []
        if ch.get("actualHasMath"):
            prop_list.append("mathml")
        if ch.get("actualHasSvg"):
            prop_list.append("svg")
        props = f' properties="{" ".join(prop_list)}"' if prop_list else ""
        manifest_lines.append(
            f'    <item id="{item_id}" href="{ch["epubFile"]}" media-type="application/xhtml+xml"{props}/>'
        )
        spine_lines.append(f'    <itemref idref="{item_id}"/>')

    for img_idx, (rel_img, disk_img) in enumerate(sorted(all_images.items())):
        mime, _ = mimetypes.guess_type(disk_img.name)
        mime = mime or "image/png"
        manifest_lines.append(
            f'    <item id="img-{img_idx:04d}" href="{html.escape(rel_img)}" media-type="{mime}"/>'
        )

    for f_idx, (rel_font, _, f_mime) in enumerate(embedded_fonts):
        manifest_lines.append(
            f'    <item id="font-{f_idx:04d}" href="{html.escape(rel_font)}" media-type="{f_mime}"/>'
        )

    modified_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    content_opf = f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="pub-id" xml:lang="zh-CN">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="pub-id">urn:uuid:{book_uuid}</dc:identifier>
    <dc:title>AI 药物发现端到端管线：完整技术笔记合订本</dc:title>
    <dc:language>zh-CN</dc:language>
    <dc:creator>AI Drug Discovery Technical Monograph</dc:creator>
    <dc:description>涵盖靶点遗传学、化学信息学、QSAR、图神经网络、蛋白质语言模型、三维扩散与流匹配生成及临床转化的完整技术专著（17卷全集）。</dc:description>
    <meta property="dcterms:modified">{modified_utc}</meta>
    <meta name="cover" content="cover-img"/>
  </metadata>
  <manifest>
{chr(10).join(manifest_lines)}
  </manifest>
  <spine toc="ncx">
{chr(10).join(spine_lines)}
  </spine>
</package>"""
    (EPUB_STAGE / "content.opf").write_text(content_opf, encoding="utf-8")
    etree.fromstring(content_opf.encode("utf-8"), parser=xml_parser)

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="EPUB/content.opf" media-type="application/epub+zip"/>
  </rootfiles>
</container>"""
    etree.fromstring(container_xml.encode("utf-8"), parser=xml_parser)

    if FINAL_EPUB.exists():
        FINAL_EPUB.unlink()

    with zipfile.ZipFile(FINAL_EPUB, "w") as zf:
        mime_info = zipfile.ZipInfo("mimetype")
        mime_info.compress_type = zipfile.ZIP_STORED
        mime_info.extra = b""
        zf.writestr(mime_info, b"application/epub+zip")
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.write(EPUB_STAGE / "content.opf", "EPUB/content.opf", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(EPUB_STAGE / "cover.xhtml", "EPUB/cover.xhtml", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(cover_png, "EPUB/images/book_cover.png", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(EPUB_STAGE / "nav.xhtml", "EPUB/nav.xhtml", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(EPUB_STAGE / "toc.ncx", "EPUB/toc.ncx", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(EPUB_STAGE / "styles/epub.css", "EPUB/styles/epub.css", compress_type=zipfile.ZIP_DEFLATED)
        for ch in epub_chapters:
            zf.write(EPUB_STAGE / ch["epubFile"], f"EPUB/{ch['epubFile']}", compress_type=zipfile.ZIP_DEFLATED)
        for rel_img, disk_img in sorted(all_images.items()):
            zf.write(disk_img, f"EPUB/{rel_img}", compress_type=zipfile.ZIP_DEFLATED)
        for rel_font, disk_font, _ in embedded_fonts:
            # Fonts (especially WOFF2) are already compressed; store cleanly
            zf.write(disk_font, f"EPUB/{rel_font}", compress_type=zipfile.ZIP_STORED)

    raw_epub_head = FINAL_EPUB.read_bytes()[:64]
    assert b"mimetypeapplication/epub+zip" in raw_epub_head, f"OCF mimetype header invalid: {raw_epub_head!r}"

    return {
        "epub_path": str(FINAL_EPUB),
        "epub_size_mb": round(FINAL_EPUB.stat().st_size / (1024 * 1024), 2),
        "xhtml_chapters_validated": len(epub_chapters) + 1,
        "unique_images_packed": len(all_images),
        "internal_links_verified": len(chapter_links),
    }


def main():
    meta = json.loads((BUILD_DIR / "headings.json").read_text(encoding="utf-8"))
    pdf_report = finalize_and_audit_pdf(meta)
    epub_report = build_and_validate_epub(meta["epubManifestChapters"], meta["pdfHeadings"])
    print(json.dumps({"pdf": pdf_report, "epub": epub_report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
