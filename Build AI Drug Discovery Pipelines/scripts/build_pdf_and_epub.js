#!/usr/bin/env node
/**
 * Per-volume high-speed Chromium CDP PDF renderer + strict EPUB 3.3 XHTML generator.
 * Renders vol-00..vol-17 PDFs (~1s each on a single warm headless Chromium session),
 * audits images/math/tables on every volume, and supports rendering Cover+TOC with exact page numbers.
 */
const fs = require("fs");
const path = require("path");
const http = require("http");
const { spawn } = require("child_process");
const WebSocket = global.WebSocket || require("ws");

const NODE_MODS = path.join(__dirname, "node_modules");
const MarkdownIt = require(path.join(NODE_MODS, "markdown-it"));
const katex = require(path.join(NODE_MODS, "katex"));
const hljs = require(path.join(NODE_MODS, "highlight.js"));

const ROOT_DIR = path.resolve(__dirname, "..");
const NOTES_DIR = path.join(ROOT_DIR, "读书笔记");
const BUILD_DIR = path.join(ROOT_DIR, ".build");
const PARTS_DIR = path.join(BUILD_DIR, "pdf_parts");
const OPT_IMG_DIR = path.join(BUILD_DIR, "opt_images");
const EPUB_STAGE = path.join(BUILD_DIR, "epub_stage");
const CHROME_BIN = process.env.CHROME_BIN || "chromium";

fs.mkdirSync(PARTS_DIR, { recursive: true });
fs.mkdirSync(EPUB_STAGE, { recursive: true });

const volFiles = fs
  .readdirSync(NOTES_DIR)
  .filter((f) => /^[0-9]{2}_.*\.md$/.test(f))
  .sort();

if (volFiles.length !== 17) {
  throw new Error(`Expected 17 volume files, got ${volFiles.length}`);
}

const chapterList = [
  { idx: 0, id: "vol-00", epubFile: "ch00_overview.xhtml", srcFile: "README.md", isOverview: true },
  ...volFiles.map((vf, i) => ({
    idx: i + 1,
    id: `vol-${String(i + 1).padStart(2, "0")}`,
    epubFile: `ch${String(i + 1).padStart(2, "0")}.xhtml`,
    srcFile: vf,
    isOverview: false,
  })),
];

const mdFileToVolId = new Map();
const mdFileToEpubFile = new Map();
mdFileToVolId.set("README.md", "vol-00");
mdFileToVolId.set("AI药物发现端到端管线_完整技术笔记合订本.md", "vol-00");
mdFileToEpubFile.set("README.md", "ch00_overview.xhtml");
mdFileToEpubFile.set("AI药物发现端到端管线_完整技术笔记合订本.md", "ch00_overview.xhtml");
for (const ch of chapterList) {
  mdFileToVolId.set(ch.srcFile, ch.id);
  mdFileToEpubFile.set(ch.srcFile, ch.epubFile);
}

function decodeHtmlEntities(s) {
  return s
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#36;/g, "$")
    .replace(/&#160;|&nbsp;/g, " ");
}

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function slugifyHeading(text, usedSlugs) {
  let base = text
    .toLowerCase()
    .replace(/<[^>]+>/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "");
  if (!base) base = "sec";
  let slug = base;
  let n = 2;
  while (usedSlugs.has(slug)) {
    slug = `${base}-${n++}`;
  }
  usedSlugs.add(slug);
  return slug;
}

const SCRIPT_BMP = {
  B: 0x212c, E: 0x2130, F: 0x2131, H: 0x210b, I: 0x2110,
  L: 0x2112, M: 0x2133, R: 0x211b, e: 0x212f, g: 0x210a, o: 0x2134,
};
const DBL_BMP = {
  C: 0x2102, H: 0x210d, N: 0x2115, P: 0x2119, Q: 0x211a, R: 0x211d, Z: 0x2124,
};
const GREEK_UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϴΣΤΥΦΧΨΩ∇";
const GREEK_LOWER = "αβγδεζηθικλμνξοπρςστυφχψω∂ϵϑϰϕϱϖ";

function mapMathvariantChar(ch, mv) {
  const cp = ch.codePointAt(0);
  if (mv === "bold") {
    if (ch >= "A" && ch <= "Z") return String.fromCodePoint(0x1d400 + (cp - 65));
    if (ch >= "a" && ch <= "z") return String.fromCodePoint(0x1d41a + (cp - 97));
    if (ch >= "0" && ch <= "9") return String.fromCodePoint(0x1d7ce + (cp - 48));
    const gu = GREEK_UPPER.indexOf(ch);
    if (gu !== -1) return String.fromCodePoint(0x1d6a8 + gu);
    const gl = GREEK_LOWER.indexOf(ch);
    if (gl !== -1) return String.fromCodePoint(0x1d6c2 + gl);
  } else if (mv === "bold-italic") {
    if (ch >= "A" && ch <= "Z") return String.fromCodePoint(0x1d468 + (cp - 65));
    if (ch >= "a" && ch <= "z") return String.fromCodePoint(0x1d482 + (cp - 97));
    if (ch >= "0" && ch <= "9") return String.fromCodePoint(0x1d7ce + (cp - 48));
    const gu = GREEK_UPPER.indexOf(ch);
    if (gu !== -1) return String.fromCodePoint(0x1d71c + gu);
    const gl = GREEK_LOWER.indexOf(ch);
    if (gl !== -1) return String.fromCodePoint(0x1d736 + gl);
  } else if (mv === "script") {
    if (SCRIPT_BMP[ch]) return String.fromCodePoint(SCRIPT_BMP[ch]);
    if (ch >= "A" && ch <= "Z") return String.fromCodePoint(0x1d49c + (cp - 65));
    if (ch >= "a" && ch <= "z") return String.fromCodePoint(0x1d4b6 + (cp - 97));
  } else if (mv === "double-struck") {
    if (DBL_BMP[ch]) return String.fromCodePoint(DBL_BMP[ch]);
    if (ch >= "A" && ch <= "Z") return String.fromCodePoint(0x1d538 + (cp - 65));
    if (ch >= "a" && ch <= "z") return String.fromCodePoint(0x1d552 + (cp - 97));
    if (ch >= "0" && ch <= "9") return String.fromCodePoint(0x1d7d8 + (cp - 48));
  } else if (mv === "monospace") {
    if (ch >= "A" && ch <= "Z") return String.fromCodePoint(0x1d670 + (cp - 65));
    if (ch >= "a" && ch <= "z") return String.fromCodePoint(0x1d68a + (cp - 97));
    if (ch >= "0" && ch <= "9") return String.fromCodePoint(0x1d7f6 + (cp - 48));
  }
  return ch;
}

function upgradeToMathMLCore(mml) {
  // 1. Convert deprecated MathML 3 mathvariant="bold|bold-italic|script|double-struck|monospace"
  //    into W3C MathML Core Unicode Mathematical Alphanumeric Symbols (100% supported by STIX Two Math!).
  let out = mml.replace(
    /<(mi|mn|mtext)\b([^>]*?)\bmathvariant="(bold-italic|bold|script|double-struck|monospace)"([^>]*)>([^<]*)<\/\1>/g,
    (full, tag, pre, mv, post, rawTxt) => {
      const decoded = decodeHtmlEntities(rawTxt);
      let mapped = "";
      let allMapped = true;
      for (const ch of Array.from(decoded)) {
        const mc = mapMathvariantChar(ch, mv);
        if (mc === ch && !/[\s.\-+/()[\]_,:]/.test(ch)) {
          allMapped = false;
        }
        mapped += mc;
      }
      const attrs = allMapped ? `${pre}${post}`.replace(/\s+/g, " ").trim() : `${pre}mathvariant="${mv}"${post}`.trim();
      return `<${tag}${attrs ? " " + attrs : ""}>${escapeHtml(mapped)}</${tag}>`;
    }
  );

  // 2. Fix OpenType MATH <mover accent="true"> placement in STIX Two Math (AccentBaseHeight = 480):
  //    - Non-stretchy single accents (\hat, \tilde, \bar, \dot, \ddot, \mathring):
  //      map ASCII '^' (U+005E, yMin=309) -> 'ˆ' (U+02C6, yMin=521) and '~' (U+007E, yMin=181) -> '˜' (U+02DC, yMin=533),
  //      and enforce stretchy="false" so single-letter hats never stretch or collide with base glyphs!
  out = out.replace(
    /(<mover[^>]*\baccent="true"[^>]*>[\s\S]*?)<mo([^>]*)>([\^ˆ~˜ˉ¯˙¨⃗'`´ˇ˘˚])<\/mo>(\s*<\/mover>)/g,
    (full, before, moAttrs, accChar, after) => {
      const isTrueStretchy = /\bstretchy="true"/.test(moAttrs);
      if (isTrueStretchy) {
        // Wide accents (\widehat, \widetilde): use U+0302 / U+0303 which have HorizGlyphCoverage in STIX Two Math!
        let wideCh = accChar;
        if (accChar === "^" || accChar === "ˆ") wideCh = "̂";
        else if (accChar === "~" || accChar === "˜") wideCh = "̃";
        return `${before}<mo${moAttrs}>${wideCh}</mo>${after}`;
      }
      let normCh = accChar;
      if (accChar === "^") normCh = "ˆ";
      else if (accChar === "~") normCh = "˜";
      const cleanAttrs = /\bstretchy=/.test(moAttrs) ? moAttrs : ` stretchy="false"${moAttrs}`;
      return `${before}<mo${cleanAttrs}>${normCh}</mo>${after}`;
    }
  );
  return out;
}

function renderChapterMarkdown(rawMd, chapterMeta, mode, globalHeadings) {
  const mathStore = [];
  const codeSpanStore = [];
  const ESC_DOLLAR_TOKEN = "ESCDOLLARLITERALTOKEN";

  const lines = rawMd.split("\n");
  const outLines = [];
  let inFence = false;
  let fenceMarker = "";
  let inMultiMath = false;
  let multiMathPrefix = "";
  let multiMathBuf = [];

  function storeMath(tex, displayMode) {
    const idx = mathStore.length;
    let rendered;
    if (mode === "pdf") {
      rendered = katex.renderToString(tex.trim(), {
        displayMode,
        output: "html",
        throwOnError: true,
        strict: false,
      });
    } else {
      const mml = katex.renderToString(tex.trim(), {
        displayMode,
        output: "mathml",
        throwOnError: true,
        strict: false,
      });
      const m = mml.match(/<math[\s\S]*<\/math>/);
      rendered = upgradeToMathMLCore(m ? m[0] : mml);
    }
    mathStore.push({ displayMode, rendered });
    return displayMode ? `\n\nMATHBLOCK${idx}END\n\n` : `MATHINLINE${idx}END`;
  }

  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    const bqMatch = ln.match(/^(\s*(?:>\s*)*)(.*)$/);
    const prefix = bqMatch ? bqMatch[1] : "";
    const body = bqMatch ? bqMatch[2] : ln;

    const fenceMatch = body.match(/^(`{3,}|~{3,})/);
    if (!inMultiMath && fenceMatch) {
      if (!inFence) {
        inFence = true;
        fenceMarker = fenceMatch[1][0].repeat(fenceMatch[1].length);
      } else if (body.trim().startsWith(fenceMarker)) {
        inFence = false;
        fenceMarker = "";
      }
      outLines.push(ln);
      continue;
    }

    if (inFence) {
      outLines.push(ln);
      continue;
    }

    if (inMultiMath) {
      const closeIdx = body.indexOf("$$");
      if (closeIdx !== -1) {
        multiMathBuf.push(body.slice(0, closeIdx));
        const token = storeMath(multiMathBuf.join("\n"), true);
        const tail = body.slice(closeIdx + 2).trim();
        const cleanPrefix = multiMathPrefix.trimEnd();
        if (cleanPrefix.includes(">")) {
          outLines.push(`${cleanPrefix}`);
          outLines.push(`${cleanPrefix} ${token.trim()}`);
          outLines.push(`${cleanPrefix}`);
          if (tail) outLines.push(`${cleanPrefix} ${tail}`);
        } else {
          outLines.push("");
          outLines.push(token.trim());
          outLines.push("");
          if (tail) outLines.push(tail);
        }
        inMultiMath = false;
        multiMathBuf = [];
      } else {
        multiMathBuf.push(body);
      }
      continue;
    }

    let protectedBody = body.replace(/(`+)([\s\S]*?)\1/g, (full) => {
      const id = codeSpanStore.length;
      codeSpanStore.push(full);
      return `CODESPAN${id}END`;
    });

    protectedBody = protectedBody.replace(/\\\$/g, ESC_DOLLAR_TOKEN);

    if (protectedBody.includes("$$")) {
      const ddCount = (protectedBody.match(/\$\$/g) || []).length;
      if (ddCount % 2 === 0) {
        protectedBody = protectedBody.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => {
          const stripped = protectedBody.replace(/\$\$[\s\S]+?\$\$/g, "").trim();
          const idx = mathStore.length;
          storeMath(tex, true);
          return !stripped ? `MATHBLOCK${idx}END` : `MATHBLOCKINLINE${idx}END`;
        });
      } else {
        const openIdx = protectedBody.indexOf("$$");
        const before = protectedBody.slice(0, openIdx).trim();
        if (before) {
          const restoredBefore = before
            .replace(new RegExp(ESC_DOLLAR_TOKEN, "g"), "\\$")
            .replace(/CODESPAN(\d+)END/g, (_, id) => codeSpanStore[Number(id)]);
          outLines.push(prefix + restoredBefore);
        }
        inMultiMath = true;
        multiMathPrefix = prefix;
        multiMathBuf = [protectedBody.slice(openIdx + 2)];
        continue;
      }
    }

    protectedBody = protectedBody.replace(/\$(?!\$)((?:\\.|[^$\\])+?)\$/g, (_, tex) => {
      return storeMath(tex, false);
    });

    protectedBody = protectedBody
      .replace(new RegExp(ESC_DOLLAR_TOKEN, "g"), "&#36;")
      .replace(/CODESPAN(\d+)END/g, (_, id) => codeSpanStore[Number(id)]);

    const trimBody = protectedBody.trim();
    if (/^MATHBLOCK\d+END$/.test(trimBody)) {
      if (prefix.includes(">")) {
        const bqOnly = prefix.replace(/[^\s>]/g, "").trimEnd();
        outLines.push(bqOnly);
        outLines.push(`${bqOnly} ${trimBody}`);
        outLines.push(bqOnly);
      } else {
        // Keep list indentation intact (we disable 4-space indented code rule below, so list items stay continuous!)
        outLines.push("");
        outLines.push(prefix + trimBody);
        outLines.push("");
      }
    } else {
      outLines.push(prefix + protectedBody);
    }
  }

  const md = new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(code, lang) {
      const isAsciiDiagram = /[┌┐└┘├┤┬┴┼▼]/.test(code);
      const cls = isAsciiDiagram ? "code-block ascii-diagram" : "code-block hljs";
      if (!isAsciiDiagram && lang && hljs.getLanguage(lang)) {
        try {
          const highlighted = hljs.highlight(code, { language: lang, ignoreIllegals: true }).value;
          return `<pre class="${cls}"><code class="language-${escapeHtml(lang)}">${highlighted}</code></pre>`;
        } catch (_) {}
      }
      return `<pre class="${cls}"><code>${escapeHtml(code)}</code></pre>`;
    },
  });
  // Disable 4-space indented code blocks (all real code blocks use ``` fences; prevents indented list items/tables turning into <pre><code>!)
  md.disable("code");

  let html = md.render(outLines.join("\n"));

  // IMPORTANT: Extract standalone <p><img src="..." alt="..."></p> BEFORE substituting MATHINLINE so alt="..." never gets raw <span/<math> HTML tags!
  html = html.replace(/<p>\s*<img\s+([^>]+?)>\s*<\/p>/g, (full, attrs) => {
    const srcM = attrs.match(/src="([^"]+)"/);
    const altM = attrs.match(/alt="([^"]*)"/);
    if (!srcM) return full;
    let src = srcM[1];
    const rawAltWithTokens = altM ? altM[1] : "";
    const plainAlt = escapeHtml(
      decodeHtmlEntities(rawAltWithTokens.replace(/MATH(?:INLINE|BLOCK|BLOCKINLINE)\d+END/g, ""))
    );
    if (mode === "pdf" && !src.startsWith("http") && !src.startsWith("file://")) {
      const optCandidate = path.resolve(OPT_IMG_DIR, src);
      src = `file://${fs.existsSync(optCandidate) ? optCandidate : path.resolve(NOTES_DIR, src)}`;
    }
    const captionHtml = rawAltWithTokens ? `<figcaption class="fig-caption">${rawAltWithTokens}</figcaption>` : "";
    return `<figure class="book-figure"><img src="${src}" alt="${plainAlt}" loading="eager"/>${captionHtml}</figure>`;
  });

  html = html.replace(/<img\b([^>]*?)alt="([^"]*)"([^>]*?)>/g, (full, a, altVal, b) => {
    const cleanAlt = escapeHtml(decodeHtmlEntities(altVal.replace(/MATH(?:INLINE|BLOCK|BLOCKINLINE)\d+END/g, "")));
    return `<img${a}alt="${cleanAlt}"${b}>`;
  });

  html = html.replace(/<p>\s*MATHBLOCK(\d+)END\s*<\/p>/g, (_, id) => {
    return `<div class="math-block">${mathStore[Number(id)].rendered}</div>`;
  });
  html = html.replace(/MATHBLOCK(\d+)END/g, (_, id) => {
    return `<div class="math-block">${mathStore[Number(id)].rendered}</div>`;
  });
  html = html.replace(/MATHBLOCKINLINE(\d+)END/g, (_, id) => {
    return `<span class="math-block-inline">${mathStore[Number(id)].rendered}</span>`;
  });
  html = html.replace(/MATHINLINE(\d+)END/g, (_, id) => {
    return `<span class="math-inline">${mathStore[Number(id)].rendered}</span>`;
  });

  let secCounter = 0;
  html = html.replace(/<h([1-6])>([\s\S]*?)<\/h\1>/g, (full, lvlStr, inner) => {
    const lvl = Number(lvlStr);
    secCounter += 1;
    const plain = decodeHtmlEntities(
      inner
        .replace(/<span class="katex-html"[\s\S]*?<\/span>/g, "")
        .replace(/<annotation[\s\S]*?<\/annotation>/g, "")
        .replace(/<[^>]+>/g, "")
        .replace(/\s+/g, " ")
        .trim()
    );
    const hid = `${chapterMeta.id}-s${secCounter}`;
    if (lvl <= 3) {
      globalHeadings.push({
        chapterIdx: chapterMeta.idx,
        chapterId: chapterMeta.id,
        epubFile: chapterMeta.epubFile,
        level: lvl,
        id: hid,
        title: plain,
      });
      if (mode === "pdf") {
        // Wrap heading content in an invisible internal probe link so Chromium writes the EXACT PDF page & (x, y) coordinate into PDF annotations!
        return `<h${lvl} id="${hid}"><a class="h-probe" href="https://internal.monograph/hid/${hid}">${inner}</a></h${lvl}>`;
      }
    }
    return `<h${lvl} id="${hid}">${inner}</h${lvl}>`;
  });

  if (mode === "pdf") {
    html = html.replace(/<img\s+([^>]*?)src="(?!file:\/\/|https?:\/\/|data:)([^"]+)"([^>]*?)>/g, (_, a, s, b) => {
      return `<img ${a}src="file://${path.resolve(NOTES_DIR, s)}"${b}/>`;
    });
  }

  html = html.replace(/href="([^"#?]+\.(?:md|pdf|epub))(#[^"]*)?"/g, (full, docTarget, hashPart) => {
    let baseName = path.basename(docTarget).replace(/\.(?:pdf|epub)$/, ".md");
    try {
      baseName = decodeURIComponent(baseName);
    } catch (_) {}
    if (mode === "pdf") {
      const volId = mdFileToVolId.get(baseName);
      if (volId) return `href="https://internal.monograph/${volId}"`;
    } else {
      const epubTarget = mdFileToEpubFile.get(baseName);
      if (epubTarget) return `href="${epubTarget}${hashPart || ""}"`;
    }
    return full;
  });

  html = html.replace(/<table>([\s\S]*?)<\/table>/g, (full, inner) => {
    const firstRowM = inner.match(/<tr>([\s\S]*?)<\/tr>/);
    const colCount = firstRowM ? (firstRowM[1].match(/<t[hd]\b/g) || []).length : 0;
    let sizeCls = "tbl-normal";
    if (colCount >= 9) sizeCls = "tbl-ultrawide";
    else if (colCount >= 7) sizeCls = "tbl-wide";
    return `<div class="table-wrap ${sizeCls}"><table class="${sizeCls}" data-cols="${colCount}">${inner}</table></div>`;
  });

  html = html.replace(/<li>\s*\[\s\]\s*/g, '<li class="task-item"><span class="checkbox">☐</span> ');
  html = html.replace(/<li>\s*\[[xX]\]\s*/g, '<li class="task-item"><span class="checkbox">☑</span> ');

  // Allow long inline <code>...</code> spans (>26 chars, outside <pre>) to soft-wrap cleanly after '(', ',', '/'
  // so justified CJK lines preceding long API calls never over-stretch inter-character spacing!
  const preProtect = [];
  html = html.replace(/<pre\b[\s\S]*?<\/pre>/g, (m) => {
    const pid = preProtect.length;
    preProtect.push(m);
    return `PREPROTECT${pid}END`;
  });
  html = html.replace(/<code>([^<]{27,})<\/code>/g, (full, inner) => {
    const soft = inner.replace(/([,/(])/g, "$1&#x200B;");
    return `<code>${soft}</code>`;
  });
  html = html.replace(/PREPROTECT(\d+)END/g, (_, pid) => preProtect[Number(pid)]);

  // Render U+44EC (䓬 = 艹 + 卓) via crisp inline vector SVG in BOTH PDF and EPUB (valid XHTML+SVG namespace with unique clipPath IDs!)
  const zhuoFont = mode === "pdf" ? "Noto Sans SC" : "PingFang SC, Noto Sans CJK SC, Microsoft YaHei, NotoSansSCEmbedded, sans-serif";
  let zhuoSeq = 0;
  html = html.replace(/䓬/g, () => {
    zhuoSeq += 1;
    const clipId = `cztop-${chapterMeta.id}-${zhuoSeq}`;
    return `<span class="ext-glyph" title="䓬" aria-label="䓬"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="1em" height="1em" style="vertical-align:-0.14em;fill:currentColor;"><defs><clipPath id="${clipId}"><rect x="0" y="0" width="100" height="33"/></clipPath></defs><text x="50" y="84" text-anchor="middle" font-size="94" clip-path="url(#${clipId})" font-family="${zhuoFont}">草</text><text x="50" y="96" text-anchor="middle" font-size="88" transform="translate(0,10) scale(0.96,0.72)" transform-origin="50 55" font-family="${zhuoFont}">卓</text></svg></span>`;
  });

  html = html.replace(/️/g, "");

  if (mode === "epub") {
    html = html
      .replace(/<(img|br|hr|col|meta|link)\b([^>]*?)(?<!\/)>/gi, "<$1$2/>")
      .replace(/&nbsp;/g, "&#160;");
  }

  return { html, hasMath: mathStore.length > 0 };
}

function buildFontFaceCss() {
  const pkgs = [
    path.join(NODE_MODS, "@fontsource/noto-sans-sc/400.css"),
    path.join(NODE_MODS, "@fontsource/noto-sans-sc/600.css"),
    path.join(NODE_MODS, "@fontsource/noto-sans-sc/700.css"),
    path.join(NODE_MODS, "@fontsource/noto-serif-sc/600.css"),
    path.join(NODE_MODS, "@fontsource/noto-serif-sc/700.css"),
    path.join(NODE_MODS, "@fontsource/jetbrains-mono/400.css"),
    path.join(NODE_MODS, "@fontsource/jetbrains-mono/600.css"),
    path.join(NODE_MODS, "katex/dist/katex.min.css"),
  ];
  return pkgs
    .map((cssPath) => {
      const dir = path.dirname(cssPath);
      const raw = fs.readFileSync(cssPath, "utf8");
      return raw.replace(/url\((['"]?)(?!data:|https?:|file:)([^)'"]+)\1\)/g, (_, q, rel) => {
        return `url("file://${path.resolve(dir, rel)}")`;
      });
    })
    .join("\n");
}

function getSharedPdfCss(fontCss, isCoverDoc = false) {
  return `
    ${fontCss}
    ${isCoverDoc ? "@page :first { margin: 0; }" : ""}
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      font-family: 'Noto Sans SC', 'DejaVu Sans', sans-serif;
      font-size: 9.6pt;
      line-height: 1.66;
      color: #1e293b;
      background: #ffffff;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .cover-page {
      width: 210mm;
      height: 297mm;
      padding: 28mm 22mm 24mm 22mm;
      background: linear-gradient(155deg, #0f172a 0%, #1e3a5f 58%, #0f4c5c 100%);
      color: #f8fafc;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      page-break-after: always;
      break-after: page;
    }
    .cover-badge {
      display: inline-block;
      font-size: 9pt;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #38bdf8;
      border: 1px solid rgba(56, 189, 248, 0.45);
      padding: 5px 14px;
      border-radius: 999px;
      width: fit-content;
    }
    .cover-title {
      font-family: 'Noto Serif SC', 'Noto Sans SC', serif;
      font-size: 27pt;
      font-weight: 700;
      line-height: 1.32;
      margin: 18px 0 14px 0;
      color: #ffffff;
      background: none !important;
      border: none !important;
      padding: 0 !important;
    }
    .cover-subtitle {
      font-size: 12pt;
      line-height: 1.65;
      color: #cbd5e1;
      max-width: 162mm;
    }
    .cover-pillars {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 26px;
    }
    .cover-card {
      background: rgba(255, 255, 255, 0.07);
      border-left: 3px solid #38bdf8;
      padding: 11px 14px;
      border-radius: 6px;
    }
    .cover-card strong {
      display: block;
      font-size: 9.8pt;
      color: #e0f2fe;
      margin-bottom: 4px;
    }
    .cover-card span {
      font-size: 8.4pt;
      color: #cbd5e1;
      line-height: 1.48;
    }
    .cover-footer {
      border-top: 1px solid rgba(148, 163, 184, 0.3);
      padding-top: 14px;
      font-size: 9pt;
      color: #94a3b8;
      display: flex;
      justify-content: space-between;
    }
    .toc-title {
      font-family: 'Noto Serif SC', 'Noto Sans SC', serif;
      font-size: 18pt;
      color: #0f172a;
      border-bottom: 2px solid #0f4c5c;
      padding-bottom: 8px;
      margin: 0 0 14px 0;
    }
    .toc-list {
      list-style: none;
      padding: 0;
      margin: 0;
    }
    .toc-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      text-decoration: none;
      color: #1e293b;
      break-inside: avoid;
    }
    .toc-h1 {
      margin-top: 9px;
      margin-bottom: 3px;
      font-weight: 700;
      font-size: 9.2pt;
      color: #0f4c5c;
      border-bottom: 0.6pt solid #cbd5e1;
      padding-bottom: 2px;
    }
    .toc-h1 .toc-row { color: #0f4c5c; }
    .toc-h2 {
      font-size: 8.2pt;
      padding-left: 12px;
      margin-bottom: 2.5px;
      color: #475569;
    }
    .toc-h2 .toc-row {
      border-bottom: 0.4pt dotted #e2e8f0;
    }
    .toc-pg {
      font-family: 'JetBrains Mono', monospace;
      font-size: 8pt;
      color: #0f766e;
      white-space: nowrap;
      flex-shrink: 0;
    }
    h1, h2, h3, h4, h5 {
      font-family: 'Noto Serif SC', 'Noto Sans SC', serif;
      color: #0f172a;
      page-break-after: avoid;
      break-after: avoid;
      line-height: 1.35;
    }
    h1 {
      font-size: 17.5pt;
      margin: 0 0 14px 0;
      padding: 10px 14px;
      background: #f0fdfa;
      border-left: 5px solid #0f766e;
      border-radius: 0 6px 6px 0;
    }
    h2 {
      font-size: 13.2pt;
      margin: 18px 0 8px 0;
      padding-bottom: 4px;
      border-bottom: 1.2pt solid #cbd5e1;
      color: #1e3a5f;
    }
    h3 { font-size: 10.9pt; margin: 14px 0 6px 0; color: #0f4c5c; }
    h4 { font-size: 9.8pt; margin: 10px 0 4px 0; color: #334155; }
    p, li { text-align: justify; orphans: 3; widows: 3; }
    ul, ol { padding-left: 1.45em; margin: 6px 0; }
    li { margin: 3px 0; }
    li.task-item { list-style: none; margin-left: -1.1em; }
    .checkbox { font-family: 'DejaVu Sans', sans-serif; color: #0f766e; font-weight: bold; }
    a { color: #0369a1; text-decoration: none; }
    a.h-probe { color: inherit !important; text-decoration: none !important; }
    hr { border: none; border-top: 0.7pt solid #e2e8f0; margin: 14px 0; }
    blockquote {
      margin: 9px 0;
      padding: 8px 13px;
      background: #f8fafc;
      border-left: 3.5px solid #0284c7;
      border-radius: 0 5px 5px 0;
      color: #334155;
      font-size: 9.1pt;
    }
    blockquote p { margin: 4px 0; }
    code {
      font-family: 'JetBrains Mono', 'DejaVu Sans Mono', 'Noto Sans SC', monospace;
      font-size: 8.3pt;
      background: #f1f5f9;
      padding: 1px 4px;
      border-radius: 3px;
      color: #0f172a;
      overflow-wrap: anywhere;
    }
    pre.code-block {
      background: #f8fafc;
      border: 0.8pt solid #cbd5e1;
      border-radius: 5px;
      padding: 8.5px 11px;
      margin: 9px 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      word-break: break-word;
      line-height: 1.42;
      font-size: 7.9pt;
    }
    pre.code-block code { background: transparent; padding: 0; font-size: inherit; color: #1e293b; }
    pre.ascii-diagram {
      font-family: 'DejaVu Sans Mono', 'Noto Sans SC', monospace;
      white-space: pre;
      overflow-x: hidden;
      font-size: 6.7pt;
      line-height: 1.24;
      background: #0f172a;
      color: #f8fafc;
      border-color: #1e293b;
    }
    pre.ascii-diagram code { color: #f8fafc; }
    .hljs-keyword, .hljs-selector-tag { color: #be123c; font-weight: 600; }
    .hljs-string, .hljs-doctag { color: #047857; }
    .hljs-title, .hljs-section, .hljs-function { color: #1d4ed8; font-weight: 600; }
    .hljs-comment, .hljs-quote { color: #64748b; font-style: italic; }
    .hljs-number, .hljs-literal { color: #b45309; }
    .hljs-built_in, .hljs-type { color: #6d28d9; }
    .math-block {
      margin: 8px 0;
      padding: 3px 0;
      text-align: center;
      max-width: 100%;
      overflow: hidden;
      break-inside: avoid;
      page-break-inside: avoid;
    }
    .katex { font-size: 1.02em; }
    .katex-display { margin: 0.35em 0 !important; }
    .table-wrap { width: 100%; margin: 10px 0; overflow: hidden; }
    table { width: 100%; border-collapse: collapse; font-size: 8.3pt; line-height: 1.42; }
    table.tbl-wide { font-size: 7.4pt; }
    table.tbl-ultrawide { font-size: 6.5pt; line-height: 1.3; }
    thead { display: table-header-group; }
    tr { break-inside: avoid; page-break-inside: avoid; }
    th, td {
      border: 0.6pt solid #cbd5e1;
      padding: 4px 5.5px;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    table.tbl-normal th:first-child, table.tbl-normal td:first-child { min-width: 6.8em; word-break: normal; }
    table.tbl-wide th:first-child, table.tbl-wide td:first-child { min-width: 5.0em; word-break: normal; }
    table.tbl-ultrawide th, table.tbl-ultrawide td { padding: 2.8px 3.2px; }
    table.tbl-ultrawide th:first-child, table.tbl-ultrawide td:first-child { white-space: nowrap; }
    th { background: #f1f5f9; color: #0f172a; font-weight: 700; }
    tbody tr:nth-child(even) { background: #fcfcfd; }
    figure.book-figure {
      margin: 11px auto;
      text-align: center;
      break-inside: avoid;
      page-break-inside: avoid;
      max-width: 100%;
    }
    figure.book-figure img {
      max-width: 100%;
      max-height: 156mm;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 3px;
    }
    figcaption.fig-caption {
      margin-top: 5px;
      font-size: 8.2pt;
      color: #475569;
      line-height: 1.42;
      text-align: center;
    }
  `;
}

async function withChromeSession(fn) {
  const userDataDir = path.join(BUILD_DIR, "chrome_profile");
  fs.mkdirSync(userDataDir, { recursive: true });

  const proc = spawn(
    CHROME_BIN,
    [
      "--no-sandbox",
      "--disable-gpu",
      "--disable-dev-shm-usage",
      "--allow-file-access-from-files",
      "--remote-debugging-port=0",
      `--user-data-dir=${userDataDir}`,
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] }
  );

  const wsUrl = await new Promise((resolve, reject) => {
    let stderr = "";
    const timer = setTimeout(() => reject(new Error(`Chrome launch timeout: ${stderr}`)), 20000);
    proc.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early (${code}): ${stderr}`));
    });
  });

  const u = new URL(wsUrl);
  const targets = await new Promise((resolve, reject) => {
    http.get(`http://${u.host}/json/list`, (res) => {
      let body = "";
      res.on("data", (d) => (body += d));
      res.on("end", () => resolve(JSON.parse(body)));
    }).on("error", reject);
  });
  const pageWsUrl = targets.find((t) => t.type === "page").webSocketDebuggerUrl;
  const ws = new WebSocket(pageWsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", reject);
  });

  let seq = 1;
  const pending = new Map();
  const events = new Map();
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(typeof ev.data === "string" ? ev.data : ev.data.toString());
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (msg.method && events.has(msg.method)) {
      const handlers = events.get(msg.method).slice();
      events.set(msg.method, []);
      for (const h of handlers) h(msg.params);
    }
  });

  function send(method, params = {}) {
    const id = seq++;
    ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
  }

  function waitForEvent(method, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Timeout waiting for ${method}`)), timeoutMs);
      const list = events.get(method) || [];
      list.push((params) => {
        clearTimeout(timer);
        resolve(params);
      });
      events.set(method, list);
    });
  }

  try {
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Emulation.setDeviceMetricsOverride", {
      width: 680,
      height: 960,
      deviceScaleFactor: 1,
      mobile: false,
    });
    return await fn({ send, waitForEvent });
  } finally {
    ws.close();
    proc.kill("SIGKILL");
  }
}

async function printHtmlToPdf(cdp, htmlPath, outPdfPath) {
  const loadP = cdp.waitForEvent("Page.loadEventFired", 60000);
  await cdp.send("Page.navigate", { url: `file://${htmlPath}` });
  await loadP;

  const auditRes = await cdp.send("Runtime.evaluate", {
    awaitPromise: true,
    returnByValue: true,
    expression: `(async () => {
      await document.fonts.ready;
      const imgs = Array.from(document.images);
      await Promise.all(imgs.map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; })));
      const brokenImgs = imgs.filter(img => !img.complete || img.naturalWidth === 0).map(img => img.getAttribute("src"));
      let scaledEquations = 0;
      for (const mb of document.querySelectorAll(".math-block")) {
        const kd = mb.querySelector(".katex-display") || mb.firstElementChild;
        if (kd && kd.scrollWidth > 656) {
          const ratio = Math.max(0.58, 656 / (kd.scrollWidth + 8));
          mb.style.fontSize = (ratio * 0.94).toFixed(3) + "em";
          scaledEquations++;
        }
      }
      let overflowingTables = 0;
      for (const tw of document.querySelectorAll("table")) {
        if (tw.scrollWidth > 685) overflowingTables++;
      }
      return { images: imgs.length, brokenImgs, scaledEquations, overflowingTables };
    })()`,
  });

  const pdfRes = await cdp.send("Page.printToPDF", {
    landscape: false,
    displayHeaderFooter: false,
    printBackground: true,
    scale: 1.0,
    paperWidth: 8.27,
    paperHeight: 11.69,
    marginTop: 0.72,
    marginBottom: 0.72,
    marginLeft: 0.59,
    marginRight: 0.59,
    generateTaggedPDF: false,
    generateDocumentOutline: false,
  });

  fs.writeFileSync(outPdfPath, Buffer.from(pdfRes.data, "base64"));
  return auditRes.result.value;
}

function buildCoverTocHtml(css, tocRowsHtml) {
  return `<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"/><style>${css}</style></head>
<body>
  <div class="cover-page">
    <div>
      <div class="cover-badge">AI Drug Discovery · Complete Technical Monograph</div>
      <h1 class="cover-title">AI 药物发现端到端管线<br/>深度技术专著（完整合订本）</h1>
      <div class="cover-subtitle">
        从靶点因果遗传学、化学信息学与统计 QSAR，到分子图神经网络、蛋白质语言模型、三维等变扩散/流匹配生成及临床转化的全链路数理推导与自包含工程实践
      </div>
      <div class="cover-pillars">
        <div class="cover-card">
          <strong>第一部分 · 化学信息学与统计建模（01–07 卷）</strong>
          <span>SMILES/SMARTS、标准化、Ro5/Veber/PAINS、BCS 电离溶出、CYP450 代谢校准、RNA SPR 结合动力学、SOM/UMAP 与片段筛选 FRESCO</span>
        </div>
        <div class="cover-card">
          <strong>第二部分 · 深度分子与结构折叠（08–13 卷）</strong>
          <span>激酶虚拟筛选、主动学习 Deep Docking 与炼金术 FEP、循环退火 VAE-CYC、双流图网络 DualGraphDTA、ESM-2 与流匹配折叠 SimpleFold</span>
        </div>
        <div class="cover-card">
          <strong>第三部分 · 前沿生成与靶点科学（14–16 卷）</strong>
          <span>HierVAE 多尺度层次生成与高温暗知识蒸馏、GWAS/coloc/MR 多组学靶点发现与 AI 虚拟细胞、FlowMol3 / DiffSBDD / RFdiffusion / Boltz-2</span>
        </div>
        <div class="cover-card">
          <strong>第四部分 · 数据库、词典与题库（17 卷）</strong>
          <span>40+ 化学与结构生物数据库选型合规指南、多源活性数据防污染清洗代码、四大领域双语精解词典、83 道分级实战题与 4 大综合课题</span>
        </div>
      </div>
    </div>
    <div class="cover-footer">
      <span>全篇涵盖：17 卷核心正篇 · 291 幅高清配图 · 105 个自包含代码块 · 6,452 组数学公式</span>
      <span>全景精校出版级排版</span>
    </div>
  </div>
  <section class="toc-section">
    <div class="toc-title">全书总目录（Table of Contents）</div>
    <ul class="toc-list">
      ${tocRowsHtml}
    </ul>
  </section>
</body>
</html>`;
}

async function main() {
  const modeArg = process.argv[2] || "parts";
  const fontCss = buildFontFaceCss();

  if (modeArg === "cover") {
    // Re-render Cover+TOC with exact computed final page numbers & heading IDs from toc_pages.json!
    const tocData = JSON.parse(fs.readFileSync(path.join(BUILD_DIR, "toc_pages.json"), "utf8"));
    const rowsHtml = tocData
      .map((item) => {
        const cls = item.level === 1 ? "toc-h1" : "toc-h2";
        const linkTarget = item.id ? `https://internal.monograph/tochid/${item.id}` : `https://internal.monograph/page/${item.page}`;
        return `<li class="${cls}"><a class="toc-row" href="${linkTarget}"><span>${escapeHtml(item.title)}</span><span class="toc-pg">${item.page}</span></a></li>`;
      })
      .join("\n");
    const coverHtmlPath = path.join(PARTS_DIR, "cover_toc.html");
    fs.writeFileSync(coverHtmlPath, buildCoverTocHtml(getSharedPdfCss(fontCss, true), rowsHtml), "utf8");
    await withChromeSession(async (cdp) => {
      await printHtmlToPdf(cdp, coverHtmlPath, path.join(PARTS_DIR, "part_00_cover_toc.pdf"));
    });
    console.log("[COVER+TOC] Re-rendered with exact page numbers!");
    return;
  }

  console.log("=== Rendering 18 chapters (HTML + EPUB XHTML) and printing per-volume PDFs ===");
  const pdfHeadings = [];
  const epubHeadings = [];
  const epubManifestChapters = [];
  const volCss = getSharedPdfCss(fontCss, false);

  const chapterHtmlFiles = [];
  for (const ch of chapterList) {
    const rawMd = fs.readFileSync(path.join(NOTES_DIR, ch.srcFile), "utf8");
    const pdfRes = renderChapterMarkdown(rawMd, ch, "pdf", pdfHeadings);
    const epubRes = renderChapterMarkdown(rawMd, ch, "epub", epubHeadings);

    const chTitle =
      epubHeadings.find((h) => h.chapterId === ch.id && h.level === 1)?.title || ch.srcFile.replace(/\.md$/, "");

    const volHtmlPath = path.join(PARTS_DIR, `vol_${String(ch.idx).padStart(2, "0")}.html`);
    fs.writeFileSync(
      volHtmlPath,
      `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"/><style>${volCss}</style></head><body><section id="${ch.id}">${pdfRes.html}</section></body></html>`,
      "utf8"
    );
    chapterHtmlFiles.push({ ...ch, title: chTitle, htmlPath: volHtmlPath });

    const xhtmlContent = `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="zh-CN" lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>${escapeHtml(chTitle)}</title>
  <link rel="stylesheet" type="text/css" href="styles/epub.css"/>
</head>
<body>
  <section id="${ch.id}" epub:type="chapter">
${epubRes.html}
  </section>
</body>
</html>`;
    fs.writeFileSync(path.join(EPUB_STAGE, ch.epubFile), xhtmlContent, "utf8");
    epubManifestChapters.push({ ...ch, title: chTitle, hasMath: epubRes.hasMath });
  }

  // Also render draft Cover+TOC to measure its exact page count
  const draftTocRows = pdfHeadings
    .filter((h) => h.level <= 2)
    .map((h) => {
      const cls = h.level === 1 ? "toc-h1" : "toc-h2";
      return `<li class="${cls}"><a class="toc-row" href="https://internal.monograph/page/999"><span>${escapeHtml(h.title)}</span><span class="toc-pg">999</span></a></li>`;
    })
    .join("\n");
  const draftCoverPath = path.join(PARTS_DIR, "cover_toc.html");
  fs.writeFileSync(draftCoverPath, buildCoverTocHtml(getSharedPdfCss(fontCss, true), draftTocRows), "utf8");

  const auditSummary = { totalImages: 0, brokenImgs: [], scaledEquations: 0, overflowingTables: 0 };
  await withChromeSession(async (cdp) => {
    await printHtmlToPdf(cdp, draftCoverPath, path.join(PARTS_DIR, "part_00_cover_toc.pdf"));
    for (const ch of chapterHtmlFiles) {
      const outPdf = path.join(PARTS_DIR, `part_${String(ch.idx + 1).padStart(2, "0")}_${ch.id}.pdf`);
      const st = await printHtmlToPdf(cdp, ch.htmlPath, outPdf);
      auditSummary.totalImages += st.images;
      auditSummary.brokenImgs.push(...st.brokenImgs);
      auditSummary.scaledEquations += st.scaledEquations;
      auditSummary.overflowingTables += st.overflowingTables;
      process.stdout.write(`  [OK] ${ch.id} (imgs=${st.images}, scaledEq=${st.scaledEquations}, overTbl=${st.overflowingTables})\n`);
    }
  });

  console.log("[TOTAL CDP AUDIT]", JSON.stringify(auditSummary));
  fs.writeFileSync(
    path.join(BUILD_DIR, "headings.json"),
    JSON.stringify({ pdfHeadings, epubManifestChapters, auditSummary }, null, 2)
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
