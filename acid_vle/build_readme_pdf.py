#!/usr/bin/env python3
"""Render acid_vle/README.md into publication-quality acid_vle/README.pdf.

Uses markdown-it-py for CommonMark + GFM table parsing with pre-shielded LaTeX
math (`$...$` and `$$...$$`), MathJax 3 SVG for crisp vector equations, Mermaid
10 for vector flowcharts, and Headless Google Chrome for PDF typesetting.

Usage:
    python3 acid_vle/build_readme_pdf.py
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt


def slugify_github(heading_html: str) -> str:
    """Convert heading inner HTML to a GitHub-compatible anchor slug."""
    plain = re.sub(r"<[^>]+>", "", heading_html)
    plain = html.unescape(plain).strip().lower()
    plain = re.sub(r"[^\w\s-]", "", plain, flags=re.ASCII)
    plain = re.sub(r" ", "-", plain)
    return plain


def convert_markdown_to_html_body(md_text: str) -> str:
    """Convert Markdown with LaTeX, GFM tables, ASCII diagrams & Mermaid to HTML."""
    fenced_store: list[str] = []
    inline_code_store: list[str] = []
    display_math_store: list[str] = []
    inline_math_store: list[str] = []

    def _save_fenced(match: re.Match[str]) -> str:
        idx = len(fenced_store)
        fenced_store.append(match.group(0))
        return f"FENCEDBLOCKTOKEN{idx:05d}END"

    def _save_inline_code(match: re.Match[str]) -> str:
        idx = len(inline_code_store)
        inline_code_store.append(match.group(0))
        return f"INLINECODETOKEN{idx:05d}END"

    def _save_display_math(match: re.Match[str]) -> str:
        idx = len(display_math_store)
        display_math_store.append(match.group(1))
        return f"MATHDISPLAYTOKEN{idx:05d}END"

    def _save_inline_math(match: re.Match[str]) -> str:
        idx = len(inline_math_store)
        inline_math_store.append(match.group(1))
        return f"MATHINLINETOKEN{idx:05d}END"

    # 1. Shield fenced code blocks and inline code spans before scanning for '$'
    work = re.sub(r"^(`{3,})[^\n]*\n.*?^\1[ \t]*$", _save_fenced, md_text, flags=re.M | re.S)
    work = re.sub(r"(`+)([^\n`]+?)\1", _save_inline_code, work)

    # 2. Shield display math ($$...$$) and inline math ($...$) before Markdown/tables
    work = re.sub(r"\$\$(.*?)\$\$", _save_display_math, work, flags=re.S)
    work = re.sub(r"(?<!\\)\$(?!\$)([^\n$]+?)(?<!\\)\$", _save_inline_math, work)

    # 3. Restore code blocks & inline code so markdown-it renders them normally
    for idx, orig in enumerate(inline_code_store):
        work = work.replace(f"INLINECODETOKEN{idx:05d}END", orig)
    for idx, orig in enumerate(fenced_store):
        work = work.replace(f"FENCEDBLOCKTOKEN{idx:05d}END", orig)

    # 4. Parse CommonMark + GFM tables + strikethrough
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    try:
        md.enable("strikethrough")
    except Exception:
        pass
    rendered = md.render(work)

    # 5. Transform Mermaid code blocks and size wide ASCII diagrams cleanly
    def _process_pre_block(match: re.Match[str]) -> str:
        lang = (match.group(1) or "").strip().lower()
        code_html = match.group(2)
        raw_code = html.unescape(code_html)
        if lang == "mermaid":
            return f'<div class="mermaid-box"><pre class="mermaid">{raw_code}</pre></div>'

        lines = raw_code.splitlines()
        max_len = max((len(line) for line in lines), default=0)
        n_lines = len(lines)
        classes = ["code-block"]
        if max_len > 116:
            classes.append("ascii-xwide")
        elif max_len > 98 or lang == "text":
            classes.append("ascii-wide")
        if n_lines <= 45:
            classes.append("avoid-break")
        cls_attr = " ".join(classes)
        lang_cls = f' class="language-{html.escape(lang)}"' if lang else ""
        return f'<pre class="{cls_attr}"><code{lang_cls}>{code_html}</code></pre>'

    rendered = re.sub(
        r'<pre><code(?:\s+class="language-([^"]*)")?>(.*?)</code></pre>',
        _process_pre_block,
        rendered,
        flags=re.S,
    )

    # 6. Add GitHub-compatible heading IDs so all internal TOC links work in PDF
    seen_slugs: dict[str, int] = {}

    def _expand_math_for_slug(s: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            expr = inline_math_store[int(m.group(1))]
            expr = re.sub(r"\\text\{([^{}]*)\}", r"\1", expr)
            return expr.replace("\\", "").replace("{", "").replace("}", "").replace("_", "")

        return re.sub(r"MATHINLINETOKEN(\d{5})END", _repl, s)

    def _add_heading_id(match: re.Match[str]) -> str:
        level = match.group(1)
        inner = match.group(2)
        base_slug = slugify_github(_expand_math_for_slug(inner))
        count = seen_slugs.get(base_slug, 0)
        seen_slugs[base_slug] = count + 1
        final_slug = base_slug if count == 0 else f"{base_slug}-{count}"
        return f'<h{level} id="{final_slug}">{inner}</h{level}>'

    rendered = re.sub(r"<h([1-6])>(.*?)</h\1>", _add_heading_id, rendered, flags=re.S)

    # 7. Restore math tokens using HTML-escaped TeX inside \[...\] and \(...\)
    def _clean_tex(expr: str) -> str:
        # MathJax's minimal \text{} parser renders literal '\%' unless normalized to '%'
        cleaned = re.sub(
            r"\\text\{([^{}]*)\}",
            lambda m: "\\text{" + m.group(1).replace(r"\%", "%") + "}",
            expr,
        )
        return html.escape(cleaned, quote=False)

    for idx, expr in enumerate(display_math_store):
        safe_expr = _clean_tex(expr.strip())
        rendered = rendered.replace(
            f"MATHDISPLAYTOKEN{idx:05d}END",
            f'<div class="math-display">\\[\n{safe_expr}\n\\]</div>',
        )
    for idx, expr in enumerate(inline_math_store):
        safe_expr = _clean_tex(expr)
        rendered = rendered.replace(
            f"MATHINLINETOKEN{idx:05d}END",
            f'<span class="math-inline">\\({safe_expr}\\)</span>',
        )

    return rendered


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 15mm 13mm 16mm 13mm;
    @bottom-left {{
      content: "acid_vle — Thermodynamic, Speciation & Rotating-Wafer Evaporation Model";
      font-family: 'Lato', 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Lato', 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
  }}

  * {{
    box-sizing: border-box;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    font-family: 'Lato', 'Liberation Sans', 'DejaVu Sans', sans-serif;
    font-size: 9.4pt;
    line-height: 1.48;
    color: #1e293b;
    background: #ffffff;
  }}

  h1 {{
    font-size: 17.5pt;
    line-height: 1.22;
    color: #0f172a;
    border-bottom: 2.2px solid #1e3a8a;
    padding-bottom: 6px;
    margin: 0 0 12px 0;
    break-after: avoid;
  }}

  h2 {{
    font-size: 13.2pt;
    line-height: 1.26;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4px;
    margin: 20px 0 9px 0;
    break-after: avoid;
  }}

  h3 {{
    font-size: 10.8pt;
    line-height: 1.3;
    color: #0f172a;
    margin: 14px 0 6px 0;
    break-after: avoid;
  }}

  h4 {{
    font-size: 9.8pt;
    line-height: 1.32;
    color: #334155;
    margin: 11px 0 5px 0;
    break-after: avoid;
  }}

  p {{
    margin: 0 0 7px 0;
    text-align: left;
  }}

  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}

  li {{
    margin-bottom: 3.5px;
  }}

  li > ul, li > ol {{
    margin-top: 3px;
    margin-bottom: 4px;
  }}

  a {{
    color: #1d4ed8;
    text-decoration: none;
  }}

  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
  }}

  code {{
    font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
  }}

  pre.code-block {{
    font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace;
    font-size: 7.4pt;
    line-height: 1.28;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 7px 8px;
    margin: 8px 0 10px 0;
    white-space: pre;
    overflow-x: hidden;
  }}

  pre.code-block code {{
    font-size: inherit;
    background: transparent;
    padding: 0;
    border-radius: 0;
  }}

  pre.ascii-wide {{
    font-size: 6.4pt;
    line-height: 1.18;
    padding: 6px 7px;
  }}

  pre.ascii-xwide {{
    font-size: 5.85pt;
    line-height: 1.18;
    padding: 6px 6px;
  }}

  .avoid-break {{
    break-inside: avoid;
  }}

  .mermaid-box {{
    margin: 10px 0 12px 0;
    padding: 8px 10px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    text-align: center;
    break-inside: avoid;
  }}

  .mermaid-box svg {{
    max-width: 100% !important;
    max-height: 215mm !important;
    height: auto !important;
  }}

  .math-display {{
    margin: 6px 0 8px 0;
    padding: 2px 0;
    overflow-x: visible;
    break-inside: avoid;
  }}

  mjx-container[jax="SVG"][display="true"] {{
    margin: 0.35em 0 !important;
    max-width: 100% !important;
  }}

  mjx-container[jax="SVG"][display="true"] > svg {{
    max-width: 100% !important;
    height: auto !important;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.1pt;
    line-height: 1.35;
  }}

  thead {{
    display: table-header-group;
  }}

  tr {{
    break-inside: avoid;
  }}

  th {{
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 5.5px 7px;
    border: 1px solid #cbd5e1;
  }}

  td {{
    padding: 5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}

  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
</style>

<script>
  window.MathJax = {{
    tex: {{
      inlineMath: [['\\\\(', '\\\\)']],
      displayMath: [['\\\\[', '\\\\]']],
      processEscapes: true,
      packages: {{'[+]': ['ams', 'boldsymbol', 'newcommand']}}
    }},
    svg: {{
      fontCache: 'local',
      scale: 0.96
    }},
    startup: {{
      typeset: true
    }}
  }};
</script>
<script id="MathJax-script" src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"
        onerror="var s=document.createElement('script');s.src='file:///usr/share/javascript/mathjax/MathJax.js?config=TeX-AMS-MML_SVG';document.head.appendChild(s);"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
  document.addEventListener("DOMContentLoaded", function () {{
    if (window.mermaid) {{
      window.mermaid.initialize({{
        startOnLoad: true,
        theme: "neutral",
        securityLevel: "loose",
        flowchart: {{
          useMaxWidth: true,
          htmlLabels: true,
          curve: "basis"
        }}
      }});
    }}
  }});
</script>
</head>
<body>
{body}
</body>
</html>
"""


def find_chrome_binary() -> str:
    """Locate Google Chrome / Chromium binary for headless PDF generation."""
    for candidate in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    raise RuntimeError("Could not find google-chrome or chromium in PATH.")


def build_pdf(input_md: Path, output_pdf: Path, virtual_time_budget_ms: int = 20000) -> None:
    """Render input_md to output_pdf via Headless Chrome."""
    md_text = input_md.read_text(encoding="utf-8")
    body_html = convert_markdown_to_html_body(md_text)
    full_html = HTML_TEMPLATE.format(
        title="Acid-Water Iso-Fugacity VLCE & Rotating-Wafer Film Evaporation Model (acid_vle)",
        body=body_html,
    )

    chrome_bin = find_chrome_binary()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="acid_vle_readme_pdf_") as tmp_dir:
        html_path = Path(tmp_dir) / "README_render.html"
        tmp_pdf = Path(tmp_dir) / "README.pdf"
        html_path.write_text(full_html, encoding="utf-8")

        cmd = [
            chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--virtual-time-budget={virtual_time_budget_ms}",
            f"--print-to-pdf={tmp_pdf}",
            html_path.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            raise RuntimeError(
                f"Chrome PDF generation failed (exit {proc.returncode}):\n{proc.stderr}"
            )

        pdftotext_bin = shutil.which("pdftotext")
        if pdftotext_bin:
            extracted = subprocess.check_output([pdftotext_bin, str(tmp_pdf), "-"], text=True)
            error_markers = (
                "Syntax error in text",
                "mermaid version",
                "Math Processing Error",
                "Undefined control sequence",
                "MATHDISPLAYTOKEN",
                "MATHINLINETOKEN",
            )
            found_errors = [m for m in error_markers if m in extracted]
            if found_errors:
                raise RuntimeError(
                    f"Rendered PDF contains diagram/math rendering errors: {found_errors}"
                )

        shutil.move(str(tmp_pdf), str(output_pdf))


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build acid_vle/README.pdf from acid_vle/README.md.")
    parser.add_argument(
        "--input",
        type=Path,
        default=here / "README.md",
        help="Path to input Markdown file (default: acid_vle/README.md)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "README.pdf",
        help="Path to output PDF file (default: acid_vle/README.pdf)",
    )
    args = parser.parse_args()

    build_pdf(args.input.resolve(), args.output.resolve())
    size_kb = os.path.getsize(args.output) / 1024.0
    print(f"Built {args.output} ({size_kb:.1f} KB) from {args.input}")


if __name__ == "__main__":
    main()
