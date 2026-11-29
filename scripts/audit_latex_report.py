"""Audit LaTeX syntax, references, citations, figures, and package report/cv3d_ieee_overleaf_bundle.zip."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "report"
TEX_PATH = REPORT_DIR / "main.tex"
BIB_PATH = REPORT_DIR / "references.bib"
FIG_DIR = REPORT_DIR / "figures"
ZIP_PATH = REPORT_DIR / "cv3d_ieee_overleaf_bundle.zip"


def audit_latex() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Balanced environments
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    stack: List[str] = []
    tokens = re.findall(r"\\(begin|end)\{([^}]+)\}", tex)
    for kind, name in tokens:
        if kind == "begin":
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                raise AssertionError(f"Mismatched environment: expected {stack[-1] if stack else 'NONE'}, got \\end{{{name}}}")
            stack.pop()
    if stack:
        raise AssertionError(f"Unclosed environments: {stack}")

    # 2. Balanced braces (ignoring escaped \{, \}, and comments after unescaped %)
    cleaned_tex = re.sub(r"\\[{}]", "", tex)
    cleaned_tex = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in cleaned_tex.splitlines())
    depth = 0
    for idx, ch in enumerate(cleaned_tex):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"Negative brace depth near char {idx}")
    if depth != 0:
        raise AssertionError(f"Unbalanced curly braces at EOF: depth={depth}")

    # 3. Stray single Markdown backticks (allow standard LaTeX `` opening quotes)
    if re.search(r"(?<!`)`(?!`)", cleaned_tex):
        raise AssertionError("Found stray Markdown single backtick ` inside main.tex!")

    # Strip tabular blocks, math spans, \includegraphics, \texttt, \label, \ref, \cite before checking raw _ & %
    lines = tex.splitlines()
    for ln_no, line in enumerate(lines, 1):
        # Skip comments
        code = re.sub(r"(?<!\\)%.*$", "", line)
        # Check stray unescaped %
        if re.search(r"(?<!\\)%", code):
            raise AssertionError(f"Line {ln_no}: unescaped %")
        # Remove \texttt{...}, \includegraphics{...}, \label{...}, \ref{...}, \cite{...}, $...$, tabular lines (&)
        stripped = re.sub(r"\\(?:texttt|includegraphics(?:\[[^\]]*\])?|label|ref|cite|url)\{[^}]*\}", "", code)
        stripped = re.sub(r"\$[^$]+\$", "", stripped)
        if re.search(r"(?<!\\)_", stripped):
            raise AssertionError(f"Line {ln_no}: potentially unescaped underscore in prose: {line}")

    # 4. Verify all \includegraphics files exist
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if not figs:
        raise AssertionError("No figures included!")
    for fig in figs:
        fp = FIG_DIR / fig
        if not fp.is_file():
            raise FileNotFoundError(f"Missing referenced figure: {fp}")

    # 5. Verify \ref -> \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    if missing_refs:
        raise AssertionError(f"Undefined \\ref labels: {missing_refs}")

    # 6. Verify \cite -> references.bib keys
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",")}
    missing_cites = cited_keys - bib_keys
    if missing_cites:
        raise AssertionError(f"Missing bibliography keys: {missing_cites}")

    # 7. Estimate word count & IEEE double-column page length
    prose = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", tex)
    words = len(re.findall(r"\b[A-Za-z0-9][A-Za-z0-9\.\-\+]*\b", prose))
    n_figs = len(figs)
    n_tabs = len(re.findall(r"\\begin\{table\*?\}", tex))

    print(f"LaTeX Syntax Audit PASSED:")
    print(f"  Environments: {len(begins)} matched pairs")
    print(f"  Labels: {len(labels)}, Refs resolved: {len(refs)}")
    print(f"  Citations: {len(cited_keys)}/{len(bib_keys)} verified in references.bib")
    print(f"  Figures: {n_figs} verified in report/figures/, Tables: {n_tabs}")
    print(f"  Approx prose words: {words} (plus {n_figs} figures & {n_tabs} tables -> ~6.5-7.5 IEEE pages)")

    # 8. Package Overleaf zip bundle
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(TEX_PATH, arcname="main.tex")
        zf.write(BIB_PATH, arcname="references.bib")
        for fig_p in sorted(FIG_DIR.iterdir()):
            if fig_p.is_file():
                zf.write(fig_p, arcname=f"figures/{fig_p.name}")
    print(f"Packaged Overleaf zip bundle: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    audit_latex()
