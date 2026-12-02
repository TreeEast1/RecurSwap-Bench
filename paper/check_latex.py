#!/usr/bin/env python3
"""
Static LaTeX & ACL submission integrity verifier (runs offline without pdflatex).
Checks:
  1. Balanced braces and \\begin{...} / \\end{...} environments.
  2. Every \\cite / \\citep / \\citet / \\citealp key exists in paper/references.bib.
  3. Every \\ref / \\eqref target has a matching \\label.
  4. Every \\includegraphics target exists on disk (PDF/PNG).
  5. Every tabular row has matching column count (except \\multicolumn rows).
  6. Unescaped special chars (raw _ outside math/verbatim/URLs/comments).
  7. Prose audit (checks for overused AI cliches or empty placeholders).
"""

import os
import re
import sys

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_PATH = os.path.join(PAPER_DIR, "main.tex")
BIB_PATH = os.path.join(PAPER_DIR, "references.bib")


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def main():
    if not os.path.exists(TEX_PATH):
        print(f"ERROR: Missing {TEX_PATH}")
        sys.exit(1)
    raw = open(TEX_PATH, "r", encoding="utf-8").read()
    clean = strip_comments(raw)
    bib = open(BIB_PATH, "r", encoding="utf-8").read()
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))

    errors = []
    warnings = []

    for pat in [r"\bTBD\b", r"\bTODO\b", r"\?\?\?", r"\[INSERT", r"XX\.X"]:
        for m in re.finditer(pat, clean):
            errors.append(f"Unfilled placeholder matching `{pat}` near: {clean[max(0,m.start()-20):m.end()+20]!r}")

    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Mismatched \\end{{{env}}} (stack top: {stack[-1] if stack else 'EMPTY'})")
            else:
                stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    no_esc = re.sub(r"\\[{}]", "", clean)
    depth = 0
    for idx, ch in enumerate(no_esc):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Extra closing brace near offset {idx}: {no_esc[max(0,idx-30):idx+30]!r}")
                break
    if depth != 0:
        errors.append(f"Unbalanced braces: net depth = {depth}")

    cited = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cited.add(k)
                if k not in bib_keys:
                    errors.append(f"Missing BibTeX key: `{k}`")

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = set(re.findall(r"\\(?:eq|page|auto|c)?ref\{([^}]+)\}", clean))
    for r in sorted(refs):
        if r not in labels:
            errors.append(f"Undefined \\ref target: `{r}`")

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    for f in figs:
        full = os.path.join(PAPER_DIR, f)
        ok = os.path.exists(full) or any(os.path.exists(full + ext) for ext in (".pdf", ".png", ".jpg"))
        if not ok:
            errors.append(f"Missing figure file: `{f}`")

    body_m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", clean, re.S)
    body = body_m.group(1) if body_m else clean
    scrub = re.sub(r"\$\$[\s\S]*?\$\$", " ", body)
    scrub = re.sub(r"\$[^$\n]+\$", " ", scrub)
    scrub = re.sub(r"\\begin\{(?:equation|align|verbatim|lstlisting)\*?\}[\s\S]*?\\end\{(?:equation|align|verbatim|lstlisting)\*?\}", " ", scrub)
    scrub = re.sub(r"\\(?:label|ref|eqref|cite\w*|includegraphics|url|href)(?:\[[^\]]*\])*\{[^}]*\}", " ", scrub)
    for m in re.finditer(r"(?<!\\)_", scrub):
        ctx = scrub[max(0, m.start() - 25): min(len(scrub), m.end() + 25)].replace("\n", " ")
        errors.append(f"Possible unescaped `_` in text: `{ctx}`")

    for tm in re.finditer(r"\\begin\{tabular\}\{([^}]+)\}([\s\S]*?)\\end\{tabular\}", clean):
        spec, content = tm.group(1), tm.group(2)
        spec_clean = re.sub(r"[@>!<]\{[^}]*\}", "", spec)
        spec_clean = re.sub(r"p\{[^}]*\}", "p", spec_clean)
        ncols = len(re.findall(r"[lcrpX]", spec_clean))
        for row in content.split(r"\\"):
            row_s = row.strip()
            if not row_s or row_s.startswith(r"\toprule") or row_s.startswith(r"\bottomrule") or row_s.startswith(r"\midrule") or row_s.startswith(r"\cmidrule"):
                continue
            if r"\multicolumn" in row_s:
                continue
            amps = len(re.findall(r"(?<!\\)&", row_s))
            if amps > 0 and amps + 1 != ncols:
                warnings.append(f"Tabular spec `{spec}` ({ncols} cols) row has {amps+1} cells: {row_s[:70]!r}")

    for cliche in ["delve", "tapestry", "paradigm shift", "testament to", "in the realm of", "it is worth noting", "underscores the importance"]:
        if re.search(rf"\b{cliche}\b", body, re.I):
            warnings.append(f"AI cliche detected in prose: `{cliche}`")

    plain_words = len(re.findall(r"[A-Za-z]+", re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", body)))
    print(f"Checked {TEX_PATH}: ~{plain_words} prose words, {len(cited)} unique citations (of {len(bib_keys)} bib), {len(figs)} figures, {len(labels)} labels.")
    if warnings:
        print(f"WARNINGS ({len(warnings)}):")
        for w in warnings[:20]:
            print("  [WARN]", w)
    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors[:30]:
            print("  [ERR] ", e)
        sys.exit(1)
    print("PASS: Zero LaTeX syntax, citation, reference, or asset errors!")


if __name__ == "__main__":
    main()
