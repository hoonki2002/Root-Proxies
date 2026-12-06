"""Extract every table of the paper source into one CSV per \\label{tab:...}.

Usage: python extract_tables_from_tex.py PATH/TO/main.tex [OUT_DIR]   (default: overwrite the CSVs in the appendix folders)
Header rows (above the first \\midrule) are merged column-wise ("group / column");
LaTeX markup is stripped, numbers are kept exactly as printed.
"""
import csv
import re
import sys
from pathlib import Path

MACROS = [
    (r"\\MJ\{\}", "Model-J"), (r"\\MJ\b", "Model-J"),
    (r"\\texttt\{([^{}]*)\}", r"\1"), (r"\\textbf\{([^{}]*)\}", r"\1"), (r"\\emph\{([^{}]*)\}", r"\1"),
    (r"\\mathcal\{([^{}]*)\}", r"\1"), (r"\\mathrm\{([^{}]*)\}", r"\1"), (r"\\text\{([^{}]*)\}", r"\1"),
    (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)"), (r"\s*\(\\cref\{[^{}]*\}\)", ""), (r"\\cref\{([^{}]*)\}", r"\1"), (r"\\\|", "|"), (r"\\citep\{[^{}]*\}", ""),
    (r"\\dW", "dW"), (r"\\Delta ?", "Delta "), (r"\\cdot", "*"), (r"\\times", "x"), (r"\\rightarrow", "->"),
    (r"\\pm", "+-"), (r"\\le\b", "<="), (r"\\ge\b", ">="), (r"\\approx", "~"), (r"\\dagger", "+"), (r"\\ast", "*"),
    (r"\\bar ?r", "r_bar"), (r"\\bar\{([^{}]*)\}", r"\1_bar"), (r"\\cos", "cos"), (r"\\log", "log"), (r"\\hat ?k", "k_hat"),
    (r"\\quad|\\qquad|\\,|\\ ", " "), (r"\{,\}", ","), (r"\\%", "%"), (r"\\#", "#"), (r"\\&", "&"), (r"--", "-"),
]


def clean(s: str) -> str:
    s = s.strip()
    for _ in range(3):
        for a, b in MACROS:
            s = re.sub(a, b, s)
    s = s.replace("$", "").replace("_{", "_").replace("{", "").replace("}", "")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def split_cells(row: str):
    cells = []
    for c in re.split(r"(?<!\\)&", row):
        m = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^{}]*\}\{(.*)\}\s*$", c, re.S)
        if m:
            cells += [clean(m.group(2))] + [None] * (int(m.group(1)) - 1)  # None = spanned
        else:
            cells.append(clean(c))
    return cells


def tables(tex: str):
    for env in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.S):
        body = env.group(1)
        lab = re.search(r"\\label\{(tab:[^}]*)\}", body)
        tab = re.search(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}", body, re.S)
        if lab and tab:
            yield lab.group(1), tab.group(1)


def convert(tabular: str):
    header, rows, in_body = [], [], False
    for raw in re.split(r"\\\\", tabular):
        line = re.sub(r"\\(toprule|bottomrule|hline)", "", raw)
        line = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", line)
        line = re.sub(r"\\rowcolor\{[^}]*\}", "", line)
        if "\\midrule" in line:
            in_body = True
            line = line.replace("\\midrule", "")
        if not line.strip():
            continue
        (rows if in_body else header).append(split_cells(line))
    width = max(len(r) for r in header + rows)
    merged = []
    for j in range(width):
        parts = []
        for h in header:
            # a spanned cell inherits the label of the cell that spans it
            k = j
            while k > 0 and k < len(h) and h[k] is None:
                k -= 1
            v = h[k] if k < len(h) else ""
            if v:
                parts.append(v)
        merged.append(" / ".join(dict.fromkeys(parts)))
    body = [[c if c is not None else "" for c in r] + [""] * (width - len(r)) for r in rows]
    return merged, body


def main():
    tex = Path(sys.argv[1]).read_text()
    root = Path(__file__).parent
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None    # default: overwrite each CSV in its appendix folder
    for label, tabular in tables(tex):
        head, body = convert(tabular)
        name = label.replace(":", "_") + ".csv"
        if out is None:
            found = sorted(root.glob(f"*/{name}"))
            dst = found[0] if found else root / name
        else:
            dst = out / name
        with open(dst, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(body)
        print(label, len(body), "rows")


if __name__ == "__main__":
    main()
