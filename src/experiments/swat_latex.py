import re
from pathlib import Path

TABLES = {
    "TOPOMA result (SWaT)": ("Published SWaT TOPOMA results and local full-update runs.", "reference-set", "lrrrrr"),
    "Weight": ("Precision (P), recall (R), F1, and false positive rate (FPR) by anomaly update weight.",
     "update-weight", "rrrrrrrrr"),
    "Setting": ("Sensitivity to TOPOMA and preprocessing settings.", "sensitivity", "lrrrrrrr"),
}
FIGURES = {
    "anomaly_weight.png": ("Metrics by anomaly update weight. Dashed lines mark published TOPOMA values.",
                           "update-weight"),
    "precision_recall_tradeoff.png": ("Precision and recall by update weight. The star marks published TOPOMA.",
                                     "precision-recall"),
    "parameter_sensitivity.png": ("F1 sensitivity by setting. Dashed lines mark the published TOPOMA F1.",
                                  "sensitivity"),
}
ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}",
})
INLINE = re.compile(r"(`[^`]+`|\*[^*]+\*|\[[^\]]+\]\([^)]*\))")


def inline_latex(text):
    parts = INLINE.split(text)
    for index, part in enumerate(parts):
        if index % 2 == 0:
            parts[index] = part.translate(ESCAPES)
        elif part == "`1 − (1 − alpha) × w`":
            parts[index] = r"\(1 - (1 - \alpha)w\)"
        elif part.startswith("*"):
            parts[index] = r"\emph{" + part[1:-1].translate(ESCAPES) + "}"
        else:
            label = part[1:].split("](", 1)[0] if part.startswith("[") else part[1:-1]
            parts[index] = r"\texttt{" + label.translate(ESCAPES) + "}"
    return "".join(parts)


def write_latex(lines, path: Path):
    output = [
        "% Requires graphicx in the parent document preamble.",
        "% Override this path in the parent document if plots/ is elsewhere.",
        r"\providecommand{\swatexperimentsplotdir}{plots}",
        "",
    ]
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("|"):
            table = []
            while index < len(lines) and lines[index].startswith("|"):
                table.append([cell.strip() for cell in lines[index].strip("|").split("|")])
                index += 1
            caption, label, alignment = TABLES[table[0][0]]
            environment = "table*"
            columns = "|" + "|".join(alignment) + "|"
            output.extend([
                rf"\begin{{{environment}}}[tbp]", r"\centering",
                rf"\caption{{{caption}}}", rf"\label{{tab:swat-{label}}}",
                r"\small", r"\setlength{\tabcolsep}{4pt}",
                rf"\begin{{tabular}}{{{columns}}}", r"\hline",
                " & ".join(map(inline_latex, table[0])) + r" \\",
                r"\hline",
            ])
            for row in table[2:]:
                output.append(" & ".join(map(inline_latex, row)) + r" \\")
            output.extend([r"\hline", r"\end{tabular}", rf"\end{{{environment}}}"])
            continue
        if line.startswith("# "):
            output.append(r"\section{" + inline_latex(line[2:]) + "}")
            output.append(r"\label{sec:swat-experiments}")
        elif line.startswith("## "):
            output.append(r"\subsection{" + inline_latex(line[3:]) + "}")
        elif line.startswith("!["):
            filename = line.split("](plots/", 1)[1][:-1]
            caption, label = FIGURES[filename]
            output.extend([
                r"\begin{figure*}[tbp]", r"\centering",
                rf"\includegraphics[width=0.85\linewidth]{{\swatexperimentsplotdir/{filename}}}",
                rf"\caption{{{caption}}}", rf"\label{{fig:swat-{label}}}", r"\end{figure*}",
            ])
        else:
            output.append(inline_latex(line))
        index += 1
    path.write_text("\n".join(output) + "\n", encoding="utf-8")
