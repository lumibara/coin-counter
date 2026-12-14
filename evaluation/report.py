"""
Metrics as a markdown report, shown on the CI run page.
"""

from common.coins import DENOMINATIONS
from common.structures import Metrics, Scores


def _row(name: str, scores: Scores, *extra: object) -> str:
    cells = [name, f"{scores.precision:.3f}", f"{scores.recall:.3f}", f"{scores.f1:.3f}"]
    return "| " + " | ".join(cells + [str(value) for value in extra]) + " |"


def to_markdown(metrics: Metrics) -> str:
    matrix = metrics.confusion_matrix
    lines = [
        "## Coin counter metrics",
        "",
        f"- Images: {metrics.images}",
        f"- Fully correct images: {metrics.fully_correct_images_ratio:.1%}",
        f"- Total amount MAE: {metrics.total_amount_mae:.1f} cents",
        "",
        "| Coins | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
        _row("Localization", metrics.localization),
        _row("Micro", metrics.micro),
        _row("Macro", metrics.macro),
        "",
        "### Per class",
        "",
        "| Class | Precision | Recall | F1 | Labels |",
        "|---|---:|---:|---:|---:|",
    ]
    for c, name in enumerate(DENOMINATIONS):
        lines.append(_row(name, metrics.per_class[c], matrix[c].sum()))

    lines += [
        "",
        "### Confusion matrix",
        "",
        "Rows are labels, columns predictions.",
        "",
        "| | " + " | ".join(DENOMINATIONS) + " | missed |",
        "|---|" + "---:|" * (len(DENOMINATIONS) + 1),
    ]
    for c, name in enumerate(DENOMINATIONS):
        lines.append(f"| {name} | " + " | ".join(str(n) for n in matrix[c]) + " |")
    lines.append("| extra | " + " | ".join(str(n) for n in matrix[-1, :-1]) + " | |")

    return "\n".join(lines) + "\n"
