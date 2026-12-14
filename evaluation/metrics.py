"""
Metrics of predicted coins against the labels.

    match_image    pairs the label and predicted coins of one image
    evaluate       Metrics of a predictions file, see common/structures.py

Coins are counted in one confusion matrix: row is the label class, column the
predicted class. The last row holds extra predictions, the last column missed labels.
"""

import math
from pathlib import Path
from statistics import fmean

import numpy as np

from common.coins import DENOMINATIONS, total_cents
from common.structures import BoxedCoin, Metrics, Scores
from evaluation.schema import iter_images, read_images

MAX_CENTER_OFFSET = 0.5  # largest centre distance of a pair, in label coin radii
N_CLASSES = len(DENOMINATIONS)


def _offset(label: BoxedCoin, pred: BoxedCoin) -> float:
    """
    Distance between the box centres, in label coin radii, min(w, h) / 2.
    """
    radius = min(label.bbox.w, label.bbox.h) / 2
    
    return math.dist(label.bbox.center, pred.bbox.center) / radius


def match_image(
    label_coins: list[BoxedCoin], pred_coins: list[BoxedCoin]
) -> list[tuple[int, int]]:
    """
    Index pairs (label, pred) of the same coin. Each label coin takes the nearest
    prediction not paired yet, if it lies within MAX_CENTER_OFFSET.
    """
    pairs = []
    free = list(range(len(pred_coins)))  # predictions not paired yet
    for i, label in enumerate(label_coins):
        if not free:
            break
        offsets = [_offset(label, pred) for pred in pred_coins]
        j = min(free, key=lambda k: offsets[k])
        if offsets[j] <= MAX_CENTER_OFFSET:
            pairs.append((i, j))
            free.remove(j)

    return pairs


def _image_confusion_matrix(
    label_coins: list[BoxedCoin], pred_coins: list[BoxedCoin]
) -> np.ndarray:
    """
    Confusion matrix of one image.
    """
    matrix = np.zeros((N_CLASSES + 1, N_CLASSES + 1), dtype=np.int64)
    pairs = match_image(label_coins, pred_coins)
    for i, j in pairs:
        matrix[label_coins[i].category, pred_coins[j].category] += 1

    paired_labels = {i for i, _ in pairs}
    paired_preds = {j for _, j in pairs}
    for i, coin in enumerate(label_coins):
        if i not in paired_labels:
            matrix[coin.category, -1] += 1  # missed
    for j, coin in enumerate(pred_coins):
        if j not in paired_preds:
            matrix[-1, coin.category] += 1  # extra

    return matrix


def _ratio(part, whole) -> float:
    return float(part / whole) if whole else 0.0


def _prf(tp, fp, fn) -> Scores:
    """
    Precision, recall and F1.
    """
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall)

    return Scores(precision, recall, f1)


def _cents(coins: list[BoxedCoin]) -> int:
    return total_cents([DENOMINATIONS[coin.category] for coin in coins])


def evaluate(labels_path: Path, predictions_path: Path) -> Metrics:
    """
    Metrics of the predictions file against the labels file.
    Over the predicted images only.
    """
    labels = {image.file_name: image for image in read_images(labels_path)}
    matrix = np.zeros((N_CLASSES + 1, N_CLASSES + 1), dtype=np.int64)
    n_images = n_fully_correct = amount_error = 0

    for pred_image in iter_images(predictions_path):
        if pred_image.file_name not in labels:
            raise ValueError(f"{pred_image.file_name} has no labels")
        label_coins = labels[pred_image.file_name].coins

        image_matrix = _image_confusion_matrix(label_coins, pred_image.coins)
        matrix += image_matrix
        n_images += 1
        if image_matrix.trace() == image_matrix.sum():
            n_fully_correct += 1
        amount_error += abs(_cents(label_coins) - _cents(pred_image.coins))

    tp = matrix.diagonal()[:N_CLASSES]
    fp = matrix[:, :N_CLASSES].sum(axis=0) - tp
    fn = matrix[:N_CLASSES].sum(axis=1) - tp
    matched = matrix[:N_CLASSES, :N_CLASSES].sum()
    extra, missed = matrix[-1].sum(), matrix[:, -1].sum()
    per_class = [_prf(tp[c], fp[c], fn[c]) for c in range(N_CLASSES)]

    return Metrics(
        images=n_images,
        confusion_matrix=matrix,
        localization=_prf(matched, extra, missed),
        micro=_prf(tp.sum(), fp.sum(), fn.sum()),
        macro=Scores(
            precision=fmean(scores.precision for scores in per_class),
            recall=fmean(scores.recall for scores in per_class),
            f1=fmean(scores.f1 for scores in per_class),
        ),
        per_class=per_class,
        fully_correct_images_ratio=_ratio(n_fully_correct, n_images),
        total_amount_mae=_ratio(amount_error, n_images),
    )
