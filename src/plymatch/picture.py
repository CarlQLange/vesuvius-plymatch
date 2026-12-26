"""A broken sheet with different sheets laid against it, to judge a match by eye."""

import numpy as np
from fiberjoin.segment import View
from scipy.ndimage import gaussian_filter1d

from .strips import carried_on

AROUND = 2  # layers averaged to either side of the middle


def papyrus(view, u, v, height, width):
    """A patch of the middle of the sheet, with slow changes of brightness across the fibres taken out."""
    layers = view.window(max(u, 0), max(v, 0), height, width)
    if layers is None:
        return np.full((height, width), np.nan)
    middle = layers.shape[0] // 2
    image = layers[middle - AROUND : middle + AROUND + 1].astype(np.float32).mean(0)
    held = image > 0
    flat = lambda x: gaussian_filter1d(gaussian_filter1d(x, 40, axis=1), 40, axis=0)
    image -= flat(image) / np.maximum(flat(held.astype(np.float32)), 0.05)
    image /= image[held].std() + 1e-6
    return np.where(held, image, np.nan)


def laid_against(source, other, gap):
    """The source up to the gap, the empty gap, and the other sheet from where the source would carry on."""
    pixel = source.px_mm
    width, height, across = (round(mm / pixel) for mm in (*gap.strip_mm, gap.gap_mm))
    view, there = View(source, gap.side), View(other, gap.side)
    u, v = view.from_pixel(*((gap.centre, gap.edge) if view.swap else (gap.edge, gap.centre)))
    a, b = there.from_pixel(*other.nearest(carried_on(view, u, v, height, u + across + height / 2))[1])
    a = int(np.clip(round(a - height / 2), 0, max(there.length - height, 0)))
    b = int(np.clip(round(b - width / 2), 0, max(there.width - width, 0)))
    parts = papyrus(view, u + 1 - height, v - width // 2, height, width), papyrus(there, a, b, height, width)
    return np.concatenate([parts[0], np.full((across, width), np.nan), parts[1]])


def draw(path, rows, dpi=160):
    """`rows` holds, for each tear, a title, the source, the gap and a list of (label, sheet) to lay against it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = max(len(sheets) for *_, sheets in rows)
    figure, axes = plt.subplots(len(rows), columns, figsize=(6.2 * columns, 2.6 * len(rows)), squeeze=False)
    for line, (title, source, gap, sheets) in zip(axes, rows):
        for axis in line:
            axis.axis("off")
        for axis, (label, sheet) in zip(line, sheets):
            image = laid_against(source, sheet, gap)
            size = image.shape[1] * source.px_mm, image.shape[0] * source.px_mm
            axis.imshow(image, cmap="gray", vmin=-2.5, vmax=2.5, extent=(0, size[0], size[1], 0), interpolation="antialiased")
            axis.set_facecolor("white")
            axis.set_title(f"{title}: {label}", loc="left", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
