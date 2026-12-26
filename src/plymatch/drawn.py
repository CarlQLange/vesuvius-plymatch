"""A piece of a traced sheet whose layers are drawn from the scan when they're asked for."""

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Lock

import numpy as np
from fiberjoin.extend import CT
from fiberjoin.segment import Segment
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from .strips import placed

LAYERS = 27  # a voxel of the scan's level apart, with the sheet in the middle one
LEVEL = 3  # the scan is read at level 2, and fiberjoin sees pixels twice as large
PIXELS = 5  # of the finer grid, to a node
TILE = 192
THREADS = 16
BLOCKS_KEPT = 250


class Fine:
    """The layers around a mesh, whose nodes are in voxels of the full scan and 0 for a hole."""

    def __init__(self, name, nodes, scan):
        self.name, self.scan = name, scan
        self.valid = (nodes > 0).all(-1)
        self.shape = (LAYERS, *(n * PIXELS for n in self.valid.shape))
        on_nodes = filled(nodes, ~self.valid), normals(np.where(self.valid[..., None], nodes, np.nan))
        self.surface = [np.moveaxis(a, -1, 0) for a in on_nodes]
        self._chunks = {}  # fiberjoin's segments have one, and it's emptied after use

    def window(self, row, col, h, w):
        out = np.zeros((LAYERS, h, w), np.uint8)
        places = list(product(range(row // TILE, (row + h - 1) // TILE + 1), range(col // TILE, (col + w - 1) // TILE + 1)))
        with ThreadPoolExecutor(THREADS) as pool:
            for (i, j), found in zip(places, pool.map(lambda place: self.tile(*place), places)):
                top, bottom = max(row, i * TILE), min(row + h, (i + 1) * TILE)
                left, right = max(col, j * TILE), min(col + w, (j + 1) * TILE)
                part = found[:, top - i * TILE : bottom - i * TILE, left - j * TILE : right - j * TILE]
                out[:, top - row : bottom - row, left - col : right - col] = part
        return out

    def tile(self, i, j):
        """Kept in the folder of the scan's cache, since the same places are asked for many times over."""
        path = Path(self.scan.cache) / f"{self.name}.{i}.{j}.npy".replace(":", "-")
        if not path.exists():
            np.save(path, self.painted(i, j))
        return np.load(path, mmap_mode="r")

    def painted(self, i, j):
        at = np.stack(np.mgrid[i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]).astype(np.float32) / PIXELS
        last = np.array(self.valid.shape)[:, None, None] - 1
        held = (at <= last).all(0) & self.valid[tuple(np.minimum(np.rint(at).astype(int), last))]
        out = np.zeros((LAYERS, TILE, TILE), np.uint8)
        if held.any():
            nodes, normal = (np.stack([map_coordinates(axis, at[:, held], order=1, mode="nearest") for axis in a]) for a in self.surface)
            normal /= np.maximum(np.linalg.norm(normal, axis=0), 1e-6)
            depth = np.arange(LAYERS, dtype=np.float32) - LAYERS // 2
            points = (nodes * self.scan.scale)[::-1, None] + depth[:, None] * normal[::-1, None]
            out[:, held] = brightness(self.scan, points)
        return out


class Drawn(Segment):
    """Stands in for a segment with a published surface volume. `nodes` are as for `Fine`."""

    def __init__(self, name, nodes, scan, voxel_um):
        self.name, self.xyz, self.voxel_um = name, np.asarray(nodes, np.float32), voxel_um
        self.level, self.px_mm = LEVEL, voxel_um * 2**LEVEL / 1000
        self.fine = Fine(name, self.xyz, scan)
        self.valid = self.fine.valid
        self.shape = (LAYERS, *(n // 2 for n in self.fine.shape[1:]))
        self.per_node = self.shape[1] / len(self.xyz)

        # what fiberjoin's segments look up places with
        step = np.linalg.norm(np.diff(self.xyz[::7], axis=1), axis=-1)
        self.spacing = float(np.median(step[self.valid[::7, 1:] & self.valid[::7, :-1]]))
        self._thin = max(1, int(190 / (self.spacing * voxel_um)))
        self._nodes = np.argwhere(self.valid[:: self._thin, :: self._thin]) * self._thin
        self._tree = cKDTree(self.xyz[tuple(self._nodes.T)])

    def window(self, row, col, h, w):
        """Pixels average the four finer ones, or those of them that hold papyrus if at least two do."""
        if row < 0 or col < 0 or row + h > self.shape[1] or col + w > self.shape[2]:
            return None
        fours = self.fine.window(2 * row, 2 * col, 2 * h, 2 * w).reshape(LAYERS, h, 2, w, 2)
        held = (fours > 0).sum((2, 4))
        return np.where(held >= 2, fours.sum((2, 4), dtype=np.float32) / np.maximum(held, 1), 0).astype(np.uint8)


def brightness(scan, points):
    """At points in voxels of the scan's level, given as depth, row and column. Outside the scan it's 0."""
    ends = points[:, [0, -1]].reshape(3, -1)  # layers are flat between the outermost two
    first = np.maximum(np.floor(ends.min(1)).astype(int), 0)
    box = scan.box(first, np.minimum(np.ceil(ends.max(1)).astype(int) + 1, scan.shape))
    within = points - first[:, None, None].astype(np.float32)
    return map_coordinates(box, within, np.float32, order=1) + 0.5


class Blocks(CT):
    """fiberjoin's reader, with whole boxes of the scan as well as points. What it reads stays in the cache folder."""

    def __init__(self, url, scale, cache):
        super().__init__(url, scale, cache)
        self.being_read = defaultdict(Lock)
        self.kept = OrderedDict()

    def box(self, first, end):
        out = np.zeros(np.maximum(end - first, 1), np.uint8)
        blocks = [range(a // size, (b - 1) // size + 1) for a, b, size in zip(first, end, self.chunk)]
        for block in product(*blocks):
            corner = np.array(block) * self.chunk
            start, stop = np.maximum(first, corner), np.minimum(end, corner + self.chunk)
            cut = lambda origin: tuple(slice(a, b) for a, b in zip(start - origin, stop - origin))
            out[cut(first)] = self._load(np.ravel_multi_index(block, self.grid))[cut(corner)]
        return out

    def _load(self, key):
        with self.being_read[int(key)]:
            block = self.kept.get(key)
            if block is None:
                block = self.kept[key] = super()._load(key)
        if len(self.kept) > BLOCKS_KEPT:
            self.kept.popitem(last=False)
        return block


def drawn(segment, side, first, left, height, width, beyond_gap):
    """Like `strips.published`, for a `Drawn` sheet."""
    return placed(segment.fine, segment, side, first, left, height, width), segment.voxel_um * 2 ** (LEVEL - 1)


def normals(nodes):
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = np.cross(np.gradient(nodes, axis=0), np.gradient(nodes, axis=1))
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return filled(normal, np.isnan(normal).any(-1))


def filled(values, missing):
    """The missing values borrowed from the nearest place that has one."""
    return values[tuple(distance_transform_edt(missing, return_distances=False, return_indices=True))]
