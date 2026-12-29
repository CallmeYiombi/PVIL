"""Extraction of cell-centred crops and their storage as zarr.

A crop is crop_size x crop_size about the centroid, in every channel and in the original dtype.
The instance mask of every cell in the crop, and the nucleus mask in the same labelling, are
relabelled 1..K and stored alongside it, and the new label of the centre cell is recorded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def extract_crop(image: np.ndarray, nuc: np.ndarray, cell: np.ndarray, cy: float, cx: float, label: int,
                 crop_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """image [C,H,W] and matched nuc/cell masks [H,W] -> (img, nuc, cell, center_label).
    Raises ValueError when the crop would cross the image border."""
    half = crop_size // 2
    y0, x0 = int(np.rint(cy)) - half, int(np.rint(cx)) - half
    h, w = cell.shape
    if y0 < 0 or x0 < 0 or y0 + crop_size > h or x0 + crop_size > w:
        raise ValueError("the crop crosses the border of the field of view")
    sl = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))
    c, n = cell[sl], nuc[sl]
    ids = np.union1d(np.unique(c), np.unique(n))
    ids = ids[ids > 0]
    lut = np.zeros(int(max(cell.max(), nuc.max())) + 1, np.uint16)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.uint16)
    return image[(slice(None),) + sl], lut[n], lut[c], int(lut[label])


class CropWriter:
    """The crop zarr of a dataset, written in order by a single writer process with the size known in advance."""

    def __init__(self, path: str | Path, n: int, n_channels: int, crop_size: int, dtype, chunk: int = 64):
        import zarr
        from zarr.codecs import BloscCodec

        comp = [BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")]
        root = zarr.open_group(str(path), mode="w")
        self.images = root.create_array("images", shape=(n, n_channels, crop_size, crop_size), dtype=dtype,
                                        chunks=(chunk, n_channels, crop_size, crop_size), compressors=comp)
        self.nuc = root.create_array("nuc_mask", shape=(n, crop_size, crop_size), dtype="uint16",
                                     chunks=(chunk, crop_size, crop_size), compressors=comp)
        self.cell = root.create_array("cell_mask", shape=(n, crop_size, crop_size), dtype="uint16",
                                      chunks=(chunk, crop_size, crop_size), compressors=comp)
        self.root = root

    def write(self, start: int, images: np.ndarray, nuc: np.ndarray, cell: np.ndarray) -> None:
        end = start + len(images)
        self.images[start:end] = images
        self.nuc[start:end] = nuc
        self.cell[start:end] = cell
