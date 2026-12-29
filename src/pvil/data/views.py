"""View construction and augmentation, as batched GPU operations.

The inputs are the stored crop (uint8 [B,C,150,150]) and the binary masks of the centre cell
(nucleus, cell). The N view additionally takes the union masks of every cell in the crop
(nucleus, cell), via CropStore.load(with_all=True).

Order: resize (bilinear for images, nearest for masks), then brightness and contrast, then view
masking and density patches, then geometric augmentation. Brightness and contrast are applied
before masking so that the area outside the mask of the S view stays exactly zero and the CD/SD
patch intensities are preserved. The CD/SD patches are drawn at the 224 input resolution, and the
geometric augmentation is applied to the patches as well. Geometric parameters are drawn
separately (`sample_geometry`) so that several views of the same cell can receive the same
transform.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

VIEWS = ("C", "S", "CD", "SD", "N", "B")


def to_input(img_u8: torch.Tensor, nuc: torch.Tensor, cell: torch.Tensor, size: int, scale: float = 255.0,
             masks_all: tuple[torch.Tensor, torch.Tensor] | None = None):
    """uint8 [B,C,h,w] and two bool [B,h,w] -> float [B,C,size,size] in [0,1] and two bool masks.

    If masks_all = (all nuclei, all cells) is given it is resized the same way and returned as a
    fourth value.
    """
    x = F.interpolate(img_u8.float() / scale, size=(size, size), mode="bilinear", align_corners=False)
    ms = [nuc, cell] + (list(masks_all) if masks_all is not None else [])
    m = F.interpolate(torch.stack(ms, 1).float(), size=(size, size), mode="nearest") > 0.5
    if masks_all is None:
        return x, m[:, 0], m[:, 1]
    return x, m[:, 0], m[:, 1], (m[:, 2], m[:, 3])


def draw_density_patches(x: torch.Tensor, density: torch.Tensor, size: int, inset: int) -> torch.Tensor:
    """Draw a size x size square inset px from each corner, in every channel.

    The patch value is density [B] in [0,1].
    """
    H, W = x.shape[-2:]
    y = x.clone()
    v = density.to(x.dtype).view(-1, 1, 1, 1)
    for r in (inset, H - inset - size):
        for c in (inset, W - inset - size):
            y[..., r:r + size, c:c + size] = v
    return y


def _mask_channels(x: torch.Tensor, nuc: torch.Tensor, cell: torch.Tensor, dna_idx: int) -> torch.Tensor:
    """Zero the DNA channel outside the nucleus mask and every other channel outside the cell mask."""
    keep = cell[:, None].expand_as(x).clone()
    keep[:, dna_idx] = nuc
    return x * keep


def make_view(x: torch.Tensor, nuc: torch.Tensor, cell: torch.Tensor, view: str, dna_idx: int,
              density: torch.Tensor | None = None, patch: dict | None = None,
              masks_all: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """x [B,C,H,W] and centre-cell masks nuc/cell [B,H,W] -> the view image.

    C: the crop as imaged. S: the DNA channel is zeroed outside the nucleus mask and the other
    channels outside the cell mask. (Following the benchmark, the nucleus mask is not clipped to
    the cell mask.)
    CD/SD: C/S with density patches on top; density [B] in [0,1] (CropStore.density) and
    patch = {size, inset}.
    N: the rule of S applied with the union masks of every cell in the crop,
    masks_all = (nuclei, cells), so only the background is zeroed and the neighbouring cells are
    kept.
    """
    if view == "C":
        return x
    if view == "S":
        return _mask_channels(x, nuc, cell, dna_idx)
    if view == "N":
        if masks_all is None:
            raise ValueError("the N view needs masks_all, the nucleus and cell masks of every cell")
        return _mask_channels(x, masks_all[0], masks_all[1], dna_idx)
    if view in ("CD", "SD"):
        if density is None or patch is None:
            raise ValueError(f"the {view} view needs density and patch")
        base = make_view(x, nuc, cell, view[0], dna_idx)
        return draw_density_patches(base, density, patch["size"], patch["inset"])
    if view == "B":
        raise NotImplementedError("the B view is a stub")
    raise ValueError(f"unknown view: {view}")


def photometric(x: torch.Tensor, brightness: float, contrast: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """Per-image brightness (multiplicative) +/-brightness and contrast about the image mean."""
    b = x.shape[0]
    u = torch.rand(b, 2, device=x.device, generator=gen) * 2 - 1
    bf = (1 + brightness * u[:, 0]).view(b, 1, 1, 1)
    cf = (1 + contrast * u[:, 1]).view(b, 1, 1, 1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    return ((x - mean) * cf + mean) * bf


def sample_geometry(b: int, max_deg: float, hflip: bool, vflip: bool, device, gen: torch.Generator | None = None) -> dict:
    u = torch.rand(b, 3, device=device, generator=gen)
    return {"angle": u[:, 0] * math.radians(max_deg),
            "hflip": (u[:, 1] < 0.5) if hflip else torch.zeros(b, dtype=torch.bool, device=device),
            "vflip": (u[:, 2] < 0.5) if vflip else torch.zeros(b, dtype=torch.bool, device=device)}


def apply_geometry(x: torch.Tensor, g: dict) -> torch.Tensor:
    """Flip, then rotate about the centre (bilinear, zeros outside)."""
    x = torch.where(g["hflip"].view(-1, 1, 1, 1), x.flip(-1), x)
    x = torch.where(g["vflip"].view(-1, 1, 1, 1), x.flip(-2), x)
    cos, sin = torch.cos(g["angle"]), torch.sin(g["angle"])
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta.to(x.dtype), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def build_batch(img_u8, nuc, cell, *, view: str, dna_idx: int, size: int, augment: dict | None,
                gen: torch.Generator | None = None, density: torch.Tensor | None = None,
                patch: dict | None = None, masks_all: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Shared by training and inference.

    With augment set to None only the view is built, without augmentation. masks_all is needed for
    the N view only.
    """
    if masks_all is None:
        x, n, c = to_input(img_u8, nuc, cell, size)
        ma = None
    else:
        x, n, c, ma = to_input(img_u8, nuc, cell, size, masks_all=masks_all)
    if augment:
        x = photometric(x, augment["brightness"], augment["contrast"], gen)
    x = make_view(x, n, c, view, dna_idx, density, patch, ma)
    if augment:
        g = sample_geometry(x.shape[0], augment["rotate_deg"][1], augment["hflip"], augment["vflip"], x.device, gen)
        x = apply_geometry(x, g)
    return x


def build_mixed(img_u8, nuc, cell, *, views: tuple[str, ...], dna_idx: int, size: int, augment: dict | None,
                gen: torch.Generator | None = None, density: torch.Tensor | None = None,
                patch: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """View mixing: draw one view uniformly per sample and build only that view.

    Returns (x, index of the drawn view). The order is the one of build_batch: photometric, then
    view, then geometry.
    """
    x, n, c = to_input(img_u8, nuc, cell, size)
    if augment:
        x = photometric(x, augment["brightness"], augment["contrast"], gen)
    pick = torch.randint(len(views), (x.shape[0],), device=x.device, generator=gen)
    y = torch.zeros_like(x)
    for i, v in enumerate(views):
        sel = pick == i
        if sel.any():
            y[sel] = make_view(x[sel], n[sel], c[sel], v, dna_idx, None if density is None else density[sel], patch)
    if augment:
        g = sample_geometry(y.shape[0], augment["rotate_deg"][1], augment["hflip"], augment["vflip"], y.device, gen)
        y = apply_geometry(y, g)
    return y, pick


def build_pair(img_u8, nuc, cell, *, views: tuple[str, ...], dna_idx: int, size: int, augment: dict | None,
               gen: torch.Generator | None = None, density: torch.Tensor | None = None,
               patch: dict | None = None,
               masks_all: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """For PVIL training: give several views of the same cell the same photometric and geometric
    transform.

    The order is the one of build_batch (photometric, then view, then geometry).
    """
    if masks_all is None:
        x, n, c = to_input(img_u8, nuc, cell, size)
        ma = None
    else:
        x, n, c, ma = to_input(img_u8, nuc, cell, size, masks_all=masks_all)
    if augment:
        x = photometric(x, augment["brightness"], augment["contrast"], gen)
    out = {v: make_view(x, n, c, v, dna_idx, density, patch, ma) for v in views}
    if augment:
        g = sample_geometry(x.shape[0], augment["rotate_deg"][1], augment["hflip"], augment["vflip"], x.device, gen)
        out = {v: apply_geometry(t, g) for v, t in out.items()}
    return out
