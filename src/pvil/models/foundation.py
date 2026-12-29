"""Published foundation backbones used for comparison: OpenPhenom (CA-MAE ViT-S/16) and SubCell
(MAE ViT-B/16 with gated attention pooling).

They are either fine-tuned with the recipe of the control encoder (frozen trunk, LoRA, a
128-dimensional GeGLU head) or used as fixed features, without LoRA and without a head.
The external code and weights live under `models_dir` of configs/paths.yaml, in openphenom/ and
subcell/, and are not kept in git.
  - OpenPhenom: recursionpharma/OpenPhenom on the Hugging Face Hub, under the Recursion
    non-commercial EULA, which requires the paper to name it "Phenom-Beta" and to state that it was
    modified (by LoRA).
    The input is raw 0-255 values [B, C, 256, 256]; each channel is tokenised separately into 256
    tokens, and the model's own input_norm (/255 followed by InstanceNorm2d) is used.
    The feature is the mean of the patch tokens without the CLS token (384 dimensions), as in
    MAEModel.predict of the released code.
  - SubCell: vit_model.py from CellProfiling/SubCellPortable (MIT) with the weights
    all_channels_MAE-CellS-ProtS-Pool.pth, which take four channels (r, y, b, g).
    The feature is the 1536-dimensional output of the two-head GatedAttentionPooler, as in pool_op
    of the released code.
Choices not fixed by the published code: the SubCell input slot r (microtubules) has no
counterpart in Cell Painting and is held at zero.
The slots y (ER) and b (DNA) start from the corresponding channel and g (protein) from the mean of
the remaining channels, as learnable 1x1 convolutions, and each slot is min-max normalised per
image, as in the published recipe.
As fixed features these initial values are used unchanged.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn

from pvil.models.cpbg import GeGLUHead, ImageEncoder

FAMILIES = ("dinov3", "openphenom", "subcell")
SUBCELL_WEIGHTS = "all_channels_MAE-CellS-ProtS-Pool.pth"


def family_of(model_cfg) -> str:
    f = str(model_cfg.get("family", "dinov3"))
    if f not in FAMILIES:
        raise ValueError(f"model.family {f!r}: {FAMILIES}")
    return f


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class SubCellAdapter(nn.Module):
    """C channels -> the four SubCell input slots (r microtubules, y ER, b DNA, g protein). r is held at
    zero; y, b and g are learnable 1x1 convolutions without bias, each min-max normalised per image."""

    def __init__(self, in_channels: int, dna_idx: int, er_idx: int):
        super().__init__()
        if dna_idx == er_idx or not (0 <= dna_idx < in_channels and 0 <= er_idx < in_channels):
            raise ValueError(f"dna_idx {dna_idx}, er_idx {er_idx}, in_channels {in_channels}")
        rest = [i for i in range(in_channels) if i not in (dna_idx, er_idx)]
        w = torch.zeros(3, in_channels)
        w[0, er_idx] = 1.0
        w[1, dna_idx] = 1.0
        w[2, rest] = 1.0 / len(rest)
        self.conv = nn.Conv2d(in_channels, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(w.view(3, in_channels, 1, 1))

    def forward(self, x):
        y = self.conv(x)
        lo = y.amin(dim=(2, 3), keepdim=True)
        hi = y.amax(dim=(2, 3), keepdim=True)
        y = (y - lo) / (hi - lo).clamp_min(1e-6)
        return torch.cat([torch.zeros_like(y[:, :1]), y], dim=1)


class _OpenPhenomTrunk(nn.Module):
    def __init__(self, model_dir: Path):
        super().__init__()
        if str(model_dir.parent) not in sys.path:
            sys.path.insert(0, str(model_dir.parent))
        hm = importlib.import_module(f"{model_dir.name}.huggingface_mae")
        net = hm.MAEModel.from_pretrained(str(model_dir))
        self.vit = net.encoder.vit_backbone
        self.input_norm = net.input_norm
        self.out_dim = int(self.vit.embed_dim)
        self.weights_sha256 = sha256_file(model_dir / "model.safetensors")

    def set_grad_checkpointing(self, on: bool = True):
        self.vit.set_grad_checkpointing(on)

    def forward(self, x01):
        if x01.shape[-1] != 256 or x01.shape[-2] != 256:
            raise ValueError(f"OpenPhenom needs a 256x256 input, which gives 256 tokens per channel: {tuple(x01.shape)}")
        tok = self.vit.forward_features(self.input_norm(x01 * 255.0))
        return tok[:, 1:, :].mean(dim=1)


class GatedAttentionPooler(nn.Module):
    """The GatedAttentionPooler of vit_model.py from CellProfiling/SubCellPortable
    (MIT, Copyright (c) 2024 CellProfiling), transcribed unchanged so that the weight keys match."""

    def __init__(self, dim: int, int_dim: int = 512, num_heads: int = 1, out_dim: int | None = None):
        super().__init__()
        self.num_heads = num_heads
        self.attention_v = nn.Sequential(nn.Linear(dim, int_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(dim, int_dim), nn.GELU())
        self.attention = nn.Linear(int_dim, num_heads)
        self.softmax = nn.Softmax(dim=-1)
        if out_dim is None:
            self.out_dim, self.out_proj = dim * num_heads, nn.Identity()
        else:
            self.out_dim, self.out_proj = out_dim, nn.Linear(dim * num_heads, out_dim)

    def forward(self, x):
        attn = self.softmax(self.attention(self.attention_v(x) * self.attention_u(x)).permute(0, 2, 1))
        x = torch.bmm(attn, x).view(x.shape[0], -1)
        return self.out_proj(x), attn


_SUBCELL_KEYMAP = ((".attention.attention.query.", ".attention.q_proj."), (".attention.attention.key.", ".attention.k_proj."),
                   (".attention.attention.value.", ".attention.v_proj."), (".attention.output.dense.", ".attention.o_proj."),
                   (".intermediate.dense.", ".mlp.fc1."), (".output.dense.", ".mlp.fc2."))


def _subcell_key(k: str) -> str:
    k = k.replace("encoder.layer.", "layers.", 1)
    for a, b in _SUBCELL_KEYMAP:
        if a in k:
            return k.replace(a, b, 1)
    return k


class _SubCellTrunk(nn.Module):
    def __init__(self, model_dir: Path):
        super().__init__()
        import yaml
        from transformers import ViTConfig, ViTModel
        cfg = yaml.safe_load((model_dir / "model_config.yaml").read_text())["model_config"]
        self.encoder = ViTModel(ViTConfig(**cfg["vit_model"]), add_pooling_layer=False)
        self.pool = GatedAttentionPooler(**cfg["pool_model"])
        wpath = model_dir / SUBCELL_WEIGHTS
        ck = torch.load(wpath, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict({_subcell_key(k[len("encoder."):]): v for k, v in ck.items() if "encoder." in k})
        pool = {k.replace("pool_model.", ""): v for k, v in ck.items() if "pool_model." in k}
        self.pool.load_state_dict({k.replace("1.", "0."): v for k, v in pool.items()})
        self.out_dim = int(self.pool.out_dim)
        self.weights_sha256 = sha256_file(wpath)

    def set_grad_checkpointing(self, on: bool = True):
        if on:
            self.encoder.gradient_checkpointing_enable()

    def forward(self, x):
        h = self.encoder(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        return self.pool(h)[0]


class FoundationImageEncoder(nn.Module):
    """Fine-tuned form: adapter, then the frozen trunk with LoRA, then a GeGLU head of width out_dim.
    With frozen set, the trunk features are returned as they are, without LoRA and without a head.
    The attribute names (adapter, backbone, head) are those of ImageEncoder, so that param_groups
    and trainable_state of train.py apply unchanged."""

    def __init__(self, family: str, in_channels: int, lora: dict | None, out_dim: int, models_dir: str | Path,
                 subcell_slots: dict | None = None, channel_names: list | None = None, frozen: bool = False,
                 grad_checkpointing: bool = False):
        super().__init__()
        models_dir = Path(models_dir)
        self.family, self.frozen = family, frozen
        if family == "openphenom":
            self.adapter = nn.Identity()
            trunk = _OpenPhenomTrunk(models_dir / "openphenom")
        elif family == "subcell":
            if subcell_slots is None or channel_names is None:
                raise ValueError("subcell needs model.subcell_slots {dna, er} and the channel names")
            names = list(channel_names)
            self.adapter = SubCellAdapter(in_channels, names.index(subcell_slots["dna"]), names.index(subcell_slots["er"]))
            trunk = _SubCellTrunk(models_dir / "subcell")
        else:
            raise ValueError(family)
        self.weights_sha256 = trunk.weights_sha256
        self.feat_dim = trunk.out_dim
        for p in trunk.parameters():
            p.requires_grad_(False)
        if grad_checkpointing:
            trunk.set_grad_checkpointing(True)
        if frozen:
            for p in self.adapter.parameters():
                p.requires_grad_(False)
            self.backbone, self.head = trunk, None
        else:
            from peft import LoraConfig, inject_adapter_in_model
            cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             target_modules=lora["target_modules"])
            self.backbone = inject_adapter_in_model(cfg, trunk)
            n_lora = 0
            for n, p in self.backbone.named_parameters():
                p.requires_grad_("lora_" in n)
                n_lora += p.numel() if "lora_" in n else 0
            if n_lora == 0:
                raise ValueError(f"no module matches the LoRA targets: {lora['target_modules']}")
            self.head = GeGLUHead(self.feat_dim, out_dim)

    def features(self, x):
        return self.backbone(self.adapter(x))

    def forward(self, x):
        f = self.features(x)
        return f if self.head is None else self.head(f)


def build_image_encoder(cfg, n_channels: int, channel_names: list | None = None, grad_checkpointing: bool = False,
                        frozen: bool = False) -> nn.Module:
    """With model.family absent or set to dinov3, build the plain ImageEncoder with the same arguments
    as before, leaving the behaviour unchanged."""
    from omegaconf import OmegaConf
    m = cfg.model
    f = family_of(m)
    if f == "dinov3":
        if frozen:
            raise ValueError("fixed dinov3 features are not built through this path")
        return ImageEncoder(n_channels, m.backbone, OmegaConf.to_container(m.lora), m.image_head.out_dim,
                            grad_checkpointing=grad_checkpointing)
    slots = OmegaConf.to_container(m.subcell_slots) if m.get("subcell_slots") is not None else None
    return FoundationImageEncoder(f, n_channels, None if frozen else OmegaConf.to_container(m.lora), m.image_head.out_dim,
                                  cfg.paths.models_dir, subcell_slots=slots, channel_names=channel_names, frozen=frozen,
                                  grad_checkpointing=grad_checkpointing)
