"""Shared test fixtures: mock ComfyUI ModelPatcher, ModelPatcherDynamic (--fast), and multi-arch models."""
from __future__ import annotations

import copy
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn


class DummyBlock(nn.Module):
    def __init__(self, dim: int = 32, fused_qkv: bool = False) -> None:
        super().__init__()
        self.attn = nn.Module()
        if fused_qkv:
            self.attn.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
            self.attn.out_proj = nn.Linear(dim, dim, bias=False)
        else:
            self.attn.to_q = nn.Linear(dim, dim, bias=False)
            self.attn.to_k = nn.Linear(dim, dim, bias=False)
            self.attn.to_v = nn.Linear(dim, dim, bias=False)
            self.attn.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.mlp.fc2 = nn.Linear(dim * 2, dim, bias=False)
        self.adaln_proj = nn.Module()
        self.adaln_proj.linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.attn, "qkv_proj"):
            qkv = self.attn.qkv_proj(x)
            q, _, _ = qkv.chunk(3, dim=-1)
            h = self.attn.out_proj(q)
        else:
            h = self.attn.to_out[0](self.attn.to_q(x))
        h = self.mlp.fc2(torch.relu(self.mlp.fc1(h)))
        return x + h


class DummyDiffusionModel(nn.Module):
    def __init__(self, arch: str = "minimax_h3", dim: int = 32, num_blocks: int = 4) -> None:
        super().__init__()
        self.arch = arch
        self.dim = dim
        fused = arch == "minimax_h3"
        if arch in ("minimax_h3", "wan"):
            self.blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=fused) for _ in range(num_blocks)])
        elif arch in ("flux", "chroma"):
            self.double_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks // 2)])
            self.single_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks // 2)])
            if arch == "chroma":
                self.distilled_guidance_layer = nn.Linear(dim, dim, bias=False)
        elif arch == "sd35":
            self.joint_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks)])
        elif arch == "sdxl":
            self.input_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks // 2)])
            self.output_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks // 2)])
        else:  # ltx2, qwen_image, generic
            self.transformer_blocks = nn.ModuleList([DummyBlock(dim, fused_qkv=False) for _ in range(num_blocks)])
            if arch == "ltx2":
                self.caption_projection = nn.Linear(dim, dim, bias=False)
            elif arch == "qwen_image":
                self.img_in = nn.Linear(dim, dim, bias=False)
                self.txt_in = nn.Linear(dim, dim, bias=False)

    def _iter_blocks(self):
        for attr in ("blocks", "double_blocks", "single_blocks", "joint_blocks", "input_blocks", "output_blocks", "transformer_blocks"):
            if hasattr(self, attr):
                for b in getattr(self, attr):
                    yield b

    def forward(self, x: torch.Tensor, t: torch.Tensor | float = 0.5, **kwargs: Any) -> torch.Tensor:
        # Support 4D/5D latent shapes (B, C, H, W) by operating on last dim when matching or projecting
        orig_shape = x.shape
        if x.ndim >= 3 and x.shape[-1] == self.dim:
            h = x
            for blk in self._iter_blocks():
                h = blk(h)
            return h
        # Flatten spatial/batch into tokens of width self.dim
        flat = x.reshape(-1, self.dim)
        for blk in self._iter_blocks():
            flat = blk(flat)
        return flat.reshape(orig_shape)


class MockModelPatcher:
    """Minimal faithful stand-in for ComfyUI `ModelPatcher` (and subclass for `--fast` `ModelPatcherDynamic`)."""

    def __init__(self, arch: str = "minimax_h3", dim: int = 32, num_blocks: int = 4, has_dwd: bool = False) -> None:
        diff = DummyDiffusionModel(arch=arch, dim=dim, num_blocks=num_blocks)
        unet_cfg: dict[str, Any] = {"image_model": arch}
        if arch == "minimax_h3":
            unet_cfg.update({"num_attention_heads": 4, "attention_head_dim": dim // 4, "num_layers": num_blocks})
        self.model = SimpleNamespace(
            diffusion_model=diff,
            model_config=SimpleNamespace(unet_config=unet_cfg),
        )
        self.patches: dict[str, list[Any]] = {}
        self.patches_uuid = uuid.uuid4()
        self.model_options: dict[str, Any] = {"transformer_options": {}}
        self.additional_models: dict[str, Any] = {"dwd_head": object()} if has_dwd else {}
        self._wrappers: dict[str, dict[str, Any]] = {}

    def clone(self) -> "MockModelPatcher":
        c = self.__class__.__new__(self.__class__)
        c.model = self.model
        c.patches = {k: list(v) for k, v in self.patches.items()}
        c.patches_uuid = self.patches_uuid
        c.model_options = copy.deepcopy(self.model_options)
        c.additional_models = dict(self.additional_models)
        c._wrappers = {k: dict(v) for k, v in self._wrappers.items()}
        return c

    def add_patches(self, patches: dict[str, Any], strength_patch: float = 1.0, strength_model: float = 1.0) -> list[str]:
        added = []
        for k, v in patches.items():
            self.patches.setdefault(k, []).append((float(strength_patch), v, float(strength_model), None, None))
            added.append(k)
        return added

    def add_wrapper_with_key(self, wrapper_type: Any, key: str, fn: Any) -> None:
        wtype = str(wrapper_type)
        self._wrappers.setdefault(wtype, {})[key] = fn

    def apply_model(self, x: torch.Tensor, t: torch.Tensor | float, **kwargs: Any) -> torch.Tensor:
        def _base_exec(inp_x: torch.Tensor, inp_t: Any, **kw: Any) -> torch.Tensor:
            return self.model.diffusion_model(inp_x, inp_t, **kw)

        exec_fn = _base_exec
        # Chain all registered APPLY_MODEL wrappers cleanly
        for wdict in self._wrappers.values():
            for fn in wdict.values():
                prev = exec_fn
                exec_fn = lambda ix, it, _fn=fn, _prev=prev, **ikw: _fn(_prev, ix, it, **ikw)
        return exec_fn(x, t, **kwargs)


class MockModelPatcherDynamic(MockModelPatcher):
    """Stand-in for ComfyUI `--fast` `ModelPatcherDynamic` (dynamic weight offloading/streaming)."""

    is_dynamic_patcher: bool = True


def make_synthetic_lora_sd(
    model_patcher: MockModelPatcher,
    rank: int = 4,
    seed: int = 0,
    scale: float = 0.08,
    include_adaln: bool = False,
    include_dwd: bool = False,
    only_attn: bool = False,
    only_mlp: bool = False,
    prefix: str = "diffusion_model.",
) -> dict[str, torch.Tensor]:
    """Create a realistic synthetic LoRA state_dict targeting the mock model's linear layers."""
    gen = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    diff = model_patcher.model.diffusion_model
    for name, mod in diff.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if "adaln" in low and not include_adaln:
            continue
        if only_attn and "attn" not in low:
            continue
        if only_mlp and "mlp" not in low:
            continue
        out_f, in_f = mod.weight.shape
        r = min(rank, out_f, in_f)
        A = torch.randn((r, in_f), generator=gen, dtype=torch.float32) * scale
        B = torch.randn((out_f, r), generator=gen, dtype=torch.float32) * scale
        root = f"{prefix}{name}"
        sd[f"{root}.lora_A.weight"] = A
        sd[f"{root}.lora_B.weight"] = B
        sd[f"{root}.alpha"] = torch.tensor(float(r), dtype=torch.float32)

    if include_dwd:
        sd["dwd_head.proj.weight"] = torch.randn((4, 4), generator=gen)
    return sd


@pytest.fixture
def h3_patcher() -> MockModelPatcher:
    torch.manual_seed(0)
    return MockModelPatcher(arch="minimax_h3", dim=32, num_blocks=4, has_dwd=True)


@pytest.fixture
def h3_dynamic_patcher() -> MockModelPatcherDynamic:
    torch.manual_seed(0)
    return MockModelPatcherDynamic(arch="minimax_h3", dim=32, num_blocks=4, has_dwd=True)
