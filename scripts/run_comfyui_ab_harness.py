"""Live ComfyUI Production A/B Harness (Identical-Seed Naive Stack vs. Universal LoRA Hub).

Connects to ANY running ComfyUI instance (local PC or remote BossLvl via HTTP API) to run
true end-to-end production A/B tests on real checkpoints & LoRAs (MiniMax H3, Wan 2.1/2.2,
Flux.1, SDXL, SD 3.5, Qwen-Image, Chroma, LTX-2):

  - Takes two ComfyUI API-format prompt JSONs (`--workflow-naive` and `--workflow-hub`), OR a
    single workflow JSON plus `--auto-inject-filter` which automatically splices `UniversalLoRAFilter`
    right after the last `LoraLoader` / `LoraLoaderModelOnly` / `DWDUltraFrameLoader` node for
    zero-effort A/B testing!
  - Locks the exact same seed(s) across both branches, records exact server-side execution wall
    clock for Branch A (Naive) and Branch B (Universal LoRA Hub), downloads the rendered frames,
    and generates labeled side-by-side PNG comparison panels + 4x diff heatmaps + `ab_report.md`!

Usage:
    # Mode 1: Zero-effort auto-spliced A/B test from ONE existing ComfyUI API workflow JSON
    python scripts/run_comfyui_ab_harness.py \
        --server http://127.0.0.1:8188 \
        --workflow-naive my_existing_lora_chain_api.json \
        --auto-inject-filter \
        --preset balanced \
        --seeds 42 1337 \
        --out-dir ab_results/

    # Mode 2: Explicit two-workflow comparison (Naive chain vs UniversalLoRAHub workflow)
    python scripts/run_comfyui_ab_harness.py \
        --server http://127.0.0.1:8188 \
        --workflow-naive naive_api.json \
        --workflow-hub hub_api.json \
        --seeds 42 \
        --out-dir ab_results/
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

import torch
from PIL import Image

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lora_hub.ab_compare import build_ab_comparison

_LORA_LOADER_CLASSES = {
    "LoraLoader",
    "LoraLoaderModelOnly",
    "DWDUltraFrameLoader",
    "DWDUnifiedAdapterLoader",
    "Power Lora Loader (rgthree)",
}


def set_workflow_seed(prompt: dict[str, Any], seed: int) -> dict[str, Any]:
    """Deterministically set all seed / noise_seed widgets in an API-format ComfyUI prompt."""
    out = copy.deepcopy(prompt)
    for _nid, node in out.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for key in ("seed", "noise_seed"):
            if key in inputs and isinstance(inputs[key], (int, float)):
                inputs[key] = int(seed)
    return out


def auto_inject_universal_lora_filter(
    naive_prompt: dict[str, Any],
    preset: str = "balanced",
    default_role: str = "auto",
) -> dict[str, Any]:
    """Automatically splice `UniversalLoRAFilter` right after the terminal LoRA loader node in an API prompt.

    Rewires every downstream node that consumed the terminal LoRA loader's MODEL output (`slot 0`)
    so Branch B runs the exact same prompt, seed, sampler, and LoRAs through `UniversalLoRAFilter`!
    """
    hub_prompt = copy.deepcopy(naive_prompt)
    # Find all LoRA loader nodes and identify the terminal one (not fed into another LoRA loader)
    lora_nodes = {
        nid for nid, node in hub_prompt.items()
        if isinstance(node, dict) and node.get("class_type") in _LORA_LOADER_CLASSES
    }
    if not lora_nodes:
        raise ValueError("No stock LoRA loader nodes found in workflow; cannot auto-inject UniversalLoRAFilter.")

    fed_into_lora: set[str] = set()
    for nid in lora_nodes:
        model_in = hub_prompt[nid].get("inputs", {}).get("model")
        if isinstance(model_in, list) and len(model_in) >= 1 and str(model_in[0]) in lora_nodes:
            fed_into_lora.add(str(model_in[0]))

    terminal_candidates = sorted(lora_nodes - fed_into_lora)
    terminal_id = terminal_candidates[-1]

    filter_id = f"universal_lora_filter_{int(time.time())}"
    hub_prompt[filter_id] = {
        "class_type": "UniversalLoRAFilter",
        "inputs": {
            "model": [terminal_id, 0],
            "preset": preset,
            "default_role": default_role,
            "preserve_distill_patches": True,
            "dynamic_schedule": True,
            "flat_schedule_1_0": False,
        },
    }

    # Rewire every consumer of [terminal_id, 0] (except the newly injected filter itself!)
    for nid, node in hub_prompt.items():
        if nid == filter_id or not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for k, v in list(inputs.items()):
            if isinstance(v, list) and len(v) == 2 and str(v[0]) == terminal_id and int(v[1]) == 0:
                inputs[k] = [filter_id, 0]

    return hub_prompt


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _queue_and_fetch_images(server: str, prompt: dict[str, Any], poll_interval: float = 1.0, timeout_sec: float = 900.0) -> tuple[torch.Tensor, float]:
    """Queue an API prompt on a live ComfyUI server, wait for completion, and return `(images [B,H,W,3], elapsed_sec)`."""
    base = server.rstrip("/")
    t0 = time.perf_counter()
    queued = _http_json(f"{base}/prompt", {"prompt": prompt})
    prompt_id = queued["prompt_id"]

    deadline = time.time() + timeout_sec
    history_entry = None
    while time.time() < deadline:
        hist = _http_json(f"{base}/history/{prompt_id}")
        if prompt_id in hist:
            history_entry = hist[prompt_id]
            break
        time.sleep(poll_interval)
    elapsed = time.perf_counter() - t0
    if history_entry is None:
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s.")

    tensors: list[torch.Tensor] = []
    outputs = history_entry.get("outputs", {})
    for _nid, out in outputs.items():
        for img_info in out.get("images", []):
            qs = urllib.parse.urlencode({
                "filename": img_info["filename"],
                "subfolder": img_info.get("subfolder", ""),
                "type": img_info.get("type", "output"),
            })
            with urllib.request.urlopen(f"{base}/view?{qs}", timeout=60.0) as resp:
                pil_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                arr = torch.tensor(list(pil_img.getdata()), dtype=torch.float32).reshape(pil_img.height, pil_img.width, 3) / 255.0
                tensors.append(arr)

    if not tensors:
        raise RuntimeError(f"ComfyUI prompt {prompt_id} completed but produced no image outputs.")
    return torch.stack(tensors, dim=0), elapsed


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Live ComfyUI Identical-Seed A/B Comparison (Naive vs UniversalLoRAHub)")
    ap.add_argument("--server", type=str, default="http://127.0.0.1:8188", help="ComfyUI server base URL")
    ap.add_argument("--workflow-naive", type=pathlib.Path, required=True, help="API-format JSON workflow for Branch A (Naive)")
    ap.add_argument("--workflow-hub", type=pathlib.Path, default=None, help="API-format JSON workflow for Branch B (UniversalLoRAHub)")
    ap.add_argument("--auto-inject-filter", action="store_true", help="Auto-splice UniversalLoRAFilter into Branch A workflow")
    ap.add_argument("--preset", type=str, default="balanced", choices=["balanced", "strict_safe", "unleashed"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("ab_results"))
    args = ap.parse_args()

    naive_base = json.loads(args.workflow_naive.read_text(encoding="utf-8"))
    if args.workflow_hub is not None:
        hub_base = json.loads(args.workflow_hub.read_text(encoding="utf-8"))
    elif args.auto_inject_filter:
        hub_base = auto_inject_universal_lora_filter(naive_base, preset=args.preset)
    else:
        raise SystemExit("Provide either --workflow-hub or --auto-inject-filter.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for seed in args.seeds:
        print(f"[ComfyUI A/B] Running seed={seed} on {args.server} ...", flush=True)
        imgs_a, sec_a = _queue_and_fetch_images(args.server, set_workflow_seed(naive_base, seed))
        imgs_b, sec_b = _queue_and_fetch_images(args.server, set_workflow_seed(hub_base, seed))

        ab_img, ab_md, ab_dict = build_ab_comparison(
            imgs_a,
            imgs_b,
            label_a=f"A: NAIVE ({sec_a:.1f}s)",
            label_b=f"B: UNIVERSAL LORA HUB [{args.preset}] ({sec_b:.1f}s)",
        )
        # Save side-by-side PNG(s)
        for fi in range(ab_img.shape[0]):
            arr = (ab_img[fi].clamp(0, 1).cpu().numpy() * 255.0).round().astype("uint8")
            out_png = args.out_dir / f"ab_seed{seed}_frame{fi:03d}.png"
            Image.fromarray(arr).save(out_png)

        (args.out_dir / f"ab_seed{seed}_report.md").write_text(ab_md, encoding="utf-8")
        ab_dict["seed"] = seed
        ab_dict["time_naive_sec"] = round(sec_a, 2)
        ab_dict["time_hub_sec"] = round(sec_b, 2)
        summary_rows.append(ab_dict)
        print(f"  seed={seed} done | Naive={sec_a:.1f}s vs Hub={sec_b:.1f}s | saved -> {args.out_dir}", flush=True)

    (args.out_dir / "ab_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"[ComfyUI A/B] Complete! Summary saved to {args.out_dir / 'ab_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
