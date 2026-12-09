"""ComfyUI-Universal-LoRA-Hub — Standalone Architecture-Agnostic Multi-LoRA Stack Orchestrator."""
from .lora_hub.key_mapper import install_minimax_h3_lora_keys_hook
from .lora_hub.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

install_minimax_h3_lora_keys_hook()

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
