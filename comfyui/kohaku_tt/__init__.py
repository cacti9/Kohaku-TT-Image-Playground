"""ComfyUI package: MOSS-Image rendering on Tenstorrent through the playground server.

Load it by symlinking this folder into ComfyUI's custom_nodes/ :

    ln -s <this repo>/comfyui/kohaku_tt <ComfyUI>/custom_nodes/kohaku_tt

The sibling modules are imported by absolute name because ComfyUI loads custom nodes
with spec_from_file_location, which does not make relative imports reliable.
"""

import os as _os
import sys as _sys

_HERE = _os.path.realpath(_os.path.dirname(_os.path.abspath(__file__)))
if _HERE not in _sys.path:
    _sys.path.insert(1, _HERE)

from kohaku_tt_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

WEB_DIRECTORY = "./web"

try:
    from server import PromptServer as _PromptServer
except ImportError:
    _PromptServer = None

if _PromptServer is not None:
    from kohaku_tt_dit_checkpoint_proxy import register_routes

    register_routes(_PromptServer.instance.routes)
    from kohaku_tt_lora_proxy import register_lora_route

    register_lora_route(_PromptServer.instance.routes)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
