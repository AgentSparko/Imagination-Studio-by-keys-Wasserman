"""ComfyUI node: Viggle Remake's conditioning at the studio's Sharp size as well (app/remake.py, spark/spark_remake.py).

Viggle's node pack (comfyui/ComfyUI-Viggle-Remake, Apache-2.0, installed by spark/setup-remake.sh) takes a short edge
of 480 or 736, the two sizes Viggle measured. MiniMax H3 renders natively up to 768 (the studio's Sharp 1376x768), and
the node's own canvas rule keeps a source whose sides are multiples of 32 at its own size, so the only change is the
upper end of the range. Viggle's node is loaded from its own file and subclassed: its code is not copied here.

spark/comfy.sh copies this folder into ComfyUI/custom_nodes/studio_remake when Viggle's pack is installed beside it.
"""

import importlib.util
import os
import sys

_pack = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ComfyUI-Viggle-Remake", "nodes.py")
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if os.path.isfile(_pack):
    _spec = importlib.util.spec_from_file_location("studio_remake_viggle_nodes", _pack)
    _viggle = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _viggle
    _spec.loader.exec_module(_viggle)

    class StudioRemakeConditioning(_viggle.RemakeConditioning):
        @classmethod
        def INPUT_TYPES(cls):
            types = _viggle.RemakeConditioning.INPUT_TYPES()
            edge = types["required"]["short_edge"]
            types["required"]["short_edge"] = (edge[0], {**edge[1], "max": 768,
                                                         "tooltip": "480 (832x480), 736 (1280x736) or 768 (the studio's Sharp 1376x768)."})
            return types

    NODE_CLASS_MAPPINGS["StudioRemakeConditioning"] = StudioRemakeConditioning
    NODE_DISPLAY_NAME_MAPPINGS["StudioRemakeConditioning"] = "Viggle Remake Conditioning (studio sizes)"
