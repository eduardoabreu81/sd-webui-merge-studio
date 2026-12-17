"""Which WebUI this runs in: Forge Neo, or reForge, whose engine is ComfyUI's.

The modules that load and save models import Forge Neo's `backend` exactly as
they always did. Only where that package does not exist do they take the
stand-ins of `host_reforge`, which nothing imports on Forge Neo.
"""

from __future__ import annotations

import importlib.util
import sys


def _exists(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def is_reforge() -> bool:
    """True only where Forge Neo's backend is absent and reForge's loader is there."""
    return not _exists("backend") and _exists("modules_forge") and _exists("modules_forge.role_loader") and _exists("comfy")


#: Saving the text encoder and VAE in the same file needs Forge Neo's engine.
FULL_SAVE_REFUSED = (
    "On reForge, Merge Studio writes the diffusion model only: pick 'UNet Only'. "
    "Putting the text encoder and VAE in the same file works on Forge Neo."
)
