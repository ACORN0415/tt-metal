# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Deprecated alias for :mod:`ttml.models.llama.hf_format`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from . import hf_format as _hf_format
from .hf_format import hf_layout, hf_spec, load_from_safetensors, patch_hf_config

if TYPE_CHECKING:
    from .hf_format import LoadResult

warnings.warn(
    "ttml.models.llama.safetensors_loader has moved to ttml.models.llama.hf_format "
    "and will be removed in a future release.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "LoadResult",
    "hf_layout",
    "hf_spec",
    "load_from_safetensors",
    "patch_hf_config",
]


def __getattr__(name: str) -> Any:
    if name == "LoadResult":
        return getattr(_hf_format, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
