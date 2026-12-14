# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace safetensors checkpoint format on top of ``ttml.distributed_checkpointing``.

Models declare their parameter-to-HF conversion contract via :class:`HfSpec` / :class:`HfTensors`
(``model.hf_spec()`` or ``model.hf_layout()``); this package applies those conversions to read HuggingFace checkpoints
into live models (:func:`load`) and write HuggingFace model directories from live models (:func:`export`) or offline
from DCP checkpoints (:func:`export_from_checkpoint`).
"""

from ._reader import HfCheckpoint, LoadResult, load
from ._spec import (
    BlockTransform,
    ConfigPatcher,
    HfLayoutProvider,
    HfLoadPlan,
    HfSpec,
    HfSpecLike,
    HfSpecProvider,
    HfTensor,
    HfTensors,
    assemble_hf_tensors,
    check_canonical_shape,
    check_fused_layout,
    split_hf_tensors,
)
from ._writer import (
    HF_CONFIG_FILES,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    export,
    export_from_checkpoint,
    write,
)

__all__ = [
    "BlockTransform",
    "ConfigPatcher",
    "HF_CONFIG_FILES",
    "HfCheckpoint",
    "HfLayoutProvider",
    "HfLoadPlan",
    "HfSpec",
    "HfSpecLike",
    "HfSpecProvider",
    "HfTensor",
    "HfTensors",
    "LoadResult",
    "WEIGHTS_INDEX_NAME",
    "WEIGHTS_NAME",
    "assemble_hf_tensors",
    "check_canonical_shape",
    "check_fused_layout",
    "export",
    "export_from_checkpoint",
    "load",
    "split_hf_tensors",
    "write",
]
