# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace Llama conversion spec (``hf_layout`` / ``hf_spec``) and safetensors loader wrapper."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ttml.common.utils import permute_proj_rows, unpermute_proj_rows

if TYPE_CHECKING:
    from ttml.distributed_checkpointing.formats.hf import HfCheckpoint, HfSpec, HfTensors, LoadResult
    from ttml.modules import AbstractModuleBase

from .. import WeightTyingType
from . import LlamaConfig, compute_swiglu_intermediate_size

__all__ = [
    "LoadResult",
    "hf_layout",
    "hf_spec",
    "load_from_safetensors",
    "patch_hf_config",
]

# Collapsed on read so the layout names each tensor once.
_NAME_ALIASES = {
    "wte.weight": "embed_tokens.weight",
    "transformer.wte.weight": "embed_tokens.weight",
}

# Shipped by some checkpoints; TTML derives these at runtime.
_NOT_WEIGHTS = ("rotary_emb.inv_freq",)

# Tying makes these one parameter, so the model keeps whichever name it walks first.
_TIED_SUFFIXES = ("fc/weight", "tok_emb/weight")


def _canonical(name: str) -> str:
    stripped = name.removeprefix("model.")
    stripped = _NAME_ALIASES.get(stripped, stripped)
    return stripped if stripped.startswith("lm_head.") else f"model.{stripped}"


def hf_layout(
    config: LlamaConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> dict[str, HfTensors]:
    """Map each parameter of a Llama built from *config* to the HF tensors its rows hold, in order.

    The one table load and export both read: a fused parameter holds several tensors (``qkv_linear`` q, k and v;
    ``w_gate_up`` gate and up), q and k rows are in TTML's RoPE order, and a tied embedding appears once. Shapes are
    HF's, which a canonical parameter matches: no TP interleave, no vocab padding. No model is needed, so the layout
    serves a dcp checkpoint as well as a live model. *parameter_names* infers the module root prefix (when *root* is
    omitted) and decides which of the tied names (``<root>/fc/weight``, ``<root>/tok_emb/weight``) the embedding goes
    by; when omitted they default to ``"Llama"`` and ``Llama/fc/weight`` (``Llama.hf_layout()`` passes the model's own
    parameter names).
    """
    from ttml.distributed_checkpointing.formats.hf import HfTensor, HfTensors
    from ttml.distributed_checkpointing.formats.hf._spec import _validate_str_iterable

    names: set[str] | None = None
    if parameter_names is not None:
        names = set(_validate_str_iterable(parameter_names, source="parameter_names", item_desc="parameter names"))
    if root is None:
        if names and (anchor := next((n for n in sorted(names) if n.endswith("/ln_fc/gamma")), None)) is not None:
            resolved_root = anchor.removesuffix("/ln_fc/gamma")
        elif names and (slashed := [n for n in names if "/" in n]):
            resolved_root = min(slashed).split("/", 1)[0]
        else:
            resolved_root = "Llama"
    else:
        if not isinstance(root, str):
            raise TypeError(f"root must be str or None, got {type(root).__name__}")
        if not root:
            raise ValueError("root must be a non-empty string")
        resolved_root = root
    root = resolved_root

    hidden = config.hidden_size
    embedding_shape = (config.vocab_size, hidden)
    layout: dict[str, HfTensors] = {}
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (f"{root}/{suffix}" for suffix in _TIED_SUFFIXES if names and f"{root}/{suffix}" in names),
            f"{root}/{_TIED_SUFFIXES[0]}",
        )
        layout[tied] = HfTensors((HfTensor("model.embed_tokens.weight", embedding_shape),))
    else:
        layout[f"{root}/tok_emb/weight"] = HfTensors((HfTensor("model.embed_tokens.weight", embedding_shape),))
        layout[f"{root}/fc/weight"] = HfTensors((HfTensor("lm_head.weight", embedding_shape),))
    layout[f"{root}/ln_fc/gamma"] = HfTensors((HfTensor("model.norm.weight", (hidden,)),))

    # As the model sizes them: GroupedQueryAttention and LlamaMLP.
    head_dim = hidden // config.num_attention_heads
    q_rows, kv_rows = config.num_attention_heads * head_dim, config.num_key_value_heads * head_dim
    intermediate_size = config.intermediate_size or compute_swiglu_intermediate_size(hidden)

    # HF's half-split RoPE rows <-> TTML's interleaved pairs, for q and k; V is not rotated.
    def rope_unpermute(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        return [
            unpermute_proj_rows(q, config.num_attention_heads),
            unpermute_proj_rows(k, config.num_key_value_heads),
            v,
        ]

    def rope_permute(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        return [
            permute_proj_rows(q, config.num_attention_heads),
            permute_proj_rows(k, config.num_key_value_heads),
            v,
        ]

    for layer in range(config.num_hidden_layers):
        param, hf = f"{root}/blocks/{layer}", f"model.layers.{layer}"
        layout[f"{param}/attention_norm/gamma"] = HfTensors((HfTensor(f"{hf}.input_layernorm.weight", (hidden,)),))
        layout[f"{param}/mlp_norm/gamma"] = HfTensors((HfTensor(f"{hf}.post_attention_layernorm.weight", (hidden,)),))
        # Block order is the contract with heads_creation, which reads [Q | K | V].
        layout[f"{param}/attention/qkv_linear/weight"] = HfTensors(
            (
                HfTensor(f"{hf}.self_attn.q_proj.weight", (q_rows, hidden)),
                HfTensor(f"{hf}.self_attn.k_proj.weight", (kv_rows, hidden)),
                HfTensor(f"{hf}.self_attn.v_proj.weight", (kv_rows, hidden)),
            ),
            from_hf=rope_unpermute,
            to_hf=rope_permute,
        )
        layout[f"{param}/attention/out_linear/weight"] = HfTensors(
            (HfTensor(f"{hf}.self_attn.o_proj.weight", (hidden, q_rows)),)
        )
        # Block order is the contract with swiglu_packed, which reads [gate | up].
        layout[f"{param}/mlp/w_gate_up/weight"] = HfTensors(
            (
                HfTensor(f"{hf}.mlp.gate_proj.weight", (intermediate_size, hidden)),
                HfTensor(f"{hf}.mlp.up_proj.weight", (intermediate_size, hidden)),
            )
        )
        layout[f"{param}/mlp/w2/weight"] = HfTensors(
            (HfTensor(f"{hf}.mlp.down_proj.weight", (hidden, intermediate_size)),)
        )
    return layout


def _biases(parameter_names: AbstractSet[str]) -> set[str]:
    """The one exemption from coverage: HF Llama ships no biases, so a model configured with them
    keeps its init values. Read off the model, so a newly biased layer needs no change here;
    ``_check_coverage`` withdraws the exemption for a checkpoint that does ship them."""
    return {name for name in parameter_names if name.endswith("/bias")}


def _check_coverage(
    parameter_names: AbstractSet[str], layout: Mapping[str, HfTensors], checkpoint_names: frozenset[str]
) -> None:
    """Every parameter must be mapped by *layout* or be a bias the checkpoint does not carry,
    and every layout entry must land. A renamed or newly fused module shows up here instead of as a quietly
    untrained weight; so does a checkpoint that ships the biases the model was built with."""
    targets = set(layout)

    def checkpoint_ships(bias: str) -> bool:
        """True if the checkpoint has a ``.bias`` beside a source of the sibling weight entry."""
        held = layout.get(bias.removesuffix("/bias") + "/weight")
        sources = tuple(t.name for t in held.tensors) if held else ()
        return any(source.removesuffix(".weight") + ".bias" in checkpoint_names for source in sources)

    biases = _biases(parameter_names)
    shipped_biases = sorted(bias for bias in biases if checkpoint_ships(bias))
    uncovered = sorted(parameter_names - targets - biases)
    unknown = sorted(targets - parameter_names)
    if not uncovered and not unknown and not shipped_biases:
        return

    def line(label: str, name: str) -> str:
        return f"\n  {label:<20}{name}"

    detail = "".join(line("no rule feeds", name) for name in uncovered)
    detail += "".join(line("no such parameter", name) for name in unknown)
    detail += "".join(line("bias shipped for", name) for name in shipped_biases)
    hints = []
    if uncovered or unknown:
        hints.append(f"Update hf_layout() in {Path(__file__).name} to match the model.")
    if shipped_biases:
        hints.append("This loader leaves biases at their init values and cannot load the ones this checkpoint ships.")
    raise RuntimeError(f"the loader and this Llama disagree about its parameters:{detail}\n" + "\n".join(hints))


def _prepare_load(
    checkpoint: HfCheckpoint,
    parameter_names: AbstractSet[str],
    layout: Mapping[str, HfTensors],
) -> None:
    _check_coverage(parameter_names, layout, checkpoint.names)


def patch_hf_config(config: LlamaConfig, hf_config: dict[str, Any]) -> None:
    """Keep a copied Llama ``config.json`` consistent with the exported model weights."""
    tied = config.weight_tying == WeightTyingType.Enabled
    if tied and hf_config.get("tie_word_embeddings") is not True:
        hf_config["tie_word_embeddings"] = True
    elif not tied and hf_config.get("tie_word_embeddings") is True:
        hf_config["tie_word_embeddings"] = False
    intermediate_size = config.intermediate_size or compute_swiglu_intermediate_size(config.hidden_size)
    head_dim = config.hidden_size // config.num_attention_heads
    for key, value in (
        ("vocab_size", config.vocab_size),
        ("hidden_size", config.hidden_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("num_key_value_heads", config.num_key_value_heads),
        ("intermediate_size", intermediate_size),
    ):
        if hf_config.get(key) != value:
            hf_config[key] = value
    if "head_dim" in hf_config and hf_config["head_dim"] != head_dim:
        hf_config["head_dim"] = head_dim


def hf_spec(
    config: LlamaConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """The HuggingFace conversion spec for a Llama built from *config*."""
    from ttml.distributed_checkpointing.formats.hf import HfSpec

    return HfSpec(
        layout=hf_layout(config, parameter_names, root=root),
        canonical_name=_canonical,
        ignored_key_suffixes=_NOT_WEIGHTS,
        tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        prepare_load=_prepare_load,
        patch_hf_config=lambda hf_cfg: patch_hf_config(config, hf_cfg),
    )


def load_from_safetensors(model: AbstractModuleBase, safetensors_path: str | os.PathLike[str]) -> LoadResult:
    """Load a HuggingFace Llama checkpoint into *model* via ``ttml.distributed_checkpointing.formats.hf.load``.

    *safetensors_path* is a directory of .safetensors files holding one complete model, with HF's tensor names.
    Structural, checkpoint-header, and model-metadata checks run before any parameter is written; per-parameter
    finiteness and overflow checks run during streaming load (see :func:`hf.load`).
    """
    from ttml.distributed_checkpointing.formats import hf as hf_format

    return hf_format.load(model, safetensors_path)


def __getattr__(name: str) -> Any:
    if name == "LoadResult":
        from ttml.distributed_checkpointing.formats.hf import LoadResult

        return LoadResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
