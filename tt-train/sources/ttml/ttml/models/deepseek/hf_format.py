# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace ``DeepseekV3ForCausalLM`` conversion spec (``hf_layout`` / ``hf_spec``) for Python DeepSeek.

- Loading and exporting go through ``ttml.distributed_checkpointing.formats.hf`` (``hf.load``, ``hf.export``,
  ``hf.export_from_checkpoint``) using ``DeepSeek.hf_spec()`` / ``DeepSeekConfig.hf_spec()``.
- Covers MLA with or without Q-LoRA (``q_lora_rank == 0`` vs ``> 0``), dense MLP layers, MoE layers with shared and
  routed experts (both ``moe_type="dense"`` and ``moe_type="sparse_ep"``, including EP > 1 where each ``w_gate_i`` /
  ``w_up_i`` / ``w_down_i`` parameter stacks ``D`` global experts along dim 0), and the ``_expert_bias`` buffer
  (``mlp.gate.e_score_correction_bias``).
- Assumes HuggingFace DeepSeek-V3's default ``rope_interleave=True`` (interleaved RoPE pairs, matching ``ttml``'s
  ``mla_q_rope`` and ``rope`` directly without row permutation).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Iterable

from ttml.distributed_checkpointing.formats import hf as hf_format
from ttml.distributed_checkpointing.formats.hf import HfSpec, HfTensor, HfTensors, LoadResult

from .transformer import resolve_moe_ep_axis

if TYPE_CHECKING:
    from . import DeepSeek, DeepSeekConfig


def _resolve_moe_layout(
    config: DeepSeekConfig,
    names: set[str] | None,
    root: str,
) -> tuple[str, int, int]:
    """Return ``(mode, ep_size, e_local)`` for MoE layers.

    When *names* is given (live model or offline DCP checkpoint), infers dense vs ``sparse_ep`` and ``e_local``
    directly from the parameter names so offline ``export_from_checkpoint`` works without a device or mesh.
    """
    n_experts = config.n_routed_experts
    if names and config.n_dense_layers < config.n_layers:
        prefix = f"{root}/blocks/{config.n_dense_layers}/ffn/"
        sparse_gates = [n for n in names if n.startswith(f"{prefix}w_gate_")]
        if sparse_gates:
            e_local = len(sparse_gates)
            if n_experts % e_local != 0:
                raise ValueError(
                    f"DeepSeekConfig.n_routed_experts ({n_experts}) is not divisible by "
                    f"local sparse_ep expert count ({e_local})"
                )
            return "sparse_ep", n_experts // e_local, e_local
        if any(n.startswith(f"{prefix}experts/") for n in names):
            return "dense", 1, n_experts

    moe_type = str(getattr(config, "moe_type", "sparse_ep")).lower()
    if moe_type == "dense":
        return "dense", 1, n_experts
    if moe_type != "sparse_ep":
        raise ValueError(f"DeepSeekConfig.moe_type must be 'dense' or 'sparse_ep', got {moe_type!r}")

    import ttml as _ttml

    ep_axis = resolve_moe_ep_axis(config)
    ep_size = _ttml.mesh().axis_size(ep_axis) if ep_axis is not None else 1
    if n_experts % ep_size != 0:
        raise ValueError(f"DeepSeekConfig.n_routed_experts ({n_experts}) must be divisible by EP axis size ({ep_size})")
    return "sparse_ep", ep_size, n_experts // ep_size


def hf_layout(
    config: DeepSeekConfig,
    parameter_names: Iterable[str] | None = None,
    root: str = "DeepSeek",
) -> dict[str, HfTensors]:
    """Map each parameter (and ``_expert_bias`` buffer) of a ``DeepSeek`` built from *config* to the HF
    ``DeepseekV3ForCausalLM`` tensors it holds.

    *parameter_names* gives the root name and (for ``sparse_ep``) the EP sharding factor ``D = n_routed_experts //
    e_local``; by default ``root`` and the active mesh's EP axis size (or 1 when no mesh is open).
    """
    if isinstance(parameter_names, (str, bytes)):
        raise TypeError(f"parameter_names must be an iterable of parameter names, not {type(parameter_names).__name__}")
    names = set(parameter_names) if parameter_names is not None else None
    if names:
        root = min(names).split("/", 1)[0]

    dim = config.dim
    vocab = config.vocab_size
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    q_out = config.n_heads * qk_head_dim
    kv_up_out = config.n_heads * (config.qk_nope_head_dim + config.v_head_dim)
    attn_in = config.n_heads * config.v_head_dim
    moe_mode, ep_size, e_local = _resolve_moe_layout(config, names, root)

    def held(hf_name: str, shape: tuple[int, ...]) -> HfTensors:
        return HfTensors((HfTensor(hf_name, shape),))

    layout: dict[str, HfTensors] = {
        f"{root}/tok_emb/weight": held("model.embed_tokens.weight", (vocab, dim)),
        f"{root}/head/weight": held("lm_head.weight", (vocab, dim)),
        f"{root}/norm/gamma": held("model.norm.weight", (dim,)),
    }

    for i in range(config.n_layers):
        p, hf = f"{root}/blocks/{i}", f"model.layers.{i}"
        layout[f"{p}/attn_norm/gamma"] = held(f"{hf}.input_layernorm.weight", (dim,))
        layout[f"{p}/ffn_norm/gamma"] = held(f"{hf}.post_attention_layernorm.weight", (dim,))

        # MLA
        if config.q_lora_rank == 0:
            layout[f"{p}/attn/wq/weight"] = held(f"{hf}.self_attn.q_proj.weight", (q_out, dim))
        else:
            layout[f"{p}/attn/wq_a/weight"] = held(f"{hf}.self_attn.q_a_proj.weight", (config.q_lora_rank, dim))
            layout[f"{p}/attn/q_norm/gamma"] = held(f"{hf}.self_attn.q_a_layernorm.weight", (config.q_lora_rank,))
            layout[f"{p}/attn/wq_b/weight"] = held(f"{hf}.self_attn.q_b_proj.weight", (q_out, config.q_lora_rank))
        layout[f"{p}/attn/wkv_a/weight"] = held(
            f"{hf}.self_attn.kv_a_proj_with_mqa.weight", (config.kv_lora_rank + config.qk_rope_head_dim, dim)
        )
        layout[f"{p}/attn/kv_norm/gamma"] = held(f"{hf}.self_attn.kv_a_layernorm.weight", (config.kv_lora_rank,))
        layout[f"{p}/attn/wkv_b/weight"] = held(f"{hf}.self_attn.kv_b_proj.weight", (kv_up_out, config.kv_lora_rank))
        layout[f"{p}/attn/wo/weight"] = held(f"{hf}.self_attn.o_proj.weight", (dim, attn_in))

        # FFN: dense SwiGLU MLP for the first n_dense_layers, MoE for the rest
        if i < config.n_dense_layers:
            layout[f"{p}/ffn/w1/weight"] = held(f"{hf}.mlp.gate_proj.weight", (config.inter_dim, dim))
            layout[f"{p}/ffn/w3/weight"] = held(f"{hf}.mlp.up_proj.weight", (config.inter_dim, dim))
            layout[f"{p}/ffn/w2/weight"] = held(f"{hf}.mlp.down_proj.weight", (dim, config.inter_dim))
        else:
            layout[f"{p}/ffn/gate/weight"] = held(f"{hf}.mlp.gate.weight", (config.n_routed_experts, dim))
            layout[f"{p}/ffn/_expert_bias"] = held(f"{hf}.mlp.gate.e_score_correction_bias", (config.n_routed_experts,))
            if config.n_shared_experts > 0:
                shared_inter = config.n_shared_experts * config.moe_inter_dim
                layout[f"{p}/ffn/shared_experts/w1/weight"] = held(
                    f"{hf}.mlp.shared_experts.gate_proj.weight", (shared_inter, dim)
                )
                layout[f"{p}/ffn/shared_experts/w3/weight"] = held(
                    f"{hf}.mlp.shared_experts.up_proj.weight", (shared_inter, dim)
                )
                layout[f"{p}/ffn/shared_experts/w2/weight"] = held(
                    f"{hf}.mlp.shared_experts.down_proj.weight", (dim, shared_inter)
                )

            if moe_mode == "dense":
                for e in range(config.n_routed_experts):
                    layout[f"{p}/ffn/experts/{e}/w1/weight"] = held(
                        f"{hf}.mlp.experts.{e}.gate_proj.weight", (config.moe_inter_dim, dim)
                    )
                    layout[f"{p}/ffn/experts/{e}/w3/weight"] = held(
                        f"{hf}.mlp.experts.{e}.up_proj.weight", (config.moe_inter_dim, dim)
                    )
                    layout[f"{p}/ffn/experts/{e}/w2/weight"] = held(
                        f"{hf}.mlp.experts.{e}.down_proj.weight", (dim, config.moe_inter_dim)
                    )
            else:
                stacked = ep_size > 1
                for j in range(e_local):
                    global_experts = [r * e_local + j for r in range(ep_size)]
                    layout[f"{p}/ffn/w_gate_{j}"] = HfTensors(
                        tuple(
                            HfTensor(f"{hf}.mlp.experts.{e}.gate_proj.weight", (config.moe_inter_dim, dim))
                            for e in global_experts
                        ),
                        stacked=stacked,
                    )
                    layout[f"{p}/ffn/w_up_{j}"] = HfTensors(
                        tuple(
                            HfTensor(f"{hf}.mlp.experts.{e}.up_proj.weight", (config.moe_inter_dim, dim))
                            for e in global_experts
                        ),
                        stacked=stacked,
                    )
                    layout[f"{p}/ffn/w_down_{j}"] = HfTensors(
                        tuple(
                            HfTensor(f"{hf}.mlp.experts.{e}.down_proj.weight", (dim, config.moe_inter_dim))
                            for e in global_experts
                        ),
                        stacked=stacked,
                    )

    return layout


def patch_hf_config(config: DeepSeekConfig, hf_config: dict[str, Any]) -> None:
    """Keep a copied DeepSeek-V3 ``config.json`` consistent with the exported weights."""
    if hf_config.get("tie_word_embeddings") is not False:
        hf_config["tie_word_embeddings"] = False
    if hf_config.get("vocab_size") != config.vocab_size:
        hf_config["vocab_size"] = config.vocab_size


def hf_spec(
    config: DeepSeekConfig,
    parameter_names: Iterable[str] | None = None,
    root: str = "DeepSeek",
) -> HfSpec:
    """The HuggingFace conversion spec for a ``DeepSeek`` built from *config*."""
    return HfSpec(
        layout=hf_layout(config, parameter_names, root=root),
        tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        patch_hf_config=lambda hf_cfg: patch_hf_config(config, hf_cfg),
    )


def load_from_safetensors(
    model: DeepSeek,
    safetensors_path: str | os.PathLike,
    config: DeepSeekConfig | None = None,
) -> LoadResult:
    """Load HuggingFace ``DeepseekV3ForCausalLM`` safetensors into a Python DeepSeek model, through ``hf.load``.

    Every check runs before any parameter is written: a missing tensor, or one whose shape is not what *config*
    implies, raises. Parameters the table does not map keep their values and are reported.
    """
    resolved_config = model.config if config is None else config
    parameters = model.parameters()
    if not parameters:
        raise RuntimeError("model has no parameters; cannot infer root prefix")
    result = hf_format.load(model, safetensors_path, spec=hf_spec(resolved_config, parameters))
    if result.left_at_init or result.unused:
        print(result)
    return result
