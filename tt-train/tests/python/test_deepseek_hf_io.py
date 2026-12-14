# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek's HF table (``ttml.models.deepseek.hf_layout``), against ``transformers.DeepseekV3ForCausalLM``.

Covers:
  - ``HfTensors(stacked=True)`` (dim-0 stacked experts for ``SparseMoEEP`` at EP > 1),
  - ``_expert_bias`` buffer <-> ``mlp.gate.e_score_correction_bias`` (while ignoring internal ``_token_counts``),
  - MLA with and without Q-LoRA (``q_lora_rank > 0`` and ``q_lora_rank == 0``),
  - both ``moe_type="dense"`` and ``moe_type="sparse_ep"``,
  - non-tile-multiple ``vocab_size`` padding via ``checkpoint_layout``,
  - forward logit parity against ``transformers.DeepseekV3ForCausalLM``,
  - live ``hf.export`` and offline ``hf.export_from_checkpoint`` round-trips.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.distributed_checkpointing.formats import hf
from ttml.distributed_checkpointing.formats.hf import HfTensor, HfTensors
from ttml.distributed_checkpointing.formats.hf._spec import (
    assemble_hf_tensors,
    check_canonical_shape,
    split_hf_tensors,
)
from ttml.models.deepseek import (
    DeepSeek,
    DeepSeekConfig,
    hf_layout,
    hf_spec,
    load_from_safetensors,
)
from ttml.models.deepseek.hf_format import patch_hf_config

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

DIM = 64
INTER_DIM = 128
MOE_INTER_DIM = 64
LAYERS = 2
DENSE_LAYERS = 1
HEADS = 4
ROUTED_EXPERTS = 4
SHARED_EXPERTS = 1
ACTIVATED_EXPERTS = 2
EXPERT_GROUPS = 2
LIMITED_GROUPS = 1
KV_LORA_RANK = 32
QK_NOPE_DIM = 32
QK_ROPE_DIM = 32
V_HEAD_DIM = 32
VOCAB = 120  # not a multiple of 32: tok_emb and head are tile-padded to 128 rows
SEQ = 32
ROPE_THETA = 10000.0
ROUTE_SCALE = 2.5

# BF16 logit parity bounds against transformers float32 reference.
LOGITS_MAX_ULP = 64.0
LOGITS_P99_ULP = 16.0


def hf_deepseek(directory, *, q_lora_rank: int = 32):
    """Save a small random ``DeepseekV3ForCausalLM`` into *directory* in bf16; return a prompt and HF's fp32 logits."""
    config = transformers.DeepseekV3Config(
        vocab_size=VOCAB,
        hidden_size=DIM,
        intermediate_size=INTER_DIM,
        moe_intermediate_size=MOE_INTER_DIM,
        num_hidden_layers=LAYERS,
        first_k_dense_replace=DENSE_LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        n_routed_experts=ROUTED_EXPERTS,
        n_shared_experts=SHARED_EXPERTS,
        num_experts_per_tok=ACTIVATED_EXPERTS,
        n_group=EXPERT_GROUPS,
        topk_group=LIMITED_GROUPS,
        routed_scaling_factor=ROUTE_SCALE,
        norm_topk_prob=True,
        q_lora_rank=q_lora_rank if q_lora_rank > 0 else None,
        kv_lora_rank=KV_LORA_RANK,
        qk_nope_head_dim=QK_NOPE_DIM,
        qk_rope_head_dim=QK_ROPE_DIM,
        v_head_dim=V_HEAD_DIM,
        max_position_embeddings=SEQ,
        rope_theta=ROPE_THETA,
        rope_interleave=True,
        rope_scaling=None,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.DeepseekV3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)
            else:
                param.copy_(torch.randn_like(param) * DIM**-0.5)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Non-zero distinct biases so a missing or misordered bias shows up immediately.
                buf.copy_(torch.linspace(-0.08, 0.08, buf.numel()))
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_deepseek_config(
    *,
    moe_type: str = "sparse_ep",
    q_lora_rank: int = 32,
    use_tp: bool = False,
) -> DeepSeekConfig:
    return DeepSeekConfig(
        vocab_size=VOCAB,
        dim=DIM,
        inter_dim=INTER_DIM,
        moe_inter_dim=MOE_INTER_DIM,
        n_layers=LAYERS,
        n_dense_layers=DENSE_LAYERS,
        n_heads=HEADS,
        n_routed_experts=ROUTED_EXPERTS,
        n_shared_experts=SHARED_EXPERTS,
        n_activated_experts=ACTIVATED_EXPERTS,
        n_expert_groups=EXPERT_GROUPS,
        n_limited_groups=LIMITED_GROUPS,
        score_func="sigmoid",
        route_scale=ROUTE_SCALE,
        moe_type=moe_type,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=KV_LORA_RANK,
        qk_nope_head_dim=QK_NOPE_DIM,
        qk_rope_head_dim=QK_ROPE_DIM,
        v_head_dim=V_HEAD_DIM,
        max_seq_len=SEQ,
        rope_theta=ROPE_THETA,
        use_tp=use_tp,
    )


# ---------------------------------------------------------------------------
# Device-free unit tests
# ---------------------------------------------------------------------------


def test_stacked_hf_tensors_round_trip_and_validation(expect_error):
    held = HfTensors(
        (HfTensor("e0", (3, 4)), HfTensor("e1", (3, 4))),
        stacked=True,
    )
    assert held.expected_2d_shape == (3, 4)
    check_canonical_shape("p", held, (2, 1, 3, 4))

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = (np.arange(12, dtype=np.float32) + 100).reshape(3, 4)
    assembled = assemble_hf_tensors({"e0": a, "e1": b}, held)
    assert assembled.shape == (2, 3, 4)
    split = split_hf_tensors(assembled.reshape(2, 1, 3, 4), held)
    assert np.array_equal(split["e0"], a)
    assert np.array_equal(split["e1"], b)

    with expect_error(TypeError, "stacked must be bool"):
        HfTensors((HfTensor("e0", (3, 4)),), stacked=1)  # type: ignore[arg-type]
    with expect_error(ValueError, "share one block_shape"):
        HfTensors((HfTensor("e0", (3, 4)), HfTensor("e1", (5, 4))), stacked=True)
    with expect_error(RuntimeError, "expected stacked"):
        check_canonical_shape("p", held, (1, 1, 3, 4))
    with expect_error(RuntimeError, "expected stacked"):
        check_canonical_shape("p", held, (2, 2, 3, 4))
    with expect_error(ValueError, "allow_row_padding"):
        check_canonical_shape("p", held, (2, 1, 3, 4), allow_row_padding=True)


@pytest.mark.parametrize(
    "moe_type,q_lora_rank",
    [("dense", 32), ("sparse_ep", 32), ("sparse_ep", 0)],
    ids=["dense_qlora", "sparse_ep_qlora", "sparse_ep_no_qlora"],
)
def test_the_layout_names_every_tensor_transformers_saves(tmp_path, moe_type, q_lora_rank):
    """Device-free: the table and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_deepseek(tmp_path, q_lora_rank=q_lora_rank)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    layout = hf_layout(ttml_deepseek_config(moe_type=moe_type, q_lora_rank=q_lora_rank))
    held = {tensor.name: tensor.shape for tensors in layout.values() for tensor in tensors.tensors}
    assert held == saved


def test_sparse_ep_layout_infers_ep_size_from_parameter_names(tmp_path, expect_error):
    """Device-free: offline export infers EP=2 from 2 local w_gate_{0,1} params for 4 routed experts."""
    hf_deepseek(tmp_path, q_lora_rank=32)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    # Simulate parameter names of an EP=2 model (e_local=2 for n_routed_experts=4).
    ep2_param_names = [
        "DeepSeek/blocks/1/ffn/w_gate_0",
        "DeepSeek/blocks/1/ffn/w_gate_1",
    ]
    layout = hf_layout(cfg, ep2_param_names)
    gate0 = layout["DeepSeek/blocks/1/ffn/w_gate_0"]
    gate1 = layout["DeepSeek/blocks/1/ffn/w_gate_1"]
    assert gate0.stacked is True
    assert [t.name for t in gate0.tensors] == [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.experts.2.gate_proj.weight",
    ]
    assert [t.name for t in gate1.tensors] == [
        "model.layers.1.mlp.experts.1.gate_proj.weight",
        "model.layers.1.mlp.experts.3.gate_proj.weight",
    ]
    held = {tensor.name: tensor.shape for tensors in layout.values() for tensor in tensors.tensors}
    assert held == saved

    with expect_error(TypeError, "iterable of parameter names"):
        hf_layout(cfg, "DeepSeek/tok_emb/weight")

    cfg_dict = {"tie_word_embeddings": True, "vocab_size": 999}
    patch_hf_config(cfg, cfg_dict)
    assert cfg_dict == {"tie_word_embeddings": False, "vocab_size": VOCAB}


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "moe_type,q_lora_rank",
    [("dense", 32), ("sparse_ep", 32), ("sparse_ep", 0)],
    ids=["dense_qlora", "sparse_ep_qlora", "sparse_ep_no_qlora"],
)
def test_logits_match_transformers(tmp_path, moe_type, q_lora_rank):
    """Load a ``transformers`` DeepSeek-V3 checkpoint (including ``e_score_correction_bias``) and check logits."""
    ids, expected = hf_deepseek(tmp_path, q_lora_rank=q_lora_rank)
    cfg = ttml_deepseek_config(moe_type=moe_type, q_lora_rank=q_lora_rank)
    model = DeepSeek(cfg)

    result = load_from_safetensors(model, tmp_path)
    assert result.left_at_init == ()
    assert result.unused == ()
    assert "DeepSeek/blocks/1/ffn/_expert_bias" in result.loaded

    # Verify _expert_bias buffer actually received HF's e_score_correction_bias.
    saved = read_safetensors_dir(tmp_path)
    loaded_bias = model.blocks[1].ffn._expert_bias.tensor.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)
    expected_bias = saved["model.layers.1.mlp.gate.e_score_correction_bias"].astype(np.float32)
    assert np.allclose(loaded_bias, expected_bias, atol=1e-3)

    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, SEQ),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    actual = model(tokens, None).to_numpy(ttnn.DataType.FLOAT32).reshape(SEQ, VOCAB)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert_within_bf16_ulp(
        actual,
        expected,
        max_ulp=LOGITS_MAX_ULP,
        p99_ulp=LOGITS_P99_ULP,
        p99_floor_binades=0,
    )


@pytest.mark.requires_device
def test_export_and_offline_export_from_checkpoint_round_trip(tmp_path):
    """Live ``hf.export`` and offline ``hf.export_from_checkpoint`` reproduce HF weights and ``e_score_correction_bias``
    bit-for-bit, and reload cleanly in ``transformers.DeepseekV3ForCausalLM.from_pretrained``."""
    source = tmp_path / "source"
    hf_deepseek(source, q_lora_rank=32)
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32)
    model = DeepSeek(cfg)
    load_from_safetensors(model, source)

    live_dir = tmp_path / "live_export"
    hf.export(model, live_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(live_dir), read_safetensors_dir(source))

    ckpt_dir = tmp_path / "dcp_ckpt"
    dcp.save(model, str(ckpt_dir))
    offline_dir = tmp_path / "offline_export"
    hf.export_from_checkpoint(ckpt_dir, hf_spec(cfg), offline_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(offline_dir), read_safetensors_dir(live_dir))

    reloaded = transformers.DeepseekV3ForCausalLM.from_pretrained(str(offline_dir))
    expected = transformers.DeepseekV3ForCausalLM.from_pretrained(str(source))
    for name, ref_tensor in expected.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], ref_tensor), f"mismatch on {name}"
