# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Multi-device EP > 1 + TP > 1 coverage for DeepSeek HF load, live export, and offline export.

Its own module because ``tp_mesh`` is a module-scoped ``[1, 2]`` mesh fixture.
"""

from __future__ import annotations

import pytest

import ttml.distributed_checkpointing as dcp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.distributed_checkpointing.formats import hf
from ttml.models.deepseek import DeepSeek, load_from_safetensors

from test_deepseek_hf_io import hf_deepseek, ttml_deepseek_config

pytestmark = pytest.mark.requires_device


def test_deepseek_ep2_tp2_load_export_and_offline_export(tp_mesh, tmp_path):
    """Under ``use_tp=True`` on a ``[1, 2]`` mesh, ``SparseMoEEP`` partitions 4 experts across EP=2 into
    ``w_gate_{0,1}`` of canonical shape ``(2, 1, moe_inter_dim, dim)``. Load from HF, export live, and export
    offline from DCP all reproduce the HF checkpoint bit-for-bit."""
    source = tmp_path / "source"
    hf_deepseek(source, q_lora_rank=32)
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32, use_tp=True)
    model = DeepSeek(cfg)

    result = load_from_safetensors(model, source)
    assert result.left_at_init == ()
    assert result.unused == ()
    assert "DeepSeek/blocks/1/ffn/w_gate_0" in result.loaded
    assert "DeepSeek/blocks/1/ffn/w_gate_1" in result.loaded
    assert "DeepSeek/blocks/1/ffn/_expert_bias" in result.loaded

    live_dir = tmp_path / "live_export"
    hf.export(model, live_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(live_dir), read_safetensors_dir(source))

    ckpt_dir = tmp_path / "dcp_ckpt"
    dcp.save(model, str(ckpt_dir))
    offline_dir = tmp_path / "offline_export"
    hf.export_from_checkpoint(ckpt_dir, cfg, offline_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(offline_dir), read_safetensors_dir(source))
