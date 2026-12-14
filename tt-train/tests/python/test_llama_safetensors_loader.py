# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Llama safetensors loader, and the HF export that inverts it."""

from __future__ import annotations

import importlib
import json
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import (
    INTERMEDIATE,
    MODEL_HEAD_DIM,
    MODEL_HIDDEN,
    N_HEADS,
    N_KV_HEADS,
    N_LAYERS,
    SEQ_LEN,
    VOCAB,
    assert_same_tensors,
    coverage_config,
    e2e_config,
    hf_tensors,
    read_safetensors_dir,
    save_checkpoint,
    store_as,
    write_hf_checkpoint,
)
from ttml.common.utils import build_causal_mask, permute_proj_rows, unpermute_proj_rows
from ttml.models import EmbeddingPlacement, WeightTyingType
from ttml.models.llama import (
    Llama,
    LlamaConfig,
    LlamaRopeScalingConfig,
    hf_format as llama_hf_format,
    hf_layout,
    hf_spec,
    load_from_safetensors,
)
from ttml.models.llama.hf_format import (
    _canonical,
    _check_coverage,
)
from ttml.distributed_checkpointing._layouts import Identity, fused_segments
from ttml.distributed_checkpointing._planner import TensorInfo
from ttml.distributed_checkpointing._state_dict import LOGICAL_DTYPES, MODEL_PREFIX, LiveTensor
from ttml.distributed_checkpointing._topology import Label, Placement
from ttml.distributed_checkpointing.formats import hf as hf_format
from ttml.distributed_checkpointing.formats.hf import (
    HfCheckpoint,
    HfLoadPlan,
    HfSpec,
    HfTensor,
    HfTensors,
    LoadResult,
    assemble_hf_tensors,
    check_canonical_shape,
    check_fused_layout,
    split_hf_tensors,
)
from ttml.distributed_checkpointing.formats.hf import _reader as reader_mod
from ttml.distributed_checkpointing.formats.hf._reader import (
    _check_missing_sources,
    _check_tied_embeddings,
)
from ttml.distributed_checkpointing.formats.hf._writer import _export_dtype, _order_layout
from ttml.parallel import TPStrategy

ROW_DIM, COL_DIM = 2, 3
_TIED_NAMES = ("Llama/fc/weight", "Llama/tok_emb/weight")


def _interleave_blocks(blocks, tp_size: int) -> np.ndarray:
    if tp_size <= 1:
        return np.concatenate(blocks, axis=0)
    slices_by_block = [np.split(block, tp_size) for block in blocks]
    return np.concatenate([slices[rank] for rank in range(tp_size) for slices in slices_by_block], axis=0)


def fuse_qkv(q, k, v, num_heads, num_kv_heads, tp_size):
    blocks = [unpermute_proj_rows(q, num_heads), unpermute_proj_rows(k, num_kv_heads), v]
    return _interleave_blocks(blocks, tp_size)


def fuse_gate_up(gate, up, tp_size):
    return _interleave_blocks([gate, up], tp_size)


class HeadersOnly:
    """A fake checkpoint with shapes but no data, so any attempt to read a tensor fails."""

    def __init__(self, shapes: dict[str, tuple[int, ...]]) -> None:
        self._shapes = shapes
        self.names = frozenset(shapes)

    def shape(self, name: str) -> tuple[int, ...]:
        return self._shapes[name]


class TestHelpers:
    @pytest.mark.parametrize(
        "raw,canonical",
        [
            ("model.embed_tokens.weight", "model.embed_tokens.weight"),
            ("embed_tokens.weight", "model.embed_tokens.weight"),
            ("model.wte.weight", "model.embed_tokens.weight"),
            ("transformer.wte.weight", "model.embed_tokens.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ],
    )
    def test_canonical_collapses_checkpoint_spellings(self, raw, canonical):
        assert _canonical(raw) == canonical

    def test_unpermute_matches_the_explicit_definition(self):
        """out[2i] = w[i], out[2i+1] = w[half+i], per head."""
        n_heads, per_head, cols = 3, 6, 2
        w = np.arange(n_heads * per_head * cols, dtype=np.float32).reshape(n_heads * per_head, cols)
        got, half = unpermute_proj_rows(w, n_heads), per_head // 2
        for head in range(n_heads):
            base = head * per_head
            for i in range(half):
                assert np.array_equal(got[base + 2 * i], w[base + i])
                assert np.array_equal(got[base + 2 * i + 1], w[base + half + i])

    def test_unpermute_moves_a_bias_like_a_weight_row(self):
        """Qwen3 unpermutes its 1-D Q/K biases with the same helper."""
        w = np.arange(12, dtype=np.float32).reshape(12, 1)
        assert np.array_equal(unpermute_proj_rows(w[:, 0], 2), unpermute_proj_rows(w, 2)[:, 0])

    @pytest.mark.parametrize("shape", [(24, 3), (24,), (24, 2, 5)], ids=["2-D", "1-D", "3-D"])
    @pytest.mark.parametrize("n_heads", [1, 2, 3])
    def test_permute_inverts_unpermute(self, shape, n_heads):
        w = np.random.default_rng(0).standard_normal(shape)
        assert np.array_equal(permute_proj_rows(unpermute_proj_rows(w, n_heads), n_heads), w)
        assert np.array_equal(unpermute_proj_rows(permute_proj_rows(w, n_heads), n_heads), w)

    def test_permute_matches_the_explicit_definition(self):
        """out[i] = w[2i], out[half+i] = w[2i+1], per head: HF's halves back from TTML's pairs."""
        n_heads, per_head, cols = 3, 6, 2
        w = np.arange(n_heads * per_head * cols, dtype=np.float32).reshape(n_heads * per_head, cols)
        got, half = permute_proj_rows(w, n_heads), per_head // 2
        for head in range(n_heads):
            base = head * per_head
            for i in range(half):
                assert np.array_equal(got[base + i], w[base + 2 * i])
                assert np.array_equal(got[base + half + i], w[base + 2 * i + 1])

    def test_permute_rejects_rows_that_do_not_split_into_heads(self, expect_error):
        with expect_error(RuntimeError, "not divisible by n_heads"):
            permute_proj_rows(np.zeros((6, 2)), 4)

    def test_permute_rejects_heads_of_odd_rows(self, expect_error):
        with expect_error(RuntimeError, "must be even"):
            permute_proj_rows(np.zeros((6, 2)), 2)

    @pytest.mark.parametrize("n_heads", [0, -2], ids=["zero", "negative"])
    def test_permute_rejects_non_positive_heads(self, expect_error, n_heads):
        with expect_error(RuntimeError, "must be positive"):
            permute_proj_rows(np.zeros((8, 2)), n_heads)

    def test_permute_rejects_scalar_array(self, expect_error):
        with expect_error(RuntimeError, "at least a 1-D"):
            permute_proj_rows(np.array(1.0), 2)


class TestExportDtype:
    @pytest.mark.parametrize(
        "stored",
        [np.float32, ml_dtypes.bfloat16],
        ids=["f32 parameters", "bf16 parameters"],
    )
    def test_defaults_to_the_parameters_dtype(self, stored):
        assert _export_dtype(None, {np.dtype(stored)}) == np.dtype(stored)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16], ids=["f32", "f16", "bf16"])
    def test_an_explicit_dtype_overrides_the_parameters(self, dtype):
        assert _export_dtype(dtype, {np.dtype(np.float32)}) == np.dtype(dtype)

    @pytest.mark.parametrize("bad", [np.float64, "not_a_dtype", object()], ids=["float64", "bad_str", "object"])
    def test_rejects_a_dtype_the_loader_cannot_read(self, expect_error, bad):
        with expect_error(ValueError, "dtype must be one of"):
            _export_dtype(bad, {np.dtype(np.float32)})

    def test_rejects_parameters_that_disagree_or_are_empty(self, expect_error):
        with expect_error(ValueError, "pass dtype"):
            _export_dtype(None, {np.dtype(np.float32), np.dtype(ml_dtypes.bfloat16)})
        with expect_error(ValueError, "stored as none"):
            _export_dtype(None, set())


class TestReadCheckpoint:
    def test_rejects_a_directory_without_safetensors_files(self, tmp_path, expect_error):
        (tmp_path / "config.json").write_text("{}")
        with expect_error(FileNotFoundError, "No .safetensors files found"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_a_quantized_tensor_before_reading_it(self, tmp_path, expect_error):
        """An int8 weight would otherwise load as raw integers, and an FP8 one fail after earlier writes."""
        save_checkpoint(tmp_path, {"model.layers.0.mlp.down_proj.weight": np.zeros((3, 4), np.int8)})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint, expect_error(RuntimeError, "stored as I8"):
            checkpoint.shape("model.layers.0.mlp.down_proj.weight")

    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16, np.float16], ids=["f32", "bf16", "f16"])
    def test_reads_a_tensor_in_its_stored_dtype(self, tmp_path, dtype):
        """Real checkpoints are bf16; safetensors resolves it only through ml_dtypes."""
        w = np.arange(12, dtype=np.float32).reshape(3, 4).astype(dtype)
        save_checkpoint(tmp_path, {"model.layers.0.mlp.down_proj.weight": w})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint:
            got = checkpoint["model.layers.0.mlp.down_proj.weight"]
        assert got.dtype == dtype and got.shape == (3, 4)
        assert np.array_equal(got.astype(np.float32), w.astype(np.float32))

    def test_reads_1d_norm_in_its_hf_shape(self, tmp_path):
        save_checkpoint(tmp_path, {"model.norm.weight": np.arange(4, dtype=np.float32)})
        with HfCheckpoint(tmp_path, _canonical) as checkpoint:
            assert checkpoint.shape("model.norm.weight") == (4,)
            assert checkpoint["model.norm.weight"].shape == (4,)

    def test_rejects_two_spellings_of_one_tensor(self, tmp_path, expect_error):
        zeros = np.zeros((2, 2), np.float32)
        save_checkpoint(tmp_path, {"model.wte.weight": zeros, "embed_tokens.weight": zeros})
        with expect_error(RuntimeError, "collides with another tensor"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_a_tensor_present_in_two_shards(self, tmp_path, expect_error):
        zeros = np.zeros((2, 2), np.float32)
        save_checkpoint(tmp_path, {"norm.weight": zeros}, {"norm.weight": zeros})
        with expect_error(RuntimeError, "collides with another tensor"):
            HfCheckpoint(tmp_path, _canonical)

    def test_rejects_missing_dir_file_path_subdir_and_bad_canonical_name(self, tmp_path, expect_error):
        with expect_error(FileNotFoundError, "does not exist"):
            HfCheckpoint(tmp_path / "nonexistent")

        regular_file = tmp_path / "model.safetensors"
        regular_file.write_bytes(b"")
        with expect_error(NotADirectoryError, "not a directory"):
            HfCheckpoint(regular_file)

        subdir_only = tmp_path / "subdir_only"
        (subdir_only / "fake.safetensors").mkdir(parents=True)
        with expect_error(FileNotFoundError, "No .safetensors files found"):
            HfCheckpoint(subdir_only)

        valid_dir = tmp_path / "valid"
        valid_dir.mkdir()
        save_checkpoint(valid_dir, {"w": np.zeros((2, 2), np.float32)})
        for bad_canon in ("", 0, False, "model."):
            with expect_error(TypeError, "canonical_name must be callable or None"):
                HfCheckpoint(valid_dir, canonical_name=bad_canon)
        for bad_ret in (None, "", 123):
            with expect_error(TypeError, "must return a non-empty str"):
                HfCheckpoint(valid_dir, canonical_name=lambda _raw, r=bad_ret: r)

    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16, np.float16], ids=["f32", "bf16", "f16"])
    def test_slice_reads_leading_rows_and_rejects_quantized(self, tmp_path, dtype, expect_error):
        w = np.arange(20, dtype=np.float32).reshape(5, 4).astype(dtype)
        q = np.zeros((2, 2), np.int8)
        save_checkpoint(tmp_path, {"w": w, "q": q})
        with HfCheckpoint(tmp_path) as checkpoint:
            assert "w" in checkpoint and "missing" not in checkpoint
            assert checkpoint.dtype("q") == "I8"
            got = checkpoint.slice("w", slice(1, 4))
            assert got.dtype == dtype and got.shape == (3, 4)
            assert np.array_equal(got.astype(np.float32), w[1:4].astype(np.float32))
            with expect_error(RuntimeError, "stored as I8"):
                _ = checkpoint["q"]
            with expect_error(RuntimeError, "stored as I8"):
                checkpoint.slice("q", slice(0, 1))
        # Passing allowed_dtypes=None permits inspecting and reading non-float tensors.
        with HfCheckpoint(tmp_path, allowed_dtypes=None) as any_ckpt:
            assert any_ckpt.shape("q") == (2, 2)
            assert np.array_equal(any_ckpt["q"], q)


# ── Coverage: does the rule set match the model? ──

_HF_TOP_LEVEL = {
    "Llama/tok_emb/weight": ("model.embed_tokens.weight",),
    "Llama/fc/weight": ("lm_head.weight",),
    "Llama/ln_fc/gamma": ("model.norm.weight",),
}
_HF_PER_LAYER = {
    "attention_norm/gamma": ("input_layernorm.weight",),
    "mlp_norm/gamma": ("post_attention_layernorm.weight",),
    "attention/qkv_linear/weight": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    "attention/out_linear/weight": ("self_attn.o_proj.weight",),
    "mlp/w_gate_up/weight": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    "mlp/w2/weight": ("mlp.down_proj.weight",),
}
_TOP_LEVEL = tuple(_HF_TOP_LEVEL)
_PER_LAYER_FUSED = tuple(_HF_PER_LAYER)
_PER_LAYER_PRE_FUSION = (
    "attention_norm/gamma",
    "mlp_norm/gamma",
    "attention/q_linear/weight",
    "attention/kv_linear/weight",
    "attention/out_linear/weight",
    "mlp/w1/weight",
    "mlp/w3/weight",
    "mlp/w2/weight",
)


def param_names(per_layer):
    return {*_TOP_LEVEL, *(f"Llama/blocks/{i}/{p}" for i in range(N_LAYERS) for p in per_layer)}


def hf_sources(param: str, tied: bool = False) -> tuple[str, ...]:
    """The HF tensors *param* holds."""
    if tied and param in _TIED_NAMES:
        return _HF_TOP_LEVEL["Llama/tok_emb/weight"]
    if param in _HF_TOP_LEVEL:
        return _HF_TOP_LEVEL[param]
    _, _, layer, suffix = param.split("/", 3)
    return tuple(f"model.layers.{layer}.{source}" for source in _HF_PER_LAYER[suffix])


class TestCoverage:
    """Device-free: ``hf_layout`` is pure and ``_check_coverage`` takes a set of names."""

    def test_accepts_the_current_model(self):
        config, names = coverage_config(), param_names(_PER_LAYER_FUSED)
        _check_coverage(names, hf_layout(config, names), frozenset())

    def test_layout_names_the_sources_each_parameter_holds(self):
        config, names = coverage_config(), param_names(_PER_LAYER_FUSED)
        layout = hf_layout(config, names)
        assert {p: tuple(t.name for t in held.tensors) for p, held in layout.items()} == {
            n: hf_sources(n) for n in names
        }
        transformed = {p for p, held in layout.items() if held.from_hf is not None}
        assert transformed == {n for n in names if n.endswith("qkv_linear/weight")}, "only qkv is unpermuted"

    def test_rejects_the_pre_fusion_model_naming_both_directions(self, expect_error):
        """When model parameter names diverge from ``hf_layout``, coverage reports both directions."""
        config, names = coverage_config(), param_names(_PER_LAYER_PRE_FUSION)
        with expect_error(RuntimeError, "disagree about its parameters") as excinfo:
            _check_coverage(names, hf_layout(config, names), frozenset())
        message = str(excinfo.value)
        assert "no rule feeds       Llama/blocks/0/attention/q_linear/weight" in message
        assert "no such parameter   Llama/blocks/0/attention/qkv_linear/weight" in message

    def test_hf_layout_infers_custom_root_prefix_from_parameter_names(self, expect_error):
        config = coverage_config(weight_tying=WeightTyingType.Enabled)
        custom_names = {n.replace("Llama/", "MyLlama/", 1) for n in param_names(_PER_LAYER_FUSED) - {"Llama/fc/weight"}}
        layout = hf_layout(config, custom_names)
        assert set(layout) == custom_names
        assert all(name.startswith("MyLlama/") for name in layout)
        _check_coverage(custom_names, layout, frozenset())

        # Nested wrapper root inferred from /ln_fc/gamma even with an alphabetically earlier unrelated prefix.
        nested_names = {
            n.replace("Llama/", "Wrapper/backbone/", 1) for n in param_names(_PER_LAYER_FUSED) - {"Llama/fc/weight"}
        }
        nested_layout = hf_layout(config, nested_names | {"Adapter/lora_a"})
        assert set(nested_layout) == nested_names

        # Explicit root is preserved even when parameter_names is given.
        explicit = hf_layout(config, ["Wrapper/backbone/tok_emb/weight"], root="Wrapper/backbone")
        assert "Wrapper/backbone/tok_emb/weight" in explicit

        # Slashless names fall back to "Llama"; non-str / empty names and bad root are rejected.
        assert "Llama/fc/weight" in hf_layout(config, ["bias"])
        with expect_error(TypeError, "parameter_names elements must be str"):
            hf_layout(config, [123])
        with expect_error(ValueError, "non-empty strings"):
            hf_layout(config, [""])
        with expect_error(TypeError, "root must be str or None"):
            hf_layout(config, root=42)
        with expect_error(ValueError, "root must be a non-empty string"):
            hf_layout(config, root="")

    def test_attention_biases_are_declared_init_only(self):
        """HF Llama ships no attention biases, so a biased model must still be loadable."""
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {
            f"Llama/blocks/{i}/attention/{linear}/bias"
            for i in range(N_LAYERS)
            for linear in ("qkv_linear", "out_linear")
        }
        _check_coverage(names, hf_layout(config, names), frozenset())

    def test_rejects_a_checkpoint_that_ships_a_bias_the_model_has(self, expect_error):
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/blocks/0/attention/qkv_linear/bias"}
        with expect_error(RuntimeError, "bias shipped for    Llama/blocks/0/attention/qkv_linear/bias"):
            _check_coverage(names, hf_layout(config, names), frozenset({"model.layers.0.self_attn.q_proj.bias"}))

    def test_a_bias_for_another_linear_keeps_the_exemption(self):
        config = coverage_config(attention_bias=True)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/blocks/0/attention/qkv_linear/bias"}
        _check_coverage(names, hf_layout(config, names), frozenset({"lm_head.bias"}))

    def test_canonical_preserves_lm_head_bias_so_coverage_rejects_it(self, expect_error):
        assert _canonical("lm_head.bias") == "lm_head.bias"
        assert _canonical("model.lm_head.bias") == "lm_head.bias"
        config = coverage_config(weight_tying=WeightTyingType.Disabled)
        names = param_names(_PER_LAYER_FUSED) | {"Llama/fc/bias"}
        with expect_error(RuntimeError, "bias shipped for    Llama/fc/bias"):
            _check_coverage(names, hf_layout(config, names), frozenset({_canonical("lm_head.bias")}))

    def test_deprecated_safetensors_loader_shim_and_runtime_load_result(self):
        from ttml.models.llama.hf_format import LoadResult as LlamaLoadResult

        assert LlamaLoadResult is LoadResult
        sys.modules.pop("ttml.models.llama.safetensors_loader", None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mod = importlib.import_module("ttml.models.llama.safetensors_loader")
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)
        assert mod.load_from_safetensors is load_from_safetensors
        assert mod.LoadResult is LoadResult
        assert mod.hf_layout is hf_layout
        assert mod.hf_spec is hf_spec

    @pytest.mark.parametrize("survivor", ["Llama/fc/weight", "Llama/tok_emb/weight"])
    def test_tying_feeds_whichever_name_survived(self, survivor):
        """Which of the two names survives dedup is a module-traversal detail, not a contract."""
        config = coverage_config(weight_tying=WeightTyingType.Enabled)
        names = (param_names(_PER_LAYER_FUSED) - set(_TIED_NAMES)) | {survivor}
        layout = hf_layout(config, names)
        assert survivor in layout and set(layout).intersection(_TIED_NAMES) == {survivor}
        _check_coverage(names, layout, frozenset())

    def test_tying_rejects_two_separate_parameters(self, expect_error):
        """Both names present means unshared tensors: the layout feeds one, coverage flags the other."""
        config, names = coverage_config(weight_tying=WeightTyingType.Enabled), param_names(_PER_LAYER_FUSED)
        with expect_error(RuntimeError, "no rule feeds       Llama/tok_emb/weight"):
            _check_coverage(names, hf_layout(config, names), frozenset())


class TestSources:
    """Runs without a device. ``_check_missing_sources`` validates presence without reading data;
    ``_check_tied_embeddings`` compares ``lm_head.weight`` with the embedding in chunks."""

    @staticmethod
    def layout_for(tying: WeightTyingType):
        names = param_names(_PER_LAYER_FUSED)
        if tying == WeightTyingType.Enabled:
            names -= {"Llama/fc/weight"}
        return hf_layout(coverage_config(weight_tying=tying), names)

    @staticmethod
    def sources_of(layout):
        return {t.name for held in layout.values() for t in held.tensors}

    def test_a_missing_source_names_its_parameter(self, expect_error):
        layout = self.layout_for(WeightTyingType.Disabled)
        headers = HeadersOnly(dict.fromkeys(self.sources_of(layout) - {"model.layers.0.mlp.up_proj.weight"}, (1, 1)))
        with expect_error(RuntimeError, r"blocks/0/mlp/w_gate_up/weight: the checkpoint has no .*up_proj.weight"):
            _check_missing_sources(headers, layout, lambda n: n if n in headers.names else None)

    def test_tied_checkpoint_on_an_untied_model_says_to_tie_and_alias_resolves_it(self, expect_error):
        layout = self.layout_for(WeightTyingType.Disabled)
        headers = HeadersOnly(dict.fromkeys(self.sources_of(layout) - {"lm_head.weight"}, (1, 1)))
        with expect_error(RuntimeError, "weight_tying=Enabled"):
            _check_missing_sources(
                headers,
                layout,
                lambda n: n if n in headers.names else None,
                tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
            )
        aliases = {"lm_head.weight": "model.embed_tokens.weight"}
        _check_missing_sources(
            headers,
            layout,
            lambda n: n if n in headers.names else (aliases.get(n) if aliases.get(n) in headers.names else None),
            tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        )
        # Hint still fires and suggests the resolved alias target when embed_key itself is aliased.
        aliased_headers = HeadersOnly(
            dict.fromkeys(
                (self.sources_of(layout) - {"lm_head.weight", "model.embed_tokens.weight"}) | {"custom_embed.weight"},
                (1, 1),
            )
        )
        embed_alias = {"model.embed_tokens.weight": "custom_embed.weight"}
        with expect_error(RuntimeError, r"aliases=\{'lm_head\.weight': 'custom_embed\.weight'\}"):
            _check_missing_sources(
                aliased_headers,
                layout,
                lambda n: (
                    n
                    if n in aliased_headers.names
                    else (embed_alias.get(n) if embed_alias.get(n) in aliased_headers.names else None)
                ),
                tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
            )

    @staticmethod
    def write_tied(directory, layout, lm_head_offset: float) -> HfCheckpoint:
        """Write every source as zeros, a random embedding, and ``lm_head = embedding + lm_head_offset``."""
        tensors = {name: np.zeros((2, 2), np.float32) for name in TestSources.sources_of(layout)}
        tensors["model.embed_tokens.weight"] = np.random.default_rng(3).standard_normal((4, 2)).astype(np.float32)
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"] + lm_head_offset
        save_checkpoint(directory, tensors)
        return HfCheckpoint(directory, _canonical)

    def test_untied_checkpoint_on_a_tied_model_says_to_untie(self, tmp_path, expect_error):
        spec = hf_spec(
            coverage_config(weight_tying=WeightTyingType.Enabled), param_names(_PER_LAYER_FUSED) - {"Llama/fc/weight"}
        )
        assert spec.tied_embeddings is not None
        with (
            self.write_tied(tmp_path, spec.layout, 1.0) as checkpoint,
            expect_error(RuntimeError, "weight_tying=Disabled"),
        ):
            _check_tied_embeddings(checkpoint, spec.layout, spec.tied_embeddings)

    def test_a_tied_checkpoint_may_keep_a_copy_of_its_embedding_as_lm_head(self, tmp_path):
        """Some tied exports include lm_head.weight as a copy of the embedding; HF ignores it, and so do we."""
        spec = hf_spec(
            coverage_config(weight_tying=WeightTyingType.Enabled), param_names(_PER_LAYER_FUSED) - {"Llama/fc/weight"}
        )
        assert spec.tied_embeddings is not None
        with self.write_tied(tmp_path, spec.layout, 0.0) as checkpoint:
            _check_tied_embeddings(checkpoint, spec.layout, spec.tied_embeddings)

    def test_tied_check_handles_chunked_comparison_shape_mismatch_nan_and_aliases(
        self, tmp_path, monkeypatch, expect_error
    ):
        monkeypatch.setattr(reader_mod, "_TIED_CHECK_CHUNK_ROWS", 2)
        layout = {"p": HfTensors((HfTensor("embed", (5, 2)),))}
        emb = np.arange(10, dtype=np.float32).reshape(5, 2)

        # Equal across multiple chunks (5 rows, chunk=2).
        d_eq = tmp_path / "eq"
        d_eq.mkdir()
        save_checkpoint(d_eq, {"embed": emb, "head": emb.copy()})
        with HfCheckpoint(d_eq) as ckpt:
            _check_tied_embeddings(ckpt, layout, ("embed", "head"))

        # Mismatch in last chunk (row 4).
        d_diff = tmp_path / "diff"
        d_diff.mkdir()
        head_diff = emb.copy()
        head_diff[4, 1] += 1.0
        save_checkpoint(d_diff, {"embed": emb, "head": head_diff})
        with HfCheckpoint(d_diff) as ckpt, expect_error(RuntimeError, "weight_tying=Disabled"):
            _check_tied_embeddings(ckpt, layout, ("embed", "head"))

        # Shape mismatch refuses before reading tensor data (HeadersOnly raises on any read).
        headers_shape = HeadersOnly({"embed": (5, 2), "head": (3, 2)})
        with expect_error(RuntimeError, "weight_tying=Disabled"):
            _check_tied_embeddings(headers_shape, layout, ("embed", "head"))

        # Identical NaNs do not emit a misleading tied-mismatch error (finiteness check rejects them instead).
        d_nan = tmp_path / "nan"
        d_nan.mkdir()
        emb_nan = emb.copy()
        emb_nan[0, 0] = np.nan
        save_checkpoint(d_nan, {"embed": emb_nan, "head": emb_nan.copy()})
        with HfCheckpoint(d_nan) as ckpt:
            _check_tied_embeddings(ckpt, layout, ("embed", "head"))

        # Alias awareness: if embed is resolved via alias, differing head is still caught;
        # if layout maps head via alias, head is not treated as unmapped.
        d_alias = tmp_path / "alias"
        d_alias.mkdir()
        save_checkpoint(d_alias, {"alt_embed": emb, "head": head_diff})
        with HfCheckpoint(d_alias) as ckpt:
            with expect_error(RuntimeError, "weight_tying=Disabled"):
                _check_tied_embeddings(
                    ckpt,
                    layout,
                    ("embed", "head"),
                    source=lambda n: "alt_embed" if n == "embed" else (n if n in ckpt.names else None),
                )
            layout_with_head = {
                "p": HfTensors((HfTensor("embed", (5, 2)),)),
                "h": HfTensors((HfTensor("head_alias", (5, 2)),)),
            }
            _check_tied_embeddings(
                ckpt,
                layout_with_head,
                ("embed", "head"),
                source=lambda n: {"embed": "alt_embed", "head_alias": "head"}.get(n, n),
            )

        # Aliased head key: when head_key is absent and resolves through source to a renamed tensor,
        # a distinct renamed head is rejected and an identical one is accepted.
        d_aliased_head = tmp_path / "aliased_head"
        d_aliased_head.mkdir()
        save_checkpoint(d_aliased_head, {"embed": emb, "renamed_head_diff": head_diff, "renamed_head_eq": emb.copy()})
        with HfCheckpoint(d_aliased_head) as ckpt:
            with expect_error(RuntimeError, "weight_tying=Disabled"):
                _check_tied_embeddings(
                    ckpt,
                    layout,
                    ("embed", "head"),
                    source=lambda n: {"head": "renamed_head_diff"}.get(n, n if n in ckpt.names else None),
                )
            _check_tied_embeddings(
                ckpt,
                layout,
                ("embed", "head"),
                source=lambda n: {"head": "renamed_head_eq"}.get(n, n if n in ckpt.names else None),
            )


# ── End-to-end: a synthetic HF checkpoint through the real loader ──


def as_stored(param, array: np.ndarray) -> np.ndarray:
    """*array* as *param* stores it, so a read-back comparison can be exact: an fp32 parameter
    keeps the checkpoint's values, a bf16 one rounds them."""
    if param.dtype() == ttnn.DataType.FLOAT32:
        return array.astype(np.float32)
    return array.astype(ml_dtypes.bfloat16).astype(np.float32)


def gather(tensor, shard_dim: int | None) -> np.ndarray:
    """A mapper-placed *tensor* as one float32 host array. ``Sharding.gather`` follows whatever placement
    the tensor has, so the assert is what catches a weight sharded on the wrong dim."""
    sharding = ttml.Sharding.from_tensor(tensor)
    if shard_dim is None:
        assert sharding.is_fully_replicated, f"expected a replicated tensor, got {sharding.placements}"
    else:
        placement = sharding.placements[ttml.mesh().axis_index("tp")]
        assert (
            isinstance(placement, ttnn.PlacementShard) and placement.dim == shard_dim
        ), f"expected a shard on dim {shard_dim} over 'tp', got {sharding.placements}"
    return sharding.gather(tensor).astype(np.float32)


def read_param(params, name: str, shard_dim: int | None) -> np.ndarray:
    """A parameter as a 2-D ``[out_features, in_features]`` array."""
    full = gather(params[name], shard_dim)
    return full.reshape(full.shape[-2], full.shape[-1])


def tp_shard_dim(param: str, placement: EmbeddingPlacement) -> int | None:
    if param.endswith(("qkv_linear/weight", "w_gate_up/weight", "Llama/fc/weight")):
        return ROW_DIM
    if param.endswith(("out_linear/weight", "w2/weight")):
        return COL_DIM
    if param == "Llama/tok_emb/weight":
        return {
            EmbeddingPlacement.Replicated: None,
            EmbeddingPlacement.VocabParallel: ROW_DIM,
            EmbeddingPlacement.FeatureParallel: COL_DIM,
        }[placement]
    return None


def expected_value(param: str, hf: dict[str, np.ndarray], tp_size: int, tied: bool) -> np.ndarray:
    """*param*'s full ``[rows, cols]`` value, laid out for *tp_size* ranks."""
    sources = [hf[name] for name in hf_sources(param, tied)]
    if param.endswith("qkv_linear/weight"):
        q, k, v = sources
        return fuse_qkv(q, k, v, N_HEADS, N_KV_HEADS, tp_size)
    if param.endswith("w_gate_up/weight"):
        gate, up = sources
        return fuse_gate_up(gate, up, tp_size)
    (single,) = sources
    return single.reshape(1, -1) if single.ndim == 1 else single


def assert_every_parameter_loaded(model, hf, tp_size=1, placement=EmbeddingPlacement.Replicated):
    """Every parameter holds its HF sources bit-exactly, in the layout its placement demands. A
    tile-padded parameter holds them in its leading rows, with zero padding below."""
    params = model.parameters()
    tied = model.config.weight_tying == WeightTyingType.Enabled
    for name in params:
        expected = as_stored(params[name], expected_value(name, hf, tp_size, tied))
        got = read_param(params, name, tp_shard_dim(name, placement) if tp_size > 1 else None)
        rows = expected.shape[0]
        assert got.shape[0] >= rows and got.shape[1] == expected.shape[1], f"{name}: {got.shape} vs {expected.shape}"
        assert np.array_equal(got[:rows], expected), f"{name}: does not hold its checkpoint sources"
        if got.shape[0] > rows:
            assert not got[rows:].any(), f"{name}: padding rows must be zeros"


TYINGS = [WeightTyingType.Disabled, WeightTyingType.Enabled]


@pytest.mark.requires_device
class TestLoadIntoModel:
    @pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16], ids=["f32", "bf16"])
    def test_reports_a_clean_load(self, tmp_path, dtype):
        write_hf_checkpoint(tmp_path, hf_tensors(dtype=dtype))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        result = load_from_safetensors(model, tmp_path)

        assert sorted(result.loaded) == sorted(model.parameters())
        assert result.unused == () and result.left_at_init == (), result

    def test_leaves_biases_at_init_and_ignores_rotary_buffers(self, tmp_path):
        """HF Llama ships no biases, so a biased model keeps their init values; inv_freq is derived at runtime."""
        hf = hf_tensors()
        hf["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.ones(MODEL_HEAD_DIM // 2, np.float32)
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, attention_bias=True))
        biases = sorted(name for name in model.parameters() if name.endswith("/bias"))
        assert biases, "premise: the model has attention biases"
        before = {name: model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32) for name in biases}

        result = load_from_safetensors(model, tmp_path)

        assert result.left_at_init == tuple(biases)
        assert result.unused == ()
        for name in biases:
            assert np.array_equal(model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32), before[name]), name
        weights = {name: param for name, param in model.parameters().items() if not name.endswith("/bias")}
        assert sorted(result.loaded) == sorted(weights)

    def test_rejects_a_checkpoint_missing_a_fused_source(self, tmp_path, expect_error):
        """A fused parameter needs all of its sources; a partial group must not load silently."""
        save_checkpoint(tmp_path, {k: v for k, v in hf_tensors().items() if "v_proj" not in k})
        with expect_error(RuntimeError, "the checkpoint has no"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)

    def test_a_failed_check_leaves_the_model_untouched(self, tmp_path, expect_error):
        """A bad tensor in the last layer must fail the load before any earlier layer is written."""
        hf = hf_tensors()
        hf[f"model.layers.{N_LAYERS - 1}.mlp.down_proj.weight"] = np.zeros(
            (MODEL_HIDDEN, INTERMEDIATE // 2), np.float32
        )
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        before = {name: param.to_numpy(ttnn.DataType.FLOAT32) for name, param in model.parameters().items()}

        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert np.array_equal(param.to_numpy(ttnn.DataType.FLOAT32), before[name]), f"{name} was assigned"

    @pytest.mark.parametrize(
        "short,long",
        [("self_attn.q_proj", "self_attn.k_proj"), ("mlp.gate_proj", "mlp.up_proj")],
        ids=["q short, k long", "gate short, up long"],
    )
    def test_rejects_a_fused_block_of_the_wrong_size(self, tmp_path, short, long, expect_error):
        """One block is a head's width short and the next as much long, so together they still fill the fused parameter,
        and the RoPE unpermute still splits q and k into heads. Without a check on each block,
        the long block's first rows would load where the short one's last rows belong."""
        hf = hf_tensors()
        pfx = "model.layers.0"
        short_block, long_block = hf[f"{pfx}.{short}.weight"], hf[f"{pfx}.{long}.weight"]
        hf[f"{pfx}.{short}.weight"] = short_block[:-MODEL_HEAD_DIM]
        hf[f"{pfx}.{long}.weight"] = np.concatenate([long_block, short_block[-MODEL_HEAD_DIM:]])
        write_hf_checkpoint(tmp_path, hf)
        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_every_parameter_holds_its_sources(self, tmp_path, tying):
        hf = write_hf_checkpoint(tmp_path, hf_tensors(tied=tying == WeightTyingType.Enabled))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, tying))
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf)

    @pytest.mark.parametrize(
        "checkpoint_dtype", [np.float32, ml_dtypes.bfloat16, np.float16], ids=["f32 file", "bf16 file", "f16 file"]
    )
    @pytest.mark.parametrize("dtype", [ttnn.DataType.FLOAT32, ttnn.DataType.BFLOAT16], ids=["f32 model", "bf16 model"])
    def test_keeps_the_models_dtype(self, tmp_path, dtype, checkpoint_dtype):
        """The model decides the precision and the checkpoint supplies the values: an fp32 parameter
        holds the checkpoint's values exactly, a bf16 one their rounding."""
        hf = write_hf_checkpoint(tmp_path, hf_tensors(dtype=checkpoint_dtype))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        store_as(model, dtype)
        load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert param.dtype() == dtype, f"{name}: stored as {param.dtype()}"
        assert_every_parameter_loaded(model, hf)

    def test_a_tied_checkpoint_may_keep_a_copy_of_its_embedding_as_lm_head(self, tmp_path):
        hf = hf_tensors()
        hf["lm_head.weight"] = hf["model.embed_tokens.weight"].copy()
        write_hf_checkpoint(tmp_path, hf)
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, WeightTyingType.Enabled))
        assert load_from_safetensors(model, tmp_path).unused == ("lm_head.weight",)
        assert_every_parameter_loaded(model, hf)

    def test_pads_the_vocab_the_model_rounds_up_to_a_tile(self, tmp_path):
        vocab = VOCAB - 8
        hf = write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated, vocab_size=vocab))
        assert model.padded_vocab_size > vocab, "premise: the model rounds the vocab up"
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf)

    @pytest.mark.parametrize("vocab", [VOCAB - 8, VOCAB + 8], ids=["shorter", "longer"])
    def test_rejects_a_checkpoint_whose_vocab_disagrees_with_the_config(self, tmp_path, vocab, expect_error):
        """Both shorter and longer checkpoint vocabs must be refused rather than padded or cropped silently."""
        write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        with expect_error(RuntimeError, "the model's config implies"):
            load_from_safetensors(Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated)), tmp_path)


# ── Against HuggingFace ──

# Over six seeds, a correct load measured at most 13 ULP at the peak and 4 at the p99
# (5.5 with llama3 RoPE). A load that skips the RoPE unpermute, swaps gate and up, or misreads rope_theta
# measured at least 62 and 41; one that ignores llama3 scaling, at least 198 and 134.
HF_MAX_ULP = 32.0
HF_MAX_ULP_P99 = 8.0


# Llama 3's RoPE scaling, shrunk so the scaled bands rotate within SEQ_LEN positions: wavelengths
# past original_max_position_embeddings / low_freq_factor = 16 are stretched 8x, and 16 / high_freq_factor..16
# are blended.
LLAMA3_ROPE = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 16,
}


def hf_llama(directory, tied: bool, rope: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``LlamaForCausalLM`` into *directory* in bf16, as real checkpoints ship.
    Return a prompt and HF's float32 logits for it, computed from those same bf16 weights.
    *rope* adds a RoPE scaling, e.g. ``LLAMA3_ROPE``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        hidden_size=MODEL_HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV_HEADS,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ_LEN,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0, **(rope or {})},
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so swapping two norms shows
            else:
                # HF's 0.02 init leaves attention near uniform, where skipping the RoPE unpermute passes.
                param.copy_(torch.randn_like(param) * MODEL_HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()  # exact: every bf16 value is a float32

    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ_LEN))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_logits(model: Llama, ids: np.ndarray) -> np.ndarray:
    """*model*'s ``[seq, vocab]`` logits for *ids*."""
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(SEQ_LEN, device=True),
    )
    composer = None
    if model.config.tp_strategy.tensor_parallel:
        device = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, COL_DIM)
    values = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return values.reshape(SEQ_LEN, -1)[:, :VOCAB]


def assert_logits_match_hf(directory, tied: bool, rope: dict | None = None, **config_overrides) -> None:
    """Build the model from HF's config.json and load its checkpoint, as the examples do, then compare logits."""
    ids, expected = hf_llama(directory, tied, rope)
    model = Llama(LlamaConfig.from_hf(directory, max_position_embeddings=SEQ_LEN, **config_overrides))
    load_from_safetensors(model, directory)
    model.eval()
    # Logits cross zero and their error is absolute, so every element is measured in ULP at the peak.
    assert_within_bf16_ulp(
        ttml_logits(model, ids), expected, "logits vs HF", HF_MAX_ULP, HF_MAX_ULP_P99, p99_floor_binades=0
    )


@pytest.mark.requires_device
class TestMatchesHuggingFace:
    @pytest.mark.parametrize("rope", [None, LLAMA3_ROPE], ids=["default rope", "llama3 rope"])
    @pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
    def test_logits(self, tmp_path, tied, rope):
        assert_logits_match_hf(tmp_path, tied, rope)

    def test_sees_llama3_scaling_ignored(self, tmp_path, expect_error):
        """The llama3 case above can tell scaled RoPE from plain RoPE."""
        with expect_error(AssertionError, "logits vs HF: ulp="):
            assert_logits_match_hf(tmp_path, tied=False, rope=LLAMA3_ROPE, rope_scaling=LlamaRopeScalingConfig())

    def test_sees_q_and_k_left_in_hf_row_order(self, tmp_path, monkeypatch, expect_error):
        """The end-to-end oracle shares this bug with the loader, so only HF can see it."""
        monkeypatch.setattr(llama_hf_format, "unpermute_proj_rows", lambda rows, n_heads: rows)
        with expect_error(AssertionError, "logits vs HF: ulp="):
            assert_logits_match_hf(tmp_path, tied=False)


# ── Export: the HF checkpoint back from a loaded model ──


class TestSplitHfTensors:
    """Device-free: ``split_hf_tensors`` undoes how a loader assembles a parameter from its HF tensors."""

    def test_splits_a_fused_qkv_parameter_into_its_tensors(self):
        """q and k come back in HF's row order, which the loader permutes for RoPE."""
        hf = hf_tensors()
        q_name = "model.layers.0.self_attn.q_proj.weight"
        k_name = "model.layers.0.self_attn.k_proj.weight"
        v_name = "model.layers.0.self_attn.v_proj.weight"
        held = HfTensors(
            (
                HfTensor(q_name, hf[q_name].shape),
                HfTensor(k_name, hf[k_name].shape),
                HfTensor(v_name, hf[v_name].shape),
            ),
            from_hf=lambda q, k, v: [unpermute_proj_rows(q, N_HEADS), unpermute_proj_rows(k, N_KV_HEADS), v],
            to_hf=lambda q, k, v: [permute_proj_rows(q, N_HEADS), permute_proj_rows(k, N_KV_HEADS), v],
        )
        fused = fuse_qkv(hf[q_name], hf[k_name], hf[v_name], N_HEADS, N_KV_HEADS, tp_size=1)
        split = split_hf_tensors(fused, held)
        assert list(split) == [q_name, k_name, v_name]
        for name in (q_name, k_name, v_name):
            assert np.array_equal(split[name], hf[name]), f"{name}: not the checkpoint's"

    def test_splits_a_fused_gate_up_parameter_into_its_tensors(self):
        hf = hf_tensors()
        gate_name = "model.layers.1.mlp.gate_proj.weight"
        up_name = "model.layers.1.mlp.up_proj.weight"
        held = HfTensors((HfTensor(gate_name, hf[gate_name].shape), HfTensor(up_name, hf[up_name].shape)))
        fused = fuse_gate_up(hf[gate_name], hf[up_name], tp_size=1)
        split = split_hf_tensors(fused, held)
        assert list(split) == [gate_name, up_name]
        for name in (gate_name, up_name):
            assert np.array_equal(split[name], hf[name]), f"{name}: not the checkpoint's"

    def test_refuses_rows_past_its_tensors(self, expect_error):
        """A canonical parameter carries no vocab padding: extra rows mean the array is not canonical."""
        vocab = VOCAB - 8
        hf = hf_tensors(vocab=vocab)
        held = HfTensors((HfTensor("model.embed_tokens.weight", (vocab, MODEL_HIDDEN)),))
        padded = np.concatenate([hf["model.embed_tokens.weight"], np.ones((8, MODEL_HIDDEN), np.float32)])
        with expect_error(RuntimeError, f"does not match expected 2-D \\({vocab}, {MODEL_HIDDEN}\\)"):
            split_hf_tensors(padded, held)

    def test_splits_1d_tensors_laid_side_by_side_in_one_row(self, expect_error):
        """A fused bias holds its 1-D tensors as columns of its one row; the inverse runs on the 1-D blocks."""
        k, v = np.arange(4, dtype=np.float32), np.arange(4, 10, dtype=np.float32)
        held = HfTensors(
            (HfTensor("k.bias", (4,)), HfTensor("v.bias", (6,))),
            from_hf=lambda k, v: [k[::-1], v],
            to_hf=lambda k, v: [k[::-1], v],
        )
        split = split_hf_tensors(np.concatenate([k[::-1], v]).reshape(1, 1, 1, -1), held)
        assert np.array_equal(split["k.bias"], k) and np.array_equal(split["v.bias"], v)
        with expect_error(RuntimeError, r"does not match expected 2-D \(1, 10\)"):
            split_hf_tensors(np.zeros((2, 10), np.float32), held)

    def test_hf_tensor_and_hf_tensors_validation(self, expect_error):
        # List shapes are coerced to hashable tuples of ints and work in split_hf_tensors.
        from_list = HfTensor("w", [4, 2])
        assert from_list.shape == (4, 2) and isinstance(from_list.shape, tuple)
        assert hash(from_list) == hash(HfTensor("w", (4, 2)))
        split = split_hf_tensors(np.arange(8, dtype=np.float32).reshape(4, 2), HfTensors((from_list,)))
        assert split["w"].shape == (4, 2)

        with expect_error(TypeError, "HfTensor.name must be str"):
            HfTensor(123, (4, 2))
        with expect_error(ValueError, "HfTensor.name must be non-empty"):
            HfTensor("", (4, 2))
        with expect_error(TypeError, "must be int, not bool"):
            HfTensor("x", (True, 2))
        with expect_error(TypeError, "must be int, not bool"):
            HfTensor("x", (np.bool_(True), 2))
        with expect_error(TypeError, "must be int, got float"):
            HfTensor("x", (4.9, 2))
        with expect_error(ValueError, "1-D or 2-D HF tensor shape"):
            HfTensor("x", (2, 3, 4))
        with expect_error(ValueError, "must be positive"):
            HfTensor("x", (4, 0))
        with expect_error(ValueError, "at least one HfTensor"):
            HfTensors(())
        # List of HfTensor is coerced to a hashable tuple; non-HfTensor elements and non-callable transforms are refused.
        from_list_tensors = HfTensors([from_list])
        assert isinstance(from_list_tensors.tensors, tuple) and hash(from_list_tensors) == hash(HfTensors((from_list,)))
        with expect_error(TypeError, "HfTensors elements must be HfTensor"):
            HfTensors(("not-a-tensor",))
        with expect_error(TypeError, "from_hf and to_hf must be callable"):
            HfTensors((from_list,), from_hf="bad", to_hf="bad")
        with expect_error(ValueError, "duplicate HF tensor names"):
            HfTensors((HfTensor("dup", (4, 2)), HfTensor("dup", (4, 2))))
        with expect_error(ValueError, "1-D or 2-D tensors, not both"):
            HfTensors((HfTensor("w", (4, 2)), HfTensor("b", (4,))))
        with expect_error(ValueError, "share one column count"):
            HfTensors((HfTensor("a", (4, 2)), HfTensor("b", (4, 3))))
        with expect_error(ValueError, "from_hf and to_hf"):
            HfTensors((HfTensor("w", (4, 2)),), from_hf=lambda x: [x])
        with expect_error(TypeError, "HfSpec.layout must be a mapping"):
            HfSpec(layout="not-a-mapping")
        with expect_error(ValueError, "HfSpec.layout must map at least one parameter"):
            HfSpec(layout={})
        with expect_error(TypeError, "HfSpec.layout must map str parameter names to HfTensors"):
            HfSpec(layout={"a": "not-an-HfTensors"})
        with expect_error(ValueError, "duplicate HF tensor name in HfSpec.layout"):
            HfSpec(
                layout={
                    "a": HfTensors((HfTensor("same.weight", (4, 2)),)),
                    "b": HfTensors((HfTensor("same.weight", (4, 2)),)),
                }
            )
        with expect_error(TypeError, "HfSpec.patch_hf_config must be callable or None"):
            HfSpec(layout={"a": HfTensors((HfTensor("a.weight", (4, 2)),))}, patch_hf_config="not-callable")

        def patcher(cfg):
            return cfg

        positional_spec = HfSpec({"a": HfTensors((HfTensor("a.weight", (4, 2)),))}, patcher)
        assert positional_spec.patch_hf_config is patcher
        assert positional_spec.canonical_name is None

    def test_check_canonical_shape_validation(self, expect_error):
        w = HfTensors((HfTensor("w", (4, 2)),))
        b = HfTensors((HfTensor("k.bias", (4,)), HfTensor("v.bias", (6,))))
        check_canonical_shape("w", w, (4, 2))
        check_canonical_shape("w", w, (1, 1, 4, 2))
        check_canonical_shape("b", b, (1, 1, 1, 10))
        with expect_error(RuntimeError, "leading dims"):
            check_canonical_shape("w", w, (2, 1, 4, 2))
        with expect_error(RuntimeError, "does not match expected 2-D"):
            check_canonical_shape("w", w, (4,))
        with expect_error(RuntimeError, "does not match expected 2-D"):
            check_canonical_shape("b", b, (1, 1, 1, 8))

    def test_takes_the_parameters_4d_shape(self):
        hf = hf_tensors()
        name = "model.layers.0.mlp.down_proj.weight"
        held = HfTensors((HfTensor(name, hf[name].shape),))
        split = split_hf_tensors(hf[name].reshape(1, 1, *hf[name].shape), held)
        assert np.array_equal(split[name], hf[name])

    def test_rejects_non_unit_leading_dims(self, expect_error):
        held = HfTensors((HfTensor("w", (4, 2)),))
        with expect_error(RuntimeError, "leading dims"):
            split_hf_tensors(np.zeros((2, 1, 4, 2), np.float32), held)

    def test_rejects_column_mismatch_and_bad_inverse_output(self, expect_error):
        held = HfTensors((HfTensor("a", (4, 2)), HfTensor("b", (4, 2))))
        with expect_error(RuntimeError, r"does not match expected 2-D \(8, 2\)"):
            split_hf_tensors(np.zeros((8, 3), np.float32), held)

        short_inv = HfTensors(
            (HfTensor("a", (4, 2)), HfTensor("b", (4, 2))),
            from_hf=lambda a, b: [a, b],
            to_hf=lambda a, b: [a],
        )
        with expect_error(RuntimeError, "to_hf returned 1 blocks, expected 2"):
            split_hf_tensors(np.zeros((8, 2), np.float32), short_inv)

        transposed_inv = HfTensors(
            (HfTensor("w", (4, 2)),),
            from_hf=lambda w: [w],
            to_hf=lambda w: [w.T],
        )
        with expect_error(RuntimeError, r"block has shape \(2, 4\), expected \(4, 2\)"):
            split_hf_tensors(np.zeros((4, 2), np.float32), transposed_inv)

    def test_gives_a_norm_back_as_1d(self):
        hf = hf_tensors()
        held = HfTensors((HfTensor("model.norm.weight", (MODEL_HIDDEN,)),))
        split = split_hf_tensors(hf["model.norm.weight"].reshape(1, -1), held)
        assert split["model.norm.weight"].shape == (MODEL_HIDDEN,)
        assert np.array_equal(split["model.norm.weight"], hf["model.norm.weight"])

    def test_copies_out_of_the_parameter(self):
        hf = hf_tensors()
        name = "model.layers.0.mlp.down_proj.weight"
        held = HfTensors((HfTensor(name, hf[name].shape),))
        values = hf[name].copy()
        split = split_hf_tensors(values, held)
        values[:] = 0.0
        assert np.array_equal(split[name], hf[name]), "the split tensor is a view of the parameter's values"

    def test_needs_the_rows_of_every_tensor(self, expect_error):
        held = HfTensors((HfTensor("q", (128, MODEL_HIDDEN)), HfTensor("k", (64, MODEL_HIDDEN))))
        with expect_error(RuntimeError, r"does not match expected 2-D \(192, 128\)"):
            split_hf_tensors(np.zeros((191, MODEL_HIDDEN), np.float32), held)


class TestAssembleHfTensors:
    """Device-free unit tests for ``HfTensor(transposed=True)``, ``assemble_hf_tensors``, ``HfSpec``, and
    ``HfLoadPlan`` validation."""

    def test_transposed_hf_tensor_properties_and_round_trip(self, expect_error):
        t = HfTensor("c_attn.weight", (4, 12), transposed=True)
        assert t.block_shape == (12, 4)
        assert t.rows == 12 and t.cols == 4
        raw = np.arange(48, dtype=np.float32).reshape(4, 12)
        block = t.to_block(raw)
        assert block.shape == (12, 4)
        assert np.array_equal(block, raw.T)
        assert np.array_equal(t.from_block(block), raw)

        with expect_error(ValueError, "only a 2-D tensor can be held transposed"):
            HfTensor("bias", (4,), transposed=True)

        held = HfTensors((t,))
        assert held.expected_2d_shape == (12, 4)
        assembled = assemble_hf_tensors({"c_attn.weight": raw}, held)
        assert assembled.shape == (12, 4)
        assert np.array_equal(assembled, raw.T)
        split = split_hf_tensors(assembled, held)
        assert split["c_attn.weight"].flags["C_CONTIGUOUS"]
        assert np.array_equal(split["c_attn.weight"], raw)

        # Mixed transposed and non-transposed stacked rows share ``cols``.
        mixed = HfTensors((HfTensor("a", (4, 6), transposed=True), HfTensor("b", (2, 4))))
        assert mixed.expected_2d_shape == (8, 4)
        a = np.arange(24, dtype=np.float32).reshape(4, 6)
        b = np.arange(8, dtype=np.float32).reshape(2, 4)
        joined = assemble_hf_tensors({"a": a, "b": b}, mixed)
        assert joined.shape == (8, 4)
        recovered = split_hf_tensors(joined, mixed)
        assert np.array_equal(recovered["a"], a) and np.array_equal(recovered["b"], b)

        with expect_error(ValueError, "share one column count"):
            HfTensors((HfTensor("a", (4, 6), transposed=True), HfTensor("b", (2, 6))))

    def test_assemble_round_trips_fused_2d_and_1d_with_transforms(self, expect_error):
        rng = np.random.default_rng(11)
        # Fused 2-D round trip with tuple-returning transforms (Sequence, not only list).
        q_w = rng.standard_normal((4, 6)).astype(np.float32)
        k_w = rng.standard_normal((2, 6)).astype(np.float32)
        held_2d = HfTensors(
            (HfTensor("q.weight", (4, 6)), HfTensor("k.weight", (2, 6))),
            from_hf=lambda q, k: (q[::-1], k),
            to_hf=lambda q, k: (q[::-1], k),
        )
        canonical_2d = assemble_hf_tensors({"q.weight": q_w, "k.weight": k_w}, held_2d)
        assert canonical_2d.shape == (6, 6)
        assert np.array_equal(canonical_2d[:4], q_w[::-1]) and np.array_equal(canonical_2d[4:], k_w)
        rec_2d = split_hf_tensors(canonical_2d, held_2d)
        assert np.array_equal(rec_2d["q.weight"], q_w) and np.array_equal(rec_2d["k.weight"], k_w)

        # Fused 1-D round trip with generator-returning transforms.
        k_bias = rng.standard_normal(4).astype(np.float32)
        v_bias = rng.standard_normal(6).astype(np.float32)
        held_1d = HfTensors(
            (HfTensor("k.bias", (4,)), HfTensor("v.bias", (6,))),
            from_hf=lambda k, v: (x for x in (k[::-1], v)),
            to_hf=lambda k, v: (x for x in (k[::-1], v)),
        )
        canonical_1d = assemble_hf_tensors({"k.bias": k_bias, "v.bias": v_bias}, held_1d)
        assert canonical_1d.shape == (1, 10)
        assert np.array_equal(canonical_1d[0, :4], k_bias[::-1])
        assert np.array_equal(canonical_1d[0, 4:], v_bias)
        recovered = split_hf_tensors(canonical_1d, held_1d)
        assert np.array_equal(recovered["k.bias"], k_bias) and np.array_equal(recovered["v.bias"], v_bias)

        # Single 1-D tensor avoids extra copy and reshapes to [1, cols].
        norm = HfTensors((HfTensor("norm.weight", (4,)),))
        w = np.arange(4, dtype=np.float32)
        single = assemble_hf_tensors({"norm.weight": w}, norm)
        assert single.shape == (1, 4) and np.shares_memory(single, w)

        with expect_error(RuntimeError, "missing from values"):
            assemble_hf_tensors({"k.bias": k_bias}, held_1d)
        with expect_error(RuntimeError, "the model implies"):
            assemble_hf_tensors({"k.bias": np.zeros((3,), np.float32), "v.bias": v_bias}, held_1d)

        bad_count = HfTensors(
            (HfTensor("k.bias", (4,)), HfTensor("v.bias", (6,))),
            from_hf=lambda k, v: [k],
            to_hf=lambda k, v: [k, v],
        )
        with expect_error(RuntimeError, "from_hf returned 1 blocks, expected 2"):
            assemble_hf_tensors({"k.bias": k_bias, "v.bias": v_bias}, bad_count)

        bare_ndarray = HfTensors(
            (HfTensor("k.bias", (4,)), HfTensor("v.bias", (4,))),
            from_hf=lambda k, v: np.stack([k, v]),
            to_hf=lambda k, v: np.stack([k, v]),
        )
        with expect_error(TypeError, "from_hf must return a sequence of arrays, got ndarray"):
            assemble_hf_tensors({"k.bias": k_bias, "v.bias": k_bias}, bare_ndarray)
        with expect_error(TypeError, "to_hf must return a sequence of arrays, got ndarray"):
            split_hf_tensors(np.zeros((1, 8), np.float32), bare_ndarray)

        bad_shape = HfTensors(
            (HfTensor("w", (4, 2)),),
            from_hf=lambda x: [x.T],
            to_hf=lambda x: [x],
        )
        with expect_error(RuntimeError, r"block has shape \(2, 4\), expected \(4, 2\)"):
            assemble_hf_tensors({"w": np.zeros((4, 2), np.float32)}, bad_shape)

    def test_assemble_promotes_mixed_bf16_and_f16_losslessly(self):
        a = np.array([[1.0, -2.5], [3.0, 0.25]], dtype=ml_dtypes.bfloat16)
        b = np.array([[0.5, 4.0], [-1.25, 2.0]], dtype=np.float16)
        held_2d = HfTensors((HfTensor("a", (2, 2)), HfTensor("b", (2, 2))))
        out_2d = assemble_hf_tensors({"a": a, "b": b}, held_2d)
        assert out_2d.dtype == np.float32 and out_2d.shape == (4, 2)
        assert np.array_equal(out_2d[:2], a.astype(np.float32))
        assert np.array_equal(out_2d[2:], b.astype(np.float32))

        held_1d = HfTensors((HfTensor("a", (4,)), HfTensor("b", (4,))))
        out_1d = assemble_hf_tensors({"a": a.reshape(-1), "b": b.reshape(-1)}, held_1d)
        assert out_1d.dtype == np.float32 and out_1d.shape == (1, 8)
        assert np.array_equal(out_1d[0, :4], a.reshape(-1).astype(np.float32))
        assert np.array_equal(out_1d[0, 4:], b.reshape(-1).astype(np.float32))

        # Mixed (bfloat16, float16, float64) must promote to float64, never silently downcast to float32.
        c = np.full((2, 2), 1e40, dtype=np.float64)
        held_3 = HfTensors((HfTensor("a", (2, 2)), HfTensor("b", (2, 2)), HfTensor("c", (2, 2))))
        out_3 = assemble_hf_tensors({"a": a, "b": b, "c": c}, held_3)
        assert out_3.dtype == np.float64 and np.array_equal(out_3[4:], c)

        # Non-native big-endian bfloat16 mixed with float16 promotes cleanly to float32.
        a_be = a.astype(np.dtype(ml_dtypes.bfloat16).newbyteorder(">"))
        out_be = assemble_hf_tensors({"a": a_be, "b": b}, held_2d)
        assert out_be.dtype == np.float32 and np.array_equal(out_be[:2], a.astype(np.float32))

    def test_hf_spec_and_load_plan_validate_and_freeze_all_fields(self, expect_error):
        layout = {"w": HfTensors((HfTensor("w", (2, 2)),))}
        aliases = {"a": "b"}
        spec = HfSpec(layout=layout, aliases=aliases)
        plan = HfLoadPlan(layout=layout, aliases=aliases, slice_rows={"w": 2})
        # Mutating caller dicts after construction must not affect frozen HfSpec or HfLoadPlan.
        layout["bad"] = "not-HfTensors"
        aliases[""] = 123
        assert list(spec.layout) == ["w"] and dict(spec.aliases) == {"a": "b"}
        assert list(plan.layout) == ["w"] and dict(plan.aliases) == {"a": "b"}
        with expect_error(TypeError, "does not support item assignment"):
            spec.layout["x"] = spec.layout["w"]
        with expect_error(TypeError, "does not support item assignment"):
            spec.aliases["x"] = "y"
        with expect_error(TypeError, "does not support item assignment"):
            plan.slice_rows["w"] = 1

        clean_layout = {"w": HfTensors((HfTensor("w", (2, 2)),))}

        # HfSpec field validation.
        with expect_error(ValueError, "non-empty strings"):
            HfSpec(layout={"": HfTensors((HfTensor("w", (2, 2)),))})
        with expect_error(TypeError, "HfSpec.canonical_name"):
            HfSpec(layout=clean_layout, canonical_name="not_callable")
        with expect_error(TypeError, "HfSpec.aliases"):
            HfSpec(layout=clean_layout, aliases=["a"])
        with expect_error(ValueError, "HfSpec.aliases"):
            HfSpec(layout=clean_layout, aliases={"": "w"})
        with expect_error(TypeError, "HfSpec.ignored_key_suffixes"):
            HfSpec(layout=clean_layout, ignored_key_suffixes="rotary_emb.inv_freq")
        with expect_error(TypeError, "HfSpec.ignored_key_suffixes"):
            HfSpec(layout=clean_layout, ignored_key_suffixes=(123,))
        with expect_error(ValueError, "HfSpec.ignored_key_suffixes"):
            HfSpec(layout=clean_layout, ignored_key_suffixes=("",))
        spec_list_suffix = HfSpec(layout=clean_layout, ignored_key_suffixes=["inv_freq"])
        assert spec_list_suffix.ignored_key_suffixes == ("inv_freq",)
        with expect_error(TypeError, "HfSpec.tied_embeddings"):
            HfSpec(layout=clean_layout, tied_embeddings="ab")
        with expect_error(ValueError, "HfSpec.tied_embeddings"):
            HfSpec(layout=clean_layout, tied_embeddings=("a",))
        with expect_error(ValueError, "HfSpec.tied_embeddings"):
            HfSpec(layout=clean_layout, tied_embeddings=("a", ""))
        with expect_error(TypeError, "HfSpec.prepare_load"):
            HfSpec(layout=clean_layout, prepare_load=42)

        # HfLoadPlan field validation.
        with expect_error(ValueError, "HfLoadPlan.layout"):
            HfLoadPlan(layout={})
        with expect_error(ValueError, "duplicate HF tensor name in HfLoadPlan.layout"):
            HfLoadPlan(layout={"a": HfTensors((HfTensor("dup", (2, 2)),)), "b": HfTensors((HfTensor("dup", (2, 2)),))})
        with expect_error(TypeError, "HfLoadPlan.allow_row_padding"):
            HfLoadPlan(allow_row_padding="w")
        with expect_error(ValueError, "non-empty strings"):
            HfLoadPlan(slice_rows={"": 2})
        with expect_error(TypeError, "HfLoadPlan.slice_rows"):
            HfLoadPlan(slice_rows={"w": True})
        with expect_error(TypeError, "HfLoadPlan.slice_rows"):
            HfLoadPlan(slice_rows={"w": np.bool_(True)})
        with expect_error(TypeError, "HfLoadPlan.slice_rows"):
            HfLoadPlan(slice_rows={"w": 2.0})
        with expect_error(ValueError, "must be positive"):
            HfLoadPlan(slice_rows={"w": 0})


class TestLoad:
    """Device-free unit tests for ``hf.load``: spec resolution, kwargs, ``HfLoadPlan``, tied aliases,
    pre-write validation, FSDP reshard ordering, numerics, partial-load advice, and multi-rank coordination."""

    @staticmethod
    def _setup_fake_load(monkeypatch, entries, *, fsdp_states=None, place_hook=None, group=None):
        """Patch ``_reader`` device hooks so ``hf.load`` runs end-to-end without a Tenstorrent device.

        *entries* maps primary parameter name -> dict of optional overrides:
        ``shape`` (default ``(1, 1, 4, 2)``), ``dtype`` (default ``"BF16"``), ``transform`` (default ``Identity()``),
        ``tp_split`` (default ``(1, 1, 1, 1)``), ``aliases`` (extra tied names), ``fused_name`` (default ``False``).
        """
        label = Label((Placement.replicate(),), (1,), ((0, 0),))
        live_list: list[LiveTensor] = []
        raw_params: dict[str, object] = {}
        alias_lookup: dict[int, list[str]] = {}
        for primary, cfg in entries.items():
            shape = cfg.get("shape", (1, 1, 4, 2))
            dtype = cfg.get("dtype", "BF16")
            transform = cfg.get("transform", Identity())
            tp_split = cfg.get("tp_split", (1,) * len(shape))
            extra_aliases = tuple(cfg.get("aliases", ()))
            live_keys = tuple(sorted({f"{MODEL_PREFIX}{primary}", *(f"{MODEL_PREFIX}{a}" for a in extra_aliases)}))
            tok = object()
            raw_params[primary] = tok
            if extra_aliases:
                alias_lookup[id(tok)] = [primary, *extra_aliases]
            info = TensorInfo(
                f"{MODEL_PREFIX}{primary}",
                "param",
                dtype,
                "TILE",
                label,
                shape,
                transform,
                live_keys,
                tp_split=tp_split,
            )
            live_list.append(LiveTensor(f"{MODEL_PREFIX}{primary}", tok, info, fused_name=cfg.get("fused_name", False)))

        placed: dict[str, np.ndarray] = {}
        reshard_calls: list[int] = []
        states = list(fsdp_states or [])

        def fake_reshard(_model):
            reshard_calls.append(1)
            return states

        def fake_place(lt, shards, _device, _local):
            name = lt.key[len(MODEL_PREFIX) :]
            if place_hook is not None:
                place_hook(name, shards)
            (raw,) = shards.values()
            placed[name] = raw.view(LOGICAL_DTYPES[lt.info.dtype]).copy()

        monkeypatch.setattr(reader_mod, "_python_parameters", lambda _m, _p: (alias_lookup, {}))
        monkeypatch.setattr(reader_mod, "reshard_fsdp_modules", fake_reshard)
        monkeypatch.setattr(reader_mod, "collect_model", lambda _m: list(live_list))
        monkeypatch.setattr(reader_mod, "_place", fake_place)
        monkeypatch.setattr(reader_mod, "mesh_device", lambda: SimpleNamespace(shape=[1, 1]))
        monkeypatch.setattr(reader_mod, "local_coords", lambda: [(0, 0)])
        monkeypatch.setattr(reader_mod, "_shares_mesh", lambda _local, _dev=None: False)
        monkeypatch.setattr(reader_mod, "check_label_unchanged", lambda _lt, _when: None)
        if group is not None:
            monkeypatch.setattr(reader_mod, "current_group", lambda: group)

        return SimpleNamespace(parameters=lambda: dict(raw_params)), placed, reshard_calls

    def test_spec_forms_open_checkpoint_and_load_result_str(self, tmp_path, monkeypatch, expect_error):
        w = np.arange(8, dtype=np.float32).reshape(4, 2)
        save_checkpoint(tmp_path, {"raw_w": w, "extra.weight": w, "layer.rotary_emb.inv_freq": w})
        model, placed, _ = self._setup_fake_load(monkeypatch, {"w": {"dtype": "F32"}, "lora_a": {"dtype": "F32"}})

        # Missing both hf_spec and hf_layout -> TypeError before touching anything.
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.load(model, tmp_path)
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.load(model, tmp_path, spec=123)

        # Plain mapping + canonical_name kwarg.
        layout = {"w": HfTensors((HfTensor("w", (4, 2)),))}
        res = hf_format.load(model, tmp_path, spec=layout, canonical_name=lambda n: "w" if n == "raw_w" else n)
        assert res.loaded == ("w",)
        assert res.left_at_init == ("lora_a",)
        assert res.unused == ("extra.weight", "layer.rotary_emb.inv_freq")
        assert np.array_equal(placed["w"].reshape(4, 2), w)
        text = str(res)
        assert "Loaded 1 parameters." in text
        assert "- lora_a" in text
        assert "- extra.weight" in text

        # Callable spec returning HfSpec with ignored_key_suffixes, plus hf_layout-only provider.
        placed.clear()
        res2 = hf_format.load(
            model,
            tmp_path,
            spec=lambda _names: HfSpec(
                layout=layout,
                canonical_name=lambda n: "w" if n == "raw_w" else n,
                ignored_key_suffixes=("rotary_emb.inv_freq",),
            ),
        )
        assert res2.unused == ("extra.weight",)

        placed.clear()
        provider = SimpleNamespace(hf_layout=lambda _names: {"w": HfTensors((HfTensor("raw_w", (4, 2)),))})
        hf_format.load(model, tmp_path, spec=provider)
        assert np.array_equal(placed["w"].reshape(4, 2), w)

        # Reusing an already-open HfCheckpoint does not close it; explicit canonical_name raises ValueError;
        # spec.canonical_name is allowed when caller canonical_name is omitted.
        placed.clear()
        with HfCheckpoint(tmp_path, canonical_name=lambda n: "w" if n == "raw_w" else n) as open_ckpt:
            with expect_error(ValueError, "canonical_name cannot be passed"):
                hf_format.load(model, open_ckpt, spec=layout, canonical_name=lambda n: n)
            hf_format.load(
                model,
                open_ckpt,
                spec=HfSpec(layout=layout, canonical_name=lambda n: "unused_" + n),
            )
            assert np.array_equal(open_ckpt["w"], w), "load() must not close a caller-owned HfCheckpoint"

    def test_aliases_allow_row_padding_slice_rows_and_prepare_load_precedence(
        self, tmp_path, monkeypatch, expect_error
    ):
        w_emb = np.arange(12, dtype=np.float32).reshape(6, 2)
        w_pos = np.arange(20, dtype=np.float32).reshape(10, 2)
        save_checkpoint(tmp_path, {"embed": w_emb, "wpe": w_pos})
        model, placed, _ = self._setup_fake_load(
            monkeypatch,
            {
                "tok": {"shape": (1, 1, 8, 2), "dtype": "F32"},
                "head": {"shape": (1, 1, 8, 2), "dtype": "F32"},
                "pos": {"shape": (1, 1, 4, 2), "dtype": "F32"},
            },
        )
        full_layout = {
            "tok": HfTensors((HfTensor("embed", (6, 2)),)),
            "head": HfTensors((HfTensor("lm_head", (6, 2)),)),
            "pos": HfTensors((HfTensor("wpe", (4, 2)),)),
        }

        def prepare(_ckpt, _names, _layout):
            return HfLoadPlan(
                layout=full_layout,
                aliases={"lm_head": "wrong_alias"},
                allow_row_padding=("tok",),
                slice_rows={"pos": 3},  # caller slice_rows={"pos": 4} must win over plan!
            )

        spec = HfSpec(
            layout={"tok": HfTensors((HfTensor("placeholder", (2, 2)),))},
            aliases={"lm_head": "spec_wrong"},
            prepare_load=prepare,
        )
        # Verify slice_rows uses checkpoint.slice() and does not materialize the full tensor via __getitem__.
        slice_calls: list[tuple[str, slice]] = []
        orig_slice = HfCheckpoint.slice
        orig_getitem = HfCheckpoint.__getitem__

        def spy_slice(self_ckpt, name, key):
            slice_calls.append((name, key))
            return orig_slice(self_ckpt, name, key)

        def spy_getitem(self_ckpt, name):
            assert name != "wpe", "slice_rows must read via checkpoint.slice(), not full __getitem__"
            return orig_getitem(self_ckpt, name)

        monkeypatch.setattr(HfCheckpoint, "slice", spy_slice)
        monkeypatch.setattr(HfCheckpoint, "__getitem__", spy_getitem)
        res = hf_format.load(
            model,
            tmp_path,
            spec=spec,
            aliases={"lm_head": "embed"},
            allow_row_padding=("head",),
            slice_rows={"pos": 4},
        )
        assert slice_calls == [("wpe", slice(0, 4))]
        assert res.loaded == ("tok", "head", "pos")
        # Both tok and head zero-padded from 6 -> 8 rows.
        for key in ("tok", "head"):
            got = placed[key].reshape(8, 2)
            assert np.array_equal(got[:6], w_emb)
            assert not got[6:].any()
        assert np.array_equal(placed["pos"].reshape(4, 2), w_pos[:4])

        # Verify plan.aliases wins over spec.aliases when caller passes no aliases.
        placed.clear()
        spec_plan_wins = HfSpec(
            layout=full_layout,
            aliases={"lm_head": "spec_wrong"},
            prepare_load=lambda _c, _n, _l: HfLoadPlan(
                aliases={"lm_head": "embed"},
                allow_row_padding=("tok", "head"),
                slice_rows={"pos": 4},
            ),
        )
        hf_format.load(model, tmp_path, spec=spec_plan_wins)
        assert np.array_equal(placed["head"].reshape(8, 2)[:6], w_emb)

        # Invalid prepare_load return type raises TypeError; layout passed to prepare_load is read-only.
        bad_spec = HfSpec(layout=full_layout, prepare_load=lambda _c, _n, _l: {"not": "a plan"})
        with expect_error(TypeError, "HfLoadPlan or None"):
            hf_format.load(model, tmp_path, spec=bad_spec)

        def mutating_prepare(_ckpt, _names, layout_view):
            layout_view["tok"] = "bad"
            return None

        with expect_error(TypeError, "does not support item assignment"):
            hf_format.load(model, tmp_path, spec=HfSpec(layout=full_layout, prepare_load=mutating_prepare))

        # Untied Llama spec loads from a tied checkpoint when aliases maps lm_head.weight -> model.embed_tokens.weight.
        tied_dir = tmp_path / "llama_tied"
        tied_dir.mkdir()
        llama_cfg = coverage_config(weight_tying=WeightTyingType.Disabled)
        tied_tensors = hf_tensors(tied=True, dtype=np.float32)
        save_checkpoint(tied_dir, tied_tensors)
        untied_layout = hf_layout(llama_cfg, param_names(_PER_LAYER_FUSED))
        llama_entries = {
            pname: {
                "shape": (1, 1, *held.expected_2d_shape),
                "dtype": "F32",
            }
            for pname, held in untied_layout.items()
        }
        llama_model, llama_placed, _ = self._setup_fake_load(monkeypatch, llama_entries)
        llama_model.hf_spec = lambda names=None: hf_spec(llama_cfg, names)
        with expect_error(RuntimeError, "weight_tying=Enabled"):
            hf_format.load(llama_model, tied_dir)
        res_llama = hf_format.load(
            llama_model,
            tied_dir,
            aliases={"lm_head.weight": "model.embed_tokens.weight"},
        )
        assert "Llama/fc/weight" in res_llama.loaded and "Llama/tok_emb/weight" in res_llama.loaded
        assert np.array_equal(
            llama_placed["Llama/fc/weight"].reshape(tied_tensors["model.embed_tokens.weight"].shape),
            tied_tensors["model.embed_tokens.weight"],
        )

    def test_tied_parameter_aliases_and_duplicate_tied_refusal(self, tmp_path, monkeypatch, expect_error):
        emb = np.arange(8, dtype=np.float32).reshape(4, 2)
        save_checkpoint(tmp_path, {"model.embed_tokens.weight": emb, "lm_head.weight": emb})
        model, placed, reshard_calls = self._setup_fake_load(
            monkeypatch,
            {"Llama/fc/weight": {"shape": (1, 1, 4, 2), "dtype": "F32", "aliases": ("Llama/tok_emb/weight",)}},
        )
        # Loading via tied alias succeeds and reports primary key in loaded, nothing in left_at_init.
        res = hf_format.load(
            model,
            tmp_path,
            spec={"Llama/tok_emb/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),))},
        )
        assert res.loaded == ("Llama/fc/weight",)
        assert res.left_at_init == ()
        assert np.array_equal(placed["Llama/fc/weight"].reshape(4, 2), emb)

        # Mapping both tied aliases fails with ValueError before resharding or writing.
        placed.clear()
        reshard_calls.clear()
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.load(
                model,
                tmp_path,
                spec={
                    "Llama/fc/weight": HfTensors((HfTensor("lm_head.weight", (4, 2)),)),
                    "Llama/tok_emb/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),)),
                },
            )
        # Conflicting tied aliases in slice_rows are also refused instead of silently overwritten.
        with expect_error(ValueError, "same tied parameter.*slice_rows"):
            hf_format.load(
                model,
                tmp_path,
                spec={"Llama/fc/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),))},
                slice_rows={"Llama/fc/weight": 2, "Llama/tok_emb/weight": 4},
            )
        assert not placed and not reshard_calls

        # Tied Llama spec built with the non-primary alias name works through prepare_load/_check_coverage.
        tied_dir = tmp_path / "llama_tied_alias"
        tied_dir.mkdir()
        tied_cfg = coverage_config(weight_tying=WeightTyingType.Enabled)
        tied_tensors = hf_tensors(tied=True, dtype=np.float32)
        save_checkpoint(tied_dir, tied_tensors)
        fc_layout = hf_layout(tied_cfg, param_names(_PER_LAYER_FUSED) - {"Llama/tok_emb/weight"})
        tied_entries = {
            pname: {
                "shape": (1, 1, *held.expected_2d_shape),
                "dtype": "F32",
                **({"aliases": ("Llama/tok_emb/weight",)} if pname == "Llama/fc/weight" else {}),
            }
            for pname, held in fc_layout.items()
        }
        tied_model, tied_placed, _ = self._setup_fake_load(monkeypatch, tied_entries)
        tok_spec = hf_spec(tied_cfg, param_names(_PER_LAYER_FUSED) - {"Llama/fc/weight"})
        assert "Llama/tok_emb/weight" in tok_spec.layout
        res_tied = hf_format.load(tied_model, tied_dir, spec=tok_spec)
        assert "Llama/fc/weight" in res_tied.loaded and res_tied.left_at_init == ()
        assert np.array_equal(
            tied_placed["Llama/fc/weight"].reshape(tied_tensors["model.embed_tokens.weight"].shape),
            tied_tensors["model.embed_tokens.weight"],
        )

    def test_validation_errors_reshard_ordering_and_write_nothing(self, tmp_path, monkeypatch, expect_error):
        d_main = tmp_path / "main"
        d_main.mkdir()
        save_checkpoint(
            d_main,
            {
                "w": np.zeros((4, 2), np.float32),
                "w_short": np.zeros((2, 2), np.float32),
                "w_wide": np.zeros((4, 3), np.float32),
                "w3d": np.zeros((2, 2, 2), np.float32),
                "b": np.zeros((2,), np.float32),
                "b_long": np.zeros((4,), np.float32),
                "q": np.zeros((4, 2), np.int8),
            },
        )
        fsdp_state = SimpleNamespace(_cached_shards={"k": "v"})
        model, placed, reshard_calls = self._setup_fake_load(
            monkeypatch,
            {
                "w": {"shape": (1, 1, 4, 2), "dtype": "F32"},
                "b": {"shape": (1, 1, 1, 2), "dtype": "F32"},
                "u32": {"shape": (1, 1, 4, 2), "dtype": "U32"},
                "qkv": {
                    "shape": (1, 1, 4, 2),
                    "dtype": "F32",
                    "tp_split": (1, 1, 2, 1),
                    "fused_name": True,
                },
                "bad_rank": {"shape": (2, 1, 4, 2), "dtype": "F32"},
            },
            fsdp_states=[fsdp_state],
        )

        # Checkpoint/spec errors must fail BEFORE reshard_fsdp_modules is called.
        with expect_error(FileNotFoundError, "does not exist"):
            hf_format.load(model, tmp_path / "missing", spec={"w": HfTensors((HfTensor("w", (4, 2)),))})
        with expect_error(RuntimeError, "parameters the model does not have"):
            hf_format.load(model, d_main, spec={"ghost": HfTensors((HfTensor("w", (4, 2)),))})
        with expect_error(TypeError, "must be an iterable of parameter names, not str"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, allow_row_padding="w")
        with expect_error(ValueError, "allow_row_padding names a parameter not in layout"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, allow_row_padding=("ghost",))
        with expect_error(ValueError, "allow_row_padding supports only 2-D"):
            hf_format.load(model, d_main, spec={"b": HfTensors((HfTensor("b", (2,)),))}, allow_row_padding=("b",))
        with expect_error(TypeError, "must be int, got float"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, slice_rows={"w": 4.0})
        with expect_error(TypeError, "must be int, not bool"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, slice_rows={"w": True})
        with expect_error(ValueError, "slice_rows names a parameter not in layout"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, slice_rows={"ghost": 2})
        with expect_error(ValueError, "single non-transposed 2-D"):
            hf_format.load(
                model,
                d_main,
                spec={"w": HfTensors((HfTensor("w", (2, 4), transposed=True),))},
                slice_rows={"w": 4},
            )
        with expect_error(ValueError, "must match the layout tensor rows"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))}, slice_rows={"w": 2})
        with expect_error(RuntimeError, r"implies \[>= 4, 2\]"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w_short", (4, 2)),))}, slice_rows={"w": 4})
        with expect_error(RuntimeError, r"implies \[>= 4, 2\]"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w_wide", (4, 2)),))}, slice_rows={"w": 4})
        with expect_error(RuntimeError, "the model's config implies"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w3d", (4, 2)),))})
        with expect_error(RuntimeError, "stored as I8"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("q", (4, 2)),))})
        # Pre-opened HfCheckpoint(allowed_dtypes=None) must still reject non-float sources (standalone and fused)
        # before resharding.
        with HfCheckpoint(d_main, allowed_dtypes=None) as any_ckpt:
            with expect_error(RuntimeError, "stored as I8"):
                hf_format.load(model, any_ckpt, spec={"w": HfTensors((HfTensor("q", (4, 2)),))})
            with expect_error(RuntimeError, "stored as I8"):
                hf_format.load(
                    model,
                    any_ckpt,
                    spec={"w": HfTensors((HfTensor("w", (4, 2)), HfTensor("q", (4, 2))))},
                )

        # Unmaterialized lazy parameters fail before FSDP resharding.
        orig_py_params = reader_mod._python_parameters
        monkeypatch.setattr(
            reader_mod,
            "_python_parameters",
            lambda _m, _p: (_ for _ in ()).throw(dcp.LazyParameterError("w has not been materialized")),
        )
        with expect_error(dcp.LazyParameterError, "has not been materialized"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w", (4, 2)),))})
        monkeypatch.setattr(reader_mod, "_python_parameters", orig_py_params)
        assert not reshard_calls and not placed and fsdp_state._cached_shards == {"k": "v"}

        # Model-side errors run after reshard_fsdp_modules but before clearing _cached_shards or writing any parameter.
        with expect_error(ValueError, "hf.load supports BF16, F32"):
            hf_format.load(model, d_main, spec={"u32": HfTensors((HfTensor("w", (4, 2)),))})
        with expect_error(dcp.LayoutError, "fused_segments"):
            hf_format.load(model, d_main, spec={"qkv": HfTensors((HfTensor("w", (4, 2)),))})
        with expect_error(RuntimeError, "leading dims"):
            hf_format.load(model, d_main, spec={"bad_rank": HfTensors((HfTensor("w", (4, 2)),))})
        with expect_error(RuntimeError, "does not match expected 2-D"):
            hf_format.load(model, d_main, spec={"w": HfTensors((HfTensor("w_short", (2, 2)),))})
        with expect_error(RuntimeError, "does not match expected 2-D"):
            hf_format.load(model, d_main, spec={"b": HfTensors((HfTensor("b_long", (4,)),))})

        # check_fused_layout failure inside hf.load (declared segments disagree with HF tensor sizes).
        d_fused = tmp_path / "fused"
        d_fused.mkdir()
        save_checkpoint(d_fused, {"p_small": np.zeros((2, 2), np.float32), "p_big": np.zeros((4, 2), np.float32)})
        model_fused, placed_fused, _ = self._setup_fake_load(
            monkeypatch,
            {
                "fused": {
                    "shape": (1, 1, 6, 2),
                    "dtype": "F32",
                    "transform": fused_segments(2, (4, 2), 2),
                    "tp_split": (1, 1, 2, 1),
                    "fused_name": True,
                }
            },
            fsdp_states=[fsdp_state],
        )
        with expect_error(ValueError, "disagree"):
            hf_format.load(
                model_fused,
                d_fused,
                spec={"fused": HfTensors((HfTensor("p_small", (2, 2)), HfTensor("p_big", (4, 2))))},
            )
        assert not placed and not placed_fused and fsdp_state._cached_shards == {"k": "v"}

    def test_numerics_overflow_nonfinite_and_partial_failure_advice(self, tmp_path, monkeypatch, expect_error):
        # F32 -> BF16 overflow (3.4e38 > BF16 max ~3.3895e38).
        d_ovf = tmp_path / "ovf"
        d_ovf.mkdir()
        save_checkpoint(d_ovf, {"w": np.full((4, 2), 3.4e38, dtype=np.float32)})
        model, placed, _ = self._setup_fake_load(monkeypatch, {"w": {"shape": (1, 1, 4, 2), "dtype": "BF16"}})
        with expect_error(dcp.DtypeMismatchError, "overflows to non-finite"):
            hf_format.load(model, d_ovf, spec={"w": HfTensors((HfTensor("w", (4, 2)),))})
        assert not placed

        # NaN rejected.
        d_nan = tmp_path / "nan"
        d_nan.mkdir()
        arr = np.zeros((4, 2), dtype=np.float32)
        arr[0, 0] = np.nan
        save_checkpoint(d_nan, {"w": arr})
        with expect_error(dcp.CheckpointError, "non-finite"):
            hf_format.load(model, d_nan, spec={"w": HfTensors((HfTensor("w", (4, 2)),))})
        assert not placed

        # Mixed F16 + BF16 fused parameter loads cleanly into BF16.
        d_mix = tmp_path / "mix"
        d_mix.mkdir()
        a = np.ones((2, 2), dtype=ml_dtypes.bfloat16)
        b = np.full((2, 2), 2.0, dtype=np.float16)
        save_checkpoint(d_mix, {"a": a, "b": b})
        hf_format.load(model, d_mix, spec={"w": HfTensors((HfTensor("a", (2, 2)), HfTensor("b", (2, 2))))})
        assert np.array_equal(placed["w"].reshape(4, 2)[:2], a)
        assert np.array_equal(placed["w"].reshape(4, 2)[2:], b.astype(ml_dtypes.bfloat16))

        # Mid-write failure wraps with partial-load advice.
        d_part = tmp_path / "part"
        d_part.mkdir()
        save_checkpoint(d_part, {"a": np.ones((4, 2), np.float32), "b": np.ones((4, 2), np.float32)})

        def fail_on_second(name, _shards):
            if name == "p2":
                raise RuntimeError("boom on p2")

        model2, placed2, _ = self._setup_fake_load(
            monkeypatch,
            {"p1": {"dtype": "F32"}, "p2": {"dtype": "F32"}},
            place_hook=fail_on_second,
        )
        with expect_error(dcp.CheckpointError, r"hf\.load failed at p2 after 1 of 2 parameters were loaded.*partly"):
            hf_format.load(
                model2,
                d_part,
                spec={"p1": HfTensors((HfTensor("a", (4, 2)),)), "p2": HfTensors((HfTensor("b", (4, 2)),))},
            )
        assert list(placed2) == ["p1"]

    def test_multirank_phase_and_agree_stop_all_ranks_before_resharding(self, tmp_path, monkeypatch, expect_error):
        save_checkpoint(tmp_path, {"w": np.ones((4, 2), np.float32)})
        phases_seen: list[str] = []

        class FailingPeerGroup:
            size = 2
            rank = 0

            def phase(self, name, fn, note=None):
                phases_seen.append(name)
                result = fn()
                if name == "opening and validating the HF checkpoint":
                    raise dcp.CheckpointError(f"{name} failed on rank(s) [1] of 2: rank 1: FileNotFoundError")
                return result

            def agree(self, name, value, shown=None):
                return [value, value]

        model, placed, reshard_calls = self._setup_fake_load(
            monkeypatch,
            {"w": {"dtype": "F32"}},
            group=FailingPeerGroup(),
        )
        with expect_error(dcp.CheckpointError, r"failed on rank\(s\) \[1\] of 2"):
            hf_format.load(model, tmp_path, spec={"w": HfTensors((HfTensor("w", (4, 2)),))})
        assert phases_seen == ["checking HF load arguments", "opening and validating the HF checkpoint"]
        assert not reshard_calls and not placed

        # Ranks disagreeing on checkpoint manifest / layout / options fail in group.agree before resharding,
        # and the agreement hash actually changes when layout or aliases differ.
        seen_hashes: list[int] = []

        class RecordingGroup:
            size = 2
            rank = 0

            def phase(self, name, fn, note=None):
                return fn()

            def agree(self, name, value, shown=None):
                seen_hashes.append(value)
                raise dcp.CheckpointError(f"the ranks disagree on {name}")

        d_agree = tmp_path / "agree"
        d_agree.mkdir()
        save_checkpoint(d_agree, {"a": np.ones((4, 2), np.float32), "b": np.full((4, 2), 2.0, np.float32)})
        model2, placed2, reshard_calls2 = self._setup_fake_load(
            monkeypatch,
            {"p1": {"dtype": "F32"}, "p2": {"dtype": "F32"}},
            group=RecordingGroup(),
        )
        spec_a = {"p1": HfTensors((HfTensor("a", (4, 2)),))}
        spec_ab = {"p1": HfTensors((HfTensor("a", (4, 2)),)), "p2": HfTensors((HfTensor("b", (4, 2)),))}
        with expect_error(dcp.CheckpointError, "the ranks disagree on the HF checkpoint and load options"):
            hf_format.load(model2, d_agree, spec=spec_a)
        with expect_error(dcp.CheckpointError, "the ranks disagree on the HF checkpoint and load options"):
            hf_format.load(model2, d_agree, spec=spec_ab)
        with expect_error(dcp.CheckpointError, "the ranks disagree on the HF checkpoint and load options"):
            hf_format.load(model2, d_agree, spec=spec_a, aliases={"x": "a"})
        assert len(seen_hashes) == 3 and len(set(seen_hashes)) == 3
        assert not reshard_calls2 and not placed2


class TestCheckFusedLayout:
    """Device-free: dcp's row order for a fused parameter must be the one the HF tensors an export cuts it into imply,
    or the export would cut q, k and v in the wrong places while the row total still adds up."""

    QKV = HfTensors((HfTensor("q", (128, 32)), HfTensor("k", (64, 32)), HfTensor("v", (64, 32))))
    TP2_ROWS = (1, 1, 2, 1)  # the tp_split of a column-parallel weight over two shards

    def test_the_declared_segments_pass(self):
        check_fused_layout("qkv", self.QKV, fused_segments(2, (128, 64, 64), 2), self.TP2_ROWS)

    def test_a_weight_not_split_over_tp_has_nothing_to_reorder(self):
        check_fused_layout("qkv", self.QKV, Identity(), (1, 1, 1, 1))

    def test_segments_that_disagree_with_the_hf_tensors_are_refused(self, expect_error):
        # The same 256 rows declared as [k; q; v]: the total agrees, the blocks do not.
        with expect_error(ValueError, "disagree"):
            check_fused_layout("qkv", self.QKV, fused_segments(2, (64, 128, 64), 2), self.TP2_ROWS)

    def test_a_fused_weight_split_over_tp_without_a_declaration_is_refused(self, expect_error):
        with expect_error(ValueError, "disagree"):
            check_fused_layout("qkv", self.QKV, Identity(), self.TP2_ROWS)

    def test_hf_tensors_that_do_not_split_over_the_shards_are_refused(self, expect_error):
        with expect_error(ValueError, "cannot split over 3 TP shards"):
            check_fused_layout("qkv", self.QKV, Identity(), (1, 1, 3, 1))

    def test_1d_tensors_are_checked_along_the_one_row(self, expect_error):
        kv_bias = HfTensors((HfTensor("k", (64,)), HfTensor("v", (64,))))
        check_fused_layout("kv_bias", kv_bias, fused_segments(3, (64, 64), 2), (1, 1, 1, 2))
        with expect_error(ValueError, "disagree"):
            check_fused_layout("kv_bias", kv_bias, Identity(), (1, 1, 1, 2))

    def test_a_parameter_of_one_tensor_is_not_checked(self):
        check_fused_layout("o", HfTensors((HfTensor("o", (32, 32)),)), Identity(), self.TP2_ROWS)

    @pytest.mark.parametrize("tp_split", [(), (2,)], ids=["0d", "1d"])
    def test_rejects_tp_split_with_too_few_dims(self, expect_error, tp_split):
        with expect_error(ValueError, "at least 2-D tp_split"):
            check_fused_layout("qkv", self.QKV, Identity(), tp_split)


class TestHfLayout:
    """Device-free: the layout is built from the config, as for a checkpoint with no model."""

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_names_every_tensor_of_the_checkpoint_once(self, tying):
        hf = hf_tensors(tied=tying == WeightTyingType.Enabled)
        layout = hf_layout(coverage_config(weight_tying=tying), param_names(_PER_LAYER_FUSED))
        tensors = [tensor for held in layout.values() for tensor in held.tensors]
        assert sorted(tensor.name for tensor in tensors) == sorted(hf)
        assert {tensor.name: tensor.shape for tensor in tensors} == {name: value.shape for name, value in hf.items()}

    def test_holds_the_vocab_without_its_padding(self):
        vocab = VOCAB - 8
        layout = hf_layout(coverage_config(vocab_size=vocab), param_names(_PER_LAYER_FUSED))
        for param in ("Llama/tok_emb/weight", "Llama/fc/weight"):
            (tensor,) = layout[param].tensors
            assert tensor.shape == (vocab, MODEL_HIDDEN), param

    def test_only_qkv_reorders_its_rows(self):
        layout = hf_layout(coverage_config())
        reordered = {param for param, held in layout.items() if held.from_hf is not None}
        assert reordered == {f"Llama/blocks/{i}/attention/qkv_linear/weight" for i in range(N_LAYERS)}
        assert all((held.from_hf is None) == (held.to_hf is None) for held in layout.values())

    @pytest.mark.parametrize("tied", _TIED_NAMES)
    def test_a_tied_embedding_goes_by_the_models_name(self, tied):
        names = (param_names(_PER_LAYER_FUSED) - set(_TIED_NAMES)) | {tied}
        layout = hf_layout(coverage_config(weight_tying=WeightTyingType.Enabled), names)
        assert set(_TIED_NAMES) & set(layout) == {tied}
        (tensor,) = layout[tied].tensors
        assert tensor.name == "model.embed_tokens.weight"

    def test_rejects_str_parameter_names(self, expect_error):
        with expect_error(TypeError, "iterable of parameter names"):
            hf_layout(coverage_config(weight_tying=WeightTyingType.Enabled), "Llama/tok_emb/weight")


class TestWrite:
    """Device-free: validation, error paths, and per-file replacement rolled back on error in ``hf.write``."""

    LAYOUT = {
        "a": HfTensors((HfTensor("a.weight", (4, 2)),)),
        "b": HfTensors((HfTensor("b.weight", (4, 2)),)),
    }

    def test_rejects_unmapped_duplicate_and_missing_parameters(self, tmp_path, expect_error):
        w = np.zeros((4, 2), np.float32)
        with expect_error(NotImplementedError, "extra"):
            hf_format.write([("extra", w)], self.LAYOUT, tmp_path / "u", dtype=np.float32)
        assert not (tmp_path / "u").exists()

        with expect_error(RuntimeError, "given twice"):
            hf_format.write([("a", w), ("a", w)], self.LAYOUT, tmp_path / "d", dtype=np.float32)
        assert not (tmp_path / "d").exists()

        with expect_error(RuntimeError, "no values were given"):
            hf_format.write([("a", w)], self.LAYOUT, tmp_path / "m", dtype=np.float32)
        assert not (tmp_path / "m").exists()

    def test_rejects_duplicate_hf_tensor_names_and_bad_dtype(self, tmp_path, expect_error):
        dup = {
            "a": HfTensors((HfTensor("same.weight", (4, 2)),)),
            "b": HfTensors((HfTensor("same.weight", (4, 2)),)),
        }
        with expect_error(ValueError, "duplicate HF tensor name"):
            hf_format.write([], dup, tmp_path / "dup", dtype=np.float32)
        with expect_error(ValueError, "float64"):
            hf_format.write([], self.LAYOUT, tmp_path / "f64", dtype=np.float64)
        with expect_error(ValueError, "explicit dtype"):
            hf_format.write([], self.LAYOUT, tmp_path / "none_dtype", dtype=None)
        with expect_error(ValueError, "at least one parameter"):
            hf_format.write([], {}, tmp_path / "empty", dtype=np.float32)
        file_out = tmp_path / "not_a_dir"
        file_out.write_bytes(b"file")
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.LAYOUT, file_out, dtype=np.float32)
        dangling = tmp_path / "dangling_link"
        dangling.symlink_to(tmp_path / "nonexistent_target")
        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write([], self.LAYOUT, dangling, dtype=np.float32)

    def test_rejects_directory_collision_up_front_and_handles_out_of_order_shards(
        self, tmp_path, monkeypatch, expect_error
    ):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        # Directory with same name as target file must fail before reading any parameter.
        collide_dir = tmp_path / "collide"
        (collide_dir / "model.safetensors").mkdir(parents=True)
        (collide_dir / "model.safetensors" / "sentinel").write_bytes(b"keep")
        consumed = False

        def unread_stream():
            nonlocal consumed
            consumed = True
            yield "a", a
            yield "b", b

        with expect_error(IsADirectoryError, "cannot replace directory"):
            hf_format.write(unread_stream(), self.LAYOUT, collide_dir, dtype=np.float32)
        assert not consumed
        assert (collide_dir / "model.safetensors" / "sentinel").read_bytes() == b"keep"

        # Reverse parameter order flushes shard 2 immediately when it completes, before "a" is yielded.
        import safetensors.numpy as st_np

        saved: list[str] = []
        real_save_file = st_np.save_file

        def spy_save_file(tensors, filename, metadata=None):
            saved.append(Path(filename).name)
            return real_save_file(tensors, filename, metadata=metadata)

        monkeypatch.setattr(st_np, "save_file", spy_save_file)

        def reverse_stream():
            yield "b", b
            assert saved == ["model-00002-of-00002.safetensors"], f"expected eager flush of shard 2, got {saved}"
            yield "a", a

        out = tmp_path / "reverse"
        hf_format.write(reverse_stream(), self.LAYOUT, out, dtype=np.float32, max_shard_size=40)
        assert saved == ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"]
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})

    def test_f32_to_bf16_rounds_nearest_even_and_failed_nested_out_dir_cleans_parents(self, tmp_path, expect_error):
        # Half-ULP tie-to-even values: 0x3f808000 -> 0x3f80 (even), 0x3f818000 -> 0x3f82 (even), 0x3f808001 -> 0x3f81.
        bits = np.array([0x3F808000, 0x3F818000, 0x3F808001, 0x3F800000], dtype=np.uint32)
        f32 = bits.view(np.float32).reshape(2, 2)
        layout = {"a": HfTensors((HfTensor("a.weight", (2, 2)),))}
        out = tmp_path / "bf16"
        hf_format.write([("a", f32)], layout, out, dtype=ml_dtypes.bfloat16)
        reloaded = read_safetensors_dir(out)["a.weight"]
        assert reloaded.dtype == ml_dtypes.bfloat16
        np.testing.assert_array_equal(
            reloaded.view(np.uint16).reshape(-1),
            np.array([0x3F80, 0x3F82, 0x3F81, 0x3F80], dtype=np.uint16),
        )

        nested = tmp_path / "missing_a" / "missing_b" / "out"
        with expect_error(RuntimeError, "no values were given"):
            hf_format.write([], self.LAYOUT, nested, dtype=np.float32)
        assert not (tmp_path / "missing_a").exists()

    def test_export_requires_model_hf_spec_or_layout_when_spec_omitted(self, tmp_path, expect_error):
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.export(object(), tmp_path / "out")
        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.export(object(), tmp_path / "out", spec="not-a-mapping")
        assert not (tmp_path / "out").exists()

    def test_failed_install_on_new_nested_out_dir_cleans_up_out_and_parents(self, tmp_path, monkeypatch, expect_error):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        nested = tmp_path / "fresh_a" / "fresh_b" / "out"
        real_replace = os.replace
        calls = 0

        def fail_second_replace(src, dst):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated install failure")
            return real_replace(src, dst)

        monkeypatch.setattr("ttml.distributed_checkpointing.formats.hf._writer.os.replace", fail_second_replace)
        with expect_error(OSError, "simulated install failure"):
            hf_format.write([("a", a), ("b", b)], self.LAYOUT, nested, dtype=np.float32, max_shard_size=40)
        assert not (tmp_path / "fresh_a").exists()

    def test_validates_hf_source_dir_and_preserves_prior_export_on_error(self, tmp_path, expect_error):
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text("{}")
        earlier = src / "model.safetensors"
        earlier.write_bytes(b"keep me")

        with expect_error(FileNotFoundError, "hf_source_dir"):
            hf_format.write([], self.LAYOUT, tmp_path / "out", dtype=np.float32, hf_source_dir=tmp_path / "missing")
        with expect_error(ValueError, "different directories"):
            hf_format.write([], self.LAYOUT, src, dtype=np.float32, hf_source_dir=src)
        assert earlier.read_bytes() == b"keep me"

        # Mid-stream failure leaves an existing export untouched.
        out = tmp_path / "existing"
        out.mkdir()
        prev = out / "model.safetensors"
        prev.write_bytes(b"prior export")

        def failing_stream():
            yield "a", np.zeros((4, 2), np.float32)
            raise RuntimeError("boom")

        with expect_error(RuntimeError, "boom"):
            hf_format.write(failing_stream(), self.LAYOUT, out, dtype=np.float32)
        assert sorted(p.name for p in out.iterdir()) == ["model.safetensors"]
        assert prev.read_bytes() == b"prior export"

    def test_sharded_then_single_file_removes_stale_shards_and_index(self, tmp_path):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        out = tmp_path / "out"
        hf_format.write([("a", a), ("b", b)], self.LAYOUT, out, dtype=np.float32, max_shard_size=40)
        assert (out / "model.safetensors.index.json").is_file()
        assert len(list(out.glob("model-*-of-*.safetensors"))) == 2

        hf_format.write([("a", a), ("b", b)], self.LAYOUT, out, dtype=np.float32)
        assert sorted(p.name for p in out.iterdir()) == ["model.safetensors"]
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})

    def test_failed_second_replacement_rolls_back_to_previous_export(self, tmp_path, monkeypatch, expect_error):
        old_a = np.arange(8, dtype=np.float32).reshape(4, 2)
        old_b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        new_a = old_a + 100.0
        new_b = old_b + 100.0

        # 1. Sharded -> sharded: failing on the second staged replacement restores every prior shard.
        out = tmp_path / "sharded"
        hf_format.write([("a", old_a), ("b", old_b)], self.LAYOUT, out, dtype=np.float32, max_shard_size=40)
        before_files = sorted(p.name for p in out.iterdir())
        real_replace = os.replace
        installs = 0

        def fail_second_install(src, dst):
            nonlocal installs
            if Path(dst).parent == out and Path(src).parent.name.startswith(".hf_export_"):
                installs += 1
                if installs == 2:
                    raise OSError("injected replace failure")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_second_install)
        with expect_error(OSError, "injected replace failure"):
            hf_format.write([("a", new_a), ("b", new_b)], self.LAYOUT, out, dtype=np.float32, max_shard_size=40)
        assert sorted(p.name for p in out.iterdir()) == before_files
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": old_a, "b.weight": old_b})

        # 2. Single-file -> sharded: failing on the second staged replacement removes new shards and keeps the prior file.
        monkeypatch.setattr(os, "replace", real_replace)
        single_out = tmp_path / "single"
        hf_format.write([("a", old_a), ("b", old_b)], self.LAYOUT, single_out, dtype=np.float32)
        installs = 0

        def fail_second_single(src, dst):
            nonlocal installs
            if Path(dst).parent == single_out and Path(src).parent.name.startswith(".hf_export_"):
                installs += 1
                if installs == 2:
                    raise OSError("injected replace failure")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_second_single)
        with expect_error(OSError, "injected replace failure"):
            hf_format.write([("a", new_a), ("b", new_b)], self.LAYOUT, single_out, dtype=np.float32, max_shard_size=40)
        assert sorted(p.name for p in single_out.iterdir()) == ["model.safetensors"]
        assert_same_tensors(read_safetensors_dir(single_out), {"a.weight": old_a, "b.weight": old_b})

    def test_syncs_config_json_dtype_and_llama_fields_and_removes_stale_config_files(self, tmp_path):
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "config.json").write_text(
            json.dumps(
                {
                    "torch_dtype": "bfloat16",
                    "dtype": "bfloat16",
                    "tie_word_embeddings": False,
                    "vocab_size": 256,
                    "hidden_size": MODEL_HIDDEN * 2,
                    "num_hidden_layers": 4,
                    "num_attention_heads": N_HEADS * 2,
                    "num_key_value_heads": N_KV_HEADS * 2,
                    "intermediate_size": INTERMEDIATE * 2,
                    "head_dim": MODEL_HEAD_DIM * 2,
                    "rope_parameters": {"rope_theta": 10000.0},
                }
            ),
            encoding="utf-8",
        )
        # Read-only 0444 source config.json (as in shared read-only HF caches) must still sync cleanly.
        (src1 / "config.json").chmod(0o444)
        (src1 / "chat_template.jinja").write_text("old template", encoding="utf-8")
        (src1 / "generation_config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")

        a = np.zeros((4, 2), np.float32)
        b = np.zeros((4, 2), np.float32)
        out = tmp_path / "out"
        cfg = coverage_config(weight_tying=WeightTyingType.Enabled)
        spec = cfg.hf_spec()
        assert {k: v.tensors for k, v in spec.layout.items()} == {k: v.tensors for k, v in hf_spec(cfg).layout.items()}
        assert callable(spec.patch_hf_config)
        assert dcp.formats.hf is hf_format

        def patch_with_nested_mutation(hf_cfg):
            cfg.patch_hf_config(hf_cfg)
            hf_cfg["rope_parameters"]["rope_theta"] = 500000.0

        hf_format.write(
            [("a", a), ("b", b)],
            self.LAYOUT,
            out,
            dtype=np.float32,
            hf_source_dir=src1,
            patch_hf_config=patch_with_nested_mutation,
        )
        synced = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert synced["torch_dtype"] == "float32"
        assert synced["dtype"] == "float32"
        assert synced["tie_word_embeddings"] is True
        assert synced["vocab_size"] == cfg.vocab_size
        assert synced["hidden_size"] == cfg.hidden_size
        assert synced["num_hidden_layers"] == cfg.num_hidden_layers
        assert synced["num_attention_heads"] == cfg.num_attention_heads
        assert synced["num_key_value_heads"] == cfg.num_key_value_heads
        assert synced["intermediate_size"] == cfg.intermediate_size
        assert synced["head_dim"] == MODEL_HEAD_DIM
        assert synced["rope_parameters"]["rope_theta"] == 500000.0
        assert (out / "chat_template.jinja").is_file()
        assert (out / "generation_config.json").is_file()

        # Untying flips tie_word_embeddings from True -> False, and re-exporting without optional files drops them.
        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "config.json").write_text(
            json.dumps({"torch_dtype": "float32", "tie_word_embeddings": True}), encoding="utf-8"
        )
        untied_cfg = coverage_config(weight_tying=WeightTyingType.Disabled)
        hf_format.write(
            [("a", a), ("b", b)],
            self.LAYOUT,
            out,
            dtype=np.float32,
            hf_source_dir=src2,
            patch_hf_config=untied_cfg.patch_hf_config,
        )
        assert json.loads((out / "config.json").read_text(encoding="utf-8"))["tie_word_embeddings"] is False
        assert not (out / "chat_template.jinja").exists()
        assert not (out / "generation_config.json").exists()

    def test_refuses_narrowing_cast_overflow_to_non_finite(self, tmp_path, expect_error):
        layout = {"a": HfTensors((HfTensor("a.weight", (2, 2)),))}
        be_bf16 = np.array([[1e5, -7e4], [1.0, 2.0]], dtype=ml_dtypes.bfloat16).astype(
            np.dtype(ml_dtypes.bfloat16).newbyteorder(">")
        )
        cases = [
            np.array([[1e5, -7e4], [1.0, 2.0]], dtype=ml_dtypes.bfloat16),
            np.array([[1e5, np.nan], [1.0, 2.0]], dtype=np.float32),
            np.array([[1e5, -np.inf], [1.0, 2.0]], dtype=np.float32),
            np.array([[100000, 0], [1, 2]], dtype=np.int32),
            np.array([[100000, 0], [1, 2]], dtype=np.uint32),
            be_bf16,
        ]
        for idx, arr in enumerate(cases):
            out = tmp_path / f"f16_ovf_{idx}"
            with expect_error(ValueError, "a.weight.*overflows to non-finite"):
                hf_format.write([("a", arr)], layout, out, dtype=np.float16)
            assert not out.exists()

        # Non-real dtypes are refused rather than silently dropping imaginary parts or overflowing.
        for idx, bad in enumerate(
            [
                np.array([[1e5 + 2j, 0.0], [1.0, 2.0]], dtype=np.complex64),
                np.array([[1e5, 0.0], [1.0, 2.0]], dtype=object),
                np.array([[10**6, 0], [1, 2]], dtype="timedelta64[s]"),
            ]
        ):
            out = tmp_path / f"non_real_{idx}"
            with expect_error(ValueError, "cannot export"):
                hf_format.write([("a", bad)], layout, out, dtype=np.float16)
            assert not out.exists()

    def test_sync_config_json_validates_types_and_dotdot_out_dir_does_not_leak(self, tmp_path, expect_error):
        a = np.zeros((4, 2), np.float32)
        b = np.zeros((4, 2), np.float32)
        bad_json_src = tmp_path / "bad_json_src"
        bad_json_src.mkdir()
        (bad_json_src / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
        with expect_error(ValueError, "JSON object"):
            hf_format.write(
                [("a", a), ("b", b)], self.LAYOUT, tmp_path / "o_bad_json", dtype=np.float32, hf_source_dir=bad_json_src
            )

        good_src = tmp_path / "good_src"
        good_src.mkdir()
        (good_src / "config.json").write_text('{"torch_dtype": "float32"}', encoding="utf-8")
        with expect_error(TypeError, "patch_hf_config must return a mapping or None"):
            hf_format.write(
                [("a", a), ("b", b)],
                self.LAYOUT,
                tmp_path / "o_bad_ret",
                dtype=np.float32,
                hf_source_dir=good_src,
                patch_hf_config=lambda cfg: True,
            )

        # A ".." segment whose parent does not exist must not be created or leaked, and the returned path is readable.
        dotdot_out = tmp_path / "ghost_sub" / ".." / "dotdot_target"
        ret = hf_format.write([("a", a), ("b", b)], self.LAYOUT, dotdot_out, dtype=np.float32)
        assert not (tmp_path / "ghost_sub").exists()
        assert (ret / "model.safetensors").is_file()
        assert (tmp_path / "dotdot_target" / "model.safetensors").is_file()

        # Non-directory and dangling-symlink targets reached via a nonexistent ".." parent fail up front.
        existing_file = tmp_path / "existing_file"
        existing_file.write_bytes(b"file")
        consumed = False

        def unread():
            nonlocal consumed
            consumed = True
            yield "a", a

        with expect_error(NotADirectoryError, "not a directory"):
            hf_format.write(unread(), self.LAYOUT, tmp_path / "ghost" / ".." / "existing_file", dtype=np.float32)
        assert not consumed

        dangling_target = tmp_path / "missing_dangling_target"
        dangling_link = tmp_path / "dangling_dotdot"
        dangling_link.symlink_to(dangling_target)
        for bad_out in (
            tmp_path / "ghost" / ".." / "dangling_dotdot",
            dangling_link / "child",
            dangling_link / "sub" / "..",
            existing_file / "..",
        ):
            with expect_error(NotADirectoryError, "not a directory"):
                hf_format.write(unread(), self.LAYOUT, bad_out, dtype=np.float32)
        assert not consumed and not dangling_target.exists()

        # Transformers v5 "dtype"-only config updates "dtype" without inserting "torch_dtype"; dtype-less adds it.
        v5_src = tmp_path / "v5_src"
        v5_src.mkdir()
        (v5_src / "config.json").write_text(json.dumps({"dtype": "bfloat16"}), encoding="utf-8")
        v5_out = hf_format.write(
            [("a", a), ("b", b)], self.LAYOUT, tmp_path / "v5_out", dtype=np.float32, hf_source_dir=v5_src
        )
        v5_cfg = json.loads((v5_out / "config.json").read_text(encoding="utf-8"))
        assert v5_cfg == {"dtype": "float32"}

        nodtype_src = tmp_path / "nodtype_src"
        nodtype_src.mkdir()
        (nodtype_src / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        nodtype_out = hf_format.write(
            [("a", a), ("b", b)],
            self.LAYOUT,
            tmp_path / "nodtype_out",
            dtype=ml_dtypes.bfloat16,
            hf_source_dir=nodtype_src,
        )
        assert json.loads((nodtype_out / "config.json").read_text(encoding="utf-8")) == {
            "model_type": "llama",
            "torch_dtype": "bfloat16",
        }

    def test_write_rejects_non_callable_patch_hf_config_before_reading_parameters(self, tmp_path, expect_error):
        consumed = False

        def unread():
            nonlocal consumed
            consumed = True
            yield "a", np.zeros((4, 2), np.float32)

        with expect_error(TypeError, "patch_hf_config must be callable or None"):
            hf_format.write(unread(), self.LAYOUT, tmp_path / "bad_patch", dtype=np.float32, patch_hf_config={})
        assert not consumed

    def test_preserves_backup_when_rollback_restore_fails(self, tmp_path, monkeypatch, expect_error):
        old_a = np.arange(8, dtype=np.float32).reshape(4, 2)
        old_b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        new_a = old_a + 10.0
        new_b = old_b + 10.0
        out = tmp_path / "out"
        hf_format.write([("a", old_a), ("b", old_b)], self.LAYOUT, out, dtype=np.float32, max_shard_size=40)

        real_replace = os.replace
        installs = 0

        def fail_install_then_restore(src, dst):
            nonlocal installs
            if Path(dst).parent == out and Path(src).parent.name.startswith(".hf_export_"):
                installs += 1
                if installs == 2:
                    raise OSError("install failed")
            if Path(src).parent.name == ".backup":
                raise OSError("restore failed")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_install_then_restore)
        with expect_error(RuntimeError, r"prior files are preserved in .*\.backup") as exc_info:
            hf_format.write([("a", new_a), ("b", new_b)], self.LAYOUT, out, dtype=np.float32, max_shard_size=40)
        # Staging dir was kept beside out_dir (not inside it) with the backed-up file intact.
        kept = list(tmp_path.glob(f".hf_export_{out.name}_*"))
        assert len(kept) == 1
        assert (kept[0] / ".backup").is_dir()
        assert str(kept[0] / ".backup") in str(exc_info.value)

    def test_nfs_post_commit_cleanup_error_warns_instead_of_failing(self, tmp_path, monkeypatch):
        a = np.arange(8, dtype=np.float32).reshape(4, 2)
        b = np.arange(8, 16, dtype=np.float32).reshape(4, 2)
        out = tmp_path / "out"

        def fail_rmtree(path, *args, **kwargs):
            raise OSError(39, "Directory not empty", str(path))

        monkeypatch.setattr("ttml.distributed_checkpointing.formats.hf._writer.shutil.rmtree", fail_rmtree)
        with pytest.warns(RuntimeWarning, match="could not remove staging directory"):
            hf_format.write([("a", a), ("b", b)], self.LAYOUT, out, dtype=np.float32)
        assert_same_tensors(read_safetensors_dir(out), {"a.weight": a, "b.weight": b})
        # Staging happened in a sibling directory, never inside out_dir itself.
        assert not list(out.glob(".hf_export_*"))

    def test_mountpoint_out_dir_falls_back_to_staging_inside_out_dir(self, tmp_path, monkeypatch):
        from ttml.distributed_checkpointing.formats.hf._writer import _choose_staging_parent

        out = tmp_path / "mnt_out"
        out.mkdir()
        real_stat = os.stat

        class FakeStat:
            def __init__(self, dev):
                self.st_dev = dev

        monkeypatch.setattr(
            "ttml.distributed_checkpointing.formats.hf._writer.os.stat",
            lambda p: FakeStat(1) if Path(p) == out.resolve() else FakeStat(2),
        )
        assert _choose_staging_parent(out.resolve()) == out.resolve()
        monkeypatch.setattr("ttml.distributed_checkpointing.formats.hf._writer.os.stat", real_stat)
        assert _choose_staging_parent(out.resolve()) == out.resolve().parent

    def test_multi_rank_guard_refuses_non_zero_and_allows_rank_zero(self, tmp_path, monkeypatch, expect_error):
        monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
        monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 4)
        monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
        with expect_error(RuntimeError, "rank 0 only"):
            hf_format.export(object(), tmp_path / "o1")
        with expect_error(RuntimeError, "rank 0 only"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", self.LAYOUT, tmp_path / "o2")

        monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
        # Rank 0 passes the multi-rank guard and reaches normal argument validation.
        with expect_error(TypeError, "does not define hf_spec"):
            hf_format.export(object(), tmp_path / "o3")

    def test_order_layout_puts_layers_in_numeric_order_between_embed_and_head(self):
        llama_layout = {
            "p_head": HfTensors((HfTensor("lm_head.weight", (4, 2)),)),
            "p_l10": HfTensors((HfTensor("model.layers.10.mlp.down_proj.weight", (4, 2)),)),
            "p_norm": HfTensors((HfTensor("model.norm.weight", (2,)),)),
            "p_l2": HfTensors((HfTensor("model.layers.2.mlp.down_proj.weight", (4, 2)),)),
            "p_emb": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),)),
        }
        assert list(_order_layout(llama_layout)) == ["p_emb", "p_l2", "p_l10", "p_norm", "p_head"]

        # GPT-2 naming (wte/wpe/h.N/ln_f/lm_head) and substring non-match ("newtest" contains "wte").
        gpt2_layout = {
            "p_head": HfTensors((HfTensor("lm_head.weight", (4, 2)),)),
            "p_h10": HfTensors((HfTensor("transformer.h.10.attn.c_attn.weight", (4, 2)),)),
            "p_lnf": HfTensors((HfTensor("transformer.ln_f.weight", (2,)),)),
            "p_h2": HfTensors((HfTensor("transformer.h.2.attn.c_attn.weight", (4, 2)),)),
            "p_sub": HfTensors((HfTensor("transformer.h.0.mlp.newtest.weight", (4, 2)),)),
            "p_wpe": HfTensors((HfTensor("transformer.wpe.weight", (4, 2)),)),
            "p_wte": HfTensors((HfTensor("transformer.wte.weight", (4, 2)),)),
        }
        assert list(_order_layout(gpt2_layout)) == ["p_wpe", "p_wte", "p_sub", "p_h2", "p_h10", "p_lnf", "p_head"]

        # Plain mapping spec inherits fallback_patch_owner.config.patch_hf_config; explicit HfSpec(None) suppresses it.
        from ttml.distributed_checkpointing.formats.hf._spec import resolve_spec

        cfg = coverage_config()
        model_stub = SimpleNamespace(config=cfg)
        inherited = resolve_spec(self.LAYOUT, ("a", "b"), fallback_patch_owner=model_stub)
        assert inherited.patch_hf_config == cfg.patch_hf_config
        suppressed = resolve_spec(
            HfSpec(layout=self.LAYOUT, patch_hf_config=None), ("a", "b"), fallback_patch_owner=model_stub
        )
        assert suppressed.patch_hf_config is None

    def test_yield_aliases_releases_array_reference_before_next_yield(self):
        import weakref
        from ttml.distributed_checkpointing._canonical import _yield_aliases

        arr = np.zeros((4, 2), dtype=np.float32)
        ref = weakref.ref(arr)
        gen = _yield_aliases(["only"], arr)
        del arr
        name, yielded = next(gen)
        assert name == "only"
        del yielded
        # Generator is still suspended right after yielding, yet holds no reference to the array.
        assert ref() is None


class TestExportFromCheckpointValidation:
    """Device-free: ``hf.export_from_checkpoint`` validates keys, shapes, and dtypes before touching out_dir."""

    @staticmethod
    def _write_fake_index(ckpt_dir, entries: dict) -> None:
        from ttml.distributed_checkpointing._index import Index

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        index = Index(checkpoint_id="test", world={}, files=[], entries=entries, scalars={})
        (ckpt_dir / "index.json").write_text(json.dumps(index.to_json()))

    @staticmethod
    def _entry(key: str, shape: tuple[int, ...], dtype: str = "BF16", role: str = "param"):
        from ttml.distributed_checkpointing._index import Entry
        from ttml.distributed_checkpointing._topology import Label, Placement

        label = Label.normalized([Placement.replicate()], [1], [(0,)], rank=len(shape))
        return Entry(
            key=key,
            role=role,
            dtype=dtype,
            layout="TILE",
            global_shape=shape,
            canonical_shape=shape,
            transform=Identity(),
            label=label,
            tp_split=(1,) * len(shape),
            chunks=[],
            live_keys=(key,),
        )

    def test_refuses_unmapped_missing_shape_mismatch_and_unsupported_dtype(self, tmp_path, expect_error):
        layout = {"a": HfTensors((HfTensor("a.weight", (4, 2)),))}

        ckpt_unmapped = tmp_path / "unmapped"
        self._write_fake_index(
            ckpt_unmapped,
            {"model/a": self._entry("model/a", (1, 1, 4, 2)), "model/b": self._entry("model/b", (1, 1, 4, 2))},
        )
        with expect_error(NotImplementedError, "would drop them:\n  b"):
            hf_format.export_from_checkpoint(ckpt_unmapped, layout, tmp_path / "o1")
        assert not (tmp_path / "o1").exists()

        ckpt_missing = tmp_path / "missing"
        self._write_fake_index(ckpt_missing, {})
        with expect_error(RuntimeError, "has no parameters"):
            hf_format.export_from_checkpoint(ckpt_missing, layout, tmp_path / "o2")
        assert not (tmp_path / "o2").exists()

        ckpt_shape = tmp_path / "shape"
        self._write_fake_index(ckpt_shape, {"model/a": self._entry("model/a", (1, 1, 4, 3))})
        with expect_error(RuntimeError, "canonical shape"):
            hf_format.export_from_checkpoint(ckpt_shape, layout, tmp_path / "o3")
        assert not (tmp_path / "o3").exists()

        ckpt_dtype = tmp_path / "dtype"
        self._write_fake_index(ckpt_dtype, {"model/a": self._entry("model/a", (1, 1, 4, 2), dtype="I32")})
        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt_dtype, layout, tmp_path / "o4")
        assert not (tmp_path / "o4").exists()

    def test_callable_layout_receives_only_model_param_names(self, tmp_path, expect_error):
        ckpt = tmp_path / "mixed_roles"
        self._write_fake_index(
            ckpt,
            {
                "model/a": self._entry("model/a", (1, 1, 4, 2), dtype="I32", role="param"),
                "model/buf": self._entry("model/buf", (1, 1, 4, 2), role="buffer"),
                "optimizer/m/a": self._entry("optimizer/m/a", (1, 1, 4, 2), role="optimizer_state"),
            },
        )
        seen: list[str] = []

        def build_layout(names):
            seen.extend(sorted(names))
            return {"a": HfTensors((HfTensor("a.weight", (4, 2)),))}

        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt, build_layout, tmp_path / "out")
        assert seen == ["a"]

        # A callable object with .hf_spec (or .hf_layout) dispatches to it, not __call__.
        seen.clear()

        class CallableModelWithSpec:
            def __call__(self, *args, **kwargs):
                raise AssertionError("should dispatch to hf_spec, not __call__")

            def hf_spec(self, names):
                seen.extend(sorted(names))
                return HfSpec(layout={"a": HfTensors((HfTensor("a.weight", (4, 2)),))})

        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt, CallableModelWithSpec(), tmp_path / "out")
        assert seen == ["a"]

        seen.clear()

        class CallableModelWithLayout:
            def __call__(self, *args, **kwargs):
                raise AssertionError("should dispatch to hf_layout, not __call__")

            def hf_layout(self, names):
                seen.extend(sorted(names))
                return {"a": HfTensors((HfTensor("a.weight", (4, 2)),))}

        with expect_error(ValueError, "saved as I32"):
            hf_format.export_from_checkpoint(ckpt, CallableModelWithLayout(), tmp_path / "out")
        assert seen == ["a"]

        with expect_error(TypeError, "spec must be an HfSpec"):
            hf_format.export_from_checkpoint(ckpt, "not-a-layout", tmp_path / "out")
        with expect_error(TypeError, "spec must resolve to"):
            hf_format.export_from_checkpoint(ckpt, lambda names: ["a"], tmp_path / "out")

    def test_tied_alias_layout_and_duplicate_tied_keys_in_export_from_checkpoint(
        self, tmp_path, monkeypatch, expect_error
    ):
        from ttml.distributed_checkpointing._index import Entry
        from ttml.distributed_checkpointing._topology import Label, Placement

        label = Label.normalized([Placement.replicate()], [1], [(0,)], rank=4)
        tied_entry = Entry(
            key="model/Llama/tok_emb/weight",
            role="param",
            dtype="F32",
            layout="TILE",
            global_shape=(1, 1, 4, 2),
            canonical_shape=(1, 1, 4, 2),
            transform=Identity(),
            label=label,
            tp_split=(1, 1, 1, 1),
            chunks=[],
            live_keys=("model/Llama/tok_emb/weight", "model/Llama/fc/weight"),
        )
        ckpt = tmp_path / "tied_ckpt"
        self._write_fake_index(ckpt, {"model/Llama/tok_emb/weight": tied_entry})

        # Duplicate tied keys in layout are rejected.
        dup_layout = {
            "Llama/tok_emb/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),)),
            "Llama/fc/weight": HfTensors((HfTensor("lm_head.weight", (4, 2)),)),
        }
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.export_from_checkpoint(ckpt, dup_layout, tmp_path / "dup_out")

        # Pre-built HfSpec using the alias name ("Llama/fc/weight") succeeds and passes ordered names.
        expected_arr = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)
        seen_calls: list[tuple[str | None, list[str]]] = []

        def fake_iter_canonical(path, index, *, role=None, names=None):
            seen_calls.append((role, list(names)))
            yield "Llama/fc/weight", expected_arr

        monkeypatch.setattr(
            "ttml.distributed_checkpointing.formats.hf._writer._iter_canonical_from_index", fake_iter_canonical
        )
        alias_spec = HfSpec(layout={"Llama/fc/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),))})
        out = hf_format.export_from_checkpoint(ckpt, alias_spec, tmp_path / "ok_out")
        assert seen_calls == [("param", ["Llama/fc/weight"])]
        assert_same_tensors(read_safetensors_dir(out), {"model.embed_tokens.weight": expected_arr.reshape(4, 2)})

    def test_hf_spec_patch_precedence_and_ordered_streaming(self, tmp_path, monkeypatch):
        ckpt = tmp_path / "ordered_ckpt"
        self._write_fake_index(
            ckpt,
            {
                "model/Llama/blocks/10/w": self._entry("model/Llama/blocks/10/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/blocks/2/w": self._entry("model/Llama/blocks/2/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/tok_emb/weight": self._entry("model/Llama/tok_emb/weight", (1, 1, 4, 2), dtype="F32"),
            },
        )
        src = tmp_path / "src"
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"torch_dtype": "float32", "custom": "orig"}), encoding="utf-8")

        class ProviderWithNoPatchSpec:
            def patch_hf_config(self, cfg):
                cfg["custom"] = "from_provider_fallback"

            def hf_spec(self, names):
                return HfSpec(
                    layout={
                        "Llama/blocks/10/w": HfTensors((HfTensor("model.layers.10.weight", (4, 2)),)),
                        "Llama/blocks/2/w": HfTensors((HfTensor("model.layers.2.weight", (4, 2)),)),
                        "Llama/tok_emb/weight": HfTensors((HfTensor("model.embed_tokens.weight", (4, 2)),)),
                    },
                    patch_hf_config=None,
                )

        yielded_order: list[str] = []

        def fake_iter_canonical(path, index, *, role=None, names=None):
            for name in names:
                yielded_order.append(name)
                yield name, np.zeros((1, 1, 4, 2), dtype=np.float32)

        monkeypatch.setattr(
            "ttml.distributed_checkpointing.formats.hf._writer._iter_canonical_from_index", fake_iter_canonical
        )
        out = hf_format.export_from_checkpoint(
            ckpt, ProviderWithNoPatchSpec(), tmp_path / "out_none", hf_source_dir=src
        )
        # HfSpec(patch_hf_config=None) is authoritative and NOT overwritten by ProviderWithNoPatchSpec.patch_hf_config.
        assert json.loads((out / "config.json").read_text(encoding="utf-8"))["custom"] == "orig"
        # Streaming order matches _order_layout: embed_tokens, layers.2, layers.10.
        assert yielded_order == ["Llama/tok_emb/weight", "Llama/blocks/2/w", "Llama/blocks/10/w"]

        # Explicit patch_hf_config kwarg overrides HfSpec.patch_hf_config.
        out_kw = hf_format.export_from_checkpoint(
            ckpt,
            ProviderWithNoPatchSpec(),
            tmp_path / "out_kw",
            hf_source_dir=src,
            patch_hf_config=lambda c: c.update(custom="from_kwarg"),
        )
        assert json.loads((out_kw / "config.json").read_text(encoding="utf-8"))["custom"] == "from_kwarg"

    def test_real_iter_canonical_preserves_names_order_and_releases_references(self, tmp_path, monkeypatch):
        import weakref
        from ttml.distributed_checkpointing import _canonical as canonical_mod
        from ttml.distributed_checkpointing._index import Entry
        from ttml.distributed_checkpointing._topology import Label, Placement

        label = Label.normalized([Placement.replicate()], [1], [(0,)], rank=4)
        tied_emb = Entry(
            key="model/Llama/tok_emb/weight",
            role="param",
            dtype="F32",
            layout="TILE",
            global_shape=(1, 1, 4, 2),
            canonical_shape=(1, 1, 4, 2),
            transform=Identity(),
            label=label,
            tp_split=(1, 1, 1, 1),
            chunks=[],
            live_keys=("model/Llama/tok_emb/weight", "model/Llama/fc/weight"),
        )
        ckpt = tmp_path / "real_order_ckpt"
        self._write_fake_index(
            ckpt,
            {
                "model/Llama/blocks/10/w": self._entry("model/Llama/blocks/10/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/blocks/2/w": self._entry("model/Llama/blocks/2/w", (1, 1, 4, 2), dtype="F32"),
                "model/Llama/tok_emb/weight": tied_emb,
            },
        )
        refs: dict[str, weakref.ref] = {}

        def fake_read_chunks(ckpt_dir, index, entry, files):
            arr = np.ones((1, 1, 4, 2), dtype=np.float32)
            refs[entry.key] = weakref.ref(arr)
            return arr

        monkeypatch.setattr(canonical_mod, "_read_chunks", fake_read_chunks)
        requested = ["Llama/tok_emb/weight", "Llama/blocks/2/w", "Llama/blocks/10/w"]
        gen = dcp.iter_canonical(str(ckpt), role="param", names=requested)
        got_names: list[str] = []
        for name, arr in gen:
            got_names.append(name)
            del arr
            # Reference to the just-yielded array is released while iter_canonical is still suspended.
            assert refs[f"model/{name}"]() is None
        assert got_names == requested

        # Multi-alias request keeps array alive across alias 1 (a copy) and frees it right after alias 2.
        refs.clear()
        gen2 = dcp.iter_canonical(str(ckpt), role="param", names=["Llama/tok_emb/weight", "Llama/fc/weight"])
        n1, a1 = next(gen2)
        assert n1 == "Llama/tok_emb/weight"
        del a1
        assert refs["model/Llama/tok_emb/weight"]() is not None
        n2, a2 = next(gen2)
        assert n2 == "Llama/fc/weight"
        del a2
        assert refs["model/Llama/tok_emb/weight"]() is None


def loaded_model(directory, dtype=ml_dtypes.bfloat16, stored=None, **config_overrides):
    """A model, its parameters stored as *stored* (the model's default if None), loaded from a synthetic checkpoint of
    *dtype* written to *directory*; and that checkpoint's tensors."""
    directory.mkdir()
    vocab = config_overrides.get("vocab_size", VOCAB)
    tied = config_overrides.get("weight_tying") == WeightTyingType.Enabled
    hf = write_hf_checkpoint(directory, hf_tensors(vocab=vocab, dtype=dtype, tied=tied))
    model = Llama(coverage_config(**config_overrides))
    if stored is not None:
        store_as(model, stored)
    load_from_safetensors(model, directory)
    return model, hf


# A few tensors of the synthetic checkpoint each: it is about 450 kB of bf16.
SHARD_BYTES = 100_000


@pytest.mark.requires_device
class TestExportHfModel:
    """Single-device export tests (placed before ``tp_mesh`` classes so they run on a single device)."""

    @pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
    def test_reproduces_a_save_pretrained_checkpoint(self, tmp_path, tied):
        """bf16 in, bf16 out: the export of a loaded model is its checkpoint bit for bit, a tied embedding written once
        as HF writes it, with the config and tokenizer files copied alongside."""
        source = tmp_path / "source"
        hf_llama(source, tied)
        (source / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
        (source / "training_args.bin").write_bytes(b"not an HF config file")
        model = Llama(LlamaConfig.from_hf(source, max_position_embeddings=SEQ_LEN))
        load_from_safetensors(model, source)

        export = hf_format.export(model, tmp_path / "export", hf_source_dir=source)

        exported = read_safetensors_dir(export)
        assert_same_tensors(exported, read_safetensors_dir(source))
        assert ("lm_head.weight" in exported) != tied
        assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()
        assert (export / "tokenizer.json").read_bytes() == (source / "tokenizer.json").read_bytes()
        assert not (export / "training_args.bin").exists()

    def test_sharded_export_reloads_with_transformers_from_pretrained(self, tmp_path):
        """A sharded export with config files reloads via HuggingFace's AutoModelForCausalLM.from_pretrained."""
        transformers = pytest.importorskip("transformers")
        torch = pytest.importorskip("torch")
        source = tmp_path / "source"
        ids, _ = hf_llama(source, tied=False)
        model = Llama(LlamaConfig.from_hf(source, max_position_embeddings=SEQ_LEN))
        load_from_safetensors(model, source)

        export = hf_format.export(model, tmp_path / "export", hf_source_dir=source, max_shard_size=SHARD_BYTES)
        assert (export / "model.safetensors.index.json").is_file()

        reference = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
        reloaded = transformers.AutoModelForCausalLM.from_pretrained(export, dtype=torch.float32)
        reference.eval()
        reloaded.eval()
        with torch.no_grad():
            ref_logits = reference(torch.from_numpy(ids)).logits[0].numpy()
            got_logits = reloaded(torch.from_numpy(ids)).logits[0].numpy()
        assert np.array_equal(got_logits, ref_logits)

        # Exporting a BF16 source as FP32 rewrites config.json so from_pretrained(dtype="auto") loads float32.
        export_f32 = hf_format.export(model, tmp_path / "export_f32", hf_source_dir=source, dtype=np.float32)
        reloaded_auto = transformers.AutoModelForCausalLM.from_pretrained(export_f32, dtype="auto")
        assert next(reloaded_auto.parameters()).dtype == torch.float32

    def test_drops_the_vocab_padding(self, tmp_path):
        model, hf = loaded_model(tmp_path / "source", vocab_size=VOCAB - 8)
        assert model.padded_vocab_size > VOCAB - 8, "premise: the model rounds the vocab up"
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    def test_writes_an_fp32_model_as_fp32(self, tmp_path):
        model, hf = loaded_model(tmp_path / "source", dtype=np.float32, stored=ttnn.DataType.FLOAT32)
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
    def test_writes_the_dtype_it_is_asked_for(self, tmp_path, dtype):
        model, hf = loaded_model(tmp_path / "source")
        exported = read_safetensors_dir(hf_format.export(model, tmp_path / "export", dtype=dtype))
        assert_same_tensors(exported, {name: value.astype(dtype) for name, value in hf.items()})

    def test_writes_shards_that_load_back(self, tmp_path):
        """Shards, an index naming every tensor's, and nothing left of an earlier export into the directory, which
        the loader would read too. Loading them gives back the model's values."""
        model, hf = loaded_model(tmp_path / "source")
        export = tmp_path / "export"
        hf_format.export(model, export)
        assert (export / "model.safetensors").is_file(), "premise: the first export is one file"

        hf_format.export(model, export, max_shard_size=SHARD_BYTES)

        shards = sorted(path.name for path in export.glob("*.safetensors"))
        assert len(shards) > 1 and "model.safetensors" not in shards, shards
        index = json.loads((export / "model.safetensors.index.json").read_text())
        assert sorted(index["weight_map"]) == sorted(hf)
        assert sorted(set(index["weight_map"].values())) == shards
        assert index["metadata"]["total_parameters"] == sum(v.size for v in hf.values())
        assert_same_tensors(read_safetensors_dir(export), hf)

        reloaded = Llama(coverage_config())
        load_from_safetensors(reloaded, export)
        for name, param in model.parameters().items():
            assert np.array_equal(
                reloaded.parameters()[name].to_numpy(ttnn.DataType.FLOAT32),
                param.to_numpy(ttnn.DataType.FLOAT32),
            ), name

    def test_rejects_a_model_with_parameters_it_cannot_write(self, tmp_path, expect_error):
        """Attention biases have no HF tensor in the export, so it refuses rather than drop them, before touching the
        directory: an earlier export there survives."""
        model, _ = loaded_model(tmp_path / "source", attention_bias=True)
        biases = sorted(name for name in model.parameters() if name.endswith("/bias"))
        assert biases, "premise: the model has attention biases"
        export = tmp_path / "export"
        export.mkdir()
        earlier = export / "model.safetensors"
        earlier.write_bytes(b"an earlier export")

        with expect_error(NotImplementedError, biases[0]):
            hf_format.export(model, export)

        assert sorted(path.name for path in export.iterdir()) == ["model.safetensors"]
        assert earlier.read_bytes() == b"an earlier export"

    @pytest.mark.parametrize("dtype", [None, ml_dtypes.bfloat16], ids=["default_dtype", "explicit_dtype"])
    def test_rejects_layout_with_parameters_missing_from_model(self, tmp_path, expect_error, dtype):
        model, _ = loaded_model(tmp_path / "source", weight_tying=WeightTyingType.Enabled)
        untied_layout = hf_layout(coverage_config(weight_tying=WeightTyingType.Disabled))
        with expect_error(ValueError, "map the same tied parameter"):
            hf_format.export(model, tmp_path / "export_dup", dtype=dtype, spec=untied_layout)
        assert not (tmp_path / "export_dup").exists()

        extra_layer_layout = hf_layout(
            coverage_config(weight_tying=WeightTyingType.Enabled, num_hidden_layers=N_LAYERS + 1)
        )
        with expect_error(RuntimeError, "has no parameters"):
            hf_format.export(model, tmp_path / "export_missing", dtype=dtype, spec=extra_layer_layout)
        assert not (tmp_path / "export_missing").exists()

    @pytest.mark.parametrize("tying", TYINGS, ids=lambda v: v.name)
    def test_a_dcp_checkpoint_exports_offline_as_the_live_model_does(self, tmp_path, tying):
        """The checkpoint is read on the host: identical shard files and weight_map as exporting the live model."""
        model, hf = loaded_model(tmp_path / "source", weight_tying=tying)
        live = hf_format.export(model, tmp_path / "live", max_shard_size=SHARD_BYTES)
        ckpt = tmp_path / "ckpt"
        dcp.save(str(ckpt), model=model)
        offline = hf_format.export_from_checkpoint(ckpt, model.config, tmp_path / "offline", max_shard_size=SHARD_BYTES)
        assert_same_tensors(read_safetensors_dir(offline), hf)
        assert sorted(p.name for p in offline.iterdir()) == sorted(p.name for p in live.iterdir())
        assert (offline / "model.safetensors.index.json").read_text(encoding="utf-8") == (
            live / "model.safetensors.index.json"
        ).read_text(encoding="utf-8")


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
class TestLoadIntoTensorParallelModel:
    @pytest.mark.parametrize(
        "placement,tying",
        [
            (EmbeddingPlacement.Replicated, WeightTyingType.Disabled),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Disabled),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Enabled),
            (EmbeddingPlacement.FeatureParallel, WeightTyingType.Disabled),
        ],
        ids=lambda v: v.name,
    )
    def test_tensor_parallel_layout(self, tmp_path, placement, tying):
        hf = write_hf_checkpoint(tmp_path, hf_tensors(tied=tying == WeightTyingType.Enabled))
        model = Llama(e2e_config(TPStrategy.TENSOR, placement, tying))
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), placement)

    def test_pads_the_vocab_the_model_rounds_up_to_a_tile(self, tmp_path):
        """The one end-to-end vocab that is not tile-aligned: 120 rounds up to 128, and the pad rows shard too."""
        vocab = VOCAB - 8
        hf = write_hf_checkpoint(tmp_path, hf_tensors(vocab=vocab))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel, vocab_size=vocab))
        assert model.padded_vocab_size > vocab, "premise: the model rounds the vocab up"
        load_from_safetensors(model, tmp_path)
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), EmbeddingPlacement.VocabParallel)

    def test_keeps_an_fp32_models_values(self, tmp_path):
        """The fused blocks are interleaved and sharded in the parameter's dtype, not rounded to bf16 on the way."""
        hf = write_hf_checkpoint(tmp_path, hf_tensors())
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel))
        store_as(model, ttnn.DataType.FLOAT32)
        load_from_safetensors(model, tmp_path)
        for name, param in model.parameters().items():
            assert param.dtype() == ttnn.DataType.FLOAT32, f"{name}: stored as {param.dtype()}"
        assert_every_parameter_loaded(model, hf, ttml.mesh().axis_size("tp"), EmbeddingPlacement.VocabParallel)

    def test_logits_match_hugging_face(self, tmp_path):
        """Tied and vocab-parallel, as LoRA loads Llama 3.2 1B, with the fused blocks interleaved per device."""
        assert_logits_match_hf(
            tmp_path, tied=True, tp_strategy=TPStrategy.TENSOR, embedding_placement=EmbeddingPlacement.VocabParallel
        )


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
class TestExportTensorParallelModel:
    """A TP model exports the files a single-device one does: the fused blocks are taken out of every shard in segment
    order, and the vocab padding is cut, whichever way the embedding is placed."""

    @pytest.mark.parametrize(
        "placement,tying,vocab",
        [
            (EmbeddingPlacement.Replicated, WeightTyingType.Disabled, VOCAB),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Enabled, VOCAB),
            (EmbeddingPlacement.FeatureParallel, WeightTyingType.Disabled, VOCAB),
            (EmbeddingPlacement.VocabParallel, WeightTyingType.Disabled, VOCAB - 8),
        ],
        ids=["replicated", "vocab_parallel_tied", "feature_parallel", "vocab_parallel_padded"],
    )
    def test_reproduces_the_checkpoint_it_was_loaded_from(self, tmp_path, placement, tying, vocab):
        tied = tying == WeightTyingType.Enabled
        source = tmp_path / "source"
        source.mkdir()
        hf = write_hf_checkpoint(source, hf_tensors(vocab=vocab, dtype=ml_dtypes.bfloat16, tied=tied))
        model = Llama(e2e_config(TPStrategy.TENSOR, placement, tying, vocab_size=vocab))
        load_from_safetensors(model, source)
        assert_same_tensors(read_safetensors_dir(hf_format.export(model, tmp_path / "export")), hf)

    def test_a_tp_dcp_checkpoint_exports_offline(self, tmp_path):
        source = tmp_path / "source"
        source.mkdir()
        hf = write_hf_checkpoint(source, hf_tensors(dtype=ml_dtypes.bfloat16))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.VocabParallel))
        load_from_safetensors(model, source)
        dcp.save(str(tmp_path / "ckpt"), model=model)
        export = hf_format.export_from_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "export")
        assert_same_tensors(read_safetensors_dir(export), hf)

    def test_segments_the_layer_declares_wrong_are_refused_before_anything_is_written(self, tmp_path, expect_error):
        source = tmp_path / "source"
        source.mkdir()
        write_hf_checkpoint(source, hf_tensors(dtype=ml_dtypes.bfloat16))
        model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
        load_from_safetensors(model, source)
        q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
        # The fused rows declared as [k; q; v]: dcp would reorder them that way, and the export would then cut q, k
        # and v out of the wrong rows.
        model.blocks[0].attention.qkv_linear.weight.checkpoint_layout = {"fused": (2, (kv_rows, q_rows, kv_rows))}
        with expect_error(ValueError, "disagree"):
            hf_format.export(model, tmp_path / "export")
        assert not (tmp_path / "export").exists()
        dcp.save(str(tmp_path / "ckpt"), model=model)  # the checkpoint records the declaration as well
        with expect_error(ValueError, "disagree"):
            hf_format.export_from_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline")
        assert not (tmp_path / "offline").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
