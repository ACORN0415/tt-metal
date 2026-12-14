# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Read HuggingFace safetensors checkpoints into a TTML model through its :class:`HfSpec`."""

from __future__ import annotations

import os
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

import numpy as np

from ..._canonical import from_canonical
from ..._state_dict import (
    MODEL_PREFIX,
    NATIVE,
    check_canonical_fusion,
    collect_model,
    reshard_fsdp_modules,
)
from ._spec import (
    HfLayoutProvider,
    HfLoadPlan,
    HfSpec,
    HfSpecProvider,
    HfTensors,
    assemble_hf_tensors,
    check_fused_layout,
    check_spec_kind,
    resolve_spec,
)

# Float dtypes a checkpoint may store weights in; anything else (FP8, int8, packed 4-bit) is a quantized checkpoint.
_FLOAT_DTYPES = ("F32", "BF16", "F16")
_LOAD_DTYPES = frozenset({"BF16", "F32"})


class HfCheckpoint:
    """The tensors in a directory of ``.safetensors`` files, by name. Each tensor is read only when asked for.

    *canonical_name* maps a file's tensor name to the name a layout uses (GPT-2's ``transformer.`` prefix, which
    ``save_pretrained`` adds and the hub files lack, say); two tensors that map to one name are refused."""

    def __init__(self, directory: str | os.PathLike, canonical_name: Callable[[str], str] | None = None) -> None:
        from safetensors import safe_open

        files = sorted(Path(directory).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {Path(directory)}")
        canonical_name = canonical_name or (lambda name: name)
        self._files = ExitStack()
        self._where: dict[str, tuple[Any, str]] = {}
        try:
            for path in files:
                file = self._files.enter_context(safe_open(str(path), framework="np"))
                for raw in file.keys():
                    name = canonical_name(raw)
                    if name in self._where:
                        raise RuntimeError(f"{raw}: collides with another tensor already read as {name}")
                    self._where[name] = (file, raw)
        except BaseException:
            self._files.close()
            raise
        self.names: frozenset[str] = frozenset(self._where)

    def __enter__(self) -> HfCheckpoint:
        return self

    def __exit__(self, *exc) -> None:
        self._files.close()

    def shape(self, name: str) -> tuple[int, ...]:
        """The shape of *name*, from the file header. Raises if it is not stored as a float."""
        file, raw = self._where[name]
        header = file.get_slice(raw)
        if (dtype := header.get_dtype()) not in _FLOAT_DTYPES:
            raise RuntimeError(f"{raw}: stored as {dtype}; only {', '.join(_FLOAT_DTYPES)} checkpoints load")
        return tuple(header.get_shape())

    def __getitem__(self, name: str) -> np.ndarray:
        file, raw = self._where[name]
        self.shape(name)
        return np.asarray(file.get_tensor(raw))


@dataclass(frozen=True)
class LoadResult:
    loaded: tuple[str, ...]  # parameters assigned from the checkpoint
    left_at_init: tuple[str, ...]  # parameters of the model the layout does not map
    unused: tuple[str, ...]  # checkpoint tensors no parameter reads

    def __str__(self) -> str:
        lines = [f"Loaded {len(self.loaded)} parameters."]
        if self.left_at_init:
            lines.append(
                f"Left at their initial values: {len(self.left_at_init)} parameters the checkpoint has no tensor for:"
            )
            lines += [f"  - {name}" for name in self.left_at_init]
        if self.unused:
            lines.append(f"Note: {len(self.unused)} checkpoint tensors were not used:")
            lines += [f"  - {name}" for name in self.unused]
        return "\n".join(lines)


def _check_tied_embeddings(
    checkpoint: HfCheckpoint,
    layout: Mapping[str, HfTensors],
    tied_embeddings: tuple[str, str],
) -> None:
    """Refuse an untied checkpoint whose ``lm_head`` differs from the embedding when loading into a tied model."""
    embed_key, head_key = tied_embeddings
    mapped_sources = {tensor.name for held in layout.values() for tensor in held.tensors}
    if head_key in checkpoint.names and head_key not in mapped_sources and embed_key in checkpoint.names:
        if checkpoint.shape(head_key) != checkpoint.shape(embed_key) or not np.array_equal(
            checkpoint[head_key], checkpoint[embed_key]
        ):
            raise RuntimeError(
                f"the checkpoint ships a {head_key} that differs from {embed_key}, which a "
                "weight-tied model has no parameter for; load it with weight_tying=Disabled."
            )


def load(
    model: Any,
    directory: str | os.PathLike | HfCheckpoint,
    *,
    spec: (
        HfSpec
        | Mapping[str, HfTensors]
        | Callable[[Iterable[str]], HfSpec | Mapping[str, HfTensors]]
        | HfSpecProvider
        | HfLayoutProvider
        | None
    ) = None,
    canonical_name: Callable[[str], str] | None = None,
    aliases: Mapping[str, str] | None = None,
    allow_row_padding: Collection[str] = (),
    slice_rows: Mapping[str, int] | None = None,
) -> LoadResult:
    """Load the HuggingFace checkpoint in *directory* into *model* using its :class:`HfSpec`.

    By default, the parameter-to-HF conversion comes from ``model.hf_spec(parameter_names)`` (falling back to
    ``model.hf_layout(parameter_names)``); pass *spec* to override it (an :class:`HfSpec`, layout mapping, callable,
    or config/provider defining ``hf_spec`` / ``hf_layout``). Each parameter is assembled from its HF tensors
    (:func:`assemble_hf_tensors`). Parameters named in *allow_row_padding* may have fewer rows than the parameter's
    canonical shape and are zero-padded up to it (e.g. a checkpoint vocab smaller than ``config.vocab_size``); all
    other 2-D parameters must match their canonical shape exactly. Parameters named in *slice_rows* take the first
    ``slice_rows[name]`` rows of a single non-transposed 2-D HF tensor (e.g. GPT-2's ``wpe`` cut to ``block_size``). A
    tensor missing from the files is read under ``aliases[name]`` when given (an untied model's ``lm_head.weight`` from
    a tied checkpoint's embedding, say).

    Presence, float dtype, checkpoint shapes, parameter dtypes, fusion layouts, and canonical shapes are all checked
    before any parameter is written; ``from_hf`` runs per-parameter during streaming load. A parameter of the model
    that the layout does not map keeps its value and is reported (a LoRA adapter, say).

    Raises:
        FileNotFoundError: *directory* has no .safetensors files.
        LayoutError: a fused parameter is TP-sharded without declaring ``fused_segments``.
        TypeError: *spec* was omitted and *model* defines neither ``hf_spec()`` nor ``hf_layout()``, or *spec* has an
            unsupported type.
        ValueError: a parameter's stored dtype is unsupported, *slice_rows* is invalid, or a fused parameter's declared
            segments disagree with the layout (``check_fused_layout``).
        RuntimeError: the layout maps a parameter the model lacks; the checkpoint lacks a tensor; a tensor is not
            stored as a float, or its shape is not the one the model's config implies; or an untied checkpoint is
            loaded into a weight-tied model.
    """
    import ttml

    check_spec_kind(model, spec)
    fsdp_states = reshard_fsdp_modules(model)
    live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in collect_model(model) if lt.info.role == "param"}
    resolved_spec = resolve_spec(model, tuple(live)) if spec is None else resolve_spec(spec, tuple(live))
    resolved_canonical = canonical_name if canonical_name is not None else resolved_spec.canonical_name

    ctx = nullcontext(directory) if isinstance(directory, HfCheckpoint) else HfCheckpoint(directory, resolved_canonical)
    with ctx as checkpoint:
        layout = resolved_spec.layout
        merged_aliases: dict[str, str] = dict(resolved_spec.aliases)
        pad_allowed: set[str] = set(allow_row_padding)
        row_slices: dict[str, int] = dict(slice_rows or {})

        if resolved_spec.prepare_load is not None:
            plan = resolved_spec.prepare_load(checkpoint, set(live), layout)
            if plan is not None:
                if not isinstance(plan, HfLoadPlan):
                    raise TypeError(f"prepare_load must return an HfLoadPlan or None, got {type(plan).__name__}")
                if plan.layout is not None:
                    layout = plan.layout
                merged_aliases.update(plan.aliases)
                pad_allowed.update(plan.allow_row_padding)
                row_slices.update(plan.slice_rows)

        if aliases:
            merged_aliases.update(aliases)

        if unknown := sorted(set(layout) - set(live)):
            raise RuntimeError(f"the layout maps parameters the model does not have: {unknown}")

        for name, n_rows in row_slices.items():
            if name not in layout:
                raise ValueError(f"{name}: slice_rows names a parameter not in layout")
            held = layout[name]
            if len(held.tensors) != 1 or held.is_row_vector or held.tensors[0].transposed:
                raise ValueError(f"{name}: slice_rows supports only a single non-transposed 2-D HF tensor")
            if n_rows <= 0 or n_rows != held.tensors[0].shape[0]:
                raise ValueError(
                    f"{name}: slice_rows={n_rows} must match the layout tensor rows {held.tensors[0].shape[0]}"
                )

        if resolved_spec.tied_embeddings is not None:
            _check_tied_embeddings(checkpoint, layout, resolved_spec.tied_embeddings)

        def source(name: str) -> str | None:
            if name in checkpoint.names:
                return name
            alias = merged_aliases.get(name)
            return alias if alias in checkpoint.names else None

        missing = sorted(t.name for held in layout.values() for t in held.tensors if source(t.name) is None)
        if missing:
            detail = "".join(f"\n  {name}" for name in missing)
            raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}")
        for name, held in layout.items():
            for tensor in held.tensors:
                src = source(tensor.name)
                shape = checkpoint.shape(src)
                if name in row_slices:
                    n_rows = row_slices[name]
                    if len(shape) != 2 or shape[0] < n_rows or shape[1] != tensor.shape[1]:
                        raise RuntimeError(
                            f"{src}: has shape {list(shape)}; "
                            f"the model's config implies [>= {n_rows}, {tensor.shape[1]}]"
                        )
                elif shape != tuple(tensor.shape):
                    raise RuntimeError(
                        f"{src}: has shape {list(shape)}; the model's config implies {list(tensor.shape)}"
                    )
        for name, held in layout.items():
            lt = live[name]
            info = lt.info
            if info.dtype not in _LOAD_DTYPES:
                supported = ", ".join(sorted(_LOAD_DTYPES))
                raise ValueError(f"{name}: hf.load supports {supported} parameters, not {info.dtype}")
            check_canonical_fusion(lt.key, info.transform, info.tp_split, fused_name=lt.fused_name)
            check_fused_layout(name, held, info.transform, info.tp_split)
            shape = tuple(int(n) for n in info.canonical_shape)
            if len(shape) < 2 or any(dim != 1 for dim in shape[:-2]):
                raise RuntimeError(f"{name}: expected leading unit dims and rank >= 2, got {list(shape)}")
            rows, cols = shape[-2], shape[-1]
            expected_rows, expected_cols = held.expected_2d_shape
            if held.is_row_vector:
                if (rows, cols) != (1, expected_cols):
                    raise RuntimeError(
                        f"{name}: checkpoint gives shape [1, {expected_cols}], "
                        f"but parameter has canonical shape {list(shape)}"
                    )
            elif (expected_rows > rows or expected_cols != cols) or (name not in pad_allowed and expected_rows != rows):
                raise RuntimeError(
                    f"{name}: checkpoint gives shape [{expected_rows}, {expected_cols}], "
                    f"which does not fit canonical shape {list(shape)}"
                )

        for state in fsdp_states:
            state._cached_shards.clear()
        used: set[str] = set()
        for name, held in layout.items():
            values = {}
            for tensor in held.tensors:
                src = source(tensor.name)
                used.add(src)
                value = checkpoint[src]
                if name in row_slices:
                    value = value[: row_slices[name]]
                values[tensor.name] = value
            array = assemble_hf_tensors(values, held)
            lt = live[name]
            param, info = lt.tensor, lt.info
            canonical_shape = tuple(int(n) for n in info.canonical_shape)
            if array.shape[0] < canonical_shape[-2]:
                array = np.concatenate(
                    [array, np.zeros((canonical_shape[-2] - array.shape[0], array.shape[1]), array.dtype)]
                )
            device = from_canonical(array.reshape(canonical_shape), info.transform, info.global_shape)
            value = param.get_value(NATIVE)
            ttml.autograd.assign_numpy(
                param, device, layout=value.layout, mapper=ttml.Sharding.from_tensor(param).derive_mapper()
            )
            del values, array, device
        unused = tuple(
            sorted(
                name
                for name in checkpoint.names - used
                if not resolved_spec.ignored_key_suffixes or not name.endswith(resolved_spec.ignored_key_suffixes)
            )
        )
    return LoadResult(
        loaded=tuple(layout),
        left_at_init=tuple(sorted(set(live) - set(layout))),
        unused=unused,
    )
