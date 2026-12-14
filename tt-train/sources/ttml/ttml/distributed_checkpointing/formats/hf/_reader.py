# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Read HuggingFace safetensors checkpoints into a TTML model through its :class:`HfSpec`."""

from __future__ import annotations

import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

import numpy as np

from ..._canonical import _check_assign_dtype, _extract_local_shards
from ..._coordinator import current_group
from ..._index import alias_map
from ..._load import (
    _PartialFailureWording,
    _partly_restored_advice,
    _place,
    _raise_partly_restored,
    _shares_mesh,
)
from ..._state_dict import (
    LOGICAL_DTYPES,
    MODEL_PREFIX,
    _python_parameters,
    check_canonical_fusion,
    check_label_unchanged,
    collect_model,
    local_coords,
    mesh_device,
    reshard_fsdp_modules,
)
from ._spec import (
    HfLayoutProvider,
    HfLoadPlan,
    HfSpec,
    HfSpecProvider,
    HfTensors,
    _validate_aliases,
    _validate_allow_row_padding,
    _validate_slice_rows,
    assemble_hf_tensors,
    check_fused_layout,
    check_spec_kind,
    resolve_spec,
)

# Float dtypes a checkpoint may store weights in; anything else (FP8, int8, packed 4-bit) is a quantized checkpoint.
_FLOAT_DTYPES = ("F32", "BF16", "F16")
_LOAD_DTYPES = frozenset({"BF16", "F32"})
_TIED_CHECK_CHUNK_ROWS = 4096
_TIED_EMBED_KEYS = ("model.embed_tokens.weight", "transformer.wte.weight")
_HF_LOAD_WORDING = _PartialFailureWording(
    op="hf.load",
    placed_items="parameters were loaded",
    partly="the model is partly loaded",
    retry="load again or discard it",
    verb="loading",
)


class HfCheckpoint:
    """The tensors in a directory of ``.safetensors`` files, by name. Each tensor is read only when asked for.

    *canonical_name* maps a file's tensor name to the name a layout uses (GPT-2's ``transformer.`` prefix, which
    ``save_pretrained`` adds and the hub files lack, say); two tensors that map to one name are refused."""

    def __init__(self, directory: str | os.PathLike, canonical_name: Callable[[str], str] | None = None) -> None:
        from safetensors import safe_open

        if canonical_name is not None and not callable(canonical_name):
            raise TypeError(f"canonical_name must be callable or None, got {type(canonical_name).__name__}")
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {dir_path}")
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Checkpoint path is not a directory: {dir_path}")
        files = [path for path in sorted(dir_path.glob("*.safetensors")) if path.is_file()]
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {dir_path}")
        self._files = ExitStack()
        self._where: dict[str, tuple[Any, str]] = {}
        try:
            for path in files:
                file = self._files.enter_context(safe_open(str(path), framework="np"))
                for raw in file.keys():
                    name = canonical_name(raw) if canonical_name is not None else raw
                    if not isinstance(name, str) or not name:
                        raise TypeError(f"canonical_name({raw!r}) must return a non-empty str, got {name!r}")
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

    def slice(self, name: str, key: Any) -> np.ndarray:
        """Read a slice of *name* (e.g. ``slice(0, n)``) without materializing the full tensor."""
        file, raw = self._where[name]
        header = file.get_slice(raw)
        if (dtype := header.get_dtype()) not in _FLOAT_DTYPES:
            raise RuntimeError(f"{raw}: stored as {dtype}; only {', '.join(_FLOAT_DTYPES)} checkpoints load")
        return np.asarray(header[key])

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


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a.astype(np.float32), b.astype(np.float32), equal_nan=True))


def _check_tied_embeddings(
    checkpoint: HfCheckpoint,
    layout: Mapping[str, HfTensors],
    tied_embeddings: tuple[str, str],
    *,
    source: Callable[[str], str | None] | None = None,
) -> None:
    """Refuse an untied checkpoint whose ``lm_head`` differs from the embedding when loading into a tied model."""
    embed_key, head_key = tied_embeddings
    resolve = source if source is not None else (lambda name: name if name in checkpoint.names else None)
    mapped_sources = {
        resolved
        for held in layout.values()
        for tensor in held.tensors
        if (resolved := resolve(tensor.name)) is not None
    }
    embed_src = resolve(embed_key)
    if head_key not in checkpoint.names or head_key in mapped_sources or embed_src is None:
        return
    head_shape = checkpoint.shape(head_key)
    embed_shape = checkpoint.shape(embed_src)
    mismatch = head_shape != embed_shape
    if not mismatch:
        if head_shape and head_shape[0] > _TIED_CHECK_CHUNK_ROWS:
            for start in range(0, head_shape[0], _TIED_CHECK_CHUNK_ROWS):
                chunk = slice(start, min(start + _TIED_CHECK_CHUNK_ROWS, head_shape[0]))
                if not _arrays_equal(checkpoint.slice(head_key, chunk), checkpoint.slice(embed_src, chunk)):
                    mismatch = True
                    break
        elif not _arrays_equal(checkpoint[head_key], checkpoint[embed_src]):
            mismatch = True
    if mismatch:
        raise RuntimeError(
            f"the checkpoint ships a {head_key} that differs from {embed_key}, which a "
            "weight-tied model has no parameter for; load it with weight_tying=Disabled."
        )


def _check_missing_sources(
    checkpoint: HfCheckpoint,
    layout: Mapping[str, HfTensors],
    source: Callable[[str], str | None],
) -> None:
    """Raise an informative error if any HF tensor required by *layout* is absent from *checkpoint*."""
    missing = {param: [t.name for t in held.tensors if source(t.name) is None] for param, held in layout.items()}
    missing = {param: sources for param, sources in missing.items() if sources}
    if missing:
        detail = "".join(
            f"\n  {param}: the checkpoint has no {', '.join(sources)}" for param, sources in missing.items()
        )
        hint = ""
        if any(embed in checkpoint.names for embed in _TIED_EMBED_KEYS) and all(
            sources == ["lm_head.weight"] for sources in missing.values()
        ):
            hint = "\nA tied checkpoint ships no lm_head.weight; load it with weight_tying=Enabled."
        raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}{hint}")


def _run_phase(group, name: str, fn: Callable[[], Any], note: Callable[[], str | None] | None = None) -> Any:
    """Coordinate *fn* across ranks under ``tt-run`` while preserving single-process exception types."""
    return fn() if group.size == 1 else group.phase(name, fn, note=note)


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
    or config/provider defining ``hf_spec`` / ``hf_layout``). *directory* may be a path or an already-open
    :class:`HfCheckpoint` (a pre-opened checkpoint keeps its own name normalization, so *canonical_name* cannot be
    passed alongside it). Each parameter is assembled from its HF tensors (:func:`assemble_hf_tensors`). Parameters
    named in *allow_row_padding* may have fewer rows than the parameter's canonical shape and are zero-padded up to it
    (e.g. a checkpoint vocab smaller than ``config.vocab_size``); all other 2-D parameters must match their canonical
    shape exactly. Parameters named in *slice_rows* take the first ``slice_rows[name]`` rows of a single non-transposed
    2-D HF tensor (e.g. GPT-2's ``wpe`` cut to ``block_size``). A tensor missing from the files is read under
    ``aliases[name]`` when given (an untied model's ``lm_head.weight`` from a tied checkpoint's embedding, say).

    Presence, float dtype, checkpoint shapes, parameter dtypes, fusion layouts, and canonical shapes are all checked
    before any FSDP reshard or parameter write; ``from_hf`` and finiteness/overflow checks run per-parameter during
    streaming load (wrapped with partial-load advice on mid-loop failure). Under ``tt-run``, phases are coordinated
    across ranks so a failure on one rank stops every rank together. A parameter of the model that the layout does not
    map keeps its value and is reported (a LoRA adapter, say).

    Raises:
        FileNotFoundError: *directory* does not exist or has no .safetensors files.
        NotADirectoryError: *directory* exists and is not a directory.
        LayoutError: a fused parameter is TP-sharded without declaring ``fused_segments``.
        TypeError: *spec* was omitted and *model* defines neither ``hf_spec()`` nor ``hf_layout()``, or *spec* /
            *canonical_name* / *aliases* / *allow_row_padding* / *slice_rows* has an unsupported type.
        ValueError: *canonical_name* was passed with an already-open :class:`HfCheckpoint`; *spec* maps two aliases of
            the same tied parameter; a parameter's stored dtype is unsupported; *slice_rows* / *allow_row_padding* is
            invalid; or a fused parameter's declared segments disagree with the layout (``check_fused_layout``).
        DtypeMismatchError: a checkpoint tensor overflows to non-finite values when cast to the parameter's dtype.
        CheckpointError: a checkpoint tensor contains non-finite values (NaN or Inf), or loading failed mid-write.
        RuntimeError: the layout maps a parameter the model lacks; the checkpoint lacks a tensor; a tensor is not
            stored as a float, or its shape is not the one the model's config implies; or an untied checkpoint is
            loaded into a weight-tied model.
    """
    group = current_group()

    def check_args_and_spec():
        check_spec_kind(model, spec)
        if isinstance(directory, HfCheckpoint) and canonical_name is not None:
            raise ValueError("canonical_name cannot be passed when directory is already an HfCheckpoint")
        if canonical_name is not None and not callable(canonical_name):
            raise TypeError(f"canonical_name must be callable or None, got {type(canonical_name).__name__}")
        validated_aliases = _validate_aliases(aliases, source="aliases") if aliases is not None else {}
        validated_pad = _validate_allow_row_padding(allow_row_padding, source="allow_row_padding")
        validated_slices = _validate_slice_rows(slice_rows, source="slice_rows") if slice_rows is not None else {}

        raw_params = model.parameters()
        py_names, _ = _python_parameters(model, raw_params)
        param_names = tuple(raw_params)
        pre_by_name = alias_map(
            (
                (
                    f"{MODEL_PREFIX}{fqn}",
                    tuple(sorted({f"{MODEL_PREFIX}{fqn}", *(f"{MODEL_PREFIX}{n}" for n in py_names.get(id(t), []))})),
                    fqn,
                )
                for fqn, t in raw_params.items()
            ),
            MODEL_PREFIX,
        )
        resolved = resolve_spec(model, param_names) if spec is None else resolve_spec(spec, param_names)
        resolved_canon = canonical_name if canonical_name is not None else resolved.canonical_name
        return (
            validated_aliases,
            validated_pad,
            validated_slices,
            param_names,
            pre_by_name,
            resolved,
            resolved_canon,
        )

    (
        caller_aliases,
        caller_pad_allowed,
        caller_slice_rows,
        param_names,
        pre_by_name,
        resolved_spec,
        resolved_canonical,
    ) = _run_phase(group, "checking HF load arguments", check_args_and_spec)

    with ExitStack() as stack:

        def open_and_validate_checkpoint():
            ckpt = (
                directory
                if isinstance(directory, HfCheckpoint)
                else stack.enter_context(HfCheckpoint(directory, resolved_canonical))
            )
            layout = resolved_spec.layout
            plan_aliases: Mapping[str, str] = {}
            plan_pad: tuple[str, ...] = ()
            plan_slices: Mapping[str, int] = {}

            if resolved_spec.prepare_load is not None:
                plan = resolved_spec.prepare_load(ckpt, set(param_names), layout)
                if plan is not None:
                    if not isinstance(plan, HfLoadPlan):
                        raise TypeError(f"prepare_load must return an HfLoadPlan or None, got {type(plan).__name__}")
                    if plan.layout is not None:
                        layout = plan.layout
                    plan_aliases = plan.aliases
                    plan_pad = tuple(plan.allow_row_padding)
                    plan_slices = plan.slice_rows

            merged_aliases: dict[str, str] = {**resolved_spec.aliases, **plan_aliases, **caller_aliases}
            pad_allowed: set[str] = {*plan_pad, *caller_pad_allowed}
            row_slices: dict[str, int] = {**plan_slices, **caller_slice_rows}

            if unknown := sorted(set(layout) - set(pre_by_name)):
                raise RuntimeError(f"the layout maps parameters the model does not have: {unknown}")
            seen_primary: dict[str, str] = {}
            for name in layout:
                primary = pre_by_name[name]
                if primary in seen_primary:
                    raise ValueError(
                        f"{name} and {seen_primary[primary]} map the same tied parameter ({primary}); include only one"
                    )
                seen_primary[primary] = name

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

            for name in sorted(pad_allowed):
                if name not in layout:
                    raise ValueError(f"{name}: allow_row_padding names a parameter not in layout")
                if layout[name].is_row_vector:
                    raise ValueError(f"{name}: allow_row_padding supports only 2-D parameters")

            def source(name: str) -> str | None:
                if name in ckpt.names:
                    return name
                alias = merged_aliases.get(name)
                return alias if alias in ckpt.names else None

            if resolved_spec.tied_embeddings is not None:
                _check_tied_embeddings(ckpt, layout, resolved_spec.tied_embeddings, source=source)

            _check_missing_sources(ckpt, layout, source)

            for name, held in layout.items():
                for tensor in held.tensors:
                    src = source(tensor.name)
                    shape = ckpt.shape(src)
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
            return ckpt, layout, seen_primary, pad_allowed, row_slices, source

        checkpoint, layout, seen_primary, pad_allowed, row_slices, source = _run_phase(
            group, "opening and validating the HF checkpoint", open_and_validate_checkpoint
        )

        def collect_and_validate_model():
            fsdp_states = reshard_fsdp_modules(model)
            live_params = [lt for lt in collect_model(model) if lt.info.role == "param"]
            primary_live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in live_params}
            by_name = alias_map(((lt.key, lt.info.live_keys, lt) for lt in live_params), MODEL_PREFIX)
            for name, held in layout.items():
                lt = by_name[name]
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
                elif (expected_rows > rows or expected_cols != cols) or (
                    name not in pad_allowed and expected_rows != rows
                ):
                    raise RuntimeError(
                        f"{name}: checkpoint gives shape [{expected_rows}, {expected_cols}], "
                        f"which does not fit canonical shape {list(shape)}"
                    )
            return fsdp_states, primary_live, by_name

        fsdp_states, primary_live, by_name = _run_phase(
            group, "validating the model for HF load", collect_and_validate_model
        )

        placed: list[str] = []
        local: set[tuple[int, ...]] = set()
        total = len(layout)

        def placed_note() -> str | None:
            if not placed:
                return None
            return (
                f"rank {group.rank} had loaded {len(placed)} of {total} parameters, so "
                f"{_partly_restored_advice(_shares_mesh(local, mesh_device()), wording=_HF_LOAD_WORDING)}"
            )

        def place_weights() -> set[str]:
            for state in fsdp_states:
                state._cached_shards.clear()
            device = mesh_device()
            local.update(local_coords())
            shared_mesh = _shares_mesh(local, device)
            used: set[str] = set()
            for name, held in layout.items():
                lt = by_name[name]
                info = lt.info
                placing = False
                try:
                    values = {}
                    for tensor in held.tensors:
                        src = source(tensor.name)
                        used.add(src)
                        if name in row_slices:
                            values[tensor.name] = checkpoint.slice(src, slice(0, row_slices[name]))
                        else:
                            values[tensor.name] = checkpoint[src]
                    array = assemble_hf_tensors(values, held)
                    del values
                    _check_assign_dtype(name, array, info.dtype)
                    typed = array.astype(LOGICAL_DTYPES[info.dtype], copy=False)
                    del array
                    canonical_shape = tuple(int(n) for n in info.canonical_shape)
                    if typed.shape[0] < canonical_shape[-2]:
                        typed = np.concatenate(
                            [typed, np.zeros((canonical_shape[-2] - typed.shape[0], typed.shape[1]), typed.dtype)]
                        )
                    shards = _extract_local_shards(lt, typed.reshape(canonical_shape), local)
                    del typed
                    placing = True
                    _place(lt, shards, device, local)
                    del shards
                    placed.append(name)
                    check_label_unchanged(lt, "after set_value")
                except Exception as err:
                    _raise_partly_restored(
                        err,
                        name,
                        placed,
                        total,
                        shared_mesh,
                        placing,
                        wording=_HF_LOAD_WORDING,
                    )
            return used

        used = _run_phase(group, "loading HF weights into the model", place_weights, note=placed_note)
        unused = tuple(
            sorted(
                name
                for name in checkpoint.names - used
                if not resolved_spec.ignored_key_suffixes or not name.endswith(resolved_spec.ignored_key_suffixes)
            )
        )
    return LoadResult(
        loaded=tuple(seen_primary),
        left_at_init=tuple(sorted(set(primary_live) - set(seen_primary))),
        unused=unused,
    )
