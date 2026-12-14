# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Read HuggingFace safetensors checkpoints into a TTML model through its :class:`HfSpec`."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from ..._canonical import STORED_FLOAT_DTYPES, _check_assign_dtype, _extract_local_shards
from ..._coordinator import current_group, state_hash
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
    _named_buffers,
    _python_parameters,
    _root_name,
    check_canonical_fusion,
    check_label_unchanged,
    collect_model,
    local_coords,
    mesh_device,
    reshard_fsdp_modules,
)
from ._spec import (
    HF_FLOAT_DTYPES,
    HfLoadPlan,
    HfSpecLike,
    HfTensors,
    PathLike,
    _resolve_layout_primaries,
    _validate_aliases,
    _validate_allow_row_padding,
    _validate_slice_rows,
    _validate_str_iterable,
    assemble_hf_tensors,
    check_canonical_shape,
    check_fused_layout,
    check_spec_kind,
    resolve_spec,
)

SliceKey = slice | int | tuple[slice | int, ...]

_TIED_CHECK_CHUNK_ROWS = 4096
_DEFAULT_ALLOWED_DTYPES = tuple(HF_FLOAT_DTYPES)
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
    ``save_pretrained`` adds and the hub files lack, say); two tensors that map to one name are refused.
    *allowed_dtypes* defaults to ``("F32", "BF16", "F16")`` so quantized checkpoints are refused before reading; pass
    ``None`` to allow reading any safetensors dtype."""

    def __init__(
        self,
        directory: PathLike,
        canonical_name: Callable[[str], str] | None = None,
        *,
        allowed_dtypes: Collection[str] | None = _DEFAULT_ALLOWED_DTYPES,
    ) -> None:
        from safetensors import safe_open

        if canonical_name is not None and not callable(canonical_name):
            raise TypeError(f"canonical_name must be callable or None, got {type(canonical_name).__name__}")
        self._allowed_dtypes: tuple[str, ...] | None = (
            None
            if allowed_dtypes is None
            else _validate_str_iterable(allowed_dtypes, source="allowed_dtypes", item_desc="dtype names")
        )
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

    def __contains__(self, name: object) -> bool:
        return name in self._where

    def _checked_header(self, name: str) -> tuple[Any, str, Any]:
        file, raw = self._where[name]
        header = file.get_slice(raw)
        if self._allowed_dtypes is not None and (dtype := header.get_dtype()) not in self._allowed_dtypes:
            raise RuntimeError(f"{raw}: stored as {dtype}; only {', '.join(self._allowed_dtypes)} checkpoints load")
        return file, raw, header

    def dtype(self, name: str) -> str:
        """The stored safetensors dtype name of *name* (e.g. ``"BF16"``, ``"F32"``, ``"F8_E4M3"``)."""
        file, raw = self._where[name]
        return str(file.get_slice(raw).get_dtype())

    def _manifest(self) -> list[tuple[str, str, tuple[int, ...]]]:
        """Deterministic ``(name, dtype, shape)`` summary of every tensor header for multi-rank agreement."""
        entries: list[tuple[str, str, tuple[int, ...]]] = []
        for name in sorted(self._where):
            file, raw = self._where[name]
            header = file.get_slice(raw)
            entries.append((name, str(header.get_dtype()), tuple(int(d) for d in header.get_shape())))
        return entries

    def shape(self, name: str) -> tuple[int, ...]:
        """The shape of *name*, from the file header. Raises if its dtype is not in *allowed_dtypes*."""
        _, _, header = self._checked_header(name)
        return tuple(header.get_shape())

    def slice(self, name: str, key: SliceKey) -> np.ndarray:
        """Read a slice of *name* (e.g. ``slice(0, n)``) without materializing the full tensor."""
        _, _, header = self._checked_header(name)
        return np.asarray(header[key])

    def __getitem__(self, name: str) -> np.ndarray:
        file, raw, _ = self._checked_header(name)
        return np.asarray(file.get_tensor(raw))


@dataclass(frozen=True)
class LoadResult:
    loaded: tuple[str, ...]  # primary parameter names assigned from the checkpoint
    left_at_init: tuple[str, ...]  # primary parameters of the model the layout does not map
    unused: tuple[str, ...]  # checkpoint tensors no parameter reads (excluding ignored_key_suffixes)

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
    head_src = resolve(head_key)
    if head_src is None or head_src in mapped_sources or embed_src is None:
        return
    head_shape = checkpoint.shape(head_src)
    embed_shape = checkpoint.shape(embed_src)
    mismatch = head_shape != embed_shape
    if not mismatch:
        if head_shape and head_shape[0] > _TIED_CHECK_CHUNK_ROWS:
            for start in range(0, head_shape[0], _TIED_CHECK_CHUNK_ROWS):
                chunk = slice(start, min(start + _TIED_CHECK_CHUNK_ROWS, head_shape[0]))
                if not _arrays_equal(checkpoint.slice(head_src, chunk), checkpoint.slice(embed_src, chunk)):
                    mismatch = True
                    break
        elif not _arrays_equal(checkpoint[head_src], checkpoint[embed_src]):
            mismatch = True
    if mismatch:
        raise RuntimeError(
            f"the checkpoint ships a {head_src} that differs from {embed_src}, which a "
            "weight-tied model has no parameter for; disable weight tying (e.g. weight_tying=Disabled) to load it."
        )


def _check_missing_sources(
    checkpoint: HfCheckpoint,
    layout: Mapping[str, HfTensors],
    source: Callable[[str], str | None],
    *,
    tied_embeddings: tuple[str, str] | None = None,
) -> dict[str, str]:
    """Raise an informative error if any HF tensor required by *layout* is absent from *checkpoint*, else return the
    resolved ``{hf_name: checkpoint_key}`` map."""
    resolved: dict[str, str] = {}
    missing: dict[str, list[str]] = {}
    for param, held in layout.items():
        param_missing: list[str] = []
        for tensor in held.tensors:
            src = source(tensor.name)
            if src is None:
                param_missing.append(tensor.name)
            else:
                resolved[tensor.name] = src
        if param_missing:
            missing[param] = param_missing
    if missing:
        detail = "".join(
            f"\n  {param}: the checkpoint has no {', '.join(sources)}" for param, sources in missing.items()
        )
        hint = ""
        if tied_embeddings is not None:
            embed_key, head_key = tied_embeddings
            if (embed_src := source(embed_key)) is not None and all(
                sources == [head_key] for sources in missing.values()
            ):
                hint = (
                    f"\nA tied checkpoint ships no {head_key}; enable weight tying (e.g. weight_tying=Enabled) "
                    f"or pass aliases={{{head_key!r}: {embed_src!r}}}."
                )
        raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}{hint}")
    return resolved


def _normalize_layout_aliases(
    layout: Mapping[str, HfTensors],
    name_to_primary: Mapping[str, str],
) -> dict[str, HfTensors]:
    """Map known tied-parameter aliases in *layout* to their primary names (preserving unknown placeholder keys for
    ``prepare_load``), refusing duplicate aliases that point to the same tied parameter."""
    normalized: dict[str, HfTensors] = {}
    seen_primary: dict[str, str] = {}
    for name, held in layout.items():
        primary = name_to_primary.get(name, name)
        if primary in seen_primary:
            raise ValueError(
                f"{name} and {seen_primary[primary]} map the same tied parameter ({primary}); include only one"
            )
        seen_primary[primary] = name
        normalized[primary] = held
    return normalized


def _normalize_slice_rows(
    slices: Mapping[str, int],
    name_to_primary: Mapping[str, str],
) -> dict[str, int]:
    """Map tied-parameter aliases in *slices* to their primary names, refusing conflicting duplicate aliases."""
    normalized: dict[str, int] = {}
    seen_primary: dict[str, str] = {}
    for name, n_rows in slices.items():
        primary = name_to_primary.get(name, name)
        if primary in seen_primary:
            raise ValueError(
                f"{name} and {seen_primary[primary]} name the same tied parameter ({primary}) in slice_rows; "
                "include only one"
            )
        seen_primary[primary] = name
        normalized[primary] = n_rows
    return normalized


def _run_phase(group, name: str, fn: Callable[[], Any], note: Callable[[], str | None] | None = None) -> Any:
    """Coordinate *fn* across ranks under ``tt-run`` while preserving single-process exception types."""
    return fn() if group.size == 1 else group.phase(name, fn, note=note)


def load(
    model: Any,
    directory: PathLike | HfCheckpoint,
    *,
    spec: HfSpecLike | None = None,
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
    passed alongside it). Each parameter (``role == "param"``) is assembled from its 1-D or 2-D HF tensors
    (:func:`assemble_hf_tensors`). Parameters named in *allow_row_padding* may have fewer rows than the parameter's
    canonical shape and are zero-padded up to it (e.g. a checkpoint vocab smaller than ``config.vocab_size``); all
    other 2-D parameters must match their canonical shape exactly. Parameters named in *slice_rows* take the first
    ``slice_rows[name]`` rows of a single non-transposed 2-D HF tensor (e.g. GPT-2's ``wpe`` cut to ``block_size``). A
    tensor missing from the files is read under ``aliases[name]`` when given (an untied model's ``lm_head.weight`` from
    a tied checkpoint's embedding, say).

    Argument/spec validation, checkpoint presence, float dtypes, tied-embedding checks, and checkpoint shapes all run
    before any FSDP reshard. Model-side checks (parameter dtypes, fusion layouts, and canonical shapes) run after FSDP
    resharding and before clearing ``_cached_shards`` or writing any parameter. ``from_hf`` and finiteness/overflow
    checks run per-parameter during streaming load (wrapped with partial-load advice on mid-loop failure). Under
    ``tt-run``, ranks agree on the checkpoint manifest and load options and coordinate phases so a failure on one rank
    stops every rank together. A parameter of the model that the layout does not map keeps its value and is reported
    (a LoRA adapter, say).

    Raises:
        FileNotFoundError: *directory* does not exist or has no .safetensors files.
        NotADirectoryError: *directory* exists and is not a directory.
        LazyParameterError: *model* still has unmaterialized lazy parameters.
        LayoutError: a fused parameter is TP-sharded without declaring ``fused_segments``.
        TypeError: *spec* was omitted and *model* defines neither ``hf_spec()`` nor ``hf_layout()``, *spec* /
            *canonical_name* / *aliases* / *allow_row_padding* / *slice_rows* has an unsupported type, or
            ``canonical_name`` / ``prepare_load`` / ``from_hf`` returned an invalid type.
        ValueError: *canonical_name* was passed with an already-open :class:`HfCheckpoint`; *spec* maps two aliases of
            the same tied parameter; a parameter's stored dtype is unsupported; *slice_rows* / *allow_row_padding* is
            invalid; or a fused parameter's declared segments disagree with the layout (``check_fused_layout``).
        DtypeMismatchError: a checkpoint tensor overflows to non-finite values when cast to the parameter's dtype.
        CheckpointError: a checkpoint tensor contains non-finite values (NaN or Inf), loading failed mid-write, or a
            multi-rank peer failed / disagreed under ``tt-run``.
        RuntimeError: the layout maps a parameter the model lacks; the checkpoint lacks a tensor; two tensors collide
            after ``canonical_name``; a tensor is not stored as an allowed float dtype; a checkpoint tensor, live
            parameter canonical shape, or ``from_hf`` block disagrees with the spec; or an untied checkpoint is loaded
            into a weight-tied model.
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
        root = _root_name(model, raw_params)
        buf_names: dict[int, list[str]] = {}
        for bname, btensor in _named_buffers(model):
            buf_names.setdefault(id(btensor), []).append(f"{root}/{bname.replace('.', '/')}")
        pre_entries = [
            (
                f"{MODEL_PREFIX}{fqn}",
                tuple(sorted({f"{MODEL_PREFIX}{fqn}", *(f"{MODEL_PREFIX}{n}" for n in py_names.get(id(t), []))})),
                fqn,
            )
            for fqn, t in raw_params.items()
        ]
        for fqns in buf_names.values():
            primary_buf = fqns[0]
            pre_entries.append(
                (f"{MODEL_PREFIX}{primary_buf}", tuple(sorted(f"{MODEL_PREFIX}{n}" for n in fqns)), primary_buf)
            )
        pre_by_name = alias_map(pre_entries, MODEL_PREFIX)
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
            layout: Mapping[str, HfTensors] = MappingProxyType(
                _normalize_layout_aliases(resolved_spec.layout, pre_by_name)
            )
            plan_aliases: Mapping[str, str] = {}
            plan_pad: tuple[str, ...] = ()
            plan_slices: Mapping[str, int] = {}

            if resolved_spec.prepare_load is not None:
                plan = resolved_spec.prepare_load(ckpt, frozenset(param_names), layout)
                if plan is not None:
                    if not isinstance(plan, HfLoadPlan):
                        raise TypeError(f"prepare_load must return an HfLoadPlan or None, got {type(plan).__name__}")
                    if plan.layout is not None:
                        layout = plan.layout
                    plan_aliases = plan.aliases
                    plan_pad = tuple(plan.allow_row_padding)
                    plan_slices = plan.slice_rows

            merged_aliases: dict[str, str] = {**resolved_spec.aliases, **plan_aliases, **caller_aliases}
            pad_allowed: set[str] = {pre_by_name.get(name, name) for name in (*plan_pad, *caller_pad_allowed)}
            row_slices: dict[str, int] = {
                **_normalize_slice_rows(plan_slices, pre_by_name),
                **_normalize_slice_rows(caller_slice_rows, pre_by_name),
            }

            seen_primary = _resolve_layout_primaries(
                layout, pre_by_name, missing_msg="the layout maps parameters the model does not have:"
            )
            layout = {pre_by_name[name]: held for name, held in layout.items()}

            for name, n_rows in row_slices.items():
                if name not in layout:
                    raise ValueError(f"{name}: slice_rows names a parameter not in layout")
                held = layout[name]
                if len(held.tensors) != 1 or held.is_row_vector or held.tensors[0].transposed or held.stacked:
                    raise ValueError(f"{name}: slice_rows supports only a single non-transposed 2-D HF tensor")
                if n_rows != held.tensors[0].shape[0]:
                    raise ValueError(
                        f"{name}: slice_rows={n_rows} must match the layout tensor rows {held.tensors[0].shape[0]}"
                    )

            for name in sorted(pad_allowed):
                if name not in layout:
                    raise ValueError(f"{name}: allow_row_padding names a parameter not in layout")
                if layout[name].is_row_vector or layout[name].stacked:
                    raise ValueError(f"{name}: allow_row_padding supports only non-stacked 2-D parameters")

            def source(name: str) -> str | None:
                if name in ckpt.names:
                    return name
                alias = merged_aliases.get(name)
                return alias if alias in ckpt.names else None

            if resolved_spec.tied_embeddings is not None:
                _check_tied_embeddings(ckpt, layout, resolved_spec.tied_embeddings, source=source)

            resolved_sources = _check_missing_sources(
                ckpt, layout, source, tied_embeddings=resolved_spec.tied_embeddings
            )

            for name, held in layout.items():
                for tensor in held.tensors:
                    src = resolved_sources[tensor.name]
                    if (dtype := ckpt.dtype(src)) not in HF_FLOAT_DTYPES:
                        raise RuntimeError(
                            f"{src}: stored as {dtype}; only {', '.join(HF_FLOAT_DTYPES)} checkpoints load"
                        )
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

            agreement_hash: int | None = None
            agreement_shown: Any = None
            if group.size > 1:
                dir_label = None if isinstance(directory, HfCheckpoint) else str(Path(directory).resolve())
                layout_sig = [
                    (
                        name,
                        [(t.name, t.shape, t.transposed) for t in held.tensors],
                        held.from_hf is not None,
                        held.stacked,
                    )
                    for name, held in layout.items()
                ]
                agreement = (
                    dir_label,
                    ckpt._manifest(),
                    layout_sig,
                    sorted(merged_aliases.items()),
                    sorted(pad_allowed),
                    sorted(row_slices.items()),
                )
                agreement_hash = state_hash(agreement)
                agreement_shown = (dir_label, len(ckpt.names), len(layout), sorted(merged_aliases.items()))

            return (
                ckpt,
                layout,
                seen_primary,
                pad_allowed,
                row_slices,
                resolved_sources,
                agreement_hash,
                agreement_shown,
            )

        (
            checkpoint,
            layout,
            seen_primary,
            pad_allowed,
            row_slices,
            resolved_sources,
            agreement_hash,
            agreement_shown,
        ) = _run_phase(group, "opening and validating the HF checkpoint", open_and_validate_checkpoint)

        if group.size > 1:
            assert agreement_hash is not None
            group.agree(
                "the HF checkpoint and load options",
                agreement_hash,
                shown=agreement_shown,
            )

        def collect_and_validate_model():
            fsdp_states = reshard_fsdp_modules(model)
            live_tensors = [lt for lt in collect_model(model) if lt.info.role in ("param", "buffer")]
            primary_live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in live_tensors}
            param_keys = {lt.key[len(MODEL_PREFIX) :] for lt in live_tensors if lt.info.role == "param"}
            for name, held in layout.items():
                lt = primary_live[name]
                info = lt.info
                if info.dtype not in STORED_FLOAT_DTYPES:
                    supported = ", ".join(sorted(STORED_FLOAT_DTYPES))
                    raise ValueError(f"{name}: hf.load supports {supported} parameters, not {info.dtype}")
                check_canonical_fusion(lt.key, info.transform, info.tp_split, fused_name=lt.fused_name)
                check_fused_layout(name, held, info.transform, info.tp_split)
                check_canonical_shape(name, held, info.canonical_shape, allow_row_padding=name in pad_allowed)
            return fsdp_states, primary_live, param_keys

        fsdp_states, primary_live, param_keys = _run_phase(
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
                lt = primary_live[name]
                info = lt.info
                placing = False
                try:
                    values = {}
                    for tensor in held.tensors:
                        src = resolved_sources[tensor.name]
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
                    if not held.stacked and typed.shape[0] < canonical_shape[-2]:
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
        left_at_init=tuple(sorted(param_keys - set(seen_primary))),
        unused=unused,
    )
