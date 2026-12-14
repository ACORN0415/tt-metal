# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model-to-HuggingFace conversion contract and bidirectional tensor layout primitives.

A model declares an :class:`HfSpec` whose ``layout`` maps each TTML parameter name to an :class:`HfTensors` describing
which HF tensors its rows hold (a fused ``qkv`` parameter holds q, k and v) and how their rows are arranged
(``from_hf`` when loading from HF into TTML, ``to_hf`` when exporting from TTML back to HF), along with any
model-specific checkpoint rules (name normalization, tied-embedding pairs, ignored non-weight keys, pre-load hooks,
and export ``config.json`` patching). The spec is built from the model's config, so it serves both live models and
offline DCP checkpoints.

Currently scoped to 1-D and 2-D dense tensors (held in TTML as rank >= 2 tensors with unit leading dims, or as
``stacked=True`` tensors with ``len(tensors)`` identical blocks stacked along dim 0, such as expert-parallel MoE
weights). Both parameters (``role == "param"``) and buffers mapped by ``layout`` (``role == "buffer"``, e.g. a MoE
router's ``e_score_correction_bias``) are supported.
"""

from __future__ import annotations

import operator
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import ml_dtypes
import numpy as np

if TYPE_CHECKING:
    from ._reader import HfCheckpoint

PathLike = str | os.PathLike[str]

_BF16 = np.dtype(ml_dtypes.bfloat16)

# Float dtypes supported in HuggingFace safetensors checkpoints and exports.
HF_FLOAT_DTYPES: Mapping[str, np.dtype] = MappingProxyType(
    {
        "F32": np.dtype(np.float32),
        "BF16": _BF16,
        "F16": np.dtype(np.float16),
    }
)
HF_DTYPE_NAMES: Mapping[np.dtype, str] = MappingProxyType(
    {
        np.dtype(np.float32): "float32",
        _BF16: "bfloat16",
        np.dtype(np.float16): "float16",
    }
)

# (blocks, one per source) -> blocks of the same shapes.
BlockTransform = Callable[..., Sequence[np.ndarray]]
# Mutate a copied HF config.json dict in place (returning None) or return an updated dict.
ConfigPatcher = Callable[[dict[str, Any]], dict[str, Any] | None]


def _validate_positive_int(value: Any, *, what: str) -> int:
    """Validate that *value* is a positive integer (rejecting ``bool``, ``np.bool_``, and ``float``)."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must be int, not bool")
    try:
        num = operator.index(value)
    except TypeError:
        raise TypeError(f"{what} must be int, got {type(value).__name__}") from None
    if num <= 0:
        raise ValueError(f"{what} must be positive, got {num}")
    return num


def _validate_str_iterable(values: Any, *, source: str, item_desc: str = "strings") -> tuple[str, ...]:
    """Validate *values* as an iterable of non-empty ``str`` items (rejecting bare ``str``/``bytes``)."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{source} must be an iterable of {item_desc}, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise TypeError(f"{source} must be an iterable of {item_desc}, got {type(values).__name__}")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{source} elements must be str, got {type(item).__name__}")
        if not item:
            raise ValueError(f"{source} elements must be non-empty strings")
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class HfTensor:
    """One tensor of a HuggingFace checkpoint, held as a block of a TTML parameter: a 2-D tensor as a block of its
    rows, a 1-D tensor (a norm weight, a bias) as a block of its one row's columns."""

    name: str  # as HF names it, e.g. "model.layers.0.self_attn.q_proj.weight"
    shape: tuple[int, ...]  # its HF shape: 1-D for norm weights and biases, [out, in] otherwise
    # The parameter holds the tensor transposed: GPT-2's Conv1D stores [in, out] where a linear layer holds [out, in].
    transposed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"HfTensor.name must be str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("HfTensor.name must be non-empty")
        shape = tuple(_validate_positive_int(dim, what=f"{self.name}: HF tensor shape dims") for dim in self.shape)
        object.__setattr__(self, "shape", shape)
        if len(shape) not in (1, 2):
            raise ValueError(f"{self.name}: expected a 1-D or 2-D HF tensor shape, got {shape}")
        if self.transposed and len(shape) != 2:
            raise ValueError(f"{self.name}: only a 2-D tensor can be held transposed")

    @property
    def block_shape(self) -> tuple[int, ...]:
        """The shape of the block as the parameter holds it."""
        return (self.shape[1], self.shape[0]) if self.transposed else self.shape

    @property
    def rows(self) -> int:
        """The rows it fills in the parameter: a 1-D tensor is part of one row."""
        if len(self.shape) != 2:
            return 1
        return self.shape[1] if self.transposed else self.shape[0]

    @property
    def cols(self) -> int:
        """The columns it fills in the parameter."""
        if len(self.shape) != 2:
            return self.shape[0]
        return self.shape[0] if self.transposed else self.shape[1]

    def to_block(self, value: np.ndarray) -> np.ndarray:
        """The tensor's HF *value* as the parameter holds it."""
        return value.T if self.transposed else value

    def from_block(self, block: np.ndarray) -> np.ndarray:
        """The parameter's *block* as HF holds the tensor."""
        return (block.T if self.transposed else block).reshape(self.shape)


@dataclass(frozen=True)
class HfTensors:
    """The HF tensors one TTML parameter or buffer holds as blocks, in order, and how they are laid out.

    By default (``stacked=False``), 2-D tensors stack as rows (a fused ``[q; k; v]`` weight) and 1-D tensors sit side
    by side in one row (a fused ``[k | v]`` bias). With ``stacked=True``, tensors of identical ``block_shape`` stack
    along dim 0 of a rank >= 3 tensor (e.g. expert-parallel MoE weights of shape ``(D, 1, rows, cols)``)."""

    tensors: tuple[HfTensor, ...]
    # HF blocks -> TTML parameter blocks of the same shapes; None when the parameter holds them as HF does.
    from_hf: BlockTransform | None = None
    # TTML parameter blocks -> HF blocks: the inverse of `from_hf`.
    to_hf: BlockTransform | None = None
    # Stack identical-shape blocks along dim 0 instead of concatenating along rows/columns.
    stacked: bool = False

    def __post_init__(self) -> None:
        tensors = tuple(self.tensors)
        object.__setattr__(self, "tensors", tensors)
        if not isinstance(self.stacked, bool):
            raise TypeError(f"HfTensors.stacked must be bool, got {type(self.stacked).__name__}")
        if not tensors:
            raise ValueError("HfTensors requires at least one HfTensor")
        for tensor in tensors:
            if not isinstance(tensor, HfTensor):
                raise TypeError(f"HfTensors elements must be HfTensor, got {type(tensor).__name__}")
        if len({t.name for t in tensors}) != len(tensors):
            raise ValueError(f"{[t.name for t in tensors]}: duplicate HF tensor names in HfTensors")
        if (self.from_hf is None) != (self.to_hf is None):
            raise ValueError(f"{[t.name for t in tensors]}: from_hf and to_hf must both be set or both be None")
        if self.from_hf is not None and (not callable(self.from_hf) or not callable(self.to_hf)):
            raise TypeError(f"{[t.name for t in tensors]}: from_hf and to_hf must be callable")
        if len({len(t.shape) for t in tensors}) > 1:
            raise ValueError(f"{[t.name for t in tensors]}: a parameter holds 1-D or 2-D tensors, not both")
        if self.stacked:
            if len({t.block_shape for t in tensors}) > 1:
                raise ValueError(f"{[t.name for t in tensors]}: stacked HF tensors must share one block_shape")
        elif not self.is_row_vector and len({t.cols for t in tensors}) > 1:
            raise ValueError(f"{[t.name for t in tensors]}: 2-D tensors stacked by rows must share one column count")

    @property
    def is_row_vector(self) -> bool:
        """Whether the tensors are 1-D, laid side by side in the parameter's one row."""
        return len(self.tensors[0].shape) == 1

    @property
    def expected_2d_shape(self) -> tuple[int, int]:
        """The 2-D canonical shape ``(rows, cols)`` this parameter (or each slice when ``stacked=True``) must hold."""
        if self.stacked:
            first = self.tensors[0]
            return (1, first.shape[0]) if self.is_row_vector else (first.rows, first.cols)
        if self.is_row_vector:
            return 1, sum(tensor.shape[0] for tensor in self.tensors)
        return sum(tensor.rows for tensor in self.tensors), self.tensors[0].cols


def _validate_layout(layout: Any, *, source: str) -> dict[str, HfTensors]:
    """Validate that *layout* is a non-empty mapping of non-empty ``str -> HfTensors`` with unique HF tensor names."""
    if not isinstance(layout, Mapping):
        raise TypeError(f"{source} must be a mapping of parameter names to HfTensors, got {type(layout).__name__}")
    if not layout:
        raise ValueError(f"{source} must map at least one parameter")
    validated: dict[str, HfTensors] = {}
    seen_hf_names: set[str] = set()
    for key, value in layout.items():
        if not isinstance(key, str) or not isinstance(value, HfTensors):
            raise TypeError(
                f"{source} must map str parameter names to HfTensors, "
                f"got ({type(key).__name__}, {type(value).__name__})"
            )
        if not key:
            raise ValueError(f"{source} parameter names must be non-empty strings")
        for tensor in value.tensors:
            if tensor.name in seen_hf_names:
                raise ValueError(f"duplicate HF tensor name in {source}: {tensor.name}")
            seen_hf_names.add(tensor.name)
        validated[key] = value
    return validated


def _validate_aliases(aliases: Any, *, source: str) -> dict[str, str]:
    """Validate that *aliases* maps non-empty ``str`` tensor names to non-empty ``str`` tensor names."""
    if not isinstance(aliases, Mapping):
        raise TypeError(f"{source} must be a mapping of str to str, got {type(aliases).__name__}")
    validated: dict[str, str] = {}
    for key, value in aliases.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"{source} must map str to str, got ({type(key).__name__}, {type(value).__name__})")
        if not key or not value:
            raise ValueError(f"{source} keys and values must be non-empty strings")
        validated[key] = value
    return validated


def _validate_allow_row_padding(names: Any, *, source: str) -> tuple[str, ...]:
    """Validate *names* as an iterable of non-empty ``str`` parameter names (rejecting bare ``str``/``bytes``)."""
    return _validate_str_iterable(names, source=source, item_desc="parameter names")


def _validate_slice_rows(slice_rows: Any, *, source: str) -> dict[str, int]:
    """Validate *slice_rows* as a mapping of non-empty ``str -> positive int`` (rejecting ``bool`` and ``float``)."""
    if not isinstance(slice_rows, Mapping):
        raise TypeError(f"{source} must be a mapping of parameter names to int, got {type(slice_rows).__name__}")
    validated: dict[str, int] = {}
    for key, value in slice_rows.items():
        if not isinstance(key, str):
            raise TypeError(f"{source} keys must be str, got {type(key).__name__}")
        if not key:
            raise ValueError(f"{source} keys must be non-empty strings")
        validated[key] = _validate_positive_int(value, what=f"{source}[{key!r}]")
    return validated


def _resolve_layout_primaries(
    layout: Mapping[str, HfTensors],
    name_to_primary: Mapping[str, str],
    *,
    missing_msg: str,
) -> dict[str, str]:
    """Resolve every key in *layout* to its primary model/checkpoint parameter name, refusing missing names and
    duplicate aliases pointing to the same tied parameter."""
    if missing := sorted(set(layout) - set(name_to_primary)):
        raise RuntimeError(f"{missing_msg} {missing}")
    seen_primary: dict[str, str] = {}
    for name in layout:
        primary = name_to_primary[name]
        if primary in seen_primary:
            raise ValueError(
                f"{name} and {seen_primary[primary]} map the same tied parameter ({primary}); include only one"
            )
        seen_primary[primary] = name
    return seen_primary


@dataclass(frozen=True)
class HfLoadPlan:
    """Optional per-checkpoint adjustments returned by :attr:`HfSpec.prepare_load`."""

    layout: Mapping[str, HfTensors] | None = None
    aliases: Mapping[str, str] = field(default_factory=dict)
    allow_row_padding: Collection[str] = ()
    slice_rows: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layout is not None:
            object.__setattr__(
                self, "layout", MappingProxyType(_validate_layout(self.layout, source="HfLoadPlan.layout"))
            )
        object.__setattr__(
            self, "aliases", MappingProxyType(_validate_aliases(self.aliases, source="HfLoadPlan.aliases"))
        )
        object.__setattr__(
            self,
            "allow_row_padding",
            _validate_allow_row_padding(self.allow_row_padding, source="HfLoadPlan.allow_row_padding"),
        )
        object.__setattr__(
            self,
            "slice_rows",
            MappingProxyType(_validate_slice_rows(self.slice_rows, source="HfLoadPlan.slice_rows")),
        )


@dataclass(frozen=True)
class HfSpec:
    """Model-specific conversion contract between TTML parameters and a HuggingFace checkpoint.

    Models declare *what* maps to *what* via ``hf_spec()`` (or a plain ``layout`` mapping via ``hf_layout()``); the
    format utilities in ``ttml.distributed_checkpointing.formats.hf`` own reading and writing the safetensors files.
    """

    layout: Mapping[str, HfTensors]
    patch_hf_config: ConfigPatcher | None = None
    canonical_name: Callable[[str], str] | None = None
    aliases: Mapping[str, str] = field(default_factory=dict)
    ignored_key_suffixes: tuple[str, ...] = ()
    # (embed_key, head_key) for architectures that support weight tying:
    # - when head_key is unmapped (weight-tied model), load() refuses a checkpoint shipping a distinct head_key;
    # - when head_key is mapped (untied model) and only head_key is missing while embed_key is present, load() hints
    #   to enable weight tying or pass aliases={head_key: embed_key}.
    tied_embeddings: tuple[str, str] | None = None
    prepare_load: Callable[[HfCheckpoint, AbstractSet[str], Mapping[str, HfTensors]], HfLoadPlan | None] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layout", MappingProxyType(_validate_layout(self.layout, source="HfSpec.layout")))
        if self.patch_hf_config is not None and not callable(self.patch_hf_config):
            raise TypeError(
                f"HfSpec.patch_hf_config must be callable or None, got {type(self.patch_hf_config).__name__}"
            )
        if self.canonical_name is not None and not callable(self.canonical_name):
            raise TypeError(f"HfSpec.canonical_name must be callable or None, got {type(self.canonical_name).__name__}")
        object.__setattr__(self, "aliases", MappingProxyType(_validate_aliases(self.aliases, source="HfSpec.aliases")))
        object.__setattr__(
            self,
            "ignored_key_suffixes",
            _validate_str_iterable(
                self.ignored_key_suffixes, source="HfSpec.ignored_key_suffixes", item_desc="suffix strings"
            ),
        )
        if self.tied_embeddings is not None:
            if isinstance(self.tied_embeddings, (str, bytes, bytearray)) or not isinstance(
                self.tied_embeddings, Sequence
            ):
                raise TypeError(
                    "HfSpec.tied_embeddings must be a (embed_key, head_key) 2-tuple of str or None, "
                    f"got {type(self.tied_embeddings).__name__}"
                )
            if len(self.tied_embeddings) != 2:
                raise ValueError(f"HfSpec.tied_embeddings must have length 2, got {len(self.tied_embeddings)}")
            embed_key, head_key = self.tied_embeddings
            if not isinstance(embed_key, str) or not isinstance(head_key, str):
                raise TypeError(
                    "HfSpec.tied_embeddings elements must be str, "
                    f"got ({type(embed_key).__name__}, {type(head_key).__name__})"
                )
            if not embed_key or not head_key:
                raise ValueError("HfSpec.tied_embeddings elements must be non-empty strings")
            object.__setattr__(self, "tied_embeddings", (embed_key, head_key))
        if self.prepare_load is not None and not callable(self.prepare_load):
            raise TypeError(f"HfSpec.prepare_load must be callable or None, got {type(self.prepare_load).__name__}")


class HfSpecProvider(Protocol):
    def hf_spec(self, parameter_names: Iterable[str] | None = None) -> HfSpec:
        ...


class HfLayoutProvider(Protocol):
    def hf_layout(self, parameter_names: Iterable[str] | None = None) -> Mapping[str, HfTensors]:
        ...


HfSpecLike = (
    HfSpec
    | Mapping[str, HfTensors]
    | Callable[[Iterable[str]], HfSpec | Mapping[str, HfTensors]]
    | HfSpecProvider
    | HfLayoutProvider
)

_SPEC_KIND_ERROR = (
    "spec must be an HfSpec, a mapping, a callable, or provide hf_spec(parameter_names) / "
    "hf_layout(parameter_names); got "
)


def _resolve_config_patch(obj: Any) -> ConfigPatcher | None:
    patch = getattr(obj, "patch_hf_config", None)
    if callable(patch):
        return patch
    patch = getattr(getattr(obj, "config", None), "patch_hf_config", None)
    return patch if callable(patch) else None


def _coerce_spec(value: Any, *, source: str = "spec", fallback_patch_owner: Any = None) -> HfSpec:
    """Coerce an ``HfSpec`` or plain layout mapping into an ``HfSpec``.

    An explicit ``HfSpec`` is authoritative for ``patch_hf_config`` (even when ``None``); a plain layout mapping
    inherits ``patch_hf_config`` from *fallback_patch_owner* if one exists.
    """
    if isinstance(value, HfSpec):
        return value
    if isinstance(value, Mapping):
        patch = _resolve_config_patch(fallback_patch_owner) if fallback_patch_owner is not None else None
        return HfSpec(layout=value, patch_hf_config=patch)
    raise TypeError(
        f"{source} must resolve to an HfSpec or a mapping of parameter names to HfTensors, got {type(value).__name__}"
    )


def check_spec_kind(model: Any, spec: HfSpecLike | None) -> None:
    """Fail fast on invalid *spec* or missing model protocol before touching device state."""
    if spec is None:
        if not (callable(getattr(model, "hf_spec", None)) or callable(getattr(model, "hf_layout", None))):
            raise TypeError(f"{type(model).__name__} does not define hf_spec() or hf_layout(); pass spec explicitly")
        return
    if not (
        isinstance(spec, (HfSpec, Mapping))
        or callable(getattr(spec, "hf_spec", None))
        or callable(getattr(spec, "hf_layout", None))
        or callable(spec)
    ):
        raise TypeError(f"{_SPEC_KIND_ERROR}{type(spec).__name__}")


def resolve_spec(
    spec: HfSpecLike,
    parameter_names: tuple[str, ...],
    *,
    fallback_patch_owner: Any = None,
) -> HfSpec:
    """Resolve an ``HfSpec``, provider (``hf_spec``/``hf_layout``), plain layout mapping, or callable into an
    :class:`HfSpec`."""
    if isinstance(spec, HfSpec):
        return spec
    if callable(spec_fn := getattr(spec, "hf_spec", None)):
        result = spec_fn(parameter_names)
        if not isinstance(result, HfSpec):
            raise TypeError(f"{type(spec).__name__}.hf_spec() must return an HfSpec, got {type(result).__name__}")
        return result
    if callable(layout_fn := getattr(spec, "hf_layout", None)):
        result = layout_fn(parameter_names)
        if not isinstance(result, Mapping):
            raise TypeError(
                f"{type(spec).__name__}.hf_layout() must return a mapping of parameter names to HfTensors, "
                f"got {type(result).__name__}"
            )
        return _coerce_spec(result, source=f"{type(spec).__name__}.hf_layout()", fallback_patch_owner=spec)
    if isinstance(spec, Mapping):
        return _coerce_spec(spec, source="spec", fallback_patch_owner=fallback_patch_owner)
    if callable(spec):
        return _coerce_spec(spec(parameter_names), source="spec", fallback_patch_owner=fallback_patch_owner)
    raise TypeError(f"{_SPEC_KIND_ERROR}{type(spec).__name__}")


def check_canonical_shape(
    name: str,
    held: HfTensors,
    canonical_shape: Sequence[int],
    *,
    allow_row_padding: bool = False,
) -> None:
    """Validate a parameter's canonical shape against *held* before anything is written."""
    shape = tuple(int(dim) for dim in canonical_shape)
    expected = held.expected_2d_shape
    if held.stacked:
        if allow_row_padding:
            raise ValueError(f"{name}: allow_row_padding is not supported for stacked tensors")
        n_slices = len(held.tensors)
        if len(shape) < 3 or shape[0] != n_slices or any(dim != 1 for dim in shape[1:-2]) or shape[-2:] != expected:
            raise RuntimeError(
                f"{name}: canonical shape {tuple(canonical_shape)} does not match expected stacked "
                f"({n_slices}, ..., {expected[0]}, {expected[1]})"
            )
        return
    if len(shape) < 2:
        raise RuntimeError(f"{name}: canonical shape {tuple(canonical_shape)} does not match expected 2-D {expected}")
    if len(shape) > 2:
        if any(dim != 1 for dim in shape[:-2]):
            raise RuntimeError(f"{name}: the leading dims of {shape} must be 1")
        shape = shape[-2:]
    rows, cols = shape
    expected_rows, expected_cols = expected
    if held.is_row_vector or not allow_row_padding:
        if shape != expected:
            raise RuntimeError(
                f"{name}: canonical shape {tuple(canonical_shape)} does not match expected 2-D {expected}"
            )
    elif expected_rows > rows or expected_cols != cols:
        raise RuntimeError(f"{name}: canonical shape {tuple(canonical_shape)} cannot hold expected 2-D {expected}")


def _normalize_transform_blocks(blocks: Any, *, names: list[str], fn_name: str, expected: int) -> list[np.ndarray]:
    if isinstance(blocks, (np.ndarray, str, bytes, bytearray)) or not isinstance(blocks, Iterable):
        raise TypeError(f"{names}: {fn_name} must return a sequence of arrays, got {type(blocks).__name__}")
    materialized = [np.asarray(block) for block in blocks]
    if len(materialized) != expected:
        raise RuntimeError(f"{names}: {fn_name} returned {len(materialized)} blocks, expected {expected}")
    return materialized


def _promote_blocks(blocks: list[np.ndarray]) -> list[np.ndarray]:
    try:
        np.result_type(*(block.dtype for block in blocks))
        return blocks
    except TypeError:
        float_dtypes = set(HF_FLOAT_DTYPES.values())
        native_dtypes = [b.dtype if b.dtype.byteorder in ("=", "|") else b.dtype.newbyteorder("=") for b in blocks]
        if all(dt in float_dtypes or np.issubdtype(dt, np.floating) for dt in native_dtypes):
            # Mixed float16 + bfloat16 have no common numpy dtype; promote to the smallest lossless float dtype.
            target = np.result_type(np.float32, *(dt for dt in native_dtypes if dt != _BF16))
            return [block.astype(target) for block in blocks]
        raise


def split_hf_tensors(array: np.ndarray, held: HfTensors) -> dict[str, np.ndarray]:
    """The HF tensors one parameter holds, from its canonical values: the inverse of :func:`assemble_hf_tensors`.
    *array* is ``[rows, cols]`` (or ``[1, 1, rows, cols]``; or ``[D, ..., rows, cols]`` when ``held.stacked``) and
    must have exactly the tensors' elements: a canonical array carries no vocab padding. 2-D tensors are cut from its
    rows, 1-D ones from its one row (or dim 0 slices when stacked). Each tensor is a copy, never a view of *array*."""
    names = [tensor.name for tensor in held.tensors]
    array = np.asarray(array)
    check_canonical_shape(str(names), held, array.shape)
    if held.stacked:
        array = array.reshape((len(held.tensors), *held.expected_2d_shape))
        blocks = [array[i].reshape(-1) if held.is_row_vector else array[i] for i in range(len(held.tensors))]
    else:
        array = array.reshape(array.shape[-2:])
        if held.is_row_vector:
            sizes = [tensor.shape[0] for tensor in held.tensors]
            blocks = np.split(array.reshape(-1), np.cumsum(sizes)[:-1])
        else:
            rows = [tensor.rows for tensor in held.tensors]
            blocks = np.split(array, np.cumsum(rows)[:-1])
    if held.to_hf is not None:
        blocks = _normalize_transform_blocks(
            held.to_hf(*blocks), names=names, fn_name="to_hf", expected=len(held.tensors)
        )
    result: dict[str, np.ndarray] = {}
    for tensor, block in zip(held.tensors, blocks, strict=True):
        if block.shape != tensor.block_shape:
            raise RuntimeError(f"{tensor.name}: block has shape {block.shape}, expected {tensor.block_shape}")
        result[tensor.name] = tensor.from_block(block).copy()
    return result


def assemble_hf_tensors(values: Mapping[str, np.ndarray], held: HfTensors) -> np.ndarray:
    """One parameter's canonical array from the HF tensors it holds: the inverse of :func:`split_hf_tensors`.
    Returns ``[rows, cols]`` (or ``[D, rows, cols]`` when ``held.stacked``). *values* maps each tensor's name to its
    value, which must have the tensor's shape."""
    names = [tensor.name for tensor in held.tensors]
    blocks = []
    for tensor in held.tensors:
        if tensor.name not in values:
            raise RuntimeError(f"{tensor.name}: missing from values")
        value = np.asarray(values[tensor.name])
        if tuple(value.shape) != tuple(tensor.shape):
            raise RuntimeError(f"{tensor.name}: has shape {list(value.shape)}; the model implies {list(tensor.shape)}")
        blocks.append(tensor.to_block(value))
    if held.from_hf is not None:
        blocks = _normalize_transform_blocks(
            held.from_hf(*blocks), names=names, fn_name="from_hf", expected=len(held.tensors)
        )
    for tensor, block in zip(held.tensors, blocks, strict=True):
        if block.shape != tensor.block_shape:
            raise RuntimeError(f"{tensor.name}: block has shape {block.shape}, expected {tensor.block_shape}")
    if held.stacked:
        blocks = _promote_blocks(blocks)
        if held.is_row_vector:
            return np.stack([block.reshape(1, -1) for block in blocks], axis=0)
        return np.stack(blocks, axis=0)
    if len(blocks) == 1:
        return blocks[0].reshape(1, -1) if held.is_row_vector else blocks[0]
    blocks = _promote_blocks(blocks)
    if held.is_row_vector:
        return np.concatenate([block.reshape(-1) for block in blocks]).reshape(1, -1)
    return np.concatenate(blocks, axis=0)


def check_fused_layout(name: str, held: HfTensors, transform: Any, tp_split: Sequence[int]) -> None:
    """Refuse a parameter whose row order in dcp disagrees with the HF tensors an export cuts it into.

    dcp puts a fused parameter's rows back in canonical order with the segment sizes its layer declares
    (``fused_segments``), recorded as the parameter's *transform* for the TP split *tp_split* of each of its dims. The
    export then cuts the canonical rows at the sizes of the HF tensors *held* names. The layer and the model's HF layout
    set those sizes separately, and if they disagreed the rows would be cut in the wrong places without an error, since
    the total still adds up. So the transform the HF sizes imply for this TP split must be the one dcp has. A parameter
    of one HF tensor, a dim-0 stacked parameter (``stacked=True``), or one not split over TP along its fused dim has
    nothing to reorder and passes.

    Raises:
        ValueError: the transform is not the one the HF sizes imply, or those sizes cannot split over the TP shards.
    """
    if len(held.tensors) < 2 or held.stacked:
        return
    from ..._errors import LayoutError
    from ..._layouts import fused_segments

    ndim = len(tp_split)
    min_ndim = 1 if held.is_row_vector else 2
    if ndim < min_ndim:
        raise ValueError(f"{name}: expected at least {min_ndim}-D tp_split, got {tuple(tp_split)}")
    if held.is_row_vector:  # side by side in the parameter's one row
        dim, sizes = ndim - 1, tuple(int(tensor.shape[0]) for tensor in held.tensors)
    else:
        dim, sizes = ndim - 2, tuple(int(tensor.rows) for tensor in held.tensors)
    shards = int(tp_split[dim])
    names = ", ".join(tensor.name for tensor in held.tensors)
    try:
        expected = fused_segments(dim, sizes, shards)
    except LayoutError as err:
        raise ValueError(f"{name}: its HF tensors ({names}) cannot split over {shards} TP shards: {err}") from None
    if transform != expected:
        axis_label = "columns" if held.is_row_vector else "rows"
        raise ValueError(
            f"{name}: dcp orders its {axis_label} as {transform.to_json()}, but the HF layout cuts them into {names} "
            f"of {list(sizes)} {axis_label}, which over {shards} TP shards is {expected.to_json()}; the layer's "
            f"fused_segments and the model's HF layout disagree"
        )
