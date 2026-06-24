# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenVINO exporter.

Extends `DynamoExporter` to produce an OpenVINO `ov.Model` from an `ExportedProgram`
via `openvino.convert_model`:

1. **Torch patches** (`_PATCHES["openvino"]` via `apply_patches("openvino")`): reversibly
   monkey-patch `torch` ops at tracing time so `torch.export` emits patterns that
   OpenVINO can lower correctly.
2. **FX node fixes** (`_FX_NODE_FIXES["openvino"]` via `apply_fx_node_fixes("openvino", gm)`):
   per-node in-place rewrites on the `GraphModule` to drop or replace nodes OpenVINO
   can't convert (in-place ops, complex control flow, etc.).
3. **OpenVINO conversion** (`openvino.convert_model`): converts the `ExportedProgram`
   into an `ov.Model`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

from ..utils import logging
from ..utils.import_utils import is_openvino_available, is_torch_available
from .configs import OpenVINOConfig
from .exporter_dynamo import DynamoExporter
from .utils import (
    apply_fx_node_fixes,
    apply_patches,
    register_fx_node_fix,
    register_patch,
)


if is_torch_available():
    import torch
    from torch.export import ExportedProgram

if is_openvino_available():
    import openvino as ov

if TYPE_CHECKING:
    from ..modeling_utils import PreTrainedModel


logger = logging.get_logger(__name__)


class OpenVINOExporter(DynamoExporter):
    """Exporter that converts a [`PreTrainedModel`] to an OpenVINO `ov.Model`.

    Example:

    ```python
    >>> from transformers.exporters.exporter_openvino import OpenVINOExporter, OpenVINOConfig

    >>> exporter = OpenVINOExporter()
    >>> ov_model = exporter.export(model, inputs, config=OpenVINOConfig(dynamic=True))
    >>> ov.save_model(ov_model, "model.xml")  # save manually
    >>> # or save during export:
    >>> exporter.export(model, inputs, config=OpenVINOConfig(output_path="./model_dir"))
    ```
    """

    required_packages = ["torch", "openvino"]
    tested_versions = {"torch": "2.12.0", "openvino": "2025.1.0"}

    def export(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, Any],
        config: OpenVINOConfig | dict[str, Any],
    ) -> ov.Model:
        if isinstance(config, dict):
            config = OpenVINOConfig(**config)
        elif type(config) is not OpenVINOConfig:
            raise TypeError(f"Expected config to be an OpenVINOConfig or dict, got {type(config)}")

        with apply_patches("openvino"):
            exported_program: ExportedProgram = super().export(model, sample_inputs, config=config)
            apply_fx_node_fixes("openvino", exported_program.graph_module)

        ov_model = ov.convert_model(exported_program)
        # Extract num_kv_heads from model config for fixing state variable shapes
        num_kv_heads = getattr(model.config, "num_key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = getattr(model.config, "num_attention_heads", None)
        ov_model = _make_stateful(ov_model, num_kv_heads=num_kv_heads)

        if config.output_path is not None:
            ov.save_model(ov_model, config.output_path, compress_to_fp16=config.compress_to_fp16)

        return ov_model


# ── Stateful model transformation ──────────────────────────────────────────────
# OpenVINO GenAI expects a stateful model where KV cache is managed internally
# (as Variable/ReadValue/Assign ops) rather than as explicit graph I/O. The
# `make_stateful` transformation pairs up cache inputs with their corresponding
# outputs and converts them into internal state.


def _make_stateful(ov_model: ov.Model, num_kv_heads: int | None = None) -> ov.Model:
    """Convert KV cache inputs/outputs into internal state for OpenVINO GenAI compatibility.

    After torch.export + openvino.convert_model, the KV cache tensors appear as:
      - Inputs: known non-cache inputs (input_ids, attention_mask, position_ids) followed
        by the flattened cache tensors (one per layer per K/V).
      - Outputs: logits tensor followed by updated cache tensors in the same order.

    This function identifies cache I/O by shape (rank-4 [B,H,S,D]) and pairs them
    positionally, then applies the stateful transformation and adds a beam_idx input.
    """
    from openvino._offline_transformations import apply_make_stateful_transformation

    # Identify non-cache inputs (rank != 4) and cache inputs (rank == 4)
    _NON_CACHE_INPUTS = {"input_ids", "attention_mask", "position_ids"}
    cache_inputs = []
    for inp in ov_model.inputs:
        name = inp.get_any_name()
        if name in _NON_CACHE_INPUTS:
            continue
        shape = inp.get_partial_shape()
        if len(shape) == 4:
            cache_inputs.append(inp)

    # Identify cache outputs (rank == 4, skip the logits output which is rank 2-3)
    cache_outputs = []
    for out in ov_model.outputs:
        shape = out.get_partial_shape()
        if len(shape) == 4:
            cache_outputs.append(out)

    if not cache_inputs or len(cache_inputs) != len(cache_outputs):
        logger.warning(
            f"Cannot make stateful: found {len(cache_inputs)} cache inputs and "
            f"{len(cache_outputs)} cache outputs — counts must match."
        )
        return ov_model

    # Rename inputs/outputs to standard past_key_values pattern before making stateful
    num_layers = len(cache_inputs) // 2
    for i, (inp, out) in enumerate(zip(cache_inputs, cache_outputs)):
        layer_idx = i // 2
        kv_type = "key" if i % 2 == 0 else "value"
        inp.get_tensor().set_names({f"past_key_values.{layer_idx}.{kv_type}"})
        out.get_tensor().set_names({f"present.{layer_idx}.{kv_type}"})

    # Build the {input_name: output_name} mapping
    kv_pairs = {}
    for i in range(len(cache_inputs)):
        layer_idx = i // 2
        kv_type = "key" if i % 2 == 0 else "value"
        kv_pairs[f"past_key_values.{layer_idx}.{kv_type}"] = f"present.{layer_idx}.{kv_type}"

    apply_make_stateful_transformation(ov_model, kv_pairs)

    # Fix state variable shapes: num_kv_heads (dim 1) must be fixed so the runtime
    # initializes state as [batch, num_kv_heads, 0, head_dim] rather than
    # [batch, 0, 0, head_dim] which breaks the Concat with new KV values.
    if num_kv_heads is not None:
        for variable in ov_model.get_variables():
            info = variable.get_info()
            shape = info.data_shape
            if len(shape) == 4:
                head_dim_val = shape[3].get_length() if not shape[3].is_dynamic else 64
                info.data_shape = ov.PartialShape([shape[0], num_kv_heads, -1, head_dim_val])
                variable.update(info)

    # Rename the logits output to match GenAI's expected name
    for out in ov_model.outputs:
        shape = out.get_partial_shape()
        if len(shape) == 3:  # [batch, seq, vocab_size] — the logits output
            out.get_tensor().set_names({"logits"})
            break

    # Add beam_idx input for beam search support (i32 per GenAI contract)
    beam_idx = ov.opset13.parameter(shape=ov.PartialShape([-1]), dtype=ov.Type.i32, name="beam_idx")
    beam_idx.output(0).get_tensor().set_names({"beam_idx"})
    ov_model.add_parameters([beam_idx])

    # GenAI sends i64 for input_ids/attention_mask/position_ids, i32 for beam_idx.
    # ov.convert_model may lower i64 parameters to i32 — restore them to i64 using
    # PrePostProcessor to safely insert Convert nodes at the boundary.
    from openvino.preprocess import PrePostProcessor

    ppp = PrePostProcessor(ov_model)
    for i, model_input in enumerate(ov_model.inputs):
        name = model_input.get_any_name()
        if name == "beam_idx":
            continue
        if model_input.get_element_type() == ov.Type.i32:
            ppp.input(i).tensor().set_element_type(ov.Type.i64)
    ov_model = ppp.build()

    logger.info(
        f"Made model stateful with {num_layers} layers ({len(kv_pairs)} KV cache pairs). "
        f"Final model has {len(ov_model.inputs)} inputs."
    )
    return ov_model


# ── Stage 1: Torch patches ─────────────────────────────────────────────────────
# Each `_patch_*(original)` factory is registered via `@register_patch("openvino", path)`.
# These handle ops that OpenVINO's conversion cannot lower from the ExportedProgram.


@register_patch("openvino", "torch.roll", "torch.Tensor.roll")
def _patch_roll(original):
    """Decompose torch.roll into slice + cat for OpenVINO compatibility.

    OpenVINO's torch.export path may not handle torch.roll with dynamic shifts.
    Decompose into explicit slice and concatenation.
    """

    def patch(input, shifts, dims=None):
        if dims is None:
            flat = input.reshape(-1)
            result = _do_roll(flat, shifts if isinstance(shifts, int) else shifts[0], 0)
            return result.reshape(input.shape)
        if isinstance(shifts, int):
            shifts = (shifts,)
        if isinstance(dims, int):
            dims = (dims,)
        result = input
        for shift, dim in zip(shifts, dims):
            result = _do_roll(result, shift, dim)
        return result

    def _do_roll(tensor, shift, dim):
        size = tensor.size(dim)
        # Normalize shift to [0, size)
        shift = shift % size
        if shift == 0:
            return tensor
        return torch.cat(
            [tensor.narrow(dim, size - shift, shift), tensor.narrow(dim, 0, size - shift)],
            dim=dim,
        )

    return patch


# ── Stage 2: FX node fixes ─────────────────────────────────────────────────────
# Per-node in-place rewrites applied after torch.export and before openvino.convert_model.


@register_fx_node_fix("openvino")
def _fix_cat_with_empty_tensors(gm: torch.fx.GraphModule, node: torch.fx.Node) -> bool:
    """Remove empty (numel==0) inputs from aten.cat nodes.

    During prefill the KV cache is empty — torch.export traces a `cat([empty_0d, new_kv], dim=-2)`
    where the empty tensor has shape [0] (rank 1). OpenVINO's Concat requires all inputs to have
    matching rank, so concatenating a rank-1 [0] tensor with a rank-4 [B,H,S,D] tensor fails.
    PyTorch treats this as a no-op concat; we replicate that by stripping the empty inputs.
    """
    if node.target not in (torch.ops.aten.cat.default,):
        return False
    tensors_arg = node.args[0]
    if not isinstance(tensors_arg, (list, tuple)):
        return False
    non_empty = []
    for inp in tensors_arg:
        if not hasattr(inp, "meta"):
            non_empty.append(inp)
            continue
        val = inp.meta.get("val")
        if isinstance(val, torch.Tensor) and val.numel() == 0:
            continue
        non_empty.append(inp)
    if len(non_empty) == len(tensors_arg):
        return False
    if len(non_empty) == 1:
        node.replace_all_uses_with(non_empty[0])
        gm.graph.erase_node(node)
    else:
        node.args = (non_empty,) + node.args[1:]
    return True


@register_fx_node_fix("openvino")
def _fix_inplace_ops(gm: torch.fx.GraphModule, node: torch.fx.Node) -> bool:
    """Replace in-place aten ops with their out-of-place equivalents.

    OpenVINO conversion does not support in-place operations on tensors.
    """
    _INPLACE_TO_FUNCTIONAL = {
        torch.ops.aten.add_.Tensor: torch.ops.aten.add.Tensor,
        torch.ops.aten.mul_.Tensor: torch.ops.aten.mul.Tensor,
        torch.ops.aten.sub_.Tensor: torch.ops.aten.sub.Tensor,
        torch.ops.aten.div_.Tensor: torch.ops.aten.div.Tensor,
        torch.ops.aten.copy_.default: torch.ops.aten.clone.default,
    }
    if node.target not in _INPLACE_TO_FUNCTIONAL:
        return False
    node.target = _INPLACE_TO_FUNCTIONAL[node.target]
    return True
