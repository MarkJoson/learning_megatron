"""Narrow compatibility adapters for the pinned v0.10 tutorial runtime."""

from __future__ import annotations

import inspect

import torch


class _KwargsAsPositional(torch.nn.Module):
    """Expose tensor kwargs as positional inputs to older TE graph capture."""

    def __init__(self, module: torch.nn.Module, positional_count: int, keyword_names: tuple[str, ...]):
        super().__init__()
        self.module = module
        self.positional_count = positional_count
        self.keyword_names = keyword_names

    def forward(self, *flat_inputs):
        positional = flat_inputs[: self.positional_count]
        keyword_values = flat_inputs[self.positional_count :]
        keyword = dict(zip(self.keyword_names, keyword_values))
        return self.module(*positional, **keyword)


class _RestoreKeywordCallingConvention(torch.nn.Module):
    """Present the kwargs-aware interface expected by MCore's graph runner."""

    def __init__(self, graphed_module: torch.nn.Module, keyword_names: tuple[str, ...]):
        super().__init__()
        self.graphed_module = graphed_module
        self.keyword_names = keyword_names

    def forward(self, *args, **kwargs):
        is_first_microbatch = kwargs.pop("is_first_microbatch", None)
        flat_args = args + tuple(kwargs[name] for name in self.keyword_names)
        if is_first_microbatch is None:
            return self.graphed_module(*flat_args)
        return self.graphed_module(
            *flat_args,
            is_first_microbatch=is_first_microbatch,
        )


def install_te_cuda_graph_kwargs_compat() -> str:
    """Backport TE's ``sample_kwargs`` calling convention without faking capture.

    Transformer Engine 1.8 in NVIDIA's PyTorch 24.07 image has the same CUDA
    graph implementation used by this tutorial, but its public wrapper accepts
    tensor inputs only as positional arguments.  MCore v0.10 already calls the
    newer kwargs-aware interface.  This adapter flattens tensor kwargs before
    invoking TE's real graph capture and restores the interface for replay.
    """

    from megatron.core.transformer import cuda_graphs

    current = cuda_graphs.make_graphed_callables
    if "sample_kwargs" in inspect.signature(current).parameters:
        return "native-sample-kwargs"
    if getattr(current, "_mcore_tutorial_kwargs_compat", False):
        return "flattened-sample-kwargs"

    original = current

    def make_graphed_callables_compat(
        modules,
        sample_args,
        sample_kwargs=None,
        **capture_options,
    ):
        if isinstance(modules, (tuple, list)):
            raise TypeError("tutorial compatibility adapter expects one MCore module")
        tensor_kwargs = sample_kwargs or {}
        keyword_names = tuple(tensor_kwargs)
        adapter = _KwargsAsPositional(modules, len(sample_args), keyword_names)
        flat_sample_args = tuple(sample_args) + tuple(tensor_kwargs[name] for name in keyword_names)
        graphed = original(adapter, flat_sample_args, **capture_options)
        return _RestoreKeywordCallingConvention(graphed, keyword_names)

    make_graphed_callables_compat._mcore_tutorial_kwargs_compat = True
    cuda_graphs.make_graphed_callables = make_graphed_callables_compat
    return "flattened-sample-kwargs"
