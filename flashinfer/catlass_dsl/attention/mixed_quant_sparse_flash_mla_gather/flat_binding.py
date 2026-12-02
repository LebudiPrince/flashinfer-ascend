"""Warm, flat GM bindings for the Catlass DSL 2.2.1 launch ABI."""
from importlib.metadata import version

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch
import torch_npu


_SUPPORTED = version('ascend-catlass-dsl') == '2.2.1'


def typed_binding(tensor):
    return from_dlpack(
        tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)
    ).mark_layout_dynamic()


class FlatBinding:
    __slots__ = ('tensor',)

    def __init__(self, tensor):
        self.tensor = tensor

    def build_memref_launch_fields(self):
        # data_ptr() already includes the current view's storage offset.
        tensor = self.tensor
        ptr, n = tensor.data_ptr(), tensor.numel()
        return (ptr, ptr, 0, n, 1, 1, 1, 1, 1, 1, 1, n, 1)


def warm_binding(tensor):
    # Preserve the DLPack export checks for subclasses, non-base NPU formats,
    # autograd/views and layouts outside the measured inference path.
    if (type(tensor) is torch.Tensor and tensor.device.type == 'npu'
            and tensor.layout is torch.strided and tensor.is_contiguous()
            and not tensor.requires_grad and not tensor.is_conj() and not tensor.is_neg()
            and torch_npu.get_npu_format(tensor) in (0, 2)):
        return FlatBinding(tensor)
    return typed_binding(tensor)


def launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    cached = cache.get(key)
    if cached is not None:
        executor, bind = cached
        return executor, tuple(map(bind, tensors)) + scalars

    typed = tuple(map(typed_binding, tensors))
    args = typed + scalars
    executor = tla.compile(kernel, *args, *constants, options=arch)
    # Check the installed layout at every new specialization before enabling it.
    fast = _SUPPORTED and all(
        callable(getattr(binding, 'build_memref_launch_fields', None)) and
        binding.build_memref_launch_fields() == FlatBinding(tensor).build_memref_launch_fields()
        for tensor, binding in zip(tensors, typed)
    )
    if limit is not None and len(cache) >= limit:
        cache.clear()
    cache[key] = (executor, warm_binding if fast else typed_binding)
    return executor, args
