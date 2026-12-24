"""Pure-GPU MUSA FP64 compatibility shims for MUSA 5.3.0 / muDNN v3500.

On MUSA 5.3.0 (torch_musa 2.9.1.post2), muDNN v3500 does not yet support
float64 (DOUBLE) for a handful of elementwise operators (``where``,
``minimum``, ``maximum``, ``clamp``, ``addcmul``, ``exp``, ``log``,
``log2``, ``sqrt``).  These shims keep all computation on the MUSA GPU in
full IEEE-754 float64 precision (with full autograd support) and only
activate when inputs are ``float64`` tensors on a ``musa`` device.
"""

from __future__ import annotations

import math
from typing import Any

import torch

_PATCHED = False
_LN2 = math.log(2.0)
_SQRT2 = math.sqrt(2.0)


def _is_musa_fp64(*tensors: Any) -> bool:
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type == "musa" and t.dtype == torch.float64:
            return True
    return False


def _unbroadcast(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(target_shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


class _MusaFP64Where(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cond: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond_b, x_b, y_b = torch.broadcast_tensors(cond, x, y)
        ctx.save_for_backward(cond_b)
        ctx.x_shape = x.shape
        ctx.y_shape = y.shape
        mask = -cond_b.to(torch.int64)
        res_i = (x_b.contiguous().view(torch.int64) & mask) | (
            y_b.contiguous().view(torch.int64) & (~mask)
        )
        return res_i.view(torch.float64)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (cond_b,) = ctx.saved_tensors
        mask = -cond_b.to(torch.int64)
        g_i = grad_output.contiguous().view(torch.int64)
        gx = (g_i & mask).view(torch.float64)
        gy = (g_i & (~mask)).view(torch.float64)
        return None, _unbroadcast(gx, ctx.x_shape), _unbroadcast(gy, ctx.y_shape)


def _fp64_where(cond: torch.Tensor, x: Any, y: Any) -> torch.Tensor:
    ref = x if isinstance(x, torch.Tensor) else y
    device = ref.device if isinstance(ref, torch.Tensor) else cond.device
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float64, device=device)
    elif x.dtype != torch.float64:
        x = x.to(dtype=torch.float64)
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y, dtype=torch.float64, device=device)
    elif y.dtype != torch.float64:
        y = y.to(dtype=torch.float64)
    return _MusaFP64Where.apply(cond.to(dtype=torch.bool, device=device), x, y)


def _fp64_minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cond = (a <= b) | torch.isnan(a)
    return _fp64_where(cond, a, b)


def _fp64_maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cond = (a >= b) | torch.isnan(a)
    return _fp64_where(cond, a, b)


def _fp64_exp(x: torch.Tensor) -> torch.Tensor:
    # Range reduction: x = k * ln(2) + r, |r| <= ln(2)
    k = (x / _LN2).to(torch.int64)
    pow2k = ((k + 1023) << 52).view(torch.float64)
    r = x - k.to(torch.float64) * _LN2
    y = torch.ones_like(r)
    for n in range(15, 0, -1):
        y = 1.0 + y * (r / n)
    return pow2k * y


def _fp64_log(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int64)
    e = ((bits >> 52) & 0x7FF) - 1023
    m = ((bits & 0x000FFFFFFFFFFFFF) | (1023 << 52)).view(torch.float64)
    gt = m > _SQRT2
    m = m * (1.0 - 0.5 * gt.to(torch.float64))
    e = e + gt.to(torch.int64)
    u = (m - 1.0) / (m + 1.0)
    u2 = u * u
    s = torch.full_like(u, 1.0 / 15.0)
    for d in (13, 11, 9, 7, 5, 3, 1):
        s = (1.0 / d) + s * u2
    ln_m = 2.0 * u * s
    return e.to(torch.float64) * _LN2 + ln_m


class _MusaFP64Exp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        out = _fp64_exp(x)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (out,) = ctx.saved_tensors
        return grad_output * out


class _MusaFP64Log(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _fp64_log(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        return grad_output / x


class _MusaFP64Log2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _fp64_log(x) / _LN2

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        return grad_output / (x * _LN2)


def install_musa_fp64_shims() -> None:
    """Install idempotent MUSA FP64 operator shims when ``torch_musa`` is active."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        return

    _PATCHED = True

    _orig_where = torch.where
    _orig_minimum = torch.minimum
    _orig_maximum = torch.maximum
    _orig_clamp = torch.clamp
    _orig_addcmul = torch.addcmul
    _orig_exp = torch.exp
    _orig_tensor_exp = torch.Tensor.exp
    _orig_log = torch.log
    _orig_tensor_log = torch.Tensor.log
    _orig_log2 = torch.log2
    _orig_tensor_log2 = torch.Tensor.log2
    _orig_sqrt = torch.sqrt
    _orig_tensor_sqrt = torch.Tensor.sqrt
    _orig_einsum = torch.einsum

    def _patched_where(condition, *args, **kwargs):
        if len(args) == 2 and not kwargs and _is_musa_fp64(args[0], args[1]):
            return _fp64_where(condition, args[0], args[1])
        return _orig_where(condition, *args, **kwargs)

    def _patched_minimum(input, other, *, out=None):
        if out is None and _is_musa_fp64(input, other):
            return _fp64_minimum(input, other)
        return _orig_minimum(input, other, out=out)

    def _patched_maximum(input, other, *, out=None):
        if out is None and _is_musa_fp64(input, other):
            return _fp64_maximum(input, other)
        return _orig_maximum(input, other, out=out)

    def _patched_clamp(input, min=None, max=None, *, out=None):
        if out is None and _is_musa_fp64(input, min, max):
            res = input
            if min is not None:
                min_t = (
                    min
                    if isinstance(min, torch.Tensor)
                    else torch.as_tensor(min, dtype=torch.float64, device=input.device)
                )
                res = _fp64_maximum(res, min_t.to(dtype=torch.float64))
            if max is not None:
                max_t = (
                    max
                    if isinstance(max, torch.Tensor)
                    else torch.as_tensor(max, dtype=torch.float64, device=input.device)
                )
                res = _fp64_minimum(res, max_t.to(dtype=torch.float64))
            return res
        return _orig_clamp(input, min=min, max=max, out=out)

    def _patched_addcmul(input, tensor1, tensor2, *, value=1, out=None):
        if out is None and _is_musa_fp64(input, tensor1, tensor2):
            prod = tensor1 * tensor2
            return input + (prod if value == 1 else value * prod)
        return _orig_addcmul(input, tensor1, tensor2, value=value, out=out)

    def _patched_exp(input, *, out=None):
        if out is None and _is_musa_fp64(input):
            return _MusaFP64Exp.apply(input)
        return _orig_exp(input, out=out)

    def _patched_tensor_exp(self):
        if _is_musa_fp64(self):
            return _MusaFP64Exp.apply(self)
        return _orig_tensor_exp(self)

    def _patched_log(input, *, out=None):
        if out is None and _is_musa_fp64(input):
            return _MusaFP64Log.apply(input)
        return _orig_log(input, out=out)

    def _patched_tensor_log(self):
        if _is_musa_fp64(self):
            return _MusaFP64Log.apply(self)
        return _orig_tensor_log(self)

    def _patched_log2(input, *, out=None):
        if out is None and _is_musa_fp64(input):
            return _MusaFP64Log2.apply(input)
        return _orig_log2(input, out=out)

    def _patched_tensor_log2(self):
        if _is_musa_fp64(self):
            return _MusaFP64Log2.apply(self)
        return _orig_tensor_log2(self)

    def _patched_sqrt(input, *, out=None):
        if out is None and _is_musa_fp64(input):
            return input.pow(0.5)
        return _orig_sqrt(input, out=out)

    def _patched_tensor_sqrt(self):
        if _is_musa_fp64(self):
            return self.pow(0.5)
        return _orig_tensor_sqrt(self)

    def _patched_einsum(equation, *operands):
        if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
            ops = tuple(operands[0])
        else:
            ops = operands
        if isinstance(equation, str) and _is_musa_fp64(*ops):
            eq = equation.replace(" ", "")
            if eq == "j,jbf->bf" and len(ops) == 2:
                return (ops[0][:, None, None] * ops[1]).sum(dim=0)
            if eq == "b,s,sbf->bf" and len(ops) == 3:
                return ops[0][:, None] * (ops[1][:, None, None] * ops[2]).sum(dim=0)
            if eq == "b,cs,sbf->cbf" and len(ops) == 3:
                # ops[0]: (b,), ops[1]: (c, s), ops[2]: (s, b, f)
                return ops[0][None, :, None] * (
                    ops[1][:, :, None, None] * ops[2][None, :, :, :]
                ).sum(dim=1)
        return _orig_einsum(equation, *operands)

    torch.where = _patched_where
    torch.minimum = _patched_minimum
    torch.maximum = _patched_maximum
    torch.clamp = _patched_clamp
    torch.addcmul = _patched_addcmul
    torch.exp = _patched_exp
    torch.Tensor.exp = _patched_tensor_exp
    torch.log = _patched_log
    torch.Tensor.log = _patched_tensor_log
    torch.log2 = _patched_log2
    torch.Tensor.log2 = _patched_tensor_log2
    torch.sqrt = _patched_sqrt
    torch.Tensor.sqrt = _patched_tensor_sqrt
    torch.einsum = _patched_einsum
