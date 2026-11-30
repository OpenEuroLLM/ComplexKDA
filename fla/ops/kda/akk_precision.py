"""Storage precision of KDA's within-chunk inverse Akk = (I + tril(beta K K^T decay))^-1.

By default Akk is stored in the key dtype (bf16). For an exactly marginal head (beta = 2 with a unit key: a reflection,
no decay) the bf16-stored inverse is off by a few percent (entries 1.93 for 2 on a repeated key) and the chunk-to-chunk
state transition picks up a gain of ~5 per chunk: the state explodes although the recurrence is bounded.
``set_akk_dtype(torch.float32)`` stores Akk in fp32; every product with it (forward w / u, backward wy / dqkg) then uses
Akk split into two bf16 parts (head + tail, ~16 mantissa bits): two bf16 tensor-core dots per product. Process-wide; the Triton
backward is used while it is set (the TileLang / optimized wy backwards read a bf16 Akk).
"""

import torch
import triton
import triton.language as tl

_AKK_DTYPE = None


def set_akk_dtype(dtype) -> None:
    """None (the key dtype, default) or torch.float32."""
    global _AKK_DTYPE
    if dtype not in (None, torch.float32):
        raise ValueError(f"Akk dtype: None or torch.float32, got {dtype}")
    _AKK_DTYPE = dtype


def akk_dtype(key_dtype):
    return key_dtype if _AKK_DTYPE is None else _AKK_DTYPE


def akk_fp32() -> bool:
    return _AKK_DTYPE is torch.float32


@triton.jit
def dot_akk(a, b):
    """a @ b where a has Akk's dtype. bf16: the plain dot, b cast to bf16 (as before). fp32: a split into a bf16 head
    and a bf16 tail (a ~ hi + lo, ~16 mantissa bits), b in bf16 as before: two bf16 tensor-core dots, fp32 sums."""
    if a.dtype == tl.float32:
        a_hi = a.to(tl.bfloat16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
        b16 = b.to(tl.bfloat16)
        return tl.dot(a_hi, b16) + tl.dot(a_lo, b16)
    else:
        return tl.dot(a, b.to(a.dtype))
