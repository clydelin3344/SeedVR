# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

import torch
import torch.nn.functional as F

from torch import nn

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
    _has_flash_attn = True
except ImportError:
    _has_flash_attn = False

def _varlen_sdpa_fallback(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs):
    """Fallback for flash_attn_varlen_func using PyTorch SDPA (packed varlen → padded batch)."""
    batch_size = len(cu_seqlens_q) - 1
    num_heads = q.shape[1]
    head_dim = q.shape[2]

    q_lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist()
    k_lens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).tolist()

    q_padded = q.new_zeros(batch_size, max_seqlen_q, num_heads, head_dim)
    k_padded = k.new_zeros(batch_size, max_seqlen_k, num_heads, head_dim)
    v_padded = v.new_zeros(batch_size, max_seqlen_k, num_heads, head_dim)

    for i in range(batch_size):
        qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
        ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
        q_padded[i, :q_lens[i]] = q[qs:qe]
        k_padded[i, :k_lens[i]] = k[ks:ke]
        v_padded[i, :k_lens[i]] = v[ks:ke]

    # (batch, heads, seq, head_dim) for SDPA
    q_padded = q_padded.transpose(1, 2)
    k_padded = k_padded.transpose(1, 2)
    v_padded = v_padded.transpose(1, 2)

    # key padding mask: True = attend, False = ignore padding
    key_mask = torch.zeros(batch_size, 1, 1, max_seqlen_k, dtype=torch.bool, device=q.device)
    for i, kl in enumerate(k_lens):
        key_mask[i, 0, 0, :kl] = True
    attn_mask = torch.zeros(batch_size, 1, 1, max_seqlen_k, dtype=q.dtype, device=q.device)
    attn_mask.masked_fill_(~key_mask, float("-inf"))

    out = F.scaled_dot_product_attention(q_padded, k_padded, v_padded, attn_mask=attn_mask)
    # out: (batch, heads, seq_q, head_dim) → (batch, seq_q, heads, head_dim)
    out = out.transpose(1, 2)

    result = torch.zeros_like(q)
    for i in range(batch_size):
        qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
        result[qs:qe] = out[i, :q_lens[i]]
    return result

def flash_attn_varlen_func(*args, **kwargs):
    if _has_flash_attn:
        return _flash_attn_varlen_func(*args, **kwargs)
    return _varlen_sdpa_fallback(*args, **kwargs)

class TorchAttention(nn.Module):
    def tflops(self, args, kwargs, output) -> float:
        assert len(args) == 0 or len(args) > 2, "query, key should both provided by args / kwargs"
        q = kwargs.get("query") or args[0]
        k = kwargs.get("key") or args[1]
        b, h, sq, d = q.shape
        b, h, sk, d = k.shape
        return b * h * (4 * d * (sq / 1e6) * (sk / 1e6))

    def forward(self, *args, **kwargs):
        return F.scaled_dot_product_attention(*args, **kwargs)


class FlashAttentionVarlen(nn.Module):
    def tflops(self, args, kwargs, output) -> float:
        cu_seqlens_q = kwargs["cu_seqlens_q"]
        cu_seqlens_k = kwargs["cu_seqlens_k"]
        _, h, d = output.shape
        seqlens_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]) / 1e6
        seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]) / 1e6
        return h * (4 * d * (seqlens_q * seqlens_k).sum())

    def forward(self, *args, **kwargs):
        kwargs["deterministic"] = torch.are_deterministic_algorithms_enabled()
        return flash_attn_varlen_func(*args, **kwargs)
