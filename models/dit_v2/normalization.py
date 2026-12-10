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

from typing import Callable, Optional
from diffusers.models.normalization import RMSNorm
import torch
from torch import nn


# ── Apex fallbacks (apex not available on Windows) ───────────────────────────
try:
    from apex.normalization import FusedRMSNorm as _FusedRMSNorm
    from apex.normalization import FusedLayerNorm as _FusedLayerNorm
    _has_apex = True
except ImportError:
    _has_apex = False

    class _FusedRMSNorm(nn.Module):
        """Pure-PyTorch drop-in for apex FusedRMSNorm."""
        def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
            super().__init__()
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            self.normalized_shape = normalized_shape
            self.eps = eps
            if elementwise_affine:
                self.weight = nn.Parameter(torch.ones(normalized_shape))
            else:
                self.register_parameter("weight", None)

        def forward(self, x):
            rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            x = x * rms
            if self.weight is not None:
                x = x * self.weight
            return x

    class _FusedLayerNorm(nn.Module):
        """Pure-PyTorch drop-in for apex FusedLayerNorm."""
        def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
            super().__init__()
            self.ln = nn.LayerNorm(normalized_shape, eps=eps,
                                   elementwise_affine=elementwise_affine)

        def forward(self, x):
            return self.ln(x)

# (dim: int, eps: float, elementwise_affine: bool)
norm_layer_type = Callable[[int, float, bool], nn.Module]


def get_norm_layer(norm_type: Optional[str]) -> norm_layer_type:

    def _norm_layer(dim: int, eps: float, elementwise_affine: bool):
        if norm_type is None:
            return nn.Identity()

        if norm_type == "layer":
            return nn.LayerNorm(
                normalized_shape=dim,
                eps=eps,
                elementwise_affine=elementwise_affine,
            )

        if norm_type == "rms":
            return RMSNorm(
                dim=dim,
                eps=eps,
                elementwise_affine=elementwise_affine,
            )

        if norm_type == "fusedln":
            return _FusedLayerNorm(
                normalized_shape=dim,
                elementwise_affine=elementwise_affine,
                eps=eps,
            )

        if norm_type == "fusedrms":
            return _FusedRMSNorm(
                normalized_shape=dim,
                elementwise_affine=elementwise_affine,
                eps=eps,
            )

        raise NotImplementedError(f"{norm_type} is not supported")

    return _norm_layer
