"""The default network of :class:`~cleverly.learners.torch.TDTransformer` (roadmap X94 part (c)).

Defining an ``nn.Module`` subclass imports PyTorch, so this module imports it at the top and is
private: :mod:`cleverly.learners.torch` exports :class:`TDTransformerModule` through a
module-level ``__getattr__`` that imports this module on first access, and
``import cleverly.learners.torch`` still works without PyTorch.

Every weight is drawn from the fit's generator (:func:`~cleverly.learners.torch._core.linear_layer`
and :func:`_normal_embedding`), and no layer has dropout, so building and training the default
network neither reads nor moves torch's global generator.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ._core import linear_layer
from .transformer import JointHeads, JointSpec, TokenBatch

__all__ = ["CausalEncoder", "TDTransformerModule"]

#: Token types: the baseline token, then the covariate, treatment, censoring and outcome
#: tokens of each node.
N_TYPES = 5


def _normal_embedding(count: int, width: int, generator: Any) -> nn.Embedding:
    """An embedding table drawn from ``N(0, 0.02^2)`` with ``generator``."""
    table = nn.utils.skip_init(nn.Embedding, count, width, dtype=torch.float32)
    with torch.no_grad():
        table.weight.normal_(0.0, 0.02, generator=generator)
    return table


def _layer_norm(width: int) -> nn.LayerNorm:
    """A layer norm at its deterministic start: unit scale, zero shift."""
    return nn.LayerNorm(width, dtype=torch.float32)


class _Block(nn.Module):
    """One pre-norm transformer block: masked multi-head self-attention, then a ReLU MLP."""

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        width = spec.d_model
        self.n_heads = spec.n_heads
        self.norm_attention = _layer_norm(width)
        self.qkv = linear_layer(torch, width, 3 * width, generator)
        self.out = linear_layer(torch, width, width, generator)
        self.norm_mlp = _layer_norm(width)
        self.up = linear_layer(torch, width, spec.d_ff, generator)
        self.down = linear_layer(torch, spec.d_ff, width, generator)

    def forward(self, x: torch.Tensor, additive: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        head = width // self.n_heads
        q, k, v = self.qkv(self.norm_attention(x)).split(width, dim=-1)
        q = q.view(batch, length, self.n_heads, head).transpose(1, 2)
        k = k.view(batch, length, self.n_heads, head).transpose(1, 2)
        v = v.view(batch, length, self.n_heads, head).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / head**0.5 + additive
        mixed = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(mixed)
        return x + self.down(torch.relu(self.up(self.norm_mlp(x))))


class CausalEncoder(nn.Module):
    """The default body: ``spec.n_layers`` pre-norm blocks and a final layer norm.

    It is called as ``nn.TransformerEncoder`` is, ``encoder(x, mask=mask, is_causal=True)``,
    with ``x`` of shape ``(b, S, d_model)`` and ``mask`` the additive ``(b * n_heads, S, S)``
    mask, ``-inf`` where a query may not read a key.  It honours ``mask`` exactly; the mask
    :class:`TDTransformerModule` passes is already causal, so ``is_causal`` is accepted and not
    read.

    Parameters
    ----------
    spec : JointSpec
        The shapes and sizes.
    generator : torch.Generator
        The fit's generator, which draws every weight.
    """

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.n_heads = spec.n_heads
        self.blocks = nn.ModuleList(_Block(spec, generator) for _ in range(spec.n_layers))
        self.norm = _layer_norm(spec.d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, is_causal: bool = False
    ) -> torch.Tensor:  # numpydoc ignore=PR01,RT01
        """Encode ``x`` under ``mask``."""
        batch, length, _ = x.shape
        if mask is None:
            additive = torch.zeros((batch, self.n_heads, length, length), dtype=x.dtype)
        else:
            additive = mask.reshape(batch, self.n_heads, length, length)
        for block in self.blocks:
            x = block(x, additive)
        return self.norm(x)


class TDTransformerModule(nn.Module):
    """The package's Deep LTMLE network: embeddings, a causal encoder and three head groups.

    Each token is a linear embedding of its values plus a learned type embedding and a learned
    node embedding (Shirakawa et al. 2024, eq. (15)).  The encoder sees the package-built
    ``TokenBatch.attention`` intersected with the causal mask, so a position reads only itself
    and earlier visible tokens whatever mask it is handed.  The heads give, at every token,
    the logits of each regimen's and horizon's sequential mean, the treatment logit and the
    censoring logit; the learner reads each at the positions of the joint construction.

    Parameters
    ----------
    spec : JointSpec
        The shapes and sizes.
    generator : torch.Generator
        The fit's generator, which draws every weight of the default parts.
    encoder : torch.nn.Module or None
        The body.  ``None`` builds :class:`CausalEncoder`.  A user encoder is called as
        ``encoder(x, mask=mask, is_causal=True)``, the signature of
        ``torch.nn.TransformerEncoder`` with ``batch_first=True``, and should honour ``mask``;
        the learner's causality probe refuses one that does not.
    """

    def __init__(self, spec: JointSpec, generator: Any, *, encoder: Any = None) -> None:
        super().__init__()
        self.spec = spec
        self.embed = linear_layer(torch, spec.token_width, spec.d_model, generator)
        self.type_embedding = _normal_embedding(N_TYPES, spec.d_model, generator)
        self.node_embedding = _normal_embedding(spec.n_nodes + 1, spec.d_model, generator)
        self.encoder = CausalEncoder(spec, generator) if encoder is None else encoder
        self.q_head = linear_layer(
            torch, spec.d_model, spec.n_regimens * spec.n_horizons, generator
        )
        self.treatment_head = linear_layer(torch, spec.d_model, 1, generator)
        self.censoring_head = linear_layer(torch, spec.d_model, 1, generator)

    def forward(self, batch: TokenBatch) -> JointHeads:  # numpydoc ignore=PR01,RT01
        """The heads at every token of ``batch``."""
        values = batch.values
        size, length, _ = values.shape
        x = (
            self.embed(values)
            + self.type_embedding(batch.type_index)[None]
            + self.node_embedding(batch.node_index)[None]
        )
        causal = torch.ones((length, length), dtype=torch.bool, device=values.device).tril()
        allowed = batch.attention.to(torch.bool) & causal[None]
        additive = torch.zeros(allowed.shape, dtype=x.dtype, device=values.device)
        additive = additive.masked_fill(~allowed, float("-inf"))
        mask = additive.repeat_interleave(self.spec.n_heads, dim=0)
        hidden = self.encoder(x, mask=mask, is_causal=True)
        q = self.q_head(hidden).reshape(size, length, self.spec.n_regimens, self.spec.n_horizons)
        return JointHeads(
            q=q,
            treatment=self.treatment_head(hidden)[..., 0],
            censoring=self.censoring_head(hidden)[..., 0],
            hidden=hidden,
        )
