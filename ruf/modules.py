import torch
import torch.nn as nn
import torch.nn.functional as F

from ruf.constants import Modality
from ruf import constants as const


class TokenAdapter(nn.Module):
    def __init__(self, dim: int, vocab_size: int = const.TOKEN_VOCAB):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, dim)

        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


class ByteAdapter(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.embed = nn.Embedding(const.BYTE_VOCAB, dim)

        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


class PixelAdapter(nn.Module):
    """(B, 1, 36, W) → (B, W//32, DIM) via a non-overlapping patch conv."""

    def __init__(self, dim: int):
        super().__init__()

        self.proj = nn.Conv2d(
            1,
            dim,
            kernel_size=(const.PATCH_H, const.PATCH_W),
            stride=(const.PATCH_H, const.PATCH_W),
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class SelfAttention(nn.Module):
    sin: torch.Tensor
    cos: torch.Tensor

    def __init__(
        self,
        dim: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        dropout_p: float,
        modality: Modality,
    ):
        super().__init__()

        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.max_seq_len = max_seq_len
        self.theta = theta

        self._build_rope_cache()

        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.proj_dropout = nn.Dropout(dropout_p)

        if modality == Modality.PIXEL:
            nn.init.xavier_uniform_(self.qkv_proj.weight)
            nn.init.xavier_uniform_(self.out_proj.weight)
        else:
            nn.init.normal_(self.qkv_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

    def forward(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, L, C = x.shape

        qkv = self.qkv_proj(x)  # (B, L, 3 * C)

        # einops: "b l (three num_heads head_dim) -> three b num_heads l head_dim"
        qkv = qkv.view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = torch.unbind(qkv, dim=0)  #: (B, H, L, D)

        q, k = self.apply_rope(q, k)

        if attn_mask is not None:
            # mask: (B, L), 1 indicates should attend to, 0 indicates to be masked
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(2) == 1  # (B, 1, 1, L)

        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # einops: "b num_heads l head_dim -> b l (num_heads head_dim)"
        attn_output = attn_output.transpose(1, 2).reshape(B, L, C)

        out = self.out_proj(attn_output)
        out = self.proj_dropout(out)

        return out

    def apply_rope(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        in_dtype = q.dtype

        seq_len = q.shape[2]

        q_rot = self._rotate(q, seq_len).to(in_dtype)
        k_rot = self._rotate(k, seq_len).to(in_dtype)

        return q_rot, k_rot

    def _build_rope_cache(self) -> None:
        assert self.head_dim % 2 == 0
        freq_range = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        t_range = torch.arange(self.max_seq_len, dtype=torch.float32)

        inv_freqs = 1.0 / (self.theta ** (freq_range / self.head_dim))
        freqs = torch.outer(t_range, inv_freqs)  # [t_range, head_dim/2]

        sin = torch.sin(freqs).to(torch.float32)
        cos = torch.cos(freqs).to(torch.float32)

        # align with attention shape at this point: (B, num_heads, seq_len, head_dim)
        sin = sin.view(1, 1, self.max_seq_len, self.head_dim // 2)
        cos = cos.view(1, 1, self.max_seq_len, self.head_dim // 2)

        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("cos", cos, persistent=False)

    def _rotate(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        # slice cache to current seq_len
        cos = self.cos[:, :, :seq_len, :]
        sin = self.sin[:, :, :seq_len, :]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos

        out = torch.empty_like(x)
        out[..., 0::2] = y_even
        out[..., 1::2] = y_odd

        return out


class FeedForwardNetwork(nn.Module):
    def __init__(self, dim: int, dropout_p, modality: Modality):
        super().__init__()

        self.linear_1 = nn.Linear(dim, 4 * dim, bias=False)
        self.act = nn.SiLU()
        self.dropout_1 = nn.Dropout(dropout_p)
        self.linear_2 = nn.Linear(4 * dim, dim, bias=False)
        self.dropout_2 = nn.Dropout(dropout_p)

        if modality == Modality.PIXEL:
            nn.init.xavier_uniform_(self.linear_1.weight)
            nn.init.xavier_uniform_(self.linear_2.weight)
        else:
            nn.init.normal_(self.linear_1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.linear_2.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.act(x)
        x = self.dropout_1(x)
        x = self.linear_2(x)
        x = self.dropout_2(x)

        return x


class CrossAttention(nn.Module):
    """
    Cross-attention from queries Q to keys/values KV.

    Q has shape (B, L_q, C). KV has shape (B, L_kv, C). The output has shape
    (B, L_q, C). The KV mask, when provided, has shape (B, L_kv) with 1
    indicating "attend to" and 0 indicating "masked", matching the convention
    of SelfAttention.

    Unlike SelfAttention, this layer does not apply RoPE to either side. In our
    bottleneck the queries are learned latent slots without positional meaning,
    and the keys come from encoder output that already had RoPE applied
    during the encoder's self-attention layers.
    """

    def __init__(self, dim: int, num_heads: int, modality: Modality):
        super().__init__()

        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        if modality == Modality.PIXEL:
            nn.init.xavier_uniform_(self.q_proj.weight)
            nn.init.xavier_uniform_(self.kv_proj.weight)
            nn.init.xavier_uniform_(self.out_proj.weight)
        else:
            nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.kv_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        *,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L_q, C = q.shape
        _, L_kv, _ = kv.shape

        q_proj = self.q_proj(q)  # (B, L_q, C)
        kv_proj = self.kv_proj(kv)  # (B, L_kv, 2 * C)

        # einops: "b l (num_heads head_dim) -> b num_heads l head_dim"
        q_proj = q_proj.view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)

        # einops: "b l (two num_heads head_dim) -> two b num_heads l head_dim"
        kv_proj = kv_proj.view(B, L_kv, 2, self.num_heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )
        k, v = torch.unbind(kv_proj, dim=0)  # each: (B, num_heads, L_kv, head_dim)

        if kv_mask is not None:
            # mask: (B, L_kv) where 1 means attend, 0 means masked.
            # Broadcast to (B, 1, 1, L_kv) so it applies across all heads and
            # all query positions.
            kv_mask = kv_mask.unsqueeze(1).unsqueeze(2) == 1  # (B, 1, 1, L_kv)

        attn_output = F.scaled_dot_product_attention(q_proj, k, v, attn_mask=kv_mask)

        # einops: "b num_heads l_q head_dim -> b l_q (num_heads head_dim)"
        attn_output = attn_output.transpose(1, 2).reshape(B, L_q, C)

        out = self.out_proj(attn_output)

        return out


class BottleneckCompressor(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_latents: int,
        latent_dim: int,
        dropout_p: float,
        modality: Modality,
    ):
        super().__init__()

        assert latent_dim % num_heads == 0

        # learned query latents. (L, D)
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim) * 0.02)

        self.kv_in_proj = nn.Linear(dim, latent_dim, bias=False)

        # block runs in latent_dim
        self.q_norm = nn.RMSNorm(latent_dim)
        self.kv_norm = nn.RMSNorm(latent_dim)
        self.cross_attn = CrossAttention(
            dim=latent_dim, num_heads=num_heads, modality=modality
        )

        self.ffn_norm = nn.RMSNorm(latent_dim)
        self.ffn = FeedForwardNetwork(
            latent_dim, dropout_p=dropout_p, modality=modality
        )

        if modality == Modality.PIXEL:
            nn.init.xavier_uniform_(self.kv_in_proj.weight)
        else:
            nn.init.normal_(self.kv_in_proj.weight, mean=0.0, std=0.02)

    def forward(self, encoder_out, *, attn_mask=None):
        B = encoder_out.shape[0]

        latents = self.latents.unsqueeze(0).expand(B, -1, -1)  # (B, L, latent_dim)
        encoder_kv = self.kv_in_proj(encoder_out)  # (B, L_enc, latent_dim)

        latents_normed = self.q_norm(latents)
        encoder_normed = self.kv_norm(encoder_kv)
        attn_out = self.cross_attn(latents_normed, encoder_normed, kv_mask=attn_mask)
        latents = latents + attn_out

        latents_normed = self.ffn_norm(latents)
        latents = latents + self.ffn(latents_normed)

        return latents


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        max_seq_len: int,
        rope_theta: float,
        dropout_p: float,
        modality: Modality,
    ):
        super().__init__()

        self.attn_norm = nn.RMSNorm(dim)
        self.attn = SelfAttention(
            dim,
            num_heads,
            max_seq_len=max_seq_len,
            theta=rope_theta,
            dropout_p=dropout_p,
            modality=modality,
        )

        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = FeedForwardNetwork(dim, dropout_p=dropout_p, modality=modality)

    def forward(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # self-attention with pre-normalization and residual connection
        x_normed = self.attn_norm(x)
        attn_out = self.attn(x_normed, attn_mask=attn_mask)
        x = x + attn_out

        # ffn with pre-normalization and residual connection
        x_normed = self.ffn_norm(x)
        ffn_out = self.ffn(x_normed)
        x = x + ffn_out

        return x
