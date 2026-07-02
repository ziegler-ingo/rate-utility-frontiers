import torch
import torch.nn as nn

from ruf import constants as const
from ruf import modules as m


class LatentToSequenceReadout(nn.Module):
    def __init__(
        self,
        *,
        max_source_rate: int,
        dim: int,
        latent_dim: int,
        num_heads: int,
        dropout_p: float,
        modality: const.Modality,
    ):
        super().__init__()

        self.output_queries = nn.Parameter(torch.randn(max_source_rate, dim) * 0.02)

        self.latent_proj = nn.Linear(latent_dim, dim, bias=False)

        self.q_norm = nn.RMSNorm(dim)
        self.kv_norm = nn.RMSNorm(dim)

        self.cross_attn = m.CrossAttention(
            dim=dim, num_heads=num_heads, modality=modality
        )

        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = m.FeedForwardNetwork(dim, dropout_p=dropout_p, modality=modality)

        nn.init.normal_(self.latent_proj.weight, std=0.02)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B = latent.shape[0]

        q = self.output_queries.unsqueeze(0).expand(B, -1, -1)
        kv = self.latent_proj(latent)

        attn_out = self.cross_attn(
            self.q_norm(q),
            self.kv_norm(kv),
            kv_mask=None,
        )
        q = q + attn_out

        q = q + self.ffn(self.ffn_norm(q))

        return q


class BottleneckEncoder(nn.Module):
    def __init__(
        self,
        modality: const.Modality,
        dim: int,
        num_heads: int,
        bottleneck_l: int,
        bottleneck_d: int,
        num_enc_layers: int,
        dropout_p: float,
        max_source_rate: int,
        vocab_size: int | None = None,
    ):
        super().__init__()

        self.modality = modality

        match modality:
            case const.Modality.TOKEN:
                tok_vocab = vocab_size if vocab_size is not None else const.TOKEN_VOCAB
                self.adapter: nn.Module = m.TokenAdapter(dim=dim, vocab_size=tok_vocab)
            case const.Modality.BYTE:
                self.adapter = m.ByteAdapter(dim=dim)
            case const.Modality.PIXEL:
                self.adapter = m.PixelAdapter(dim=dim)

        self.encoder = nn.ModuleList(
            [
                m.TransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    max_seq_len=const.MAX_SEQ_LEN,
                    rope_theta=const.ROPE_THETA,
                    dropout_p=dropout_p,
                    modality=modality,
                )
                for _ in range(num_enc_layers)
            ]
        )
        self.encoder_norm = nn.RMSNorm(dim)

        latent_heads = max(1, bottleneck_d // 16)
        self.bottleneck = m.BottleneckCompressor(
            dim=dim,
            num_heads=latent_heads,
            num_latents=bottleneck_l,
            latent_dim=bottleneck_d,
            dropout_p=dropout_p,
            modality=modality,
        )

        self.readout = LatentToSequenceReadout(
            max_source_rate=max_source_rate,
            dim=dim,
            latent_dim=bottleneck_d,
            num_heads=num_heads,
            dropout_p=dropout_p,
            modality=modality,
        )

    def forward(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.adapter(x)

        # full pre-transformer adapter sequence target, not pooled
        target_seq = h.detach()  # (B, T, dim)
        target = target_seq * attn_mask.unsqueeze(-1).type_as(target_seq)
        target = target.flatten(start_dim=1)  # (B, T * dim)

        for block in self.encoder:
            h = block(h, attn_mask=attn_mask)

        h = self.encoder_norm(h)

        latent = self.bottleneck(h, attn_mask=attn_mask)  # (B, L, bottleneck_d)

        query_seq = self.readout(latent)  # (B, T, dim)

        query = query_seq.flatten(start_dim=1)  # (B, T * dim)

        return query, target
