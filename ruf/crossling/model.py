import torch
import torch.nn as nn

from ruf import constants as const
from ruf import modules as m


class CrossLingualBottleneckEncoder(nn.Module):
    def __init__(
        self,
        modality: const.Modality,
        dim: int,
        num_heads: int,
        bottleneck_l: int,
        bottleneck_d: int,
        num_enc_layers: int,
        dropout_p: float,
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

    def forward(self, x: torch.Tensor, *, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.adapter(x)

        for block in self.encoder:
            h = block(h, attn_mask=attn_mask)

        h = self.encoder_norm(h)

        latent = self.bottleneck(h, attn_mask=attn_mask)

        return latent.flatten(start_dim=1)
