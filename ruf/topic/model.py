import torch
import torch.nn as nn

from ruf import modules as m
from ruf import constants as const


class ClassifierHead(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int):
        super().__init__()

        self.norm = nn.RMSNorm(latent_dim)
        self.proj = nn.Linear(latent_dim, num_classes)

        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: (B, bottleneck_l, dim)
        pooled = latent.mean(dim=1)
        pooled = self.norm(pooled)

        return self.proj(pooled)


class PredictiveUtilityClassifier(nn.Module):
    def __init__(
        self,
        modality: const.Modality,
        dim: int,
        num_heads: int,
        bottleneck_l: int,
        bottleneck_d: int,
        num_enc_layers: int,
        dropout_p: float,
        num_classes: int = const.SIB200_NUM_CLASSES,
        vocab_size: int | None = None,
    ):
        super().__init__()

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

        self.head = ClassifierHead(latent_dim=bottleneck_d, num_classes=num_classes)

    def forward(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.adapter(x)

        for block in self.encoder:
            h = block(h, attn_mask=attn_mask)

        h = self.encoder_norm(h)

        h = self.bottleneck(h, attn_mask=attn_mask)

        out = self.head(h)

        return out
