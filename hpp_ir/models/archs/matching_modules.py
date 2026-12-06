"""Cross-Layer Prompt Component (CLPC) -- Sec. III-B / Eq. (2)-(4) of the paper.

The CLPC sits in the encoder-decoder skip connections. It turns the degradation priors
preserved by the DFPM into input-conditioned prompts and fuses them with the encoder
features, so that the decoder receives restoration-oriented context instead of blindly
transferred features.

Two complementary branches are combined for every skip level, which corresponds to the
Prompt Composition / Prompt Fusion behaviour described in the paper:

* ``SpAttention`` -- a Multi-Dconv Head Transposed Attention block. It models
  cross-channel, spatial-context aware prompt responses (the "prompt + feature"
  refinement of Eq. 4), and is applied to the encoder features of that level.
* ``ChAttention`` -- an efficient channel-wise prompt recalibration with a 1-D
  convolution of kernel size 3 over the channel descriptor, which highlights the
  channels that carry weather statistics.

The two responses are summed to form the prompt that is handed to the decoder.
"""

import torch
import torch.nn as nn
from einops import rearrange


class SpAttention(nn.Module):
    """Multi-Dconv Head Transposed Attention (MDTA) with a residual query path.

    Complexity is linear in the number of pixels because the attention map is computed
    across channels rather than across the spatial dimension.
    """

    def __init__(self, dim, num_heads, bias):
        super(SpAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones((num_heads, 1, 1)))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1,
                                    padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.project_out2 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h_origin, w_origin = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q1 = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k1 = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q1 = torch.nn.functional.normalize(q1, dim=-1)
        k1 = torch.nn.functional.normalize(k1, dim=-1)

        attn = (q1 @ k1.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v) + q1
        hw = out.shape[-1]

        # Recover the (h, w) pair that matches the flattened spatial dimension; the
        # fallback keeps non-square inputs working.
        h_target, w_target = h_origin, w_origin
        if h_target * w_target != hw:
            sqrt_hw = int(hw ** 0.5)
            for h_target in range(sqrt_hw, 0, -1):
                if hw % h_target == 0:
                    w_target = hw // h_target
                    break

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h_target, w=w_target)

        out = torch.concat((q, self.project_out(out)), dim=1)
        out = self.project_out2(out)

        return out


class ChAttention(nn.Module):
    """Channel-wise prompt recalibration (1-D convolution over the channel descriptor)."""

    def __init__(self, kernel_size=3):
        super(ChAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)

        return x * y.expand_as(x)


class _SpChMatching(nn.Module):
    """Shared implementation of the per-level CLPC (spatial + channel prompt matching)."""

    level = 0

    def __init__(self, dim=36, num_heads=4, bias=False, kernel_size=3, matching_blocks=(1, 1, 1)):
        super().__init__()
        channel = dim * 2 ** self.level
        self.spat = nn.Sequential(*[
            SpAttention(dim=channel, num_heads=num_heads[self.level], bias=bias)
            for _ in range(matching_blocks[self.level])
        ])
        self.chan = ChAttention(kernel_size=kernel_size)

    def forward(self, x):
        return self.spat(x) + self.chan(x)


class SpChMatchingModule1(_SpChMatching):
    """CLPC of encoder level 1 (dim channels)."""

    level = 0


class SpChMatchingModule2(_SpChMatching):
    """CLPC of encoder level 2 (2 * dim channels)."""

    level = 1


class SpChMatchingModule3(_SpChMatching):
    """CLPC of encoder level 3 (4 * dim channels)."""

    level = 2
