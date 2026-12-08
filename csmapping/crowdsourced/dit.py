"""Semantic map DiT layers and SD conditioning from MapVAE."""

import math
from typing import Tuple, Union

import torch
from torch import nn


def init_t_xy(end_x: int, end_y: int):
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    t_x = (t % end_x).float()
    t_y = torch.div(t, end_x, rounding_mode="floor").float()
    return t_x, t_y


def init_random_2d_freqs(
    head_dim: int, num_heads: int, theta: float = 10.0, rotate: bool = True
):
    freqs_x = []
    freqs_y = []
    mag = 1 / (
        theta ** (torch.arange(0, head_dim, 4)[: (head_dim // 4)].float() / head_dim)
    )
    for i in range(num_heads):
        angles = torch.rand(1) * 2 * torch.pi if rotate else torch.zeros(1)
        fx = torch.cat(
            [mag * torch.cos(angles), mag * torch.cos(torch.pi / 2 + angles)], dim=-1
        )
        fy = torch.cat(
            [mag * torch.sin(angles), mag * torch.sin(torch.pi / 2 + angles)], dim=-1
        )
        freqs_x.append(fx)
        freqs_y.append(fy)

    freqs_x = torch.stack(freqs_x, dim=0)
    freqs_y = torch.stack(freqs_y, dim=0)
    freqs = torch.stack([freqs_x, freqs_y], dim=0)
    return freqs


def compute_cis(freqs, t_x, t_y):
    with torch.amp.autocast("cuda", enabled=False):
        freqs_x = t_x.unsqueeze(-1) @ freqs[0].unsqueeze(-2)
        freqs_y = t_y.unsqueeze(-1) @ freqs[1].unsqueeze(-2)
        freqs_cis = torch.polar(torch.ones_like(freqs_x), freqs_x + freqs_y)
    return freqs_cis


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    assert 1 < ndim
    if freqs_cis.shape == (x.shape[-2], x.shape[-1]):
        shape = [d if i >= ndim - 2 else 1 for i, d in enumerate(x.shape)]
    elif freqs_cis.shape == (x.shape[-3], x.shape[-2], x.shape[-1]):
        shape = [d if i >= ndim - 3 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq).to(xq.device), xk_out.type_as(xk).to(xk.device)


class RotaryPosEmbAttention(nn.Module):
    def __init__(
        self,
        dim,
        input_size,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        rope_theta=10.0,
    ):
        super().__init__()
        self.dim = dim
        self.input_size = input_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        t_x, t_y = init_t_xy(end_x=input_size[1], end_y=input_size[0])
        self.register_buffer("rope_t_x", t_x)
        self.register_buffer("rope_t_y", t_y)

        freqs = init_random_2d_freqs(
            head_dim=(self.dim // self.num_heads),
            num_heads=self.num_heads,
            theta=rope_theta,
            rotate=True,
        )
        self.rope_freqs = nn.Parameter(freqs, requires_grad=True)

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        assert self.input_size[0] * self.input_size[1] == N
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        freqs_cis = compute_cis(self.rope_freqs, self.rope_t_x, self.rope_t_x)
        q, k = apply_rotary_emb(q, k, freqs_cis)
        attn = q @ k.transpose(-2, -1)

        attn_bias = torch.zeros(B, N, dtype=q.dtype, device=q.device)
        if attn_mask is not None:
            assert attn_mask.dim() == 2
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
            attn_bias = attn_bias[:, None, None, :].expand(attn.shape)
            attn += attn_bias
            attn = torch.nn.functional.softmax(attn, dim=-1)
        else:
            attn = torch.nn.functional.softmax(attn, dim=-1)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, patch_size, in_channels=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        _, _, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, embed_dim, freq_embed_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_embed_dim, embed_dim, bias=True),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim, bias=True),
        )
        self.freq_embed_dim = freq_embed_dim

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.freq_embed_dim)
        t_emb = self.mlp(t_freq)
        return t_emb


class DiTBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        input_size,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        act_layer=nn.GELU,
        skip=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.attn = RotaryPosEmbAttention(
            dim=embed_dim,
            input_size=input_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
        )
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            act_layer=act_layer,
        )
        self.ln = nn.Sequential(
            nn.SiLU(), nn.Linear(embed_dim, embed_dim * 6, bias=True)
        )
        self.skip_linear = nn.Linear(embed_dim * 2, embed_dim) if skip else None

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        skip: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ):
        if attn_mask is None:
            attn_mask = torch.ones((x.shape[0], x.shape[1]), device=x.device)

        if self.skip_linear is not None:
            x = self.skip_linear(torch.cat([x, skip], dim=-1))

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ln(
            c
        ).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(
            x=modulate(self.norm1(x), shift_msa, scale_msa), attn_mask=attn_mask
        )
        x = x + gate_mlp * self.mlp(x=modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, embed_dim, patch_size, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(embed_dim, patch_size**2 * out_channels, bias=True)
        self.ln = nn.Sequential(
            nn.SiLU(), nn.Linear(embed_dim, embed_dim * 2, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.ln(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    def __init__(
        self,
        input_size=(16, 16),
        patch_size=16,
        in_channels=16,
        out_channels=16,
        embed_dim=512,
        depth=24,
        num_heads=8,
        mlp_ratio=4.0,
        use_adaLN_zero=True,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size
        self.embed_dim = embed_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.height, self.width = (
            input_size[0] // patch_size,
            input_size[1] // patch_size,
        )
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.num_patches = self.height * self.width
        self.use_adaLN_zero = use_adaLN_zero

        self.in_blocks = nn.ModuleList(
            [
                DiTBlock(
                    embed_dim=embed_dim,
                    input_size=(self.height, self.width),
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    qk_scale=None,
                    skip=False,
                )
                for _ in range(depth // 2)
            ]
        )

        self.mid_block = DiTBlock(
            embed_dim=embed_dim,
            input_size=(self.height, self.width),
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            qk_scale=None,
            skip=False,
        )

        self.out_blocks = nn.ModuleList(
            [
                DiTBlock(
                    embed_dim=embed_dim,
                    input_size=(self.height, self.width),
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    qk_scale=None,
                    skip=True,
                )
                for _ in range(depth // 2)
            ]
        )

        self.time_embedder = TimestepEmbedder(embed_dim=embed_dim)
        self.final_layer = FinalLayer(
            embed_dim=embed_dim, patch_size=patch_size, out_channels=out_channels
        )
        self.initialize_weights()

    def initialize_weights(self):
        # First, apply the general initialization
        self.apply(self._init_weights)

        # Then, zero-out the specific layers for adaLN-Zero
        if self.use_adaLN_zero:
            # 1. All DiTBlocks
            print("Initializing adaLN-Zero for all blocks...")
            all_blocks = list(self.in_blocks) + [self.mid_block] + list(self.out_blocks)
            for block in all_blocks:
                nn.init.constant_(block.ln[-1].weight, 0)
                nn.init.constant_(block.ln[-1].bias, 0)

            # 2. FinalLayer's adaLN
            nn.init.constant_(self.final_layer.ln[-1].weight, 0)
            nn.init.constant_(self.final_layer.ln[-1].bias, 0)

            # 3. FinalLayer's output projection
            nn.init.constant_(self.final_layer.linear.weight, 0)
            nn.init.constant_(self.final_layer.linear.bias, 0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


    def unpatchify(self, x, p, c):
        x = x.reshape(shape=(x.shape[0], self.height, self.width, p, p, c))
        x = torch.einsum("nhwpqc->nchwpq", x)
        return x.reshape(shape=(x.shape[0], c, self.height * p, self.width * p))


class SDCtrlDiTv3(DiT):
    """
    SDCtrlDiT V3 with improved conditioning.
    1. Uses a learnable unconditional embedding for classifier-free guidance (CFG-ready).
    2. Following ControlNet, projects the condition with a zero-initialized 1x1 conv for stability and control.
    """

    def __init__(
        self,
        input_size=(16, 16),
        patch_size=1,
        in_channels=16,
        out_channels=16,
        embed_dim=512,
        depth=24,
        num_heads=8,
        mlp_ratio=4.0,
        use_adaLN_zero=True,
        **kwargs,
    ):
        super().__init__(
            input_size,
            patch_size,
            in_channels,
            out_channels,
            embed_dim,
            depth,
            num_heads,
            mlp_ratio,
            use_adaLN_zero=use_adaLN_zero,
            **kwargs,
        )
        # Learnable embedding for the unconditional case.
        # Its shape matches the token sequence of one patchified sample.
        self.unconditional_embedding = nn.Parameter(
            torch.randn(1, self.num_patches, self.embed_dim)
        )

        # Zero-convolution idea from ControlNet
        # A linear layer (equivalent to a 1x1 conv) projects the condition embedding
        self.cond_proj = nn.Linear(self.embed_dim, self.embed_dim)

        # Initialize weight and bias to zero
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)



class SDCtrlDiTv4(SDCtrlDiTv3):
    """
    SDCtrlDiT V4: V3 with an improved condition fusion strategy.
    1. Fuses the condition in every DiT block for stronger conditioning.
    """

    def __init__(
        self,
        input_size=(16, 16),
        patch_size=1,
        in_channels=16,
        out_channels=16,
        embed_dim=512,
        depth=24,
        num_heads=8,
        mlp_ratio=4.0,
        use_adaLN_zero=True,
        **kwargs,
    ):
        super().__init__(
            input_size,
            patch_size,
            in_channels,
            out_channels,
            embed_dim,
            depth,
            num_heads,
            mlp_ratio,
            use_adaLN_zero=use_adaLN_zero,
            **kwargs,
        )

        # One condition fusion layer per DiT block, for per-layer conditioning
        # Total layers = in_blocks + mid_block + out_blocks = depth//2 + 1 + depth//2 = depth + 1
        total_layers = depth + 1
        self.cond_fusion_layers = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.embed_dim) for _ in range(total_layers)]
        )

        # Zero-initialize all condition fusion layers
        for layer in self.cond_fusion_layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        # v4 only: per-layer condition fusion layers for per-layer conditioning

    def forward(
        self,
        x: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sd_latent: torch.Tensor,
        is_unconditional_mask: torch.Tensor,
        latent_mask: torch.Tensor = None,
        *args,
        **kwargs,
    ):
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x.device)

        timesteps = timesteps * torch.ones(
            x.shape[0], dtype=timesteps.dtype, device=timesteps.device
        )

        t_emb = self.time_embedder(timesteps)[:, None, :]

        # --- Condition processing ---
        # 1. Encode the condition from the latent
        cond_emb_from_latent = self.patch_embed(sd_latent)
        # 2. Get the unconditional embedding
        uncond_emb = self.unconditional_embedding.expand(x.shape[0], -1, -1)
        # 3. Pick the embedding per sample with is_unconditional_mask
        cond_emb = torch.where(
            is_unconditional_mask.view(-1, 1, 1),  # Expand dims for broadcasting
            uncond_emb,
            cond_emb_from_latent,
        )

        # 4. Project the condition with the zero-initialized layer (reuses v3 cond_proj)
        processed_cond_emb = self.cond_proj(cond_emb)

        # Patch-embed the input and apply the initial condition fusion
        x = self.patch_embed(x) + processed_cond_emb

        skips = []
        layer_idx = 0

        # First half of the DiT blocks
        for block in self.in_blocks:
            # Fuse the condition at every layer
            layer_cond = self.cond_fusion_layers[layer_idx](processed_cond_emb)
            x = x + layer_cond  # Per-layer condition fusion

            x = block(x, t_emb, skip=None, attn_mask=latent_mask)
            skips.append(x)
            layer_idx += 1

        # Middle block
        layer_cond = self.cond_fusion_layers[layer_idx](processed_cond_emb)
        x = x + layer_cond
        x = self.mid_block(x, t_emb)
        layer_idx += 1

        # Second half of the DiT blocks
        for block in self.out_blocks:
            layer_cond = self.cond_fusion_layers[layer_idx](processed_cond_emb)
            x = x + layer_cond  # Per-layer condition fusion

            x = block(x, t_emb, skip=skips.pop(), attn_mask=latent_mask)
            layer_idx += 1

        x = self.final_layer(x, t_emb)
        x = self.unpatchify(x, self.patch_size, self.out_channels)
        return x
