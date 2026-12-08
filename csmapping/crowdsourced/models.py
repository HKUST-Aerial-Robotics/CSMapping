"""Map priors with checkpoint-compatible parameter names."""

from pathlib import Path

import lightning as L
import torch
from diffusers import AutoencoderKL, DDIMScheduler
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

from .dit import SDCtrlDiTv4

IMAGE_SHAPE = (256, 256)
LATENT_SHAPE = (16, 16, 16)
LEARNING_RATE = 1e-4
WARMUP_STEPS = 2_000
DIFFUSION_SCHEDULE = {
    "num_train_timesteps": 1000,
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "prediction_type": "epsilon",
    "clip_sample": False,
}


class _LegacyConfigDict(dict):
    """Deserialize configuration metadata from original MapVAE checkpoints."""


def read_checkpoint(path: Path | str) -> dict:
    legacy_config = (_LegacyConfigDict, "library.utils.config.ConfigDict")
    with torch.serialization.safe_globals([legacy_config]):
        return torch.load(path, map_location="cpu", weights_only=True)


class _TrainablePrior(L.LightningModule):
    def __init__(self, max_steps: int):
        super().__init__()
        self.max_steps = max_steps

    def training_step(self, batch, batch_idx):
        loss = self.loss(batch)
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.loss(batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=LEARNING_RATE)
        warmup = LambdaLR(optimizer, lambda step: min(step / WARMUP_STEPS, 1.0))
        constant = CosineAnnealingLR(
            optimizer, T_max=max(1, self.max_steps - WARMUP_STEPS), eta_min=LEARNING_RATE
        )
        scheduler = SequentialLR(optimizer, [warmup, constant], milestones=[WARMUP_STEPS])
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class LatentNormalizer(nn.Module):
    """Channel-wise running statistics from the sampled VAE posterior."""

    def __init__(self):
        super().__init__()
        channels = LATENT_SHAPE[0]
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_std", torch.ones(channels))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    @torch.no_grad()
    def update(self, latent):
        dims = (0, 2, 3)
        mean = latent.mean(dim=dims)
        std = torch.sqrt(latent.var(dim=dims, unbiased=False) + 1e-5)
        if self.num_batches_tracked == 0:
            self.running_mean.copy_(mean)
            self.running_std.copy_(std)
        else:
            self.running_mean.mul_(0.9).add_(mean, alpha=0.1)
            self.running_std.mul_(0.9).add_(std, alpha=0.1)
        self.num_batches_tracked += 1

    def normalize(self, latent):
        normalized = (latent - self.running_mean.view(1, -1, 1, 1)) / self.running_std.view(1, -1, 1, 1)
        return normalized * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)

    def denormalize(self, latent):
        normalized = (latent - self.bias.view(1, -1, 1, 1)) / self.weight.view(1, -1, 1, 1)
        return normalized * self.running_std.view(1, -1, 1, 1) + self.running_mean.view(1, -1, 1, 1)


class MapVAE(_TrainablePrior):
    def __init__(self, max_steps: int = 50_000):
        super().__init__(max_steps)
        self.save_hyperparameters()
        self.model = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 5,
            up_block_types=("UpDecoderBlock2D",) * 5,
            block_out_channels=(32, 32, 64, 128, 256),
            layers_per_block=1,
            latent_channels=LATENT_SHAPE[0],
        )
        self.latent_normalizer = LatentNormalizer()

    def vae_encode(self, image):
        return self.latent_normalizer.normalize(self.model.encode(image).latent_dist.mode())

    def vae_decode(self, latent):
        return self.model.decode(self.latent_normalizer.denormalize(latent)).sample

    def loss(self, batch):
        image = batch["hd_bev_image"]
        posterior = self.model.encode(image).latent_dist
        latent = posterior.sample()
        reconstruction = self.model.decode(latent).sample
        if self.training:
            self.latent_normalizer.update(latent)
        kl = 0.5 * (posterior.mean.square() + posterior.logvar.exp() - posterior.logvar - 1)
        return (reconstruction - image).square().sum(dim=1).mean() + 1e-6 * kl.sum(dim=1).mean()

    def bootstrap_stable_diffusion(self, path: Path):
        checkpoint = AutoencoderKL.from_pretrained(str(path), local_files_only=True)
        state = self.model.state_dict()
        matching = {
            name: value for name, value in checkpoint.state_dict().items()
            if name in state and state[name].shape == value.shape
        }
        if not matching:
            raise ValueError(f"No compatible Stable Diffusion VAE tensors in {path}")
        self.model.load_state_dict(matching, strict=False)


class LatentDenoiser(_TrainablePrior):
    def __init__(self, vae: MapVAE, condition: str, max_steps: int = 200_000):
        super().__init__(max_steps)
        self.save_hyperparameters(ignore=["vae"])
        self.vae = vae.eval().requires_grad_(False)
        self.condition = condition
        self.denoiser = SDCtrlDiTv4(
            input_size=LATENT_SHAPE[1:], patch_size=1, in_channels=LATENT_SHAPE[0],
            out_channels=LATENT_SHAPE[0], embed_dim=384, depth=16, num_heads=6, mlp_ratio=4.0,
        )
        self.noise_scheduler = DDIMScheduler(**DIFFUSION_SCHEDULE)

    @torch.no_grad()
    def encode_condition(self, sd_map):
        unconditional = sd_map.sum(dim=(1, 2, 3)) == 0
        resized = F.interpolate(sd_map, size=IMAGE_SHAPE, mode="bilinear", align_corners=False)
        return self.vae.vae_encode(resized.repeat(1, 3, 1, 1)), unconditional

    def predict_noise(self, latent, timestep, sd_map=None, *, encoded_sd=None):
        batch_size = latent.shape[0]
        timestep = torch.as_tensor(timestep, device=latent.device).reshape(-1)
        if self.condition == "sd":
            sd_latent, unconditional = self.encode_condition(sd_map) if encoded_sd is None else encoded_sd
        else:
            sd_latent = torch.zeros((batch_size, *LATENT_SHAPE), device=latent.device)
            unconditional = torch.ones(batch_size, dtype=torch.bool, device=latent.device)
        return self.denoiser(latent, timestep, sd_latent, is_unconditional_mask=unconditional)

    def loss(self, batch):
        with torch.no_grad():
            latent = self.vae.vae_encode(batch["hd_bev_image"])
        noise = torch.randn_like(latent)
        steps = self.noise_scheduler.config.num_train_timesteps
        timestep = torch.randint(steps, (latent.shape[0],), device=latent.device)
        noisy_latent = self.noise_scheduler.add_noise(latent, noise, timestep)
        return F.mse_loss(self.predict_noise(noisy_latent, timestep, batch.get("sd_map")), noise)


def load_vae(path: Path) -> MapVAE:
    model = MapVAE()
    checkpoint = read_checkpoint(path)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    return model


def load_denoiser(vae_path: Path, dit_path: Path, condition: str) -> LatentDenoiser:
    model = LatentDenoiser(load_vae(vae_path), condition)
    checkpoint = read_checkpoint(dit_path)
    metadata = checkpoint.get("hyper_parameters", {})
    recorded = metadata.get("condition")
    legacy_flag = metadata.get("params", {}).get("sd_conditioning")
    if recorded is None and legacy_flag is not None:
        recorded = "sd" if legacy_flag else "none"
    if recorded is not None and recorded != condition:
        raise ValueError(f"{dit_path} was trained with condition={recorded}, requested {condition}")
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    return model
