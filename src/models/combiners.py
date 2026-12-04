from src.constants import QUERY_CLASSES
from typing import Callable, Optional

import lightning as L
import torch
from torch import nn
from torch.distributions import MultivariateNormal
from torch.nn.functional import normalize

from src.utils.configs import PicoAggType, PicoCombinerConfig, SteeringType


def AggFactory(
    agg_type: PicoAggType,
    cfg: PicoCombinerConfig,
    shared_dim: Optional[int],
) -> Callable:
    if agg_type == PicoAggType.SUM:
        return lambda x: normalize(torch.sum(x, dim=0), dim=0)
    if agg_type == PicoAggType.HADAMARD:
        return lambda x: normalize(torch.prod(x, dim=0), dim=0)
    if agg_type == PicoAggType.ATTN:
        return AttentionCombiner(cfg, shared_dim)
    if agg_type == PicoAggType.GAUSSIAN:
        return MpcCombiner(cfg)
    if agg_type == PicoAggType.MLP:
        return MLPCombiner(cfg, shared_dim)


class Combiner(L.LightningModule):
    """Combine individual pico embeddings. First within category (ideally logical OR), then between categories (logical AND)."""

    def __init__(self, cfg: PicoCombinerConfig, shared_dim, use_prob_encoder):
        super().__init__()
        cfg.use_prob_encoder = use_prob_encoder
        self.cfg = cfg
        self.intra_combiner = AggFactory(cfg.intra_agg, cfg, shared_dim=shared_dim)
        self.inter_combiner = AggFactory(cfg.inter_agg, cfg, shared_dim=shared_dim)

        self.steering_vec = torch.nn.Parameter(
            torch.zeros((len(QUERY_CLASSES), shared_dim))
        )
        if cfg.query_steering != SteeringType.NONE:
            nn.init.orthogonal_(self.steering_vec)
        if cfg.query_steering == SteeringType.LEARNED:
            self.steering_vec.requires_grad = True

    def forward(self, embeds, labels):
        # category specific added vector
        # gathers last cat for masked elements, but later ignored so doesn't matter
        steering_overlay = torch.index_select(
            self.steering_vec, 0, labels.flatten().clamp(min=0)
        )
        if self.cfg.use_prob_encoder:
            return self.forward_prob(embeds, labels, steering_overlay)
        else:
            return self.forward_point(embeds, labels, steering_overlay)

    def forward_point(self, batched_embeds, batched_labels, steering_overlay):
        # embeds shape: [n_elements, shared_dim]
        batched_embeds += steering_overlay.reshape(batched_embeds)
        batched_res = []
        B = batched_embeds.size(0)
        valid = torch.zeros(B, dtype=torch.bool)
        for i, embeds, labels in zip(range(B), batched_embeds, batched_labels):
            intra_embeds = []
            for label in QUERY_CLASSES.values():
                current_embeds = [e for (e, e_l) in zip(embeds, labels) if e_l == label]
                intra_embeds.append(self.inter_combiner(torch.stack(current_embeds)))
            # [shared_dim]
            if intra_embeds:
                valid[i] = True
                batched_res.append(self.intra_combiner(torch.stack(intra_embeds)))
        # [B, shared_dim]
        return {"mean": torch.stack(batched_res), "valid": valid}

    def forward_prob(self, batched_embeds, batched_labels, steering_overlay):
        # embeds shape: [B, max_elements, 2, D]
        # labels shape: [B, max_elements] (-1 if masked)
        # add overlay to mean
        batched_embeds[:, :, 0] += steering_overlay.reshape(
            batched_embeds[:, :, 0].shape
        )
        batched_means = []
        batched_logvars = []
        batched_logzs = []
        B = batched_embeds.size(0)
        valid = torch.zeros(B, dtype=torch.bool)

        for i, embeds, labels in zip(range(B), batched_embeds, batched_labels):
            intra_embeds = []
            log_z = torch.zeros(1).to(self.device)
            for label in QUERY_CLASSES.values():
                current_embeds = [e for (e, e_l) in zip(embeds, labels) if e_l == label]
                if len(current_embeds) == 0:
                    continue
                intra_embed = self.intra_combiner(current_embeds)
                intra_embeds.append(
                    torch.stack((intra_embed["mean"], intra_embed["logvar"]))
                )
                log_z += intra_embed["log_z"]
            # if there are unmasked elements
            if intra_embeds:
                # mark as valid
                valid[i] = True
                # stack all
                inter_embeds = self.inter_combiner(intra_embeds, log_z=log_z)
                batched_means.append(inter_embeds["mean"])
                batched_logvars.append(inter_embeds["logvar"])
                batched_logzs.append(inter_embeds["log_z"])
        # [B, 2, shared_dim]
        # TODO decide if logz is needed downstream
        return {
            "mean": torch.stack(batched_means),
            "logvar": torch.stack(batched_logvars),
            "log_z": torch.stack(batched_logzs),
            "valid": valid,
        }


class MLPCombiner(L.LightningModule):
    def __init__(self, cfg: PicoCombinerConfig, shared_dim):
        super().__init__()
        self.cfg = cfg
        self.shared_dim = shared_dim
        self.flattened_dim = (2 if cfg.use_prob_encoder else 1) * shared_dim
        self.model = nn.Sequential(
            nn.Linear(self.flattened_dim, self.flattened_dim),
            nn.GELU(),
            nn.Linear(self.flattened_dim, self.flattened_dim),
        )
        self.readout = nn.Sequential(
            nn.GELU(),
            nn.Linear(self.flattened_dim, self.flattened_dim),
            nn.GELU(),
            nn.Linear(self.flattened_dim, self.flattened_dim),
        )

    def forward(self, embeddings, log_z=None):
        batched = torch.stack([x.reshape(self.flattened_dim) for x in embeddings])
        agg = self.model(batched).mean(dim=0)
        if self.cfg.use_readout:
            agg = self.readout(agg)

        if self.cfg.use_prob_encoder:
            mean, var = agg.reshape(2, self.shared_dim)
            return {
                "mean": normalize(mean, dim=0),
                "logvar": var.clamp(-2, 0.5),
                "log_z": torch.zeros(1, device=self.device),
            }

        return normalize(agg, dim=0)


class AttentionCombiner(L.LightningModule):
    def __init__(self, cfg: PicoCombinerConfig, shared_dim):
        super().__init__()
        self.cfg = cfg
        self.shared_dim = shared_dim
        self.flattened_dim = (2 if cfg.use_prob_encoder else 1) * shared_dim
        encoder_layer = nn.TransformerEncoderLayer(
            self.flattened_dim, nhead=cfg.n_heads, batch_first=True
        )
        self.model = nn.TransformerEncoder(encoder_layer, num_layers=4)
        # TODO init layers better

    def forward(self, embeddings, log_z=None):
        flattened = torch.stack(embeddings).reshape(
            -1, self.flattened_dim
        )  # [n_elements, (2*)*D]
        pooled = self.model(flattened).mean(dim=0)  # [(2*)*D]
        if self.cfg.use_prob_encoder:
            mean, var = pooled.reshape(2, -1)
            return {
                "mean": normalize(mean, dim=0),
                "logvar": var.clamp(-2, 0.5),
                "log_z": torch.zeros(1, device=self.device),
            }
        return pooled


class MpcCombiner(L.LightningModule):
    """Multimodal Probabilistic Composer from neculai2022probabilistic"""

    def __init__(self, cfg: PicoCombinerConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, embeddings, log_z=torch.zeros(1)):
        if len(embeddings) == 1:
            combined = {
                "mean": embeddings[0][0],
                "logvar": embeddings[0][1],
                "log_z": log_z.to(self.device),
            }
        else:
            prior_mean = embeddings[0][0]
            prior_logvar = embeddings[0][1]
            log_z_total = log_z.to(self.device)
            for i in range(1, len(embeddings)):
                posterior_mean, posterior_logvar, log_z = product_2_gaussians(
                    prior_mean,
                    prior_logvar,
                    embeddings[i][0],
                    embeddings[i][1],
                )
                log_z_total += log_z
                prior_mean = posterior_mean
                prior_logvar = posterior_logvar

            combined = {
                "mean": posterior_mean,
                "logvar": posterior_logvar.squeeze(-2),
                "log_z": log_z_total,
            }
        return combined


def product_2_gaussians(mean1, logvar1, mean2, logvar2):
    if len(mean1.shape) == 1:
        mean1 = mean1.unsqueeze(0)
    if len(logvar1.shape) == 1:
        logvar1 = logvar1.unsqueeze(0)
    if len(mean2.shape) == 1:
        mean2 = mean2.unsqueeze(0)
    if len(logvar2.shape) == 1:
        logvar2 = logvar2.unsqueeze(0)
    variance1 = torch.exp(logvar1)
    variance2 = torch.exp(logvar2)

    target_mean = mean2
    target_variance = variance2

    inv_variance1 = 1 / variance1
    inv_target_variance = 1 / target_variance
    C = torch.diag_embed(1 / (inv_variance1 + inv_target_variance))
    c = torch.matmul(
        C,
        torch.matmul(torch.diag_embed(inv_variance1), mean1[:, :, None])
        + torch.matmul(torch.diag_embed(inv_target_variance), target_mean[:, :, None]),
    ).squeeze()
    log_z = MultivariateNormal(
        target_mean, torch.diag_embed(variance1 + target_variance + 1e-6)
    ).log_prob(mean1)
    C = torch.diagonal(C, dim1=-2, dim2=-1)
    C = torch.log(C)

    return c, C, log_z
