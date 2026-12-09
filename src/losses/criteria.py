import lightning as L
import torch
import torch.nn.functional as F

from src.utils.gaussian_utils import sample_gaussian_tensors


class MpcRetrievalLoss(L.LightningModule):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self.log_2pi = torch.log(torch.tensor(2 * torch.pi))

    def forward(
        self,
        query,
        query_logsigma,
        query_z,
        target,
        target_logsigma,
        target_z,
        reduction="mean",
        recall=False,
        n_samples=7,
        **kwargs,
    ):
        # TODO
        target_samples = sample_gaussian_tensors(
            target, target_logsigma, n_samples
        )  # [B, n_samples, shared_dim]

        inv_sigmas = torch.exp(-query_logsigma)

        diff = torch.mean(
            (target_samples.unsqueeze(0) - query.unsqueeze(1).unsqueeze(2)) ** 2, dim=-2
        )
        log_prob_unnormalized = -0.5 * (diff * inv_sigmas).sum(-1)
        scores = query_z + log_prob_unnormalized

        labels = torch.arange(0, query.shape[0], device=self.device).long()
        loss = F.cross_entropy(scores / self.temperature, labels, reduction=reduction)
        if recall:
            max_scores = torch.max(scores, dim=1).indices - torch.arange(
                0, query.shape[0], device=self.device
            )

            recall = torch.count_nonzero(max_scores == 0) / query.shape[0]
            return loss, recall
        return loss


class InfoNCERetrievalLoss(L.LightningModule):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query,
        target,
        reduction="mean",
        recall=False,
        **kwargs,
    ):

        scores = query @ target.T

        labels = torch.arange(query.shape[0], device=self.device).long()
        loss = F.cross_entropy(scores / self.temperature, labels, reduction=reduction)
        if recall:
            preds = scores.argmax(dim=1)
            recall = (preds == labels).float().mean()
            return loss, recall
        return loss


class LikelihoodRetrievalLoss(L.LightningModule):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self.log_2pi = torch.log(torch.tensor(2 * torch.pi))

    def forward(
        self,
        query,
        query_logsigma,
        query_z,
        target,
        reduction="mean",
        recall=False,
        **kwargs,
    ):
        # force higher precision
        query = query.float()
        target = target.float()

        inv_sigmas = torch.exp(-query_logsigma.float())

        # apparently smart
        query_term = (inv_sigmas * query.pow(2)).sum(dim=-1, keepdim=True)  # [B, 1]
        cross_term = (inv_sigmas * query) @ target.T  # [B, B]
        target_term = inv_sigmas @ target.pow(2).T  # [B, B]
        scores = -0.5 * (query_term - 2.0 * cross_term + target_term).clamp_min(0.0)
        if query_z is not None:
            scores += query_z.float()

        labels = torch.arange(0, query.shape[0], device=self.device).long()
        loss = F.cross_entropy(scores / self.temperature, labels, reduction=reduction)
        if recall:
            max_scores = torch.max(scores, dim=1).indices - torch.arange(
                0, query.shape[0], device=self.device
            )

            recall = torch.count_nonzero(max_scores == 0) / query.shape[0]
            return loss, recall

        return loss
