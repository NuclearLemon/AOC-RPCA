import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d, beta_l=0.2, beta_h=0.4, tau=0.1, sim_thresh=0.3,
                 hidden_mult=2, device="cpu", restrict_channel=1, proj=True):
        super().__init__()
        self.tau = tau
        self.sim_thresh = sim_thresh
        self.hidden_mult = hidden_mult
        self.device = device
        self.restrict_same_channel = restrict_channel
        self.beta_l, self.beta_h = beta_l, beta_h
        h = max(2, self.hidden_mult * d)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, h),
            nn.GELU(),
            nn.Linear(h, d),
        ).to(self.device)
        self.proj = proj

    def forward(self, Z, beta=None):
        """
        Args:
            Z: coefficient matrix of shape [nc, n]
            beta: optional tensor of shape [n] for asymmetric weighting.
                  If None, use standard symmetric attention (no weighting).
        Returns:
            Z_new: updated coefficient matrix
            A: attention matrix
            beta_out: output beta (None if input beta was None)
        """
        nc, n = Z.shape  # [nc, n]
        E = Z.transpose(0, 1)  # [n, nc]

        if self.proj:
            E = self.head(E)

        E = E - E.mean(dim=0, keepdim=True)
        E = torch.nn.functional.normalize(E, p=2, dim=1, eps=1e-12)
        Sim = E @ E.transpose(0, 1)  # [n, n]
        mask = Sim >= self.sim_thresh
        mask.fill_diagonal_(False)

        if self.restrict_same_channel > 1:
            ch = torch.arange(n, device=self.device) % self.restrict_same_channel
            same = ch.unsqueeze(1).eq(ch.unsqueeze(0))
            mask &= same

        logits = torch.full_like(Sim, -1)
        logits[mask] = Sim[mask] / self.tau
        empty = ~mask.any(dim=1)
        if empty.any():
            diag_indices = torch.where(empty)[0]
            logits[diag_indices, diag_indices] = 0.0
        A = torch.softmax(logits, dim=1)

        if beta is not None:
            Z_new = (1 - beta.view(1, -1)) * Z + beta.view(1, -1) * (Z @ A)
            beta_out = beta
        else:
            Z_new = Z @ A
            beta_out = None
        return Z_new, A, beta_out
