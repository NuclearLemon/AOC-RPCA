from time import time
import numpy as np
import torch
import torch.nn as nn
from contextlib import nullcontext
from method.self_attention import SelfAttention


class AOC_RPCA(nn.Module):
    def __init__(self, layer, n_comp, n, device='cpu', ths=1e0, c=4, self_att=True,
                 sim_thresh=0.3, beta_l=0.1, beta_h=0.5, tau=0.1,
                 restrict_channel=1, gamma=0.7, proj=True):
        super().__init__()
        self.layer, self.n_comp = layer, n_comp
        self.device = device
        self.c = c
        self.ths = nn.ParameterList()
        self.gamma, self.eps = gamma, 1e-8
        for _ in range(self.layer):
            p = nn.Parameter(torch.tensor(ths, dtype=torch.float32, device=device))
            self.ths.append(p)
            ths *= self.gamma

        self.sim_thresh, self.beta_l, self.beta_h, self.tau, self.kappa = sim_thresh, beta_l, beta_h, tau, 40
        self.X_norm, self.Lt_norm, self.St_norm = None, None, None
        self.self_att = self_att
        self.self_att_map = [None] * self.layer
        self._probe_cached_indices = None
        self.cache_sample, self.cache_last_layer = None, None

        self.nc_fixed = min(int(self.c * self.n_comp * np.log(n)), n)
        self.last_u, self.last_v = None, None
        self.restrict_channel = restrict_channel
        self.current_last_layer = 0
        if self_att:
            self.attn_modules = nn.ModuleList([
                SelfAttention(
                    d=self.nc_fixed, beta_l=beta_l, beta_h=beta_h, tau=self.tau, sim_thresh=self.sim_thresh,
                    hidden_mult=2, restrict_channel=self.restrict_channel, device=self.device, proj=proj,
                ) for _ in range(self.layer)
            ])
        else:
            self.attn_modules = None

    @staticmethod
    def _robust_outlier_score(v, q_lo=0.5, q_hi=0.9, eps=1e-8):
        v = v.detach()
        med = torch.quantile(v, q_lo)
        hi = torch.quantile(v, q_hi)
        scale = torch.clamp(hi - med, min=eps)
        s = torch.clamp((v - med) / scale, min=0.0)
        return torch.clamp(s, 0.0, 1.0)

    @staticmethod
    def _score_to_beta(s, beta_l, beta_h, power=1.0):
        s_adj = torch.clamp(s, 0.0, 1.0) ** power
        beta = beta_l + (beta_h - beta_l) * s_adj
        return torch.clamp(beta, beta_l, beta_h).detach()

    def forward(self, X, L_true=None, S_true=None, model_eval=False,
                last_layer=None, cache=True, loss_info=False, ret_beta=False):
        m, n = X.shape
        nr, nc = min(int(self.c * self.n_comp * np.log(m)), m), min(int(self.c * self.n_comp * np.log(n)), n)
        if last_layer is None:
            last_layer = self.layer
        self.current_last_layer = last_layer
        L, S = torch.zeros_like(X), torch.zeros_like(X)
        L_i_set, L_j_set = L[:nr, :].clone(), L[:, :nc].clone()
        S_i_set, S_j_set = S[:nr, :].clone(), S[:, :nc].clone()
        loss_list, A_list, S_list, beta_list = [], [], [], []
        self.A_time, self.E_time, self.total_time = 0., 0., 0.
        if (L_true is not None or S_true is not None) and (self.Lt_norm is None or self.St_norm is None):
            self.Lt_norm, self.St_norm = torch.norm(L_true, p='fro') ** 2, torch.norm(S_true, p='fro') ** 2
        else:
            self.X_norm = torch.norm(X, p='fro') ** 2

        for l in range(last_layer):
            if cache and self.cache_last_layer is not None and not model_eval:
                if l < last_layer - 1:
                    continue
                L_i_set, L_j_set = self.cache_last_layer[0].detach().clone(), self.cache_last_layer[1].detach().clone()
                S_i_set, S_j_set = self.cache_last_layer[2].detach().clone(), self.cache_last_layer[3].detach().clone()
            ctx_layer = torch.inference_mode() if l < last_layer - 1 else nullcontext()
            with (ctx_layer):
                t0 = time()
                if cache and self.cache_sample is not None and not model_eval:
                    i_set, j_set = self.cache_sample[0].detach().clone(), self.cache_sample[1].detach().clone()
                else:
                    i_set = torch.randperm(m, device=self.device)[:nr]
                    j_set = torch.randperm(n, device=self.device)[:nc]
                    if cache:
                        self.cache_sample = (i_set, j_set)
                self.X_i_set, self.X_j_set = X[i_set, :], X[:, j_set]
                t1 = time()
                if model_eval:
                    S[:, j_set] = self.hard_threshold_approx(self.X_j_set - L[:, j_set], self.ths[l], kappa=self.kappa)
                    S[i_set, :] = self.hard_threshold_approx(self.X_i_set - L[i_set, :], self.ths[l], kappa=self.kappa)
                else:
                    S_j_set = self.hard_threshold_approx(self.X_j_set - L_j_set, self.ths[l], kappa=self.kappa)
                    S_i_set = self.hard_threshold_approx(self.X_i_set - L_i_set, self.ths[l], kappa=self.kappa)
                self.E_time += time() - t1

                t1 = time()
                if model_eval:
                    C, R = self.X_j_set - S[:, j_set], self.X_i_set - S[i_set, :]
                else:
                    C, R = self.X_j_set - S_j_set, self.X_i_set - S_i_set
                with torch.no_grad():
                    try:
                        Uu, Su, Vu = torch.linalg.svd(R[:, j_set], full_matrices=False)
                    except Exception as e:
                        print(f"Catch errors in layer {l}")
                    d = Su[:self.n_comp]
                    Su_inv = torch.diag(1. / d)
                    pinv_U = Vu[:self.n_comp, :].T @ Su_inv @ Uu[:, :self.n_comp].T
                    if l + 1 == last_layer:
                        self.last_u = (Uu[:, :self.n_comp].detach(), i_set.detach().clone())
                Z = pinv_U @ R  # [nc, n]

                L_i_pre = C[i_set, :] @ Z
                R_i = R  # = X_i_set - S_i_set
                res_col = torch.mean(torch.abs(R_i - L_i_pre), dim=0)  # [n]
                s_col = self._robust_outlier_score(res_col, q_lo=0.5, q_hi=0.9)
                if self.self_att:
                    if self.beta_l is None or self.beta_h is None:
                        beta_external = None
                    else:
                        beta_external = self._score_to_beta(s_col, beta_l=self.beta_l, beta_h=self.beta_h, power=1.0)
                    Z, A, beta = self.attn_modules[l](Z, beta_external)
                    if model_eval:
                        if self.beta_l is not None and self.beta_h is not None:
                            beta_list.append(beta.cpu().detach().numpy())
                        self.self_att_map[l] = A.detach().clone()
                if model_eval:
                    L = C @ Z
                else:
                    L_i_set, L_j_set = C[i_set, :] @ Z, C @ Z[:, j_set]
                self.A_time += time() - t1
                if cache and self.cache_last_layer is None and last_layer > 1 and l == last_layer - 2:
                    self.cache_last_layer = (L_i_set.detach().clone(), L_j_set.detach().clone(),
                                             S_i_set.detach().clone(), S_j_set.detach().clone())
            if l == last_layer - 2:
                L, S = L.detach(), S.detach()
            if model_eval:
                A_list.append(L.detach().clone())
                S_list.append(S.detach().clone())
            self.total_time += time() - t0
        if not model_eval:
            if L_true is None or S_true is None:
                w_min = 0.
                w_col_recon = (1.0 - s_col).clamp(0.0, 1.0)
                w_col_recon = (1.0 - w_min) * w_col_recon + w_min  # -> [w_min, 1]
                w_col_recon = w_col_recon.detach()[j_set]
                s_row = self._robust_outlier_score(
                    (self.X_j_set - C @ Z[:, j_set] - S_j_set).abs().mean(dim=1)
                )
                w_row_recon = (1.0 - s_row).clamp(0.0, 1.0)
                w_row_recon = (1.0 - w_min) * w_row_recon + w_min  # -> [w_min, 1]
                w_row_recon = w_row_recon.detach()[i_set]

                R_i_pred, R_j_pred = self.X_i_set - (L_i_set + S_i_set), self.X_j_set - (L_j_set + S_j_set)
                term_row = (w_row_recon.view(-1, 1) * (R_j_pred[i_set, :] ** 2)).sum() / (w_row_recon.sum() + self.eps)
                term_col = (w_col_recon.view(1, -1) * (R_i_pred[:, j_set] ** 2)).sum() / (w_col_recon.sum() + self.eps)
                l_recon = (term_row + term_col)

                l_loss = 0.5 * l_recon
                if loss_info:
                    print(f"Recon={l_recon.item():.4e}")
            else:
                Lt_norm_i = torch.norm(L_true[i_set, :], p='fro') ** 2
                Lt_norm_j = torch.norm(L_true[:, j_set], p='fro') ** 2
                St_norm_i = torch.norm(S_true[i_set, :], p='fro') ** 2
                St_norm_j = torch.norm(S_true[:, j_set], p='fro') ** 2
                l_loss = 0.5 * (
                        torch.norm(L_i_set - L_true[i_set, :], p='fro') ** 2 / Lt_norm_i +
                        torch.norm(L_j_set - L_true[:, j_set], p='fro') ** 2 / Lt_norm_j +
                        torch.norm(S_i_set - S_true[i_set, :], p='fro') ** 2 / St_norm_i +
                        torch.norm(S_j_set - S_true[:, j_set], p='fro') ** 2 / St_norm_j
                )
            loss_list.append(l_loss)

        if model_eval:
            if ret_beta:
                return A_list, S_list, beta_list
            else:
                return A_list, S_list
        else:
            return loss_list

    def hard_threshold_approx(self, x, threshold, kappa=40):
        return x * torch.sigmoid(kappa * (torch.abs(x) - threshold))

    def hard_threshold(self, x, threshold):
        return x * (x.abs() > threshold)

    def name(self):
        return "AOC-RPCA"

    def empty_cache(self):
        self.cache_sample, self.cache_last_layer = None, None
        self._probe_cached_indices = None

    def print_log(self, simple=False):
        if self.beta_l is not None and self.beta_h is not None:
            print(f"beta: [{self.beta_l:.2f}, {self.beta_h:.2f}], ")
        print(f"gamma: {self.gamma}, sim_ths: {self.sim_thresh}")
        if not simple:
            print(f"SelfAtt: {self.self_att}, kappa: {self.kappa:.0f}, r_channel={self.restrict_channel}")

    def set_trainable_last_layer(self, layer: int):
        for p in self.parameters():
            p.requires_grad = False
        if self.self_att:
            for p in self.attn_modules[layer - 1].parameters():
                p.requires_grad = True

    def get_trainable_params(self, l, lr):
        trainable_params = []
        if self.attn_modules is not None:
            denoiser_params = list(self.attn_modules[l].parameters())
            if denoiser_params:
                trainable_params.append({'params': denoiser_params, 'lr': lr})
        return trainable_params

    def warm_init_layer(self, layer_idx: int):
        if layer_idx <= 1:
            return
        i = layer_idx - 1
        with torch.no_grad():
            if self.attn_modules:
                self.attn_modules[i].load_state_dict(self.attn_modules[i - 1].state_dict())

    def disable_learnable(self):
        self.self_att = False
