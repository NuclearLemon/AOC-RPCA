import os
from time import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from method.aoc_rpca import AOC_RPCA
from utils.seed_util import set_seed
from utils.train_util import train


# Run from the project root. Set train_model=False to reuse saved weights.
# For a single configuration, set sigma_list=[0.3] and c_list=[4].
# The paper uses one CPU thread for reproducible sampling and training.
m, n, n_comp = 512, 200, 3
layer = 15
epoch, epoch_print, epoch_resample = 900, 300, 30
global_seed = 42
train_model = True
save = True
sigma_list = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
c_list = [3, 4, 5]
layer_list = [1, 8, 15]
settings = ['Off', 'Mean', 'Shuffle', 'Fixed', 'Untrained', 'Full']
init_seeds = [42, 43, 44]
test_seeds = range(201, 211)
repeat = 20
model_dir = os.path.join('model', 'subspace')
result_dir = os.path.join('results', 'subspace')


def matrix_power(x, p):
    d, u = torch.linalg.eigh(x @ x.T)
    return (u * d.pow(p)) @ u.T


def generate_data(seed, sigma):
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(m, n_comp, generator=g))[0]
    L_ref = Q @ torch.randn(n_comp, n, generator=g)
    L_ref *= 0.5 / L_ref.abs().max()

    # Match the singular values of the reference matrix across all sigma values.
    gen = torch.Generator().manual_seed(8900 + seed)
    labels = torch.randperm(n, generator=gen) % n_comp
    W = torch.eye(n_comp, dtype=torch.double)[:, labels]
    W += sigma * torch.randn(n_comp, n, generator=gen, dtype=torch.double) / n_comp ** 0.5
    V = Q.double().T @ L_ref.double()
    L = (Q.double() @ matrix_power(V, 0.5) @ matrix_power(W, -0.5) @ W).float()

    # Skip the two draws reserved for pixel noise in the original generator.
    # Only the block corruption below is added to L.
    torch.rand(m, n, generator=g)
    torch.randn(m, n, generator=g)
    cols = torch.randperm(n, generator=g)[:20]
    corrupted = torch.zeros(n, dtype=torch.bool)
    corrupted[cols] = True
    data = L.clone()
    a = 3 * (L_ref.norm(dim=0).median() / 16)
    for j in cols:
        i = torch.randint(257, (1,), generator=g).item()
        data[i:i + 256, j] += torch.randn(1, generator=g).sign() * a
    return data, L, Q, corrupted


def get_model(sigma, c, seed):
    data_tensor = generate_data(global_seed, sigma)[0]
    set_seed(seed=seed)
    model = AOC_RPCA(layer, n_comp, n, device='cpu', ths=data_tensor.abs().max().item(), c=c,
                     self_att=True, restrict_channel=1, sim_thresh=0.2, beta_l=0.1, beta_h=0.5)
    path = os.path.join(model_dir, f'sigma_{sigma:g}_c_{c}_{seed}.pth')
    if train_model:
        # For efficiency, only the loss on the current sample of rows and columns is reported.
        # In this experiment, structured corruption makes the loss particularly sensitive
        # to sampling. Occasional increases in the reported loss are therefore expected.
        train(model=model, layer=layer, data_tensor=data_tensor, epoch=epoch,
              epoch_resample=epoch_resample, epoch_print=epoch_print, lr=0.05)
        if save:
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), path)
    else:
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def recovery_metrics(L, L_pred, Q):
    U, s, _ = torch.linalg.svd(L_pred, full_matrices=False)
    rank = int((s > s[0] * m * torch.finfo(s.dtype).eps).sum())
    U = U[:, :rank].double()
    # Evaluate the projector distance without forming two m x m matrices.
    residual = U - Q @ (Q.T @ U)
    spe = (max(0, n_comp - rank + 2 * residual.square().sum().item()) / (2 * n_comp)) ** 0.5
    rre = ((L_pred - L).norm() / L.norm()).item()
    return spe, rre


def score_metrics(model, sample, data, L, S_pred, corrupted):
    # Use the same sampled intersection to extract the clean reference coefficients.
    rows, cols, Z = sample
    R = data[rows] - S_pred[rows]
    U = R[:, cols]
    u, s, v = torch.linalg.svd(U, full_matrices=False)
    U_inv = v[:n_comp].T @ torch.diag(1 / s[:n_comp]) @ u[:, :n_comp].T
    error = (Z - U_inv @ L[rows]).norm(dim=0)
    residual = (R - U @ Z).abs().mean(dim=0)
    score = model._robust_outlier_score(residual)
    k = int(corrupted.sum())
    auc = (rankdata(residual.numpy())[corrupted.numpy()].sum() - k * (k + 1) / 2) / (k * (n - k))
    return auc, spearmanr(score.numpy(), error.numpy())[0]


@torch.no_grad()
def evaluate(model, sample, setting, seed, diagnostics=False):
    data, L, Q, corrupted = sample
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 12345)
    features = {}

    # Intervene only at inference, keeping the original forward pass.
    def adjust(module, args):
        Z, beta = args
        if setting == 'Off':
            return Z, torch.zeros_like(beta)
        if setting == 'Mean':
            return Z, beta.mean().expand_as(beta)
        if setting == 'Shuffle':
            return Z, beta[torch.randperm(n, generator=gen)]
        if setting == 'Fixed':
            # Replay the first row/column draws at the next layer.
            torch.manual_seed(seed)
        if diagnostics:
            features[module] = (*model.cache_sample, Z)

    hooks = [att.register_forward_pre_hook(adjust) for att in model.attn_modules]
    try:
        L_list, S_list = model(data, model_eval=True)
    finally:
        for hook in hooks:
            hook.remove()

    metrics = {}
    for l in (layer_list if diagnostics else [layer]):
        metrics[l] = recovery_metrics(L, L_list[l - 1], Q)
        if diagnostics:
            feature = features[model.attn_modules[l - 1]]
            metrics[l] += score_metrics(model, feature, data, L, S_list[l - 1], corrupted)
        else:
            metrics[l] += (np.nan, np.nan)
    return metrics, L_list


def run(sigma, c, init):
    print(f'Sigma: {sigma}, c: {c}, seed: {init}')
    model = get_model(sigma, c, init)
    modes = settings if c == 4 else ['Full']
    if 'Untrained' in modes:
        set_seed(seed=init)
        untrained = AOC_RPCA(layer, n_comp, n, ths=model.ths[0].item(), c=c, sim_thresh=0.2).eval()
    results = []
    heat = np.zeros((len(layer_list), m, n))
    for seed in test_seeds:
        data, L, Q, corrupted = generate_data(seed, sigma)
        sample = data, L, torch.linalg.qr(Q.double())[0], corrupted
        for j in range(repeat):
            path_seed = 40000 + repeat * (seed - 201) + j
            for setting in modes:
                net = untrained if setting == 'Untrained' else model
                diagnostics = setting == 'Full' and sigma == 0.3
                metrics, preds = evaluate(net, sample, setting, path_seed, diagnostics)
                for l, values in metrics.items():
                    results.append([sigma, c, init, seed, path_seed, setting, l, *values])
                if diagnostics and c == 4 and seed == 201:
                    for i, l in enumerate(layer_list):
                        err = (preds[l - 1] - L).abs()
                        heat[i] += torch.cat([err[:, ~corrupted], err[:, corrupted]], dim=1).numpy() / repeat
    return results, heat


def plot_errors(heat):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    colors = ['#ffffff', '#ffe5af', '#ffa154', '#f44950', '#b31b6b', '#450956']
    cmap = LinearSegmentedColormap.from_list('sunset', colors)
    heat = heat.reshape(len(layer_list), m // 8, 8, n).mean(axis=2)
    for name, data, vmax in [('a', heat[:, :, :-20], 0.06), ('b', heat[:, :, -20:], 0.21)]:
        fig, axes = plt.subplots(1, len(layer_list), figsize=(3.5, 1.38), squeeze=False)
        fig.subplots_adjust(left=0.077, right=0.87, bottom=0.14, top=0.852, wspace=0.105)
        for i, ax in enumerate(axes[0]):
            width = data.shape[-1]
            im = ax.imshow(data[i], cmap=cmap, aspect='auto', interpolation='nearest', vmin=0, vmax=vmax)
            ax.set_title(f'Layer {layer_list[i]}', fontsize=9, pad=3)
            ax.set_xticks([0, width / 2 - 0.5, width - 1], [1, width // 2, width])
            ax.get_xticklabels()[0].set_ha('left')
            ax.get_xticklabels()[-1].set_ha('right')
            ax.set_yticks([] if i else [0, 15.5, 31.5, 47.5, 63], [] if i else [1, 128, 256, 384, 512])
            ax.tick_params(labelsize=7, length=0, pad=2)
            ax.spines[:].set_visible(False)
        bar = fig.add_axes([0.896, 0.14, 0.016, 0.712])
        fig.colorbar(im, cax=bar, ticks=np.linspace(0, vmax, 4), format='%.2f')
        bar.spines[:].set_visible(False)
        bar.tick_params(labelsize=7, length=0, pad=2)
        fig.savefig(os.path.join(result_dir, f'sunset_{name}.png'), dpi=400)
        plt.close(fig)


def summarize(data, keys, metrics, filename):
    # Each independent test matrix contributes one value to the mean and sample SD.
    per_matrix = data.groupby(keys + ['seed'], sort=False)[metrics].mean()
    table = per_matrix.groupby(level=list(range(len(keys))), sort=False).agg(['mean', 'std'])
    print(table.round(3).to_string())
    table.to_csv(os.path.join(result_dir, filename))


def save_results(rows, maps):
    os.makedirs(result_dir, exist_ok=True)
    columns = ['sigma', 'c', 'init', 'seed', 'path', 'setting', 'layer', 'SPE', 'RRE', 'AUROC', 'SRCC']
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(result_dir, 'results.csv'), index=False)
    ablation = df[(df.c == 4) & (df.layer == layer)]
    sampling = df[(df.sigma == 0.3) & (df.setting == 'Full') & ((df.layer == layer) | (df.c == 4))]
    if not ablation.empty:
        summarize(ablation, ['sigma', 'setting'], ['SPE', 'RRE'], 'ablation.csv')
    if not sampling.empty:
        summarize(sampling, ['c', 'layer'], ['SPE', 'RRE', 'AUROC', 'SRCC'], 'sampling.csv')
    if maps:
        heat = np.mean(maps, axis=0)
        np.save(os.path.join(result_dir, 'heat.npy'), heat)
        plot_errors(heat)


if __name__ == '__main__':
    start = time()
    torch.set_num_threads(1)
    rows, maps = [], []
    for sigma in sigma_list:
        for c in c_list:
            if sigma != 0.3 and c != 4:
                continue
            for init in init_seeds:
                results, heat = run(sigma, c, init)
                rows.extend(results)
                if sigma == 0.3 and c == 4 and 'Full' in settings:
                    maps.append(heat)
    save_results(rows, maps)
    print(f'Time cost: {time() - start:.2f}s')
