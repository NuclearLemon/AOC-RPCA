import random
import numpy as np
import pandas as pd
from scipy.ndimage import convolve, gaussian_filter
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity, normalized_root_mse
from skimage.transform import resize


SBI_METRIC_COLUMNS = ["AGE", "pEPs", "pCEPs", "MS-SSIM", "PSNR"]


def _calculate_metrics(true, rec, rgb):
    mse = mean_squared_error(true, rec)
    nrmse = normalized_root_mse(true, rec, normalization='euclidean')
    psnr = peak_signal_noise_ratio(true, rec, data_range=1.0)
    if rgb:
        ssim = structural_similarity(true, rec, channel_axis=-1, data_range=1.0)
    else:
        ssim = structural_similarity(true, rec, data_range=1.0)
    return [mse, nrmse, psnr, ssim]


def _get_sample(data, idx, reshape_shape, rgb):
    if rgb:
        base = idx * 3
        channels = [data[:, base + k].reshape(reshape_shape) for k in range(3)]
        return np.stack(channels, axis=-1)
    else:
        return data[:, idx].reshape(reshape_shape)


def get_recovery_metrics(L_true, S_true, L_rec, S_rec, index_map, h, w, rgb=False):
    for arr, name in zip([L_true, S_true, L_rec, S_rec],
                         ['L_true', 'S_true', 'L_rec', 'S_rec']):
        if arr is None:
            raise ValueError(f"{name} is None")
    assert L_true.shape == L_rec.shape and S_true.shape != S_rec.shape
    df_columns = ['MSE', 'NRMSE', 'PSNR', 'SSIM']
    df_L, df_S = pd.DataFrame(columns=df_columns), pd.DataFrame(columns=df_columns)

    reshape_shape = (h, w)
    if index_map is not None:
        for sparse, indices in index_map.items():
            if not indices:
                continue
            n = len(indices)
            metrics_L, metrics_S = np.zeros(4), np.zeros(4)  # [MSE, NRMSE, PSNR, SSIM]
            for idx in indices:
                l_true = _get_sample(L_true, idx, reshape_shape, rgb=rgb)
                l_rec = _get_sample(L_rec, idx, reshape_shape, rgb=rgb)
                s_true = _get_sample(S_true, idx, reshape_shape, rgb=rgb)
                s_rec = _get_sample(S_rec, idx, reshape_shape, rgb=rgb)
                metrics_L += _calculate_metrics(l_true, l_rec, rgb=rgb)
                metrics_S += _calculate_metrics(s_true, s_rec, rgb=rgb)
            metrics_L /= n
            metrics_S /= n
            key = f"{sparse}"
            df_L.loc[key] = metrics_L
            df_S.loc[key] = metrics_S
    else:
        n = L_rec.shape[1]
        if rgb:
            n = int(n / 3)
        metrics_L, metrics_S = np.zeros(4), np.zeros(4)  # [MSE, NRMSE, PSNR, SSIM]
        for idx in range(n):
            l_true = _get_sample(L_true, idx, reshape_shape, rgb=rgb)
            l_rec = _get_sample(L_rec, idx, reshape_shape, rgb=rgb)
            s_true = _get_sample(S_true, idx, reshape_shape, rgb=rgb)
            s_rec = _get_sample(S_rec, idx, reshape_shape, rgb=rgb)
            metrics_L += _calculate_metrics(l_true, l_rec, rgb=rgb)
            metrics_S += _calculate_metrics(s_true, s_rec, rgb=rgb)
        metrics_L /= n
        metrics_S /= n
        key = ''
        df_L.loc[key] = metrics_L
        df_S.loc[key] = metrics_S
    return df_L, df_S


def get_recovery_metrics_L(L_true, L_rec, shape, rgb=False):
    metrics_L, metrics_S = np.zeros(4), np.zeros(4)  # [MSE, NRMSE, PSNR, SSIM]
    n = int(L_true.shape[1] / 3) if rgb else L_true.shape[1]
    for i in range(n):
        l_true = _get_sample(L_true, i, shape, rgb=rgb)
        l_rec = _get_sample(L_rec, i, shape, rgb=rgb)
        metrics_L += _calculate_metrics(l_true, l_rec, rgb=rgb)
    metrics_L /= n
    return metrics_L


def _to_uint_range(img, data_range=1.0):
    img = np.asarray(img, dtype=np.float64)
    if data_range == 1.0:
        img = img * 255.0
    return np.clip(img, 0.0, 255.0)


def _to_luma(img):
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img
    return 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]


def _matrix_sample(mat, idx, shape, rgb):
    if rgb:
        return mat[:, 3 * idx:3 * idx + 3].reshape(shape[0], shape[1], 3)
    return mat[:, idx].reshape(shape)


def _msssim_gray(img, ref, data_range=255.0):
    img = np.asarray(img, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float64)
    levels = len(weights)
    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    mcs = []
    for level in range(levels):
        if min(img.shape) < 11:
            break
        mu1 = gaussian_filter(img, sigma=1.5, truncate=3.5)
        mu2 = gaussian_filter(ref, sigma=1.5, truncate=3.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu12 = mu1 * mu2
        sigma1_sq = gaussian_filter(img * img, sigma=1.5, truncate=3.5) - mu1_sq
        sigma2_sq = gaussian_filter(ref * ref, sigma=1.5, truncate=3.5) - mu2_sq
        sigma12 = gaussian_filter(img * ref, sigma=1.5, truncate=3.5) - mu12
        cs_map = (2.0 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
        ssim_map = ((2.0 * mu12 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        cs = max(float(np.mean(cs_map)), 0.0)
        ssim = max(float(np.mean(ssim_map)), 0.0)
        if level == levels - 1 or min(img.shape) < 22:
            used_weights = weights[:len(mcs) + 1]
            used_weights = used_weights / used_weights.sum()
            vals = np.array(mcs + [ssim], dtype=np.float64)
            return float(np.prod(vals ** used_weights))
        mcs.append(cs)
        img = resize(img, (img.shape[0] // 2, img.shape[1] // 2),
                     anti_aliasing=True, preserve_range=True)
        ref = resize(ref, (ref.shape[0] // 2, ref.shape[1] // 2),
                     anti_aliasing=True, preserve_range=True)
    return float("nan")


def background_metrics_image(gt, pred, threshold=20.0, data_range=1.0, valid_mask=None):
    gt_gray = _to_luma(_to_uint_range(gt, data_range=data_range))
    pred_gray = _to_luma(_to_uint_range(pred, data_range=data_range))
    diff = np.abs(gt_gray - pred_gray)
    if valid_mask is None:
        valid_mask = np.ones_like(diff, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.ndim == 3:
            valid_mask = valid_mask[..., 0]
    if not np.any(valid_mask):
        return np.array([np.nan, np.nan, np.nan, np.nan, np.nan], dtype=np.float64)
    age = float(np.mean(diff[valid_mask]))
    ep = diff > threshold
    peps = float(np.mean(ep[valid_mask]) * 100.0)
    neighbor_count = convolve(
        ep.astype(np.uint8),
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.uint8),
        mode="constant",
        cval=0,
    )
    cep = ep & (neighbor_count == 4)
    pceps = float(np.mean(cep[valid_mask]) * 100.0)
    mse = float(np.mean((gt_gray[valid_mask] - pred_gray[valid_mask]) ** 2))
    psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-12)))
    pred_vis = pred_gray.copy()
    gt_vis = gt_gray.copy()
    pred_vis[~valid_mask] = 0.0
    gt_vis[~valid_mask] = 0.0
    msssim = _msssim_gray(pred_vis, gt_vis, data_range=255.0)
    return np.array([age, peps, pceps, msssim, psnr], dtype=np.float64)


def background_metrics_matrix(l_true, l_pred, shape, rgb=True, threshold=20.0, data_range=1.0,
                              mask=None):
    n = l_true.shape[1] // 3 if rgb else l_true.shape[1]
    values = []
    for idx in range(n):
        gt = _matrix_sample(l_true, idx, shape, rgb)
        pred = _matrix_sample(l_pred, idx, shape, rgb)
        if mask is not None:
            m = _matrix_sample(mask, idx, shape, rgb)
            bg = _to_luma(m) < 0.5
        else:
            bg = None
        values.append(background_metrics_image(gt, pred, threshold=threshold,
                                               data_range=data_range, valid_mask=bg))
    return pd.DataFrame([np.nanmean(np.vstack(values), axis=0)], columns=SBI_METRIC_COLUMNS)


def analyze_beta_by_sparsity(beta_list, labels_dict, rgb=True):
    if rgb:
        beta_array = np.array(beta_list).reshape(-1, 3)
    else:
        beta_array = np.array(beta_list)
    result_dict = {}
    for sparsity, sample_indices in labels_dict.items():
        if not sample_indices:
            continue
        sparsity_betas = beta_array[sample_indices]
        mean_beta_r = np.mean(sparsity_betas[:, 0])
        mean_beta_g = np.mean(sparsity_betas[:, 1])
        mean_beta_b = np.mean(sparsity_betas[:, 2])
        std_beta_r = np.std(sparsity_betas[:, 0])
        std_beta_g = np.std(sparsity_betas[:, 1])
        std_beta_b = np.std(sparsity_betas[:, 2])
        result_dict[sparsity] = {
            'sample_count': len(sample_indices),
            'mean_beta': {
                'R': mean_beta_r,
                'G': mean_beta_g,
                'B': mean_beta_b
            },
            'std_beta': {
                'R': std_beta_r,
                'G': std_beta_g,
                'B': std_beta_b
            },
        }

    return result_dict


def print_analysis_results(result_dict):
    sorted_sparsities = sorted(result_dict.keys(), key=lambda x: float(x))
    data_for_df = {}
    for sparsity in sorted_sparsities:
        data = result_dict[sparsity]
        mean, std = data['mean_beta'], data['std_beta']
        data_for_df[sparsity] = {
            'R': f"{mean['R']:.2f}±{std['R']:.2f}",
            'G': f"{mean['G']:.2f}±{std['G']:.2f}",
            'B': f"{mean['B']:.2f}±{std['B']:.2f}"
        }
    df = pd.DataFrame(data_for_df).T
    df.columns = ['R', 'G', 'B']
    print(df)
    print("-" * 40)
    return df


def random_sample_indices(n, k, seed=42):
    if k > n:
        raise ValueError("k cannot be greater than n")
    random.seed(seed)
    indices = random.sample(range(n), k)
    indices.sort()
    result = {str(i + 1): idx for i, idx in enumerate(indices)}
    return result
