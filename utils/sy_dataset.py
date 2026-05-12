import numpy as np
from collections import defaultdict
import skimage
from skimage import transform, color
from scipy.sparse import random as sparse_random
from utils.data_util import scale_img


def _split_counts_by_percent(total, percents):
    percents = np.asarray(percents, dtype=float)
    raw = percents * total
    base = np.floor(raw).astype(int)
    remainder = total - int(base.sum())
    if remainder > 0:
        frac = raw - base
        order = np.argsort(-frac)
        base[order[:remainder]] += 1
    return base


def get_sy_corrupt_data_sparsity(data_origin, num=100, seed=1, sparsity=None, percent=None,
                                 scale=1, rgb=False):
    if sparsity is None:
        sparsity = [0.8, 0.6, 0.4, 0.2]
        percent = [0.1, 0.2, 0.3, 0.4]
    sparsity = np.asarray(sparsity, dtype=float).tolist()
    percent = np.asarray(percent, dtype=float).tolist()
    if not np.isclose(np.sum(percent), 1.0, atol=1e-6):
        raise ValueError("Incorrect Percent: sum(percent) must be 1.")

    new_size = (int(scale * data_origin.shape[0]), int(scale * data_origin.shape[1]))
    data_origin = transform.resize(data_origin, new_size, anti_aliasing=True).astype(np.float32)
    m, n = data_origin.shape[:2]

    if rgb:
        if data_origin.ndim == 2:
            L0_gray = np.clip(scale_img(data_origin), 0., 1.)
            L0_rgb = np.repeat(L0_gray[..., None], 3, axis=2)  # (m,n,3)
        else:
            arr = data_origin
            if arr.shape[2] == 4:
                arr = arr[..., :3]
            elif arr.shape[2] != 3:
                arr = arr[..., :3] if arr.shape[2] > 3 else np.repeat(arr[..., :1], 3, axis=2)
            L0_rgb = np.clip(scale_img(arr), 0., 1.)
        original_img = L0_rgb  # (m,n,3)
    else:
        if data_origin.ndim == 3:
            L0 = np.clip(scale_img(color.rgb2gray(data_origin)), 0., 1.)  # (m,n)
        else:
            L0 = np.clip(scale_img(data_origin), 0., 1.)  # (m,n)
        original_img = L0

    rng = np.random.default_rng(seed)
    counts = _split_counts_by_percent(num, percent)
    s_list = np.concatenate([np.full(c, s, dtype=float) for s, c in zip(sparsity, counts)])
    assert len(s_list) == num
    rng.shuffle(s_list)
    seeds_per_sample = rng.integers(1, 10 ** 9, size=num, endpoint=False)

    HW = m * n
    cols = num * 3 if rgb else num
    data_mat = np.empty((HW, cols), dtype=np.float32)
    L_mat = np.empty((HW, cols), dtype=np.float32)
    S_mat = np.empty((HW, cols), dtype=np.float32)
    block_size = (100, 100)

    for i in range(num):
        rng_i = np.random.default_rng(int(seeds_per_sample[i]))
        s_val = float(s_list[i])

        if not rgb:
            S = np.zeros((m, n), dtype=np.float32)
            num_blocks = int(max(0.0, s_val) * 10)
            for _ in range(num_blocks):
                if m <= block_size[0] or n <= block_size[1]:
                    row_start, col_start = 0, 0
                    bs0, bs1 = m, n
                else:
                    row_start = rng_i.integers(0, m - block_size[0])
                    col_start = rng_i.integers(0, n - block_size[1])
                    bs0, bs1 = block_size
                noise_block = rng_i.random((bs0, bs1), dtype=np.float32)
                S[row_start:row_start + bs0, col_start:col_start + bs1] = noise_block
            csr = sparse_random(
                m, n,
                density=max(0.0, min(1.0, s_val)),
                format='csr',
                random_state=int(seeds_per_sample[i]),
                data_rvs=lambda size: rng_i.uniform(0.0, 1.0, size=size).astype(np.float32)
            )
            S += csr.toarray().astype(np.float32)

            img_i = np.clip(L0 + S, 0.0, 1.0)
            S_i = (img_i - L0).astype(np.float32)

            data_mat[:, i] = img_i.ravel()
            L_mat[:, i] = L0.ravel()
            S_mat[:, i] = S_i.ravel()

        else:
            for c in range(3):
                rng_ic = np.random.default_rng(rng_i.integers(1, 10 ** 9))
                Sc = np.zeros((m, n), dtype=np.float32)
                num_blocks = int(max(0.0, s_val) * 10)
                for _ in range(num_blocks):
                    if m <= block_size[0] or n <= block_size[1]:
                        row_start, col_start = 0, 0
                        bs0, bs1 = m, n
                    else:
                        row_start = rng_ic.integers(0, m - block_size[0])
                        col_start = rng_ic.integers(0, n - block_size[1])
                        bs0, bs1 = block_size
                    noise_block = rng_ic.random((bs0, bs1), dtype=np.float32)
                    Sc[row_start:row_start + bs0, col_start:col_start + bs1] = noise_block

                csr = sparse_random(
                    m, n,
                    density=max(0.0, min(1.0, s_val)),
                    format='csr',
                    random_state=int(rng_ic.integers(1, 10 ** 9)),
                    data_rvs=lambda size: rng_ic.uniform(0.0, 1.0, size=size).astype(np.float32)
                )
                Sc += csr.toarray().astype(np.float32)

                imgc = np.clip(L0_rgb[..., c] + Sc, 0.0, 1.0)
                S_c = (imgc - L0_rgb[..., c]).astype(np.float32)

                base_col = i * 3 + c
                data_mat[:, base_col] = imgc.ravel()
                L_mat[:, base_col] = L0_rgb[..., c].ravel()
                S_mat[:, base_col] = S_c.ravel()
    idx = rng.permutation(num)
    s_list = s_list[idx]

    if not rgb:
        data_mat = data_mat[:, idx]
        L_mat = L_mat[:, idx]
        S_mat = S_mat[:, idx]
    else:
        def shuffle_groups(mat):
            out = np.empty_like(mat)
            for new_i, old_i in enumerate(idx):
                src = slice(old_i * 3, old_i * 3 + 3)
                dst = slice(new_i * 3, new_i * 3 + 3)
                out[:, dst] = mat[:, src]
            return out

        data_mat = shuffle_groups(data_mat)
        L_mat = shuffle_groups(L_mat)
        S_mat = shuffle_groups(S_mat)

    return original_img, data_mat, L_mat, S_mat, s_list


class SyDataset:
    def __init__(self, data_name='camera', num=200, seed=1, sparsity=None, percent=None,
                 width=512, height=512, rgb=False, scale=1):
        self.seed = seed
        self.rgb = rgb
        self.h, self.w = height, width
        self.data_o, self.data, self.L_true, self.S_true, self.sparsity_list = \
            self._generate_data(data_name, num, seed, sparsity, percent, rgb, scale=scale)
        if self.data_o is not None and self.data_o.ndim >= 2:
            self.h, self.w = self.data_o.shape[:2]
        self.num = len(self.sparsity_list)
        self._build_index_map()

    def _generate_data(self, data_name, num, seed, sparsity, percent, rgb, scale=1):
        rng = np.random.default_rng(seed)
        if data_name == 'camera':
            data_origin = skimage.data.camera().astype(np.float32)
        elif data_name == 'chelsea':
            data_origin = skimage.data.chelsea().astype(np.float32)
        elif data_name == 'coffee':
            data_origin = skimage.data.coffee().astype(np.float32)
        elif data_name == 'astronaut':
            data_origin = skimage.data.astronaut().astype(np.float32)
        elif data_name == 'rocket':
            data_origin = skimage.data.rocket().astype(np.float32)
        elif data_name == 'logo':
            data_origin = skimage.data.logo().astype(np.float32)
        else:
            raise ValueError()
        data_o, data_k, Lt_k, St_k, sparsity_k = get_sy_corrupt_data_sparsity(
            data_origin=data_origin, num=num, seed=int(rng.integers(1, 10 ** 9)),
            sparsity=sparsity, percent=percent, rgb=rgb, scale=scale
        )
        data_o = data_o.astype(np.float32) if data_o is not None else None
        data, L_true, S_true = data_k.astype(np.float32), Lt_k.astype(np.float32), St_k.astype(np.float32)
        sparsity_list = [float(s) for s in sparsity_k]
        return data_o, data, L_true, S_true, sparsity_list

    def _build_index_map(self):
        self.index_map = defaultdict(list)
        for idx, sparse in enumerate(self.sparsity_list):
            self.index_map[sparse].append(idx)

    def get_visualization_indices(self, seed=None):
        if seed is None:
            seed = self.seed
        rng = np.random.default_rng(seed)
        viz_indices = {}
        for sparse, indices in self.index_map.items():
            if len(indices) > 0:
                index_show = int(rng.integers(0, len(indices)))
                viz_indices[sparse] = indices[index_show]
        return viz_indices

    def get_index_mapping(self):
        """return {sparsity: [sample_indices]}。"""
        return self.index_map

    def log_dataset_info(self):
        for sparse, indices in self.index_map.items():
            print(f"Sparse: {sparse} -> {len(indices)} samples")

    def sample_by_sparsity_ratio(self, n=10, seed=None):
        if seed is None:
            seed = self.seed
        rng = np.random.default_rng(seed)
        sparsity_levels = sorted(self.index_map.keys())
        counts = {}
        total_samples = self.num
        for sparsity in sparsity_levels:
            ratio = len(self.index_map[sparsity]) / total_samples
            counts[sparsity] = max(1, int(n * ratio))

        total_count = sum(counts.values())
        if total_count < n:
            max_sparsity = max(sparsity_levels)
            counts[max_sparsity] += n - total_count
        elif total_count > n:
            min_sparsity = min(sparsity_levels)
            counts[min_sparsity] -= total_count - n

        sampled_indices = []
        for sparsity, count in counts.items():
            available = self.index_map[sparsity]
            if len(available) >= count:
                sampled = rng.choice(available, count, replace=False)
            else:
                sampled = available
            sampled_indices.extend(sampled)

        if len(sampled_indices) < n:
            remaining = n - len(sampled_indices)
            all_indices = list(range(self.num))
            available = [i for i in all_indices if i not in sampled_indices]
            if available:
                additional = rng.choice(available, min(remaining, len(available)), replace=False)
                sampled_indices.extend(additional)

        sampled_indices = sorted(sampled_indices)

        tick_labels = []
        for idx in sampled_indices:
            sparsity_val = self.sparsity_list[idx]
            tick_labels.append(f"{sparsity_val:.1f}")

        sorted_pairs = sorted(zip(sampled_indices, tick_labels), key=lambda x: self.sparsity_list[x[0]])
        sampled_indices, tick_labels = zip(*sorted_pairs)
        sampled_indices = list(sampled_indices)
        tick_labels = list(tick_labels)

        return sampled_indices, tick_labels
