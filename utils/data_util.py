import os
import zipfile
from io import BytesIO
from pathlib import Path
import random
import numpy as np
from PIL import Image
from skimage.transform import resize


def get_mall_dataset(ratio=1, n_sample=50, seed=1, rgb=False, zip_path=None):
    random.seed(seed)
    np.random.seed(seed)

    if zip_path is None:
        DATADIR = os.path.join(os.getcwd(), 'data')
        zip_path = Path(DATADIR, 'mall.zip')
    frames = []
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        all_files = [f for f in zip_ref.namelist() if f.endswith('.jpg')]
        n_sample = min(n_sample, len(all_files))
        selected_files = random.sample(all_files, n_sample)
        if rgb:
            for file_path in selected_files:
                with zip_ref.open(file_path) as file:
                    img_data = BytesIO(file.read())
                    frame = Image.open(img_data)
                    frames.append(frame)
            small_frames = [frame.resize((int(frame.width * ratio), int(frame.height * ratio)))
                            for frame in frames]
            tensor_data = np.stack([np.array(frame) for frame in small_frames], axis=-1)
            height, width, channels, n_frames = tensor_data.shape
            tensor_reshaped = tensor_data.transpose(0, 1, 3, 2)
            data = tensor_reshaped.reshape(height * width, n_frames * channels)
        else:
            for file_path in selected_files:
                with zip_ref.open(file_path) as file:
                    img_data = BytesIO(file.read())
                    frame = Image.open(img_data).convert('L')
                    frames.append(frame)
            small_frames = [frame.resize((int(frame.width * ratio), int(frame.height * ratio)))
                            for frame in frames]
            data = np.stack(small_frames, -1).reshape(-1, len(small_frames))
    return data / 255.0


def scale_img(img):
    img = img.astype(np.float32)
    img = (img - img.min()) / max(1e-8, (img.max() - img.min()))
    return img


def bounded_shape(shape, max_side):
    if max_side <= 0:
        return shape
    h, w = shape
    scale = min(1.0, max_side / max(h, w))
    return max(1, int(round(h * scale))), max(1, int(round(w * scale)))


def resize_rpca_matrix(mat, old_shape, new_shape, rgb):
    if old_shape == new_shape:
        return mat
    h, w = old_shape
    new_h, new_w = new_shape
    n = mat.shape[1] // 3 if rgb else mat.shape[1]
    cols = []
    for i in range(n):
        if rgb:
            img = mat[:, 3 * i:3 * i + 3].reshape(h, w, 3)
            img = resize(img, (new_h, new_w, 3), anti_aliasing=True,
                         preserve_range=True).astype(np.float32)
            cols.extend([img[..., c].reshape(-1, 1) for c in range(3)])
        else:
            img = mat[:, i].reshape(h, w)
            img = resize(img, (new_h, new_w), anti_aliasing=True,
                         preserve_range=True).astype(np.float32)
            cols.append(img.reshape(-1, 1))
    return np.concatenate(cols, axis=1)
