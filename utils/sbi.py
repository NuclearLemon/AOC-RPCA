import io, os, re, random
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image


class SBI:
    IMG_EXTS = {".png"}  # keep SBI default

    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.gt_zip = self._find_gt_zip(self.root)

    def load(self, name, mode="all", frame_range=None, n=None, seed=42,
             rgb=False, shuffle=True, normalize=True):
        """
        Returns:
          X: (m, n) if gray; (m, 3n) if RGB with [1_R,1_G,1_B,2_R,2_G,2_B,...]
          L: same shape as X (GT tiled)
          img_shape: (H, W)
        """
        data_zip = self._find_zip(self.root, name)
        frames = self._sort_natural(self._list_images_in_zip(data_zip))

        if mode == "range" and frame_range is not None:
            s, e = frame_range[:2]
            st = frame_range[2] if len(frame_range) > 2 else 1
            frames = frames[s:e:st]
        elif mode == "random":
            assert n and n > 0, "mode='random' requires n>0"
            random.Random(seed).shuffle(frames)
            frames = frames[:n]
        assert frames, "no frames matched"

        H, W, _ = self._read_image_from_zip(data_zip, frames[0], rgb=rgb).shape
        img_shape = (H, W)
        gt_img = self._find_and_read_gt(self.gt_zip, name, target_size=(W, H), rgb=rgb)
        cols = []

        if not rgb:  # gray => (H,W,1) each, stack columns
            for f in frames:
                arr = self._read_image_from_zip(data_zip, f, rgb=False)  # H,W,1
                cols.append(arr.reshape(-1, 1))
            X = np.concatenate(cols, axis=1)  # (m, n)
            L = np.repeat(gt_img.reshape(-1, 1), X.shape[1], axis=1)
        else:  # color => flatten per-channel in RGB order
            for f in frames:
                arr = self._read_image_from_zip(data_zip, f, rgb=True)  # H,W,3
                r, g, b = (arr[..., i].reshape(-1, 1) for i in range(3))
                cols.extend([r, g, b])
            X = np.concatenate(cols, axis=1)  # (m, 3n)
            r, g, b = (gt_img[..., i].reshape(-1, 1) for i in range(3))
            L = np.concatenate([r, g, b] * len(frames), axis=1)
        if shuffle:
            idx = np.arange(X.shape[1]); random.Random(seed).shuffle(idx.tolist())
            X, L = X[:, idx], L[:, idx]

        X = X.astype(np.float32); L = L.astype(np.float32)
        if normalize: X, L = X / 255.0, L / 255.0
        return X, L, img_shape

    @staticmethod
    def _find_zip(root, name):
        cands = [p for p in root.glob("*.zip") if name.lower() in p.name.lower()]
        assert cands, f"zip containing '{name}' not found in {root}"
        return sorted(cands, key=lambda p: len(p.name))[0]

    @staticmethod
    def _find_gt_zip(root):
        # pick a zip likely to be the GT bundle
        pats = ("gt", "groundtruth", "background", "truebg", "bg")
        cands = [p for p in root.glob("*.zip") if any(s in p.name.lower() for s in pats)]
        assert cands, f"GT zip not found in {root} (expected name contains one of {pats})"
        return sorted(cands, key=lambda p: len(p.name))[0]

    @staticmethod
    def _list_images_in_zip(zip_path):
        with ZipFile(zip_path) as z:
            return [f for f in z.namelist() if os.path.splitext(f)[1].lower() in SBI.IMG_EXTS]

    @staticmethod
    def _sort_natural(lst):
        def key(s): return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
        return sorted(lst, key=key)

    @staticmethod
    def _read_image_from_zip(zip_path, inner_path, rgb=False):
        with ZipFile(zip_path) as z, z.open(inner_path) as f:
            im = Image.open(io.BytesIO(f.read()))
            im = im.convert("RGB") if rgb else im.convert("L")
        return np.array(im) if rgb else np.array(im)[..., None]

    @staticmethod
    def _find_and_read_gt(gt_zip, name, target_size, rgb):
        with ZipFile(gt_zip) as z:
            imgs = [f for f in z.namelist()
                    if os.path.splitext(f)[1].lower() in SBI.IMG_EXTS
                    and name.lower() in f.lower()]
            assert imgs, f"GT for '{name}' not found in {gt_zip}"
            gt_path = sorted(imgs, key=lambda s: len(s))[0]
            with z.open(gt_path) as f:
                im = Image.open(io.BytesIO(f.read()))
                im = im.convert("RGB") if rgb else im.convert("L")
        im = im.resize(target_size, Image.BILINEAR)
        arr = np.array(im)
        return arr if rgb else arr[..., None]
