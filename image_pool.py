"""Пул реальных фоновых фото из img/."""
import os

import cv2
import numpy as np


class ImagePool:
    EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm")

    def __init__(self, folder: str, target: int = 128):
        self.folder = folder
        self.target = target
        self.images = []
        self.reload()

    def reload(self):
        self.images = []
        if not os.path.isdir(self.folder):
            print(f"[ImagePool] Папка не найдена: {self.folder}")
            return
        count, fail = 0, 0
        for fn in sorted(os.listdir(self.folder)):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in self.EXT:
                continue
            p = os.path.join(self.folder, fn)
            if not os.path.isfile(p):
                continue
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is None:
                fail += 1
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                a = img[:, :, 3:4].astype(np.float32) / 255.0
                img = (img[:, :, :3] * a + 128.0 * (1 - a)).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            s = min(h, w)
            y0 = (h - s) // 2
            x0 = (w - s) // 2
            img = img[y0:y0 + s, x0:x0 + s]
            img = cv2.resize(img, (self.target, self.target),
                             interpolation=cv2.INTER_AREA)
            self.images.append(img.astype(np.float32) / 255.0)
            count += 1
        print(f"[ImagePool] Загружено {count} фото из {self.folder}"
              + (f" (не удалось прочитать: {fail})" if fail else ""))

    def random_crop(self, rng, out_size: int):
        if not self.images:
            return None
        img = self.images[int(rng.integers(0, len(self.images)))]
        H, W = img.shape[:2]
        frac = float(rng.uniform(0.3, 1.0))
        cs = max(4, int(min(H, W) * frac))
        y0 = int(rng.integers(0, H - cs + 1))
        x0 = int(rng.integers(0, W - cs + 1))
        crop = img[y0:y0 + cs, x0:x0 + cs]
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            crop = crop[:, ::-1].copy()
        if rng.random() < 0.5:
            crop = crop[::-1, :].copy()
        return crop


_pool = None


def get_pool():
    """Текущий пул (None если ещё не загружали)."""
    return _pool


def load_pool(folder: str, target: int = 128) -> ImagePool:
    """(Пере)создать пул из папки."""
    global _pool
    _pool = ImagePool(folder, target)
    return _pool


def reload_pool():
    """Перечитать существующий пул (если был создан)."""
    global _pool
    if _pool is not None:
        _pool.reload()
    return _pool