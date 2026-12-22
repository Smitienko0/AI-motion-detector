"""Видео-превью сцен (AnimPreview)."""
import cv2
import numpy as np
from PIL import Image, ImageTk

from config import T_FRAMES, H_IMG, W_IMG
from generator import generate_scene
from image_pool import get_pool


class AnimPreview:
    def __init__(self, app, label, info_var):
        self.app = app
        self.label = label
        self.info_var = info_var
        self.scenes = []
        self.t = 0
        self.playing = False
        self.after_id = None
        self.fps = 10
        self.n_scenes = 4
        self.cols = 2
        self._closed = False

    def regenerate(self):
        if self._closed:
            return
        cfg = self.app.gen_cfg
        self.scenes = [generate_scene(cfg=cfg) for _ in range(self.n_scenes)]
        self.t = 0
        self._render()

    def play(self):
        if self.playing or self._closed:
            return
        self.playing = True
        self._tick()

    def pause(self):
        self.playing = False
        if self.after_id is not None:
            try:
                self.app.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.play()

    def set_fps(self, fps):
        self.fps = max(1, int(fps))

    def _tick(self):
        if not self.playing or self._closed:
            return
        if not self.scenes:
            self.after_id = self.app.root.after(200, self._tick)
            return
        self.t = (self.t + 1) % T_FRAMES
        self._render()
        self.after_id = self.app.root.after(max(20, int(1000 / self.fps)), self._tick)
    def _render(self):
        if self._closed or not self.scenes:
            return
        show_outline = bool(self.app.show_outline_var.get())
        cells = []
        for frames, masks in self.scenes:
            fr = (frames[self.t].transpose(1, 2, 0) * 255).astype(np.uint8)
            ov = fr.copy()
            if show_outline:
                mask = masks[self.t]
                if mask is not None:
                    m = (mask > 0.5).astype(np.uint8) * 255
                    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(ov, cnts, -1, (0, 255, 0), 1)
            cells.append(ov)

        rows = (len(cells) + self.cols - 1) // self.cols
        row_imgs = []
        for r in range(rows):
            row = cells[r * self.cols:(r + 1) * self.cols]
            if len(row) < self.cols:
                row += [np.zeros((H_IMG, W_IMG, 3), np.uint8)] * (self.cols - len(row))
            row_imgs.append(np.concatenate(row, axis=1))
        grid = np.concatenate(row_imgs, axis=0)
        grid = cv2.resize(grid, (grid.shape[1] * 2, grid.shape[0] * 2),
                          interpolation=cv2.INTER_NEAREST)
        try:
            photo = ImageTk.PhotoImage(Image.fromarray(grid))
            self.label.config(image=photo)
            self.label.image = photo
        except Exception:
            return

        cfg = self.app.gen_cfg
        pool = get_pool()
        n_imgs = len(pool.images) if pool is not None else 0
        self.info_var.set(
            f"кадр {self.t + 1}/{T_FRAMES} | фото: {n_imgs} | "
            f"движ: {cfg.moving_objects} | стат: {cfg.static_objects} | "
            f"пусто: {cfg.empty_scene_prob*100:.0f}%"
        )

    def close(self):
        self.playing = False
        self._closed = True
        if self.after_id is not None:
            try:
                self.app.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None