"""Конфигурация: константы и GenConfig."""
import os
from dataclasses import dataclass, asdict, fields

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True

T_FRAMES, H_IMG, W_IMG = 10, 100, 100
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")


@dataclass
class GenConfig:
    # движение
    speed_min: float = 0.5
    speed_max: float = 3.0
    force_std: float = 0.4
    damping: float = 0.1
    # хаотичная инерция
    mass_min: float = 0.5
    mass_max: float = 3.0
    mass_change_prob: float = 0.1
    brake_prob: float = 0.02
    # цвет объекта
    blend_with_bg_prob: float = 0.35
    grayscale_prob: float = 0.15
    color_sat_min: float = 0.35
    color_sat_max: float = 1.0
    color_val_min: float = 0.25
    color_val_max: float = 1.0
    color_hue_shift: float = 0.0
    color_jitter: float = 0.0
    # размер объекта
    obj_size_min: int = 14
    obj_size_max: int = 32
    # веса форм
    w_blob_compound: float = 1.0
    w_limb: float = 1.2
    w_rounded_poly: float = 1.0
    w_star_branch: float = 1.0
    w_composite: float = 1.2
    # фон (базовые)
    bg_gradient: float = 0.5
    bg_noise: float = 0.4
    bg_texture: float = 0.5
    bg_sky: float = 0.3
    # цветокоррекция фона
    bg_color_jitter: float = 0.3
    bg_brightness: float = 0.0
    bg_hue_shift: float = 0.0
    bg_tint_prob: float = 0.2
    # объекты
    moving_objects: int = 1
    static_objects: int = 2
    empty_scene_prob: float = 0.15
    # шумы
    noise_std: float = 0.02
    temporal_noise_std: float = 0.025

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})