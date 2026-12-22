"""Trainer: Adam + CosineAnnealingLR, train_step, save."""
import threading

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import DEVICE
from generator import generate_batch
from losses import bce_dice_loss


class Trainer:
    def __init__(self, model, lr=1e-3):
        self.model = model.to(DEVICE)
        self.optimizer = Adam(model.parameters(), lr=lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=2000)
        self.losses = []
        self.stop_event = threading.Event()

    def set_lr(self, lr):
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=2000)

    def train_step(self, batch_size, cfg):
        self.model.train()
        x, y = generate_batch(batch_size, cfg)
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = self.model(x)
        loss = bce_dice_loss(logits, y)
        self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
        self.scheduler.step()
        return loss.item()

    def save(self, path):
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "losses": self.losses,
            "base": self.model.base, "T": self.model.T,
        }, path)