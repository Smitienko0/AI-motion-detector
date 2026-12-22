"""TemporalUNet — time-distributed 2D U-Net с temporal fusion (GroupNorm)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import T_FRAMES


class TemporalUNet(nn.Module):
    def __init__(self, base=32, T=T_FRAMES):
        super().__init__()
        self.base, self.T = base, T
        self.enc1 = self._blk(3, base)
        self.enc2 = self._blk(base, base * 2)
        self.enc3 = self._blk(base * 2, base * 4)
        self.enc4 = self._blk(base * 4, base * 8)
        g = self._gn_groups(base * 8)
        self.fuse = nn.Sequential(
            nn.Conv2d(base * 8 * T, base * 8, 1),
            nn.GroupNorm(g, base * 8), nn.ReLU(inplace=True),
        )
        self.dec3 = self._blk(base * 8 + base * 4, base * 4)
        self.dec2 = self._blk(base * 4 + base * 2, base * 2)
        self.dec1 = self._blk(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    @staticmethod
    def _gn_groups(ch):
        for g in (8, 4, 2, 1):
            if ch % g == 0:
                return g
        return 1

    @classmethod
    def _blk(cls, ic, oc):
        g = cls._gn_groups(oc)
        return nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1), nn.GroupNorm(g, oc), nn.ReLU(inplace=True),
            nn.Conv2d(oc, oc, 3, padding=1), nn.GroupNorm(g, oc), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        e1 = self.enc1(xf)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        c, h, w = e4.shape[1], e4.shape[2], e4.shape[3]
        e4 = e4.reshape(B, T, c, h, w).permute(0, 2, 1, 3, 4).reshape(B, c * T, h, w)
        bn = self.fuse(e4)
        e3l = e3.reshape(B, T, -1, e3.shape[2], e3.shape[3])[:, -1]
        e2l = e2.reshape(B, T, -1, e2.shape[2], e2.shape[3])[:, -1]
        e1l = e1.reshape(B, T, -1, e1.shape[2], e1.shape[3])[:, -1]
        d = F.interpolate(bn, size=e3l.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec3(torch.cat([d, e3l], 1))
        d = F.interpolate(d, size=e2l.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec2(torch.cat([d, e2l], 1))
        d = F.interpolate(d, size=e1l.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec1(torch.cat([d, e1l], 1))
        return self.out(d)