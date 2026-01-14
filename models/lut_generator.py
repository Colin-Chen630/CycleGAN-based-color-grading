import torch
import torch.nn as nn
from utils.lut import identity_lut


class LUTGenerator(nn.Module):
    def __init__(self, lut_dim: int = 33, identity_init: bool = True, max_delta: float = 0.15):
        super().__init__()
        self.lut_dim = lut_dim
        self.max_delta = float(max_delta)
        D = lut_dim

        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 7, 2, 3), nn.InstanceNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.InstanceNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, 2, 1), nn.InstanceNorm2d(256), nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(256, 3 * D * D * D)

        # store identity LUT as buffer (not trainable)
        id_lut = identity_lut(D).view(1, 3, D, D, D)  # (1,3,D,D,D)
        self.register_buffer("id_lut", id_lut)

        if identity_init:
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.bias.zero_()  # residual init = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x).flatten(1)
        out = self.fc(h)

        D = self.lut_dim
        delta = out.view(-1, 3, D, D, D)

        # limit per-bin deviation (insurance against crazy color shifts)
        if self.max_delta > 0:
            delta = self.max_delta * torch.tanh(delta / max(1e-6, self.max_delta))
        lut = self.id_lut + delta

        lut = torch.clamp(lut, 0.0, 1.0)
        return lut

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from utils.lut import identity_lut


# class LUTGenerator(nn.Module):
#     def __init__(self, lut_dim: int = 33, identity_init: bool = True):
#         super().__init__()
#         self.lut_dim = lut_dim
#         D = lut_dim

#         self.enc = nn.Sequential(
#             nn.Conv2d(3, 32, 7, 2, 3), nn.InstanceNorm2d(32), nn.ReLU(True),
#             nn.Conv2d(32, 64, 3, 2, 1), nn.InstanceNorm2d(64), nn.ReLU(True),
#             nn.Conv2d(64, 128, 3, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True),
#             nn.Conv2d(128, 256, 3, 2, 1), nn.InstanceNorm2d(256), nn.ReLU(True),
#             nn.AdaptiveAvgPool2d((1, 1)),
#         )
#         self.fc = nn.Linear(256, 3 * D * D * D)

#         if identity_init:
#             with torch.no_grad():
#                 id_lut = identity_lut(D).reshape(-1)
#                 self.fc.weight.zero_()
#                 self.fc.bias.copy_(id_lut)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         h = self.enc(x).flatten(1)
#         out = self.fc(h)
#         D = self.lut_dim
#         lut = out.view(-1, 3, D, D, D)
#         lut = lut.sigmoid()
#         return lut
