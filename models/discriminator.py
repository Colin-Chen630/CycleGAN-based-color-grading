import torch.nn as nn


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 3, ndf: int = 64):
        super().__init__()
        def C(in_c, out_c, k=4, s=2, p=1, norm=True):
            layers = [nn.Conv2d(in_c, out_c, k, s, p)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, True))
            return layers

        self.net = nn.Sequential(
            *C(in_ch, ndf, norm=False),
            *C(ndf, ndf*2),
            *C(ndf*2, ndf*4),
            nn.Conv2d(ndf*4, 1, 4, 1, 1)
        )

    def forward(self, x):
        return self.net(x)
