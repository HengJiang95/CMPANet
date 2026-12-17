import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, factor=32, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False
        self.groups = factor
        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.GroupNorm(in_channel // self.groups, out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class SFM(nn.Module):
    def __init__(self, dim, factor):
        super(SFM, self).__init__()
        self.sp = nn.Sequential(
            nn.Conv2d(3 * factor ** 2, dim // 2, 1),
            nn.Conv2d(dim // 2, dim // 2, 3, 1, 1, groups=dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 1),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.GELU()
        )

        self.fr = nn.Sequential(
            nn.Conv2d(6 * factor ** 2, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU()
        )

        self.agg = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GELU()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        x_sp = self.sp(x)
        ffted = torch.fft.rfft2(x, norm='ortho')
        x_fft_real = torch.unsqueeze(torch.real(ffted), dim=-1)
        x_fft_imag = torch.unsqueeze(torch.imag(ffted), dim=-1)
        ffted = torch.cat((x_fft_real, x_fft_imag), dim=-1)
        ffted = rearrange(ffted, 'b c h w d -> b (c d) h w').contiguous()
        ffted = self.fr(ffted)
        ffted = rearrange(ffted, 'b (c d) h w -> b c h w d', d=2).contiguous()
        ffted = torch.view_as_complex(ffted)
        x_fr = torch.fft.irfft2(ffted, s=(h, w), norm='ortho')

        x = self.agg(torch.cat([x_sp, x_fr], dim=1))
        return x


class FAM(nn.Module):
    """特征注意模块：融合编码器特征与多尺度辅助特征。"""
    def __init__(self, in_channel):
        super(FAM, self).__init__()
        self.merge = nn.Sequential(
            BasicConv(in_channel, in_channel, kernel_size=1, stride=1, relu=True),
            BasicConv(in_channel, in_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x1, x2):
        x = x1 * x2
        out = x1 + F.tanh(self.merge(x))
        return out


class MSAFusion(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(MSAFusion, self).__init__()
        self.conv = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True),
        )

    def forward(self, x0, x1, x2):
        x = torch.cat([x0, x1, x2], dim=1)
        return self.conv(x)


class StdPool(nn.Module):
    def __init__(self):
        super(StdPool, self).__init__()

    def forward(self, x):
        b, c, _, _ = x.size()
        std = x.view(b, c, -1).std(dim=2, keepdim=True)
        std = std.reshape(b, c, 1, 1)
        return std


class EPCAGate(nn.Module):
    def __init__(self, k_size, pool_types=['avg', 'std']):
        super(EPCAGate, self).__init__()

        self.pools = nn.ModuleList([])
        for pool_type in pool_types:
            if pool_type == 'avg':
                self.pools.append(nn.AdaptiveAvgPool2d(1))
            elif pool_type == 'max':
                self.pools.append(nn.AdaptiveMaxPool2d(1))
            elif pool_type == 'std':
                self.pools.append(StdPool())
            else:
                raise NotImplementedError

        self.conv = nn.Conv2d(1, 1, kernel_size=(1, k_size), stride=1, padding=(0, (k_size - 1) // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

        w = torch.nn.Parameter(torch.FloatTensor([-0.80]), requires_grad=True)
        w = torch.nn.Parameter(w, requires_grad=True)
        self.w = w

    def forward(self, x):
        feats = [pool(x) for pool in self.pools]

        if len(feats) == 1:
            out = feats[0]
        elif len(feats) == 2:
            weight = self.sigmoid(self.w)
            out = 1 / 2 * (feats[0] + feats[1]) + weight.expand_as(feats[0]) * feats[0] + (1 - weight.expand_as(feats[1])) * feats[1]
        else:
            assert False, "Feature Extraction Exception!"

        out = out.permute(0, 3, 2, 1).contiguous()
        out = self.conv(out)
        out = out.permute(0, 3, 2, 1).contiguous()

        out = self.sigmoid(out)
        out = out.expand_as(x)
        return x * out


class EPCALayer(nn.Module):
    def __init__(self, inp, no_spatial=False):
        super(EPCALayer, self).__init__()

        lambd = 1.5
        gamma = 1
        temp = round(abs((math.log2(inp) - gamma) / lambd))
        kernel = temp if temp % 2 else temp - 1

        self.h_cw = EPCAGate(3)
        self.w_hc = EPCAGate(3)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.c_hw = EPCAGate(kernel)

    def forward(self, x):
        x_h = x.permute(0, 2, 1, 3).contiguous()
        x_h = self.h_cw(x_h)
        x_h = x_h.permute(0, 2, 1, 3).contiguous()

        x_w = x.permute(0, 3, 2, 1).contiguous()
        x_w = self.w_hc(x_w)
        x_w = x_w.permute(0, 3, 2, 1).contiguous()

        if not self.no_spatial:
            x_c = self.c_hw(x)
            x_out = 1 / 3 * (x_c + x_h + x_w)
        else:
            x_out = 1 / 2 * (x_h + x_w)

        return x_out
