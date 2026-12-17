import torch
import torch.nn as nn
from models.layers import EPCALayer
from models.LWN import _as_wavelet, get_filter_tensors, DWT, IDWT


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SLGCA(nn.Module):
    """Spatial local global context aggregation module."""
    def __init__(self, dim, heads=2):
        super().__init__()
        self.heads = heads
        self.qkvl = nn.Sequential(
            nn.Conv2d(dim // 2, (dim // 4) * self.heads, 1, padding=0),
            nn.GroupNorm(2, (dim // 4) * self.heads),
        )
        self.pool_qk = nn.AvgPool2d(kernel_size=4, stride=2, padding=1)
        self.pool_kq = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv_out = nn.Conv2d(dim, dim, 1, padding=0)
        self.act = nn.GELU()

        self.qkv = nn.Conv3d(dim // 2, dim // 2, kernel_size=(1, 1, 1), bias=False)
        self.qkv_dwconv = nn.Conv3d(dim // 2, dim // 2, kernel_size=(3, 3, 3), stride=1, padding=1, groups=dim // 2, bias=False)
        self.fc = nn.Conv3d(1 * self.heads, 4, kernel_size=(1, 1, 1), bias=True)
        self.dep_conv = nn.Conv3d(2 * dim // self.heads, dim // 2, kernel_size=(3, 3, 3), bias=True, groups=dim // self.heads, padding=1)

    def forward(self, x):
        B, C, H, W = x.shape

        x1, x2 = torch.split(x, [C // 2, C // 2], dim=1)

        x1 = x1.unsqueeze(2)
        qkv = self.act(self.qkv_dwconv(self.qkv(x1)))
        qkv = qkv.squeeze(2)
        f_conv = qkv.permute(0, 2, 3, 1)
        f_all = qkv.reshape(f_conv.shape[0], H * W, 1 * self.heads, -1).permute(0, 2, 1, 3)
        f_all = self.fc(f_all.unsqueeze(2))
        f_all = f_all.squeeze(2)

        f_conv = f_all.permute(0, 3, 1, 2).reshape(x.shape[0], 2 * x.shape[1] // self.heads, H, W)
        f_conv = f_conv.unsqueeze(2)
        x1 = self.dep_conv(f_conv)
        x1 = x1.squeeze(2)

        x2 = self.act(self.qkvl(x2))
        x2 = x2.reshape(B, self.heads, C // 4, H, W)

        q = torch.sum(x2[:, :-2, :, :, :], dim=1)
        k = x2[:, -2, :, :, :]

        q = self.pool_qk(q) + self.pool_kq(q)
        k = self.pool_qk(k) + self.pool_kq(k)

        v = x2[:, -2, :, :, :].flatten(2)
        lfeat = x2[:, -1, :, :, :]

        qk = torch.matmul(q.flatten(2), k.flatten(2).transpose(1, 2))
        qk = torch.softmax(qk, dim=1).transpose(1, 2)

        x2 = torch.matmul(qk, v).reshape(B, C // 4, H, W)

        x = torch.cat([x1, lfeat, x2], dim=1)
        return self.conv_out(x)


class FourierBlock(nn.Module):
    def __init__(self, dim):
        super(FourierBlock, self).__init__()
        self.fpre = nn.Conv2d(dim, dim, 1, 1, 0)
        self.process1 = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0)
        )
        self.process2 = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0)
        )
        self.epca = EPCALayer(inp=dim, no_spatial=False)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        _, _, H, W = x.shape
        x_freq = torch.fft.rfft2(self.fpre(x), norm='ortho')
        mag = torch.abs(x_freq)
        pha = torch.angle(x_freq)
        e_mag = self.process1(mag)
        e_pha = self.process2(pha)

        gate_pha = self.epca(e_mag - mag)
        gate_mag = self.epca(e_pha - pha)

        pha = e_pha * self.softmax(self.avgpool(gate_pha)) + e_pha
        mag = e_mag * self.softmax(self.avgpool(gate_mag)) + e_mag
        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out, s=(H, W), norm='ortho')

        return x_out + x


class simam_module(torch.nn.Module):
    def __init__(self, channels=None, e_lambda=1e-4):
        super(simam_module, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def __repr__(self):
        s = self.__class__.__name__ + '('
        s += ('lambda=%f)' % self.e_lambda)
        return s

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activaton(y)


class WaveletAttention(nn.Module):
    def __init__(self, dim):
        super(WaveletAttention, self).__init__()
        wt_type = 'haar'
        self.wavelet = _as_wavelet(wt_type)
        dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wt_type, flip=True)
        self.dec_lo = nn.Parameter(dec_lo, requires_grad=False)
        self.dec_hi = nn.Parameter(dec_hi, requires_grad=False)
        self.rec_lo = nn.Parameter(rec_lo.flip(-1), requires_grad=False)
        self.rec_hi = nn.Parameter(rec_hi.flip(-1), requires_grad=False)

        self.wavedec = DWT(self.dec_lo, self.dec_hi, wavelet=wt_type, level=1)
        self.waverec = IDWT(self.rec_lo, self.rec_hi, wavelet=wt_type, level=1)

        self.EPCA = EPCALayer(inp=dim * 3, no_spatial=False)
        self.conv1x1 = nn.Conv2d(dim * 3, dim * 3, kernel_size=1, bias=False)
        self.activate = nn.GELU()

    def forward(self, x):
        ya, (yh, yv, yd) = self.wavedec(x)
        x_dwt = torch.cat([yh, yv, yd], dim=1)
        x_dwt1 = self.conv1x1(x_dwt)
        res = self.EPCA(x_dwt1)
        res = self.conv1x1(self.activate(res)) + x_dwt

        yh, yv, yd = torch.chunk(res, 3, dim=1)
        out = self.waverec([ya, (yh, yv, yd)], None)
        return out
