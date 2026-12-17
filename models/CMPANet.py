import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops._torch_specific import allow_ops_in_compiled_graph
allow_ops_in_compiled_graph()

from timm.layers import DropPath
from models.model_arch import (
    ChannelAttention,
    SLGCA,
    FourierBlock,
    simam_module,
    WaveletAttention,
)
from models.Radon_Transform import AT
from models.layers import BasicConv, SFM, FAM, MSAFusion
from models.LWN import _as_wavelet, get_filter_tensors, DWT, IDWT


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_channel=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.in_channel = in_channel
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = patch_size

        self.proj = nn.Conv2d(
            in_channel, embed_dim, kernel_size=kernel_size, stride=patch_size,
            padding=(kernel_size - patch_size + 1) // 2, bias=True
        )

    def forward(self, x):
        return self.proj(x)


class PatchUnEmbed(nn.Module):
    def __init__(self, patch_size=4, out_channel=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.out_channel = out_channel
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = 1

        self.proj = nn.Sequential(
            nn.Conv2d(
                embed_dim, out_channel, kernel_size=kernel_size,
                padding=kernel_size // 2, bias=True
            ),
        )

    def forward(self, x):
        return self.proj(x)


class ELGA(nn.Module):
    """Efficient Local-Global Aggregation Feed-Forward Network."""
    def __init__(self, dim, ffn_expansion_factor=2, bias=False):
        super(ELGA, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.split_channels = [hidden_features // 4, hidden_features // 4, hidden_features // 2]

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias)

        self.branch1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.split_channels[0], self.split_channels[0], kernel_size=1, bias=False),
            nn.GELU()
        )
        self.branch2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(
                self.split_channels[1], self.split_channels[1], kernel_size=3, stride=1, padding=1,
                groups=self.split_channels[1], bias=False
            ),
            nn.GELU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(
                self.split_channels[2], self.split_channels[2], kernel_size=3, padding=2,
                groups=self.split_channels[2], bias=False, dilation=2
            ),
            nn.GELU()
        )
        self.sam = simam_module()
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        residual = x
        x = self.project_in(x)
        x1, x2, x3 = torch.split(x, [self.split_channels[0], self.split_channels[1], self.split_channels[2]], dim=1)
        x11 = self.branch1(x1)
        x2 = self.branch2(x2)
        x2 = F.interpolate(x2, scale_factor=2, mode='bilinear', align_corners=True)
        x3 = self.branch3(x3)
        x = torch.cat((x11.expand_as(x1), x2, x3), dim=1)
        x = self.project_out(self.sam(x)) * self.dw(residual)
        return x + residual


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super(LayerNorm, self).__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class Mixer(nn.Module):
    """多域混合块：并行融合空间域、傅里叶域、小波域与池化分支。"""
    def __init__(
            self,
            dim,
            token_mixer_for_spatial=SLGCA,
            token_mixer_for_fourier=FourierBlock,
            token_mixer_for_wavelet=WaveletAttention,
            token_mixer_for_pool=nn.identity,
            branch_ratio=0.25,
            expand_ratio=1
    ):
        super(Mixer, self).__init__()
        self.dim = dim
        gc = int(dim * branch_ratio)
        self.mixer_spatial = token_mixer_for_spatial(dim=gc)
        self.mixer_fourier = token_mixer_for_fourier(dim=gc)
        self.mixer_wavelet = token_mixer_for_wavelet(dim=gc)
        self.mixer_pool = token_mixer_for_pool()
        self.split_indexes = (expand_ratio * dim - 3 * gc, gc, gc, gc)

        self.ca = ChannelAttention(expand_ratio * dim)
        self.gelu = nn.GELU()
        self.ca_conv = nn.Sequential(
            nn.Conv2d(expand_ratio * dim, dim, 1),
        )
        self.conv_init = nn.Sequential(
            nn.Conv2d(dim, expand_ratio * dim, 1),
            nn.Conv2d(expand_ratio * dim, expand_ratio * dim, 3, 1, 1, groups=expand_ratio * dim),
            nn.GELU()
        )

    def forward(self, x):
        x = self.conv_init(x)
        x1 = list(torch.split(x, self.split_indexes, dim=1))
        x_spatial = self.mixer_spatial(x1[0])
        x_fourier = self.mixer_fourier(x1[1])
        x_wavelet = self.mixer_wavelet(x1[2])
        x_pool = self.mixer_pool(x1[3])
        x1 = torch.cat([x_spatial, x_fourier, x_wavelet, x_pool], dim=1)
        x1 = self.gelu(x1)
        x1 = self.ca(x1)
        x = self.ca_conv(x1)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_value=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, 1, 1, 1) * init_value, requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(dim), requires_grad=True)

    def forward(self, x):
        return F.conv2d(x, weight=self.weight, bias=self.bias, groups=x.shape[1])


class Block(nn.Module):
    """并行多域 Transformer 模块。"""
    def __init__(
            self,
            dim,
            norm_layer=LayerNorm,
            token_mixer=Mixer,
            drop_path=0.1,
    ):
        super(Block, self).__init__()
        self.dim = dim
        self.pos_embed = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.mixer = token_mixer(dim=self.dim)
        self.ffn = ELGA(dim=self.dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, dim, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, dim, 1, 1)), requires_grad=True)
        self.layer_scale_1 = LayerScale(dim)
        self.layer_scale_2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.pos_embed(x)
        x = x + self.drop_path(self.beta * self.layer_scale_1(self.mixer(self.norm1(x))))
        x = x + self.drop_path(self.gamma * self.layer_scale_2(self.ffn(self.norm2(x))))
        return x


class LWN_upsample(nn.Module):
    def __init__(self, patch_size=2, embed_dim=96, out_dim=64, kernel_size=None):
        super().__init__()
        self.embed_dim = embed_dim

        wt_type = 'haar'
        self.wavelet = _as_wavelet(wt_type)
        dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wt_type, flip=True)
        self.rec_lo = nn.Parameter(rec_lo.flip(-1), requires_grad=True)
        self.rec_hi = nn.Parameter(rec_hi.flip(-1), requires_grad=True)

        self.waverec = IDWT(self.rec_lo, self.rec_hi, wavelet=wt_type, level=1)
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_dim * patch_size ** 2, kernel_size=1),
        )

    def forward(self, x):
        x = self.proj(x)
        ya, yh, yv, yd = torch.chunk(x, 4, dim=1)
        x = self.waverec([ya, (yh, yv, yd)], None)
        return x


class LWN_DownSample(nn.Module):
    """小波下采样模块：B*C*H*W -> B*(2*C)*(H/2)*(W/2)。"""
    def __init__(self, input_dim, output_dim, patch_size=2):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = output_dim

        wt_type = 'haar'
        self.wavelet = _as_wavelet(wt_type)
        dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wt_type, flip=True)
        self.dec_lo = nn.Parameter(dec_lo, requires_grad=True)
        self.dec_hi = nn.Parameter(dec_hi, requires_grad=True)

        self.wavedec = DWT(self.dec_lo, self.dec_hi, wavelet=wt_type, level=1)
        self.proj = nn.Sequential(
            nn.Conv2d(input_dim * patch_size ** 2, input_dim * 2, kernel_size=1)
        )

    def forward(self, x):
        ya, (yh, yv, yd) = self.wavedec(x)
        x = torch.cat([ya, yh, yv, yd], dim=1)
        x = self.proj(x)
        return x


class Denoise_sino(nn.Module):
    def __init__(self, in_channel=3, out_channel=3, embed_dim=[16, 32, 64, 32, 16]):
        super(Denoise_sino, self).__init__()
        self.conv_init = nn.Sequential(
            nn.Conv2d(in_channel, embed_dim[0], kernel_size=1, stride=1),
        )
        self.localfeature = nn.Sequential(
            BasicConv(embed_dim[0], embed_dim[0], kernel_size=3, stride=1, norm=False, relu=True),
            BasicConv(embed_dim[0], embed_dim[0], kernel_size=3, stride=1, norm=False, relu=True),
            BasicConv(embed_dim[0], embed_dim[0], kernel_size=3, stride=1, norm=False, relu=False),
        )
        self.globalfeature = nn.Sequential(
            *[Block(dim=int(embed_dim[0])) for _ in range(3)]
        )
        self.act = nn.Sigmoid()
        self.mixer = nn.Sequential(
            nn.Conv2d(embed_dim[0], out_channel, 1, 1, 0),
        )

    def forward(self, x):
        x1 = self.conv_init(x)
        local_feat = self.localfeature(x1)
        global_feat = self.globalfeature(x1)
        local_weight = self.act(local_feat)
        local_feat = local_feat * local_weight

        local2global = self.act(global_feat)
        global2local = self.act(local_feat)
        local_feat = local_feat * local2global
        global_feat = global_feat * global2local
        x1 = self.mixer(self.act(local_feat + global_feat) * x1)
        return x + x1


class CMPANet(nn.Module):
    """三层多输入多输出小波 UNet 重建网络。"""
    def __init__(
            self,
            in_channel=3,
            out_channel=3,
            num_blocks=[2, 2, 3],
            patch_size=1,
            embed_dim=[16, 32, 64, 32, 64],
            num_refinement_blocks=4,
            embed_kernel_size=3
    ):
        super(CMPANet, self).__init__()

        base_channel = embed_dim[0]
        self.t = torch.nn.Parameter(torch.tensor(0.001), requires_grad=True)

        wt_type = 'haar'
        self.wavelet = _as_wavelet(wt_type)
        dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wt_type, flip=True)
        self.dec_lo = nn.Parameter(dec_lo, requires_grad=False)
        self.dec_hi = nn.Parameter(dec_hi, requires_grad=False)
        self.rec_lo = nn.Parameter(rec_lo.flip(-1), requires_grad=False)
        self.rec_hi = nn.Parameter(rec_hi.flip(-1), requires_grad=False)

        self.wavedec = DWT(self.dec_lo, self.dec_hi, wavelet=wt_type, level=1)

        self.patch_embed = PatchEmbed(
            patch_size=patch_size, in_channel=in_channel,
            embed_dim=embed_dim[0], kernel_size=embed_kernel_size
        )
        self.patch_unembed = PatchUnEmbed(
            patch_size=patch_size, out_channel=out_channel,
            embed_dim=embed_dim[3], kernel_size=embed_kernel_size
        )

        self.AFFs = nn.ModuleList([
            MSAFusion(base_channel * 7, base_channel * 1),
            MSAFusion(base_channel * 7, base_channel * 2)
        ])

        self.encoder_level1 = nn.Sequential(
            *[Block(base_channel) for _ in range(num_blocks[0])]
        )
        self.down1_2 = LWN_DownSample(base_channel, int(base_channel * 2 ** 1))

        self.encoder_level2 = nn.Sequential(
            *[Block(dim=int(base_channel * 2 ** 1)) for _ in range(num_blocks[1])]
        )
        self.down2_3 = LWN_DownSample(int(base_channel * 2 ** 1), int(base_channel * 2 ** 2))

        self.latent = nn.Sequential(
            *[Block(dim=int(base_channel * 2 ** 2)) for _ in range(num_blocks[2])]
        )

        self.up3_2 = LWN_upsample(embed_dim=int(base_channel * 2 ** 2), out_dim=int(base_channel * 2 ** 1))
        self.reduce_chan_level2 = nn.Conv2d(int(base_channel * 2 ** 2), int(base_channel * 2 ** 1), kernel_size=1)
        self.decoder_level2 = nn.Sequential(
            *[Block(dim=int(base_channel * 2 ** 1)) for _ in range(num_blocks[1])]
        )

        self.up2_1 = LWN_upsample(embed_dim=int(base_channel * 2 ** 1), out_dim=int(base_channel * 2 ** 0))
        self.decoder_level1 = nn.Sequential(
            *[Block(dim=int(base_channel * 2 ** 1)) for _ in range(num_blocks[0])]
        )

        self.refinement = nn.Sequential(
            *[Block(dim=int(base_channel * 2 ** 1)) for _ in range(num_refinement_blocks)]
        )

        self.output = nn.ModuleList([
            BasicConv(base_channel * 4, out_channel * 16, kernel_size=3, relu=False, stride=1),
            BasicConv(base_channel * 2, out_channel * 4, kernel_size=3, relu=False, stride=1),
        ])

        self.FAM1 = FAM(base_channel * 4)
        self.SCM1 = SFM(base_channel * 4, factor=4)
        self.FAM2 = FAM(base_channel * 2)
        self.SCM2 = SFM(base_channel * 2, factor=2)

        self.sino_denoise = Denoise_sino(in_channel, out_channel, embed_dim=embed_dim)

    def forward(self, sino):
        # 投影域去噪与反投影
        sino_denoise = self.sino_denoise(sino)
        x = AT(sino_denoise) * self.t

        # 多尺度小波辅助路径
        ya, (yh, yv, yd) = self.wavedec(x)
        x_2 = torch.cat([ya, yh, yv, yd], dim=1)
        ya, (yh, yv, yd) = self.wavedec(x_2)
        x_4 = torch.cat([ya, yh, yv, yd], dim=1)

        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)

        # 编码器
        outputs = list()
        inp_enc_level1 = self.patch_embed(x)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        inp_enc_level2 = self.FAM2(inp_enc_level2, z2)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        inp_enc_level3 = self.FAM1(inp_enc_level3, z4)
        latent = self.latent(inp_enc_level3)

        z12 = F.interpolate(out_enc_level1, scale_factor=0.5)
        z21 = F.interpolate(out_enc_level2, scale_factor=2)
        z32 = F.interpolate(latent, scale_factor=2)
        z31 = F.interpolate(z32, scale_factor=2)

        z_0 = self.output[0](latent)
        outputs.append(z_0 + x_4)

        res2 = self.AFFs[1](z12, out_enc_level2, z32)
        res1 = self.AFFs[0](out_enc_level1, z21, z31)

        # 解码器
        inp_dec_level2 = self.up3_2(latent)
        inp_dec_level2 = torch.cat([inp_dec_level2, res2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        z_1 = self.output[1](out_dec_level2)
        outputs.append(z_1 + x_2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, res1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)

        out_dec_level = self.patch_unembed(out_dec_level1) + x
        outputs.append(out_dec_level)
        return outputs, sino_denoise


def CMPANet_t():
    return CMPANet(
        in_channel=3,
        out_channel=3,
        patch_size=1,
        embed_dim=[16, 32, 64, 32, 16],
        num_blocks=[1, 1, 1],
        num_refinement_blocks=2,
        embed_kernel_size=3
    )


def CMPANet_l():
    return CMPANet(
        in_channel=3,
        out_channel=3,
        patch_size=1,
        embed_dim=[16, 32, 64, 32, 16],
        num_blocks=[1, 1, 2],
        num_refinement_blocks=3,
        embed_kernel_size=3
    )


def CMPANet_s():
    return CMPANet(
        in_channel=3,
        out_channel=3,
        patch_size=1,
        embed_dim=[16, 32, 64, 32, 16],
        num_blocks=[2, 2, 3],
        num_refinement_blocks=4,
        embed_kernel_size=3
    )


def CMPANet_b():
    return CMPANet(
        in_channel=3,
        out_channel=3,
        patch_size=1,
        embed_dim=[16, 32, 64, 32, 16],
        num_blocks=[3, 3, 4],
        num_refinement_blocks=5,
        embed_kernel_size=3
    )


def build_net(model_name):
    class ModelError(Exception):
        def __init__(self, msg):
            self.msg = msg

        def __str__(self):
            return self.msg

    if model_name == "CMPANet_t":
        return CMPANet_t()
    elif model_name == "CMPANet_l":
        return CMPANet_l()
    elif model_name == "CMPANet_s":
        return CMPANet_s()
    elif model_name == "CMPANet_b":
        return CMPANet_b()
    raise ModelError(f'Wrong Model: {model_name}. Available: CMPANet_t, CMPANet_l, CMPANet_s, CMPANet_b.')
