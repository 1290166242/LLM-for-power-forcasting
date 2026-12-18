__all__ = ['PatchTST']

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from layers.PatchTST_backbone import PatchTST_backbone
from layers.PatchTST_layers import series_decomp
from layers.SF import FDM,FreqGuidedMDMLinear


# class FDM(nn.Module):
#     """
#     Frequency-Domain Mixing：用主频/频带替代 MDM 的时间域多尺度。
#     - freqs: rFFT 的 bin 索引列表（如 [4, 7, 12]）
#     - bw:    每个主频的半带宽（bin）
#     - learnable: 是否用可学习软掩码（端到端可微）
#     """
#     def __init__(self, input_shape, freqs, bw=2, layernorm=True, learnable=False):
#         super().__init__()
#         self.T = input_shape[0]
#         self.C = input_shape[-1]
#         self.freqs = sorted(freqs)
#         self.bw = bw
#         self.layernorm = layernorm
#         if layernorm:
#             self.norm = nn.BatchNorm1d(self.T * self.C)  # 与 MDM 一致的“展平后 BN”
#
#         # 时间维上的轻量线性映射（保长 T），每个频带一个
#         self.mix_linears = nn.ModuleList([nn.Linear(self.T, self.T) for _ in self.freqs])
#
#         self.learnable = learnable
#         if learnable:
#             # 每个频带一个 rFFT 掩码 logits，长度 L = T//2 + 1
#             self.logits = nn.Parameter(torch.zeros(len(self.freqs), self.T // 2 + 1))
#
#     def _make_hard_mask(self, L, center, bw, device):
#         m = torch.zeros(L, device=device)
#         left  = max(0, center - bw)
#         right = min(L - 1, center + bw)
#         m[left:right+1] = 1.0
#         return m
#
#     def forward(self, x):
#         # x: [B, C, T]
#         B, C, T = x.shape
#         assert T == self.T
#
#         if self.layernorm:
#             x = self.norm(torch.flatten(x, 1, -1)).reshape(x.shape)
#
#         X = torch.fft.rfft(x, dim=-1)             # [B, C, L], L = T//2 + 1
#         bands_time = []
#         L = X.size(-1)
#
#         for i, f in enumerate(self.freqs):
#             if self.learnable:
#                 mask = torch.sigmoid(self.logits[i]).view(1, 1, L)  # 软掩码
#             else:
#                 mask = self._make_hard_mask(L, f, self.bw, X.device).view(1, 1, L)
#
#             band_X = X * mask
#             band_t = torch.fft.irfft(band_X, n=T, dim=-1)  # 回到时域，长度 T
#             band_t = self.mix_linears[i](band_t)           # 时间维线性映射（T->T）
#             bands_time.append(band_t)
#
#         fused = x.clone()
#         for bt in bands_time:
#             fused = fused + bt
#         return fused  # [B, C, T]


class MDM(nn.Module):
    def __init__(self, input_shape, k=3, c=2, layernorm=True):
        super(MDM, self).__init__()
        self.seq_len = input_shape[0]
        self.k = k
        if self.k > 0:
            self.k_list = [c ** i for i in range(k, 0, -1)]
            self.avg_pools = nn.ModuleList([nn.AvgPool1d(kernel_size=k, stride=k) for k in self.k_list])
            self.linears = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(self.seq_len // k, self.seq_len // k),
                                  nn.GELU(),
                                  nn.Linear(self.seq_len // k, self.seq_len * c // k),
                                  )
                    for k in self.k_list
                ]
            )
        self.layernorm = layernorm
        if self.layernorm:
            self.norm = nn.BatchNorm1d(input_shape[0] * input_shape[-1])

    def forward(self, x):
        if self.layernorm:
            x = self.norm(torch.flatten(x, 1, -1)).reshape(x.shape)
        if self.k == 0:
            return x
        # x [batch_size, feature_num, seq_len]
        sample_x = []
        for i, k in enumerate(self.k_list):
            sample_x.append(self.avg_pools[i](x))
        sample_x.append(x)
        n = len(sample_x)
        for i in range(n - 1):
            tmp = self.linears[i](sample_x[i])
            sample_x[i + 1] = torch.add(sample_x[i + 1], tmp, alpha=1.0)
        # [batch_size, feature_num, seq_len]
        return sample_x[n - 1]

class Model(nn.Module):
    def __init__(self, configs, max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0., 
                 act:str="gelu", key_padding_mask:bool='auto',padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True, 
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, **kwargs):
        
        super().__init__()
        
        # load parameters
        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len
        
        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout
        
        individual = configs.individual
    
        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch
        
        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last
        
        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        input_shape=(configs.seq_len, configs.enc_in)
        # self.freqmixing = FDM(
        #     input_shape=input_shape,
        #     k=getattr(configs, 'fdm_k', 3),
        #     bw=getattr(configs, 'fdm_bw', 2),
        #     remove_dc=True,
        #     layernorm=getattr(configs, 'fdm_ln', True),
        #     soft=getattr(configs, 'fdm_soft', False),
        #     mix=getattr(configs, 'fdm_mix', 1.0),
        # )
        self.pastmixing = MDM(input_shape=input_shape)
        # self.pastmixing=FreqGuidedMDMLinear(input_shape=input_shape)
        # model
        self.decomposition = decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride, 
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
            self.model_res = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride, 
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
        else:
            self.model = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride, 
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var, 
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, **kwargs)
    
    
    def forward(self, x):
        # x: [Batch, Input length, Channel]
        # input_shape =(x.shape[1], x.shape[2])
        # print(input_shape)
        # pastmixing = MDM(input_shape=input_shape)
        if self.decomposition:
            # x:[Batch,  Input length,Channel]
            # x_=x.permute(0,2,1)
            # x_=self.pastmixing(x_)
            # x_=x_.permute(0,2,1)
            res_init, trend_init = self.decomp_module(x)
            res_init, trend_init = res_init.permute(0,2,1), trend_init.permute(0,2,1)  # [Batch, Channel, Input length]
            res_init=self.pastmixing(res_init)
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0,2,1)    # x: [Batch, Input length, Channel]
        else:
            x = x.permute(0,2,1)    # x: [Batch, Channel, Input length]
            x = self.model(x)
            x = x.permute(0,2,1)    # x: [Batch, Input length, Channel]
        return x