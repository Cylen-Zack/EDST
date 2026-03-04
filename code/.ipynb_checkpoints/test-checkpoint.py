# import torch
# ckpt = torch.load('/root/autodl-tmp/Single-eye-Emotion-Recognition/result/swin_tiny/save_100.pth', map_location='cpu')
# sd = ckpt['state_dict']
# print(sd['patch_embed.proj.weight'].shape)  # 常见: [embed_dim, 3, 4, 4]
# import torch
# ckpt = torch.load('/root/autodl-tmp/Single-eye-Emotion-Recognition/result/swin_tiny/save_100.pth', map_location='cpu')['state_dict']

# for k in [
#     'patch_embed.proj.weight',
#     'layers.0.downsample.reduction.weight',
#     'layers.1.downsample.reduction.weight',
#     'layers.2.downsample.reduction.weight',
#     'layers.3.downsample.reduction.weight',
# ]:
#     if k in ckpt:
#         print(k, ckpt[k].shape)
#     else:
#         print(k, 'NOT FOUND')
import torch

ckpt_path = '/root/autodl-tmp/Single-eye-Emotion-Recognition/result/swin_tiny/save_100.pth'
ckpt = torch.load(ckpt_path, map_location='cpu')
sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt

for k, v in sd.items():
    print(f"{k:80s} {tuple(v.shape)}")
