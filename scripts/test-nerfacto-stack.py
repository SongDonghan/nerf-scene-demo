"""验证 nerfacto 的最小可用组件栈：tcnn 哈希编码 + torch MLP（无融合 MLP）。"""
import torch
from nerfstudio.field_components.encodings import HashEncoding
from nerfstudio.field_components.mlp import MLP

dev = "cuda"
enc = HashEncoding(num_levels=16, min_res=16, max_res=512, log2_hashmap_size=19,
                   features_per_level=2, implementation="tcnn").to(dev)
mlp = MLP(in_dim=enc.get_out_dim(), num_layers=2, layer_width=64, out_dim=3,
          implementation="torch", activation=torch.nn.ReLU(), out_activation=torch.nn.Identity()).to(dev)
x = (torch.rand((4096, 3), device=dev) * 2 - 1).requires_grad_(True)
y = mlp(enc(x).float())
loss = y.square().mean()
loss.backward()
print("[ok] encoding = tcnn.HashEncoding, mlp = torch MLP")
print("[ok] forward:", tuple(y.shape), "finite:", bool(torch.isfinite(y).all()))
print("[ok] backward grad finite:", bool(torch.isfinite(x.grad).all()))
