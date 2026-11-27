# -*- coding: utf-8 -*-
"""验证 tinycudann 可用：import + 哈希网格编码前向（GPU）。"""
import torch

import tinycudann as tcnn

print("tcnn version:", getattr(tcnn, "__version__", "?"))
print("has Network:", hasattr(tcnn, "Network"), "| has Encoding:", hasattr(tcnn, "Encoding"))

cfg = {
    "otype": "HashGrid",
    "n_levels": 16,
    "n_features_per_level": 2,
    "log2_hashmap_size": 19,
    "base_resolution": 16,
    "per_level_scale": 1.5,
}
enc = tcnn.Encoding(3, cfg)
print("encoding n_output_dims:", enc.n_output_dims)

x = torch.rand(4096, 3, device="cuda") * 2.0 - 1.0
y = enc(x)
print("forward ok:", tuple(y.shape), y.dtype, y.device)
print("finite:", bool(torch.isfinite(y).all()))
y.sum().backward()
print("[OK] tinycudann hash-grid forward on GPU")
