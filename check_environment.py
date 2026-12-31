"""Check the solver and plotting dependencies. Pass --cuda to require a GPU."""
import sys

import pandas as pd
import torch

from progress import chart

if "--cuda" in sys.argv:
    sys.argv.remove("--cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the driver and installed torch build.")

import pinn

device = pinn.DEVICE
print(f"PyTorch {torch.__version__}, device {device}, CUDA build {torch.version.cuda}")
x = torch.linspace(-1, 1, 32, dtype=torch.float64, device=device).reshape(-1, 1)
for model in (pinn.SubPINN(), pinn.SpectralPINN(wavespeed=50.0)):
    model = model.double().to(device)
    result = model(x, x.abs())
    assert torch.isfinite(result).all()
    result.square().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
assert chart(pd.read_csv("results.tsv", sep="\t")).startswith(b"\x89PNG\r\n\x1a\n")
