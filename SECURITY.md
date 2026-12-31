# Security boundaries

This project trains its own numerical network from source. It does not accept model files or checkpoints, and the current code has no `torch.load`, `torch.jit.load`, `torch.export.load`, or `.pt2` deserialization path. Do not run untrusted Python experiments or introduce untrusted model-loading features. Any future checkpoint import needs its own security review and a safe, restricted format.

The lockfile uses PyTorch 2.13 from the official CUDA 12.9 index on Linux and Windows. Check the target GPU and driver with `uv run --locked python check_environment.py --cuda` before benchmarking. Hosted CI exercises the Linux CUDA wheel on CPU. Historical measurements may differ on other hardware or dependency versions.

The progress chart uses vl-convert with locally constructed data. Use the committed lockfile and review new dependency alerts regularly.
