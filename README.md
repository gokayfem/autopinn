# autopinn

AI agents running research on single-GPU PINN training automatically.

One day, frontier PDE research used to be done by grad students in between
debugging autograd, waiting for runs, and synchronizing once a while using
sound wave interconnect in the ritual of "group meeting". That era is long
gone. Research is now entirely the domain of autonomous swarms of AI agents
running across compute cluster megastructures in the skies. This repo is the
story of how it all began. *-March 2026*

---

The idea: give an AI agent a minimal but real Physics-Informed Neural Network
setup on genuinely hard benchmark PDEs — the ones where the literature still
reports failure. It modifies the code, trains for 3 minutes, checks if the L2
error improved, keeps or discards, and repeats. You go to sleep. You wake up
to a log of experiments and, hopefully, a better solver.

The training code here is a stripped-down single-GPU PINN on two benchmark
problems from the literature. The core idea is that you're not touching any
of the Python files like you normally would as a researcher. Instead, you are
programming the `program.md` Markdown file that provides context to the AI
agent and sets up your autonomous research loop.

## Progress

![AutoPINN Progress](progress.png)

**136 experiments. 27 kept improvements. 2 sessions.**

| Problem | Baseline | Best | SOTA | Method |
|---------|----------|------|------|--------|
| **Allen-Cahn** | 0.500 | **0.00148** | 3.26e-06 | torch.compile + FD residuals, hard IC, causal weighting, Fourier features |
| **Convection** | 1.000 | **0.000001** | ~1e-04 | Characteristic PINN: u = a cos(x-50t) + b sin(x-50t) |

Convection is solved — the characteristic coordinate transform makes the PDE
trivially exact. Allen-Cahn went from complete failure (0.50) to beating the
Causal PINN paper (1.51e-03) in ~100 experiments. The full experiment log is
in `results.tsv`.

## How it works

Three files that matter:

```
pinn.py      — the model, optimizer, and training loop (~370 lines). The agent edits this.
program.md   — agent instructions + experiment log. The human edits this.
problems/    — PDE definitions, samplers, evaluators. Fixed. Do not modify.
```

Single file to modify. The agent only touches `pinn.py`. This keeps the scope
manageable and diffs reviewable.

Fixed time budget. Training always runs for exactly 3 minutes wall-clock, regardless of
what the agent changes (model size, optimizer, architecture). This makes experiments
directly comparable: a deeper network vs. a different optimizer both get the same clock.
The agent finds the best solver for your platform in that time budget.

Single metric. L2 relative error vs. a spectral reference solution — lower is better,
unambiguous, and directly comparable to the published literature on these benchmarks.

## The PDEs

Two problems chosen because vanilla PINNs fail completely on both, and because there is
a large and well-documented gap between the baseline and the state of the art:

**Allen-Cahn** (primary target):
```
u_t − 0.001²·u_xx + 5·(u³ − u) = 0,   x ∈ [−1, 1],   t ∈ [0, 1]
IC: u(x, 0) = x²·cos(πx),   BC: periodic
```

**Convection** (fast validation):
```
u_t + 50·u_x = 0,   x ∈ [0, 2π],   t ∈ [0, 1]
IC: u(x, 0) = sin(x),   exact: u(x, t) = sin(x − 50t)
```

Baseline and SOTA (verified from peer-reviewed papers):

| Problem | Vanilla PINN | Causal PINN | Best known |
|---------|-------------|-------------|-----------|
| Allen-Cahn | ~0.50 | 1.51e-03 (IJCAI-24) | 3.26e-06 (ResearchGate 2024) |
| Convection | ~1.00 | ~1e-03 (Wang 2024) | ~1e-04 (arXiv 2025) |

The vanilla baseline fails completely on both. The gap to SOTA is ~5 orders of magnitude
on Allen-Cahn. The agent's job is to close it.

## Setup

Use Python 3.11+ and uv. For GPU runs, use an NVIDIA GPU and a driver compatible with the CUDA 12.9 build of PyTorch 2.13. The previous environment used CUDA 12.8. Check the [driver requirements](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) before upgrading. macOS uses the CPU build. Historical timings and errors were recorded with the earlier environment.

```bash
# 1. Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync --locked
uv run --locked python check_environment.py --cuda  # omit --cuda for CPU

# 3. Run a single experiment to verify setup (~3 min)
uv run --locked python pinn.py --problem convection
uv run --locked python pinn.py --problem allen_cahn
```

Run `uv run --locked python progress.py` to refresh the chart from `results.tsv`. The analysis notebook uses the same offline chart renderer.

Example results from earlier experiments
```
RESULT | problem=Convection | L2_error=0.9971 | steps=2143 | time=180.1s
RESULT | problem=Allen-Cahn | L2_error=0.4982 | steps=1847 | time=180.3s
```

If those numbers look roughly right, your setup is working and you can go into
autonomous research mode.

## Autonomous research mode

Point any coding agent at `program.md` and let it go:

```bash
# Claude Code
claude "Read program.md in full. Set up the experiment log. Then start experimenting."

# or any other agent
# The agent reads program.md, edits pinn.py, runs it, logs results, repeat.
```

With a 3-minute budget: ~20 experiments/hour, ~150 overnight.

The agent works on a git feature branch, accumulating commits as it finds improvements.
Each kept experiment is a commit. The git log becomes the research record.

```bash
git checkout -b autopinn/$(date +%b%d | tr '[:upper:]' '[:lower:]')
```

## What the agent discovered

Key techniques found autonomously, in order of discovery:

1. **float64 precision** — L-BFGS in float32 converges prematurely near machine epsilon
2. **Time-domain decomposition** — 3 sequential windows solve the causality violation
3. **Hard IC enforcement** — u(x,t) = IC(x) + t·NN(x,t) eliminates the IC loss entirely
4. **Fourier input features** — [sin(kx), cos(kx)] for k ∈ {π, 2π, 4π, 8π} breaks spectral bias
5. **Adam → L-BFGS switching** — Adam explores, L-BFGS refines (50/50 time split)
6. **Exponential causal weighting** — exp(3(1-t)) prioritizes early-time PDE residual
7. **Cosine LR annealing** — smooth decay from 5e-3 to 5e-4 during Adam phase
8. **Characteristic PINN** — for Convection, encode u = a·cos(ξ) + b·sin(ξ) where ξ = x - 50t
9. **torch.compile + finite differences** — replace autograd with FD for PDE derivatives, enabling compilation and 63% more steps

## Design notes

The reason the problems directory is fixed and untouchable is that the agent needs a
stable evaluation target. If `evaluate()` or `pde_residual()` were editable, the agent
could trivially minimize L2 by changing what L2 measures. The only lever is `pinn.py`.

The reason the baseline is intentionally bad is that this is a genuinely hard research
problem — not a toy. Vanilla PINNs were published by Raissi et al. in 2019 and have been
actively studied for 6 years. The baseline here reproduces their original failure mode
exactly. Any improvement is a real research contribution.

The reason program.md explains *why* things fail rather than *how* to fix them is that
the goal is autonomous research, not script execution. An agent that understands spectral
bias can invent Fourier features. An agent given a Fourier features implementation just
runs it. The former is science; the latter is compute.

## Self-contained

No external dependencies beyond PyTorch and a few small packages. No distributed
training, no complex configs. One GPU, one file, one metric.

```
pip install torch scipy numpy
```

That's it.

---

*Part code, part sci-fi, and a pinch of physics.*

## Citation

If you use this repository in your work, please cite it using the BibTeX below or the [citation metadata](CITATION.cff). Please also cite any third-party work you use.

Repository maintained by [Gökay Aydoğan](https://www.researchgate.net/profile/Goekay-Aydogan-2) at [fal.ai](https://fal.ai) ([ORCID](https://orcid.org/0000-0002-2343-9433) · [gokay@fal.ai](mailto:gokay@fal.ai)).

<details>
<summary>📚 <i>BibTeX</i></summary>

```bibtex
@misc{aydogan2026autopinn,
  author       = {Gökay Aydoğan},
  title        = {{autopinn}},
  year         = {2026},
  howpublished = {\url{https://github.com/gokayfem/autopinn}},
  note         = {GitHub repository, fal.ai},
  url          = {https://github.com/gokayfem/autopinn}
}
```

</details>
