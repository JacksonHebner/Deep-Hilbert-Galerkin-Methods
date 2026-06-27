# CLAUDE.md

Guidance for AI assistants working in this repository.

## What this project is

Research code for **Deep Hilbert-Galerkin Methods**: solving
infinite-dimensional (Hilbert-space) PDEs and stochastic optimal-control
problems with neural networks. The PDEs live over a function space `H` (e.g.
functions on `[0, 2π]` with Dirichlet boundary conditions), expanded in a
**trigonometric / Fourier basis**. This turns each PDE into an equation on the
sequence space `l²(ℕ)`, where a "point" is a coordinate vector of basis
coefficients and a neural network approximates the PDE solution as a function of
those coefficients.

Two PDE families are studied:
- **Kolmogorov equation** — the value function of an *uncontrolled* SPDE (fixed
  zero control). Files/folders labelled "no control".
- **Hamilton–Jacobi–Bellman (HJB) equation** — the value function of a
  *controlled* SPDE, solved with an **actor–critic** scheme. Files/folders
  labelled "trained actor" / "HJB".

The underlying dynamics `Af` range over:
- the **stochastic heat equation** (`Af = α f''`, a linear drift), and
- the **stochastic Burgers equation** (`Af = α f'' + f f'`, nonlinear), in the
  `Burgers/` tree.

This is a collection of **standalone research scripts**, not a packaged library.
There is no build system, test suite, CI, or `requirements.txt`. Each `.py` file
is run directly (`python "<script>.py"`) and is self-contained except for
importing the shared network definitions.

## Repository layout

```
neural_network_classes.py     Shared NN architectures (the only shared module)

deterministic/                Heat eq., NO noise (sigma = 0)
1D noise in constant direction/   Heat eq., 1D white noise (sigma = 1/sqrt(2pi))
trace class noise/            Heat eq., trace-class noise (sigma_k = 1/k)
Burgers/                      Nonlinear Burgers equation (uses DGMNet)
  Kolmogorov/                 Uncontrolled value function
  HJB/                        Controlled value function (actor-critic)
  Points and MC evals/        Cached sample points & Monte-Carlo ground truth (.pt)
  *.py                        Finite-difference MC ground-truth generators + evals
```

The three top-level heat folders (`deterministic`, `1D noise in constant
direction`, `trace class noise`) are **structurally parallel** — same scripts,
differing only in the noise covariance `sigma` and the reference measure used to
sample training points.

### File naming conventions

Scripts and saved weights are named descriptively (long, human-readable names
with spaces — quote them in the shell). Decode them as:

- **Training scripts**, e.g. `no noise, no control, d = 25, N = 250, WN stat.py`
  - `no control` → Kolmogorov critic only; `trained actor` → HJB actor-critic
  - `d = 25` → `basis_size` (NN input dimension)
  - `N = 250` → `sample_basis_size` (Hilbert-space truncation for sampling)
  - `WN stat` → training points drawn from the white-noise stationary measure
  - **`QPDE`** suffix → the Galerkin/"Q" loss variant (see "Two loss
    formulations" below). No suffix → plain squared-residual loss.
- **Saved weights** (`.pt2`, torch `state_dict`s checked into the repo):
  - `No control, ...` → the Kolmogorov critic
  - `Critic, trained control, ...` / `Actor, trained control, ...` → HJB pair
  - the trailing tag (`A2`, `QPDE`, `WN stat`, `TCC tail`, ...) records which
    training run / loss / measure produced it, and must match the loader.
- **Eval scripts**: `evals <case>.py` evaluates the Kolmogorov critic;
  `evals hjb <case>.py` evaluates the HJB actor + critic.

When adding a new run, follow this naming scheme exactly so that the eval
scripts (which hard-code filenames in `torch.load(...)`) keep working.

## Core architecture (`neural_network_classes.py`)

- `SimpleNN` — feedforward MLP with **Sigmoid** activations, `bias=False` on the
  output layer by default. `forward` accepts `(batch, dim_in)` or `(dim_in,)`
  and `squeeze()`s the output. Used for the heat-equation examples
  (`num_neurons=600, num_layers=1`).
- `SimpleNNReLU` — same but ReLU.
- `DGMNet` / `DGMBlock` — Deep Galerkin Method gated ("LSTM-like") network. Used
  for the harder Burgers problems (`in_dim=100, n_layers=3`). **Important:**
  `DGMNet.forward` returns a true 0-dim scalar when the output has one element,
  because `torch.func.grad`/`hessian` require scalar outputs.

## How the math maps onto the code

Every training script builds a **PDE residual operator** `pde_op_combined` that,
for a single Hilbert-space point (coefficient vector), computes the residual of
the PDE applied to the network. Recurring pieces:

- `qnet` — the **critic** / value-function network `V`.
- `control_net` — the **actor** (only in HJB / "trained actor" scripts), maps a
  point to a control vector.
- `f`, `g = func.grad(f)`, `h = func.hessian(f)` — value, gradient, Hessian of
  the critic at a point, via `torch.func`.
- `A_vec` / `nonlin_operator` — the (linearized or nonlinear) generator `A` of
  the SPDE applied to the point; `drift = <A·x, ∇V>`.
- `trace_term` — second-order noise term `(σ²/2) Σ_k λ_k² ∂²V/∂x_k²`. Present in
  the noisy heat cases, **commented out** in `deterministic` (σ = 0).
- `diff`/`deriv_mag` + `u_mag` — running cost (`|x - target|²` plus control
  penalty `λ|u|²`).
- `-gamma * val` — discounting term.
- Vectorized over a batch with `func.vmap(..., in_dims=(None, 0))` (and `None`
  for `control_net` when present).

### Two loss formulations

1. **Squared-residual** (plain, no `QPDE` suffix): `loss = (residual**2).mean()`,
   trained with a **large** learning rate (`lr = 5`).
2. **Galerkin / "QPDE"** (`QPDE` suffix): the operator returns
   `-(residual).detach() * val`, so minimizing its mean implements a
   Galerkin-style projection (test function = the network value); trained with a
   **small** learning rate (`lr = 0.05`).

Both use `Adam` plus a `LambdaLR` polynomial-decay schedule
(`(epoch + 20)**-0.6` for the critic, `**-0.75` for the actor).

### Actor–critic loop (HJB scripts)

Updates **alternate by epoch parity**:
- even `j`: update the **critic** (`qnet`) on the PDE residual; the actor is
  `.detach()`ed.
- odd `j`: update the **actor** (`control_net`) by minimizing the **Hamiltonian**
  `ham_op_combined = <u, ∇V> + λ|u|²`; the critic gradient is `.detach()`ed.

### Sampling / reference measure

Training points are sampled in `l²` as `torch.randn(Nmc, N) * adjuster`, where
`adjuster` encodes the eigenvalues of the reference (stationary) measure. The
`adjuster` differs per noise case (white noise, trace-class, etc.) — this is the
main thing that changes between the parallel heat folders.

## Evaluation

`evals*.py` scripts:
- Run on **CPU** (`torch.set_default_device('cpu')`), load weights with
  `torch.load(..., weights_only=True, map_location='cpu')` and `model.eval()`.
- Compare network outputs against ground truth over a large MC sample, reporting
  **L¹ (ME), L² (RMSE), and two relative errors**.
- Ground truth source:
  - **Heat / LQR cases** — closed-form analytic solution (e.g. the quadratic
    `M x² + Q x + R` value function from the linear-quadratic regulator).
  - **Burgers** — Monte-Carlo simulation, precomputed and cached in
    `Burgers/Points and MC evals/*.pt`. The generators are
    `finite differences Burgers manypoints.py` (MC cost via Euler–Maruyama finite
    differences) and `burger get stat points.py` (samples from the stationary
    distribution).

## Conventions & gotchas

- **Device:** training scripts set `torch.set_default_device('cuda')`; eval
  scripts use `'cpu'`. There is **no CLI/argument handling** — change behavior
  by editing the constants at the top of each script (`alpha, gamma, sigma, lam,
  basis_size, sample_basis_size, lr, Nmc, epochs`).
- **Epoch counts are huge** (millions); scripts run effectively indefinitely and
  are meant to be stopped manually. The final `torch.save(...)` only fires if the
  loop completes, so checkpointing/interruption is manual.
- **Matplotlib** uses the `TkAgg` backend and `plt.show()` — these scripts assume
  an interactive display. In a headless environment they will block/fail at the
  plotting stage (after training); training itself is unaffected.
- **`d` vs `N`:** the network sees only the first `basis_size` (`d`) coordinates
  (`input_point[0:basis_size]`); points are sampled in the larger
  `sample_basis_size` (`N`) space. Keep them consistent with the filename.
- **Filenames are load-bearing:** eval and training scripts hard-code `.pt2`
  paths relative to their own directory, so **run scripts from inside their
  containing folder** and don't rename weight files without updating loaders.
- Dependencies (no manifest in repo): `torch` (with `torch.func`), `numpy`,
  `tqdm`, `matplotlib`. A CUDA-capable GPU is assumed for training.
- `.gitignore` excludes `.DS_Store` and `.idea`. The `.pt2` weight files and
  `.pt` MC-eval caches **are** committed.

## Git workflow

- Active development branch: `claude/claude-md-docs-fat4g7`.
- Push with `git push -u origin <branch>`. Do not open a PR unless explicitly
  asked.
