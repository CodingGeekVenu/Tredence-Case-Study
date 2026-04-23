"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         THE SELF-PRUNING NEURAL NETWORK — TREDENCE ANALYTICS                ║
║         Applicant: Venumadhav S. | AI Engineer Intern                       ║
║                                                                              ║
║  Two Approaches Implemented:                                                 ║
║  1. Sigmoid + L1  (as specified in the case study)                           ║
║  2. Hard Concrete + L0  (proposed improvement — fixes the vanishing-        ║
║     gradient trap that makes Sigmoid+L1 incapable of true zero gates)       ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage:
    python self_pruning_network.py

Requirements:
    pip install torch torchvision matplotlib numpy
"""

# ──────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless-safe; swap to "TkAgg" if you have a display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import logging
import os
import math
from typing import List, Tuple, Dict, Optional

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIG
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS    = 3         # Increase to 50–80 for production-level results
BATCH_SIZE    = 128
LAMBDA_VALUES = [0.0001, 0.001, 0.01]   # low / medium / high sparsity pressure
SPARSITY_THR  = 1e-2                    # gates below this count as "pruned"
DATA_DIR      = "./data"
OUT_DIR       = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# CIFAR-10 channel stats (pre-computed)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — APPROACH A: PrunableLinear  (Sigmoid gate + L1 sparsity)
# ══════════════════════════════════════════════════════════════════════════════

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that augments every weight with a
    learnable "gate score" S.  The gate value g = sigmoid(S) multiplies the
    weight element-wise, softly pruning connections whose gate approaches 0.

    Forward pass:
        gates         = sigmoid(gate_scores)          ∈ (0, 1)
        pruned_weight = weight ⊙ gates
        output        = x @ pruned_weight.T + bias

    Both `weight` and `gate_scores` are registered nn.Parameters, so the Adam
    optimizer updates them simultaneously.  Gradients flow through both paths
    correctly by PyTorch autograd.

    ⚠️  KNOWN LIMITATION — Vanishing Gradient Trap:
        d(SparsityLoss)/dS = λ · σ(S) · (1−σ(S))
        As gate → 0 ⟹ σ(S) → 0 ⟹ gradient → 0.
        The constant push of L1 is cancelled by the diminishing sigmoid
        derivative.  Gates stall near 0 but never reach it exactly.
        See report §2.2 for the full derivation.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ── Standard parameters ───────────────────────────────────────────────
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.empty(out_features))

        # ── Gate scores: same shape as weight, registered for optimizer ───────
        # Initialise near 0 so sigmoid ≈ 0.5 (half-open gates at start)
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Match nn.Linear's default Kaiming-uniform init for weights."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)
        # Gate scores near 0 → sigmoid(0) = 0.5, so no pruning bias at init
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)    # ∈ (0, 1)
        pruned_weight = self.weight * gates                # element-wise
        return F.linear(x, pruned_weight, self.bias)

    # ── Convenience helpers ───────────────────────────────────────────────────

    @torch.no_grad()
    def get_gates(self) -> torch.Tensor:
        """Detached gate values, safe to use for metrics."""
        return torch.sigmoid(self.gate_scores)

    @torch.no_grad()
    def sparsity(self, threshold: float = SPARSITY_THR) -> float:
        """Fraction of gates below `threshold`."""
        return (self.get_gates() < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"sparsity={self.sparsity():.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — APPROACH B: HardConcreteLinear  (Hard Concrete gate + L0 sparsity)
# ══════════════════════════════════════════════════════════════════════════════

class HardConcreteLinear(nn.Module):
    """
    Improved alternative that solves the Vanishing Gradient Trap by using
    the Hard Concrete (Binary Concrete) distribution.

    Reference:
        "Learning Sparse Neural Networks through L0 Regularization"
         Louizos, Welling, Kingma — ICLR 2018

    Key idea:
        Instead of sigmoid(S) ∈ (0,1), sample a stretched-sigmoid that is
        clamped to [0,1].  After clamping, gates CAN be exactly 0 or 1,
        giving true structural sparsity.

    Training forward (stochastic):
        u ~ Uniform(0,1)
        s̃ = sigmoid( (log u - log(1−u) + log_alpha) / β )
        z̃ = s̃ · (γ − ζ) + ζ          ← stretch to (ζ, γ)
        z  = clamp(z̃, 0, 1)            ← hard thresholding
        pruned_weight = weight ⊙ z

    Inference forward (deterministic, uses mode):
        z = clamp( sigmoid(log_alpha)·(γ−ζ)+ζ, 0, 1 )

    L0 penalty (differentiable):
        P(z > 0) = sigmoid( log_alpha − β·log(−ζ/γ) )
        L0 = Σ_i P(z_i > 0)
    """

    # Hard Concrete hyper-parameters (from the original paper)
    BETA  = 2.0 / 3.0   # temperature — lower = more discrete
    ZETA  = -0.1         # lower stretch boundary
    GAMMA = 1.1          # upper stretch boundary

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.empty(out_features))

        # log_alpha: log-odds of a gate being "active"
        # Positive init → gates start mostly open during early training
        self.log_alpha = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)
        # Start with log_alpha ≈ 0.5 → P(active) ≈ 0.62
        nn.init.constant_(self.log_alpha, 0.5)

    def _sample_gates(self) -> torch.Tensor:
        """Stochastic Hard Concrete sample during training."""
        u   = torch.zeros_like(self.log_alpha).uniform_().clamp(1e-8, 1.0 - 1e-8)
        s   = torch.sigmoid(
            (torch.log(u) - torch.log(1.0 - u) + self.log_alpha) / self.BETA
        )
        z   = s * (self.GAMMA - self.ZETA) + self.ZETA
        return z.clamp(0.0, 1.0)

    def _deterministic_gates(self) -> torch.Tensor:
        """Deterministic gates at inference time (mode of distribution)."""
        z = torch.sigmoid(self.log_alpha) * (self.GAMMA - self.ZETA) + self.ZETA
        return z.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self._sample_gates() if self.training else self._deterministic_gates()
        return F.linear(x, self.weight * gates, self.bias)

    def expected_l0(self) -> torch.Tensor:
        """
        Differentiable expected L0 norm (expected number of non-zero gates).
        Gradient flows cleanly through log_alpha — no sigmoid saturation.
        """
        log_ratio = self.BETA * math.log(-self.ZETA / self.GAMMA)
        return torch.sigmoid(self.log_alpha - log_ratio).sum()

    @torch.no_grad()
    def get_gates(self) -> torch.Tensor:
        return self._deterministic_gates()

    @torch.no_grad()
    def sparsity(self, threshold: float = SPARSITY_THR) -> float:
        return (self.get_gates() < threshold).float().mean().item()


# ══════════════════════════════════════════════════════════════════════════════
# NETWORK DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

def _make_block(layer: nn.Module, width: int, dropout: float = 0.3) -> nn.Sequential:
    """Helper: prunable layer → BN → ReLU → Dropout."""
    return nn.Sequential(layer, nn.BatchNorm1d(width), nn.ReLU(inplace=True),
                         nn.Dropout(dropout))


class SigmoidPrunableNet(nn.Module):
    """
    Feed-forward MLP for CIFAR-10 using PrunableLinear (Sigmoid + L1).
    Architecture: 3072 → 1024 → 512 → 256 → 10
    BatchNorm + Dropout for regularisation.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _make_block(PrunableLinear(3072, 1024), 1024),
            _make_block(PrunableLinear(1024,  512),  512),
            _make_block(PrunableLinear( 512,  256),  256, dropout=0.2),
        )
        self.classifier = PrunableLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.view(x.size(0), -1)))

    def get_prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values — sum of sigmoid(gate_scores) across network."""
        dev = next(self.parameters()).device
        total = torch.zeros(1, device=dev)
        for layer in self.get_prunable_layers():
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    @torch.no_grad()
    def overall_sparsity(self, threshold: float = SPARSITY_THR) -> float:
        all_g = torch.cat([l.get_gates().flatten() for l in self.get_prunable_layers()])
        return (all_g < threshold).float().mean().item()

    @torch.no_grad()
    def all_gate_values(self) -> np.ndarray:
        return torch.cat([
            l.get_gates().flatten() for l in self.get_prunable_layers()
        ]).cpu().numpy()


class HardConcretePrunableNet(nn.Module):
    """
    Same architecture as SigmoidPrunableNet but using HardConcreteLinear layers
    and a differentiable L0 penalty instead of L1.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _make_block(HardConcreteLinear(3072, 1024), 1024),
            _make_block(HardConcreteLinear(1024,  512),  512),
            _make_block(HardConcreteLinear( 512,  256),  256, dropout=0.2),
        )
        self.classifier = HardConcreteLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.view(x.size(0), -1)))

    def get_prunable_layers(self) -> List[HardConcreteLinear]:
        return [m for m in self.modules() if isinstance(m, HardConcreteLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """Differentiable expected L0 norm — no vanishing gradient."""
        dev = next(self.parameters()).device
        total = torch.zeros(1, device=dev)
        for layer in self.get_prunable_layers():
            total = total + layer.expected_l0()
        return total

    @torch.no_grad()
    def overall_sparsity(self, threshold: float = SPARSITY_THR) -> float:
        all_g = torch.cat([l.get_gates().flatten() for l in self.get_prunable_layers()])
        return (all_g < threshold).float().mean().item()

    @torch.no_grad()
    def all_gate_values(self) -> np.ndarray:
        return torch.cat([
            l.get_gates().flatten() for l in self.get_prunable_layers()
        ]).cpu().numpy()


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def get_cifar10_loaders(batch_size: int = BATCH_SIZE) -> Tuple:
    """Download / load CIFAR-10 with standard augmentation for training."""

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    train_ds = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True,  download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(
        test_ds,  batch_size=256, shuffle=False,
        num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model:        nn.Module,
    loader:       torch.utils.data.DataLoader,
    optimizer:    torch.optim.Optimizer,
    lam:          float,
    device:       torch.device,
) -> Tuple[float, float, float]:
    """
    Single training epoch.
    Total Loss = CrossEntropy  +  λ · SparsityLoss

    Returns:
        (total_loss, classification_loss, sparsity_loss)  — all averages over batches
    """
    model.train()
    tot = cls = sps = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits     = model(images)
        cls_loss   = F.cross_entropy(logits, labels)
        spar_loss  = model.sparsity_loss()
        loss       = cls_loss + lam * spar_loss

        loss.backward()
        # Gradient clipping prevents rare exploding-gradient events
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        tot += loss.item()
        cls += cls_loss.item()
        sps += spar_loss.item()

    n = len(loader)
    return tot / n, cls / n, sps / n


@torch.no_grad()
def evaluate(
    model:  nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate on test set. Returns (accuracy, avg_loss)."""
    model.eval()
    correct = total = loss_sum = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits    = model(images)
        loss_sum += F.cross_entropy(logits, labels).item()
        preds     = logits.argmax(1)
        correct  += (preds == labels).sum().item()
        total    += labels.size(0)

    return correct / total, loss_sum / len(loader)


def run_experiment(
    model_class,
    lam:          float,
    train_loader,
    test_loader,
    label:        str,
) -> Dict:
    """
    Full train + evaluate cycle for one (model, lambda) combination.

    Returns a results dict containing:
      - final_accuracy, final_sparsity
      - gate_values (np.ndarray for plotting)
      - training history
    """
    model     = model_class().to(DEVICE)
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"\n{'─'*65}")
    logger.info(f"  {label}  │  λ = {lam}  │  params: {n_params:,}")
    logger.info(f"{'─'*65}")

    history = {"train_loss": [], "test_acc": [], "sparsity": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        t_loss, c_loss, s_loss = train_one_epoch(
            model, train_loader, optimizer, lam, DEVICE)
        acc, _ = evaluate(model, test_loader, DEVICE)
        spar   = model.overall_sparsity()
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["test_acc"].append(acc)
        history["sparsity"].append(spar)

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"  Ep {epoch:3d}/{NUM_EPOCHS}  loss={t_loss:.4f} "
                f"(cls={c_loss:.4f} spar={s_loss:.2f})  "
                f"acc={acc*100:.2f}%  sparsity={spar*100:.2f}%"
            )

    final_acc  = history["test_acc"][-1]
    final_spar = history["sparsity"][-1]
    gates      = model.all_gate_values()

    logger.info(f"  ✓ Final  acc={final_acc*100:.2f}%  sparsity={final_spar*100:.2f}%")

    return {
        "label":          label,
        "lambda":         lam,
        "model":          model,
        "history":        history,
        "final_accuracy": final_acc,
        "final_sparsity": final_spar,
        "gate_values":    gates,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_gate_distribution(
    gate_values: np.ndarray,
    lam:         float,
    title:       str,
    save_path:   Optional[str] = None,
) -> None:
    """
    Two-panel figure:
      Left  — linear histogram of gate values
      Right — log-scale histogram (reveals bimodal structure clearly)

    A successful pruning run shows:
      • A large spike at 0  (pruned connections)
      • A cluster near 1    (active connections)
      • Little in between   (hard pruning worked)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(f"{title}   (λ = {lam})", fontsize=13, fontweight="bold", y=1.02)

    n_pruned = (gate_values < SPARSITY_THR).sum()
    pct      = n_pruned / len(gate_values) * 100

    for ax, log_scale, color in zip(axes,
                                    [False, True],
                                    ["#3F8EFC", "#FF6B35"]):
        ax.hist(gate_values, bins=120, color=color, edgecolor="none", alpha=0.88)
        ax.axvline(SPARSITY_THR, color="crimson", linewidth=1.6,
                   linestyle="--", label=f"Threshold ({SPARSITY_THR})")
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count" + (" (log)" if log_scale else ""), fontsize=11)
        ax.set_title("Logarithmic Scale" if log_scale else "Linear Scale", fontsize=11)
        ax.legend(fontsize=9)
        ax.text(0.97, 0.95, f"Sparsity: {pct:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3",
                                       facecolor="lightyellow", edgecolor="grey"))
        if log_scale:
            ax.set_yscale("log")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved: {save_path}")
    plt.close(fig)


def plot_tradeoff_comparison(
    results_sigmoid: List[Dict],
    results_hc:      List[Dict],
    save_path:       Optional[str] = None,
) -> None:
    """
    Side-by-side bar charts comparing both approaches across λ values.
    Top row: Test Accuracy   |   Bottom row: Sparsity Level
    """
    fig = plt.figure(figsize=(14, 8))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.3)

    lambdas      = [r["lambda"] for r in results_sigmoid]
    lambda_labels = [f"λ={l}" for l in lambdas]
    colors_blue  = ["#90CAF9", "#42A5F5", "#1565C0"]
    colors_orange= ["#FFCC80", "#FFA726", "#E65100"]

    def bar_pair(ax, values, labels, colors, ylabel, title):
        bars = ax.bar(labels, values, color=colors, edgecolor="white",
                      linewidth=0.8, width=0.55)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11, pad=8)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
        ax.set_ylim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)

    accs_sig = [r["final_accuracy"] * 100 for r in results_sigmoid]
    accs_hc  = [r["final_accuracy"] * 100 for r in results_hc]
    spars_sig = [r["final_sparsity"] * 100 for r in results_sigmoid]
    spars_hc  = [r["final_sparsity"] * 100 for r in results_hc]

    bar_pair(fig.add_subplot(gs[0, 0]), accs_sig, lambda_labels, colors_blue,
             "Test Accuracy (%)", "Sigmoid + L1 — Accuracy")
    bar_pair(fig.add_subplot(gs[0, 1]), accs_hc,  lambda_labels, colors_orange,
             "Test Accuracy (%)", "Hard Concrete + L0 — Accuracy")
    bar_pair(fig.add_subplot(gs[1, 0]), spars_sig, lambda_labels, colors_blue,
             "Sparsity Level (%)", "Sigmoid + L1 — Sparsity")
    bar_pair(fig.add_subplot(gs[1, 1]), spars_hc,  lambda_labels, colors_orange,
             "Sparsity Level (%)", "Hard Concrete + L0 — Sparsity")

    fig.suptitle("Sparsity ↔ Accuracy Trade-off: Sigmoid+L1 vs Hard Concrete+L0",
                 fontsize=13, fontweight="bold", y=0.98)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"  Saved: {save_path}")
    plt.close(fig)


def print_summary_table(
    results_sigmoid: List[Dict],
    results_hc:      List[Dict],
) -> None:
    """Print a formatted results table to stdout."""
    header = f"{'Approach':<32} {'Lambda':<10} {'Test Acc':>10} {'Sparsity':>10}"
    print("\n" + "═" * 68)
    print("  RESULTS SUMMARY")
    print("═" * 68)
    print(f"  {header}")
    print("  " + "─" * 64)
    for r in results_sigmoid:
        print(f"  {'Sigmoid + L1':<32} {r['lambda']:<10} "
              f"{r['final_accuracy']*100:>9.2f}%  {r['final_sparsity']*100:>9.2f}%")
    print("  " + "·" * 64)
    for r in results_hc:
        print(f"  {'Hard Concrete + L0 (improved)':<32} {r['lambda']:<10} "
              f"{r['final_accuracy']*100:>9.2f}%  {r['final_sparsity']*100:>9.2f}%")
    print("═" * 68)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info(f"Device: {DEVICE}  |  Epochs: {NUM_EPOCHS}  |  λ values: {LAMBDA_VALUES}")

    train_loader, test_loader = get_cifar10_loaders()

    # ── Approach A: Sigmoid + L1  (case study specification) ──────────────────
    logger.info("\n\n★  APPROACH A: Sigmoid + L1 (as specified in the case study)")
    sigmoid_results = [
        run_experiment(SigmoidPrunableNet, lam, train_loader, test_loader,
                       label="SigmoidPrunableNet")
        for lam in LAMBDA_VALUES
    ]

    # ── Approach B: Hard Concrete + L0  (proposed improvement) ────────────────
    logger.info("\n\n★  APPROACH B: Hard Concrete + L0 (proposed improvement)")
    hc_results = [
        run_experiment(HardConcretePrunableNet, lam, train_loader, test_loader,
                       label="HardConcretePrunableNet")
        for lam in LAMBDA_VALUES
    ]

    # ── Print summary table ────────────────────────────────────────────────────
    print_summary_table(sigmoid_results, hc_results)

    # ── Visualisations ─────────────────────────────────────────────────────────
    logger.info("\nGenerating plots …")

    # Gate distributions for the medium-λ (best balance) models
    best_sig = sigmoid_results[1]   # λ = 0.001
    best_hc  = hc_results[1]

    plot_gate_distribution(
        best_sig["gate_values"], best_sig["lambda"],
        title="Sigmoid + L1 — Gate Value Distribution",
        save_path=os.path.join(OUT_DIR, "gate_dist_sigmoid.png"),
    )
    plot_gate_distribution(
        best_hc["gate_values"], best_hc["lambda"],
        title="Hard Concrete + L0 — Gate Value Distribution",
        save_path=os.path.join(OUT_DIR, "gate_dist_hardconcrete.png"),
    )

    # Trade-off comparison across all λ
    plot_tradeoff_comparison(
        sigmoid_results, hc_results,
        save_path=os.path.join(OUT_DIR, "tradeoff_comparison.png"),
    )

    logger.info(f"\nAll outputs saved to: {OUT_DIR}/")
    logger.info("Done ✓")


if __name__ == "__main__":
    main()
