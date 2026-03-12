import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from model import ConvEncoder, ConvDecoder, Autoencoder


def _denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Undo Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)) → [0,1]."""
    return tensor * 0.5 + 0.5


def _save_grid(images: torch.Tensor, path: str, title: str, nrow: int = 8):
    """Save a grid of images (N, C, H, W) to a PNG file with a title."""
    grid = vutils.make_grid(images.clamp(0, 1), nrow=nrow, padding=2)
    fig, ax = plt.subplots(figsize=(nrow * 1.5, images.size(0) // nrow * 1.5 + 1))
    ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def save_reconstruction_grid(
    ae: Autoencoder,
    loader: DataLoader,
    path: str,
    device: str,
    n_samples: int = 32,
    name: str = "",
):
    """
    Save a side-by-side grid: original images on top row(s), reconstructions below.
    """
    ae.eval()
    ae = ae.to(device)

    originals, reconstructed = [], []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            recons = ae(images)
            originals.append(images.cpu())
            reconstructed.append(recons.cpu())
            if sum(x.size(0) for x in originals) >= n_samples:
                break

    originals = _denormalize(torch.cat(originals)[:n_samples])
    reconstructed = _denormalize(torch.cat(reconstructed)[:n_samples])

    # Interleave: original[0], recon[0], original[1], recon[1], ...
    interleaved = torch.stack([t for pair in zip(originals, reconstructed) for t in pair])

    _save_grid(
        interleaved,
        path,
        title=f"{name} — Original (left) vs Reconstructed (right) per pair",
        nrow=8,
    )


def save_cross_decode_grid(
    encoder: ConvEncoder,
    decoder: ConvDecoder,
    loader: DataLoader,
    path: str,
    device: str,
    n_samples: int = 32,
    encoder_name: str = "AE_dogs",
    decoder_name: str = "AE_cats",
):
    """
    Encode images with `encoder`, decode with `decoder` (cross-domain).
    Saves grid: original | cross-decoded side by side.
    """
    encoder.eval()
    decoder.eval()
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    originals, cross_decoded = [], []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            latent = encoder(images)
            decoded = decoder(latent)
            originals.append(images.cpu())
            cross_decoded.append(decoded.cpu())
            if sum(x.size(0) for x in originals) >= n_samples:
                break

    originals = _denormalize(torch.cat(originals)[:n_samples])
    cross_decoded = _denormalize(torch.cat(cross_decoded)[:n_samples])

    interleaved = torch.stack([t for pair in zip(originals, cross_decoded) for t in pair])

    _save_grid(
        interleaved,
        path,
        title=f"Cross-domain: {encoder_name} encoder → {decoder_name} decoder\n"
              f"Original (left) vs Cross-decoded (right) per pair",
        nrow=8,
    )


def plot_loss_curves(
    cats_history: list[float],
    dogs_history: list[float],
    path: str,
):
    """Save training loss curves for both autoencoders."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cats_history, label="AE_cats", color="tab:orange")
    ax.plot(dogs_history, label="AE_dogs", color="tab:blue")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
