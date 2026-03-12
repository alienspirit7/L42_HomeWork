import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import Autoencoder


def train(
    model: Autoencoder,
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: str,
    save_path: str,
    name: str = "AE",
) -> list[float]:
    """
    Train an autoencoder with MSE loss.

    Returns a list of per-epoch average losses.
    Saves the best checkpoint (lowest loss) to save_path.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in loader:
            images, _ = batch
            images = images.to(device)

            reconstructed = model(images)
            loss = criterion(reconstructed, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)

        avg_loss = epoch_loss / len(loader.dataset)
        history.append(avg_loss)
        print(f"[{name}] Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

    print(f"[{name}] Best loss: {best_loss:.6f} → saved to {save_path}\n")
    return history
