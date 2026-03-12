"""
Autoencoder Cross-Domain Transfer
==================================

Pipeline:
1. Train AE_cats  on cat images  → learns to encode/decode cats
2. Train AE_dogs  on dog images  → learns to encode/decode dogs
3. Cross-decode: dog image → AE_dogs encoder → latent → AE_cats decoder
   Result: "what this dog would look like rendered in the style of a cat"

Output images are saved to ./outputs/
"""

import os
import torch

import config
from datasets import get_cat_dog_loaders
from model import Autoencoder
from train import train
from evaluate import save_reconstruction_grid, save_cross_decode_grid, plot_loss_curves


def main():
    print(f"Device: {config.DEVICE}")
    print(f"Epochs: {config.EPOCHS} | Batch: {config.BATCH_SIZE} | Latent dim: {config.LATENT_DIM}\n")

    # ── 1. Data ──────────────────────────────────────────────────────────────
    cat_loader, dog_loader = get_cat_dog_loaders(
        config.DATA_DIR, config.IMG_SIZE, config.BATCH_SIZE
    )

    # ── 2. Train AE_cats ─────────────────────────────────────────────────────
    ae_cats = Autoencoder(latent_dim=config.LATENT_DIM)
    cats_ckpt = os.path.join(config.CHECKPOINT_DIR, "ae_cats.pth")

    if os.path.exists(cats_ckpt):
        print(f"Loading existing AE_cats checkpoint: {cats_ckpt}")
        ae_cats.load_state_dict(torch.load(cats_ckpt, map_location=config.DEVICE))
        cats_history = []
    else:
        print("=" * 50)
        print("Training AE_cats")
        print("=" * 50)
        cats_history = train(
            ae_cats, cat_loader,
            epochs=config.EPOCHS, lr=config.LR,
            device=config.DEVICE, save_path=cats_ckpt, name="AE_cats",
        )
        ae_cats.load_state_dict(torch.load(cats_ckpt, map_location=config.DEVICE))

    # ── 3. Train AE_dogs ─────────────────────────────────────────────────────
    ae_dogs = Autoencoder(latent_dim=config.LATENT_DIM)
    dogs_ckpt = os.path.join(config.CHECKPOINT_DIR, "ae_dogs.pth")

    if os.path.exists(dogs_ckpt):
        print(f"Loading existing AE_dogs checkpoint: {dogs_ckpt}")
        ae_dogs.load_state_dict(torch.load(dogs_ckpt, map_location=config.DEVICE))
        dogs_history = []
    else:
        print("=" * 50)
        print("Training AE_dogs")
        print("=" * 50)
        dogs_history = train(
            ae_dogs, dog_loader,
            epochs=config.EPOCHS, lr=config.LR,
            device=config.DEVICE, save_path=dogs_ckpt, name="AE_dogs",
        )
        ae_dogs.load_state_dict(torch.load(dogs_ckpt, map_location=config.DEVICE))

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    print("\nGenerating output images...")

    save_reconstruction_grid(
        ae_cats, cat_loader,
        path=os.path.join(config.OUTPUT_DIR, "cats_reconstruction.png"),
        device=config.DEVICE, name="AE_cats",
    )

    save_reconstruction_grid(
        ae_dogs, dog_loader,
        path=os.path.join(config.OUTPUT_DIR, "dogs_reconstruction.png"),
        device=config.DEVICE, name="AE_dogs",
    )

    # Cross-domain: dog → AE_dogs encoder → AE_cats decoder
    save_cross_decode_grid(
        encoder=ae_dogs.encoder,
        decoder=ae_cats.decoder,
        loader=dog_loader,
        path=os.path.join(config.OUTPUT_DIR, "dogs_as_cats.png"),
        device=config.DEVICE,
        encoder_name="AE_dogs",
        decoder_name="AE_cats",
    )

    # Optional: also show cats through dogs decoder (reverse direction)
    save_cross_decode_grid(
        encoder=ae_cats.encoder,
        decoder=ae_dogs.decoder,
        loader=cat_loader,
        path=os.path.join(config.OUTPUT_DIR, "cats_as_dogs.png"),
        device=config.DEVICE,
        encoder_name="AE_cats",
        decoder_name="AE_dogs",
    )

    if cats_history and dogs_history:
        plot_loss_curves(
            cats_history, dogs_history,
            path=os.path.join(config.OUTPUT_DIR, "loss_curves.png"),
        )

    print("\nDone! Check the ./outputs/ folder for results.")


if __name__ == "__main__":
    main()
