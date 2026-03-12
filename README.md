# Autoencoder Cross-Domain Transfer: Cats ↔ Dogs

A PyTorch project demonstrating **convolutional autoencoders** and **cross-domain latent space transfer**.

Two autoencoders are trained independently — one on cats, one on dogs. Then, a dog image is encoded by the dog autoencoder and decoded by the cat autoencoder, producing a "cat-style" rendering of the dog, and vice versa.

---

## The Core Idea

```
Normal flow:
  Cat image  →  [AE_cats Encoder]  →  latent vector  →  [AE_cats Decoder]  →  Reconstructed cat

Cross-domain flow:
  Dog image  →  [AE_dogs Encoder]  →  latent vector  →  [AE_cats Decoder]  →  "Dog rendered as cat"
  Cat image  →  [AE_cats Encoder]  →  latent vector  →  [AE_dogs Decoder]  →  "Cat rendered as dog"
```

The key insight: both autoencoders share the **same architecture and latent space dimensionality (512-D)**, so the encoder of one can be mixed with the decoder of the other. The decoder has learned what "cat-ness" looks like, so it interprets any incoming latent vector through that lens.

---

## Project Structure

```
L42_HomeWork/
├── config.py        # Hyperparameters, paths, device selection (CUDA / MPS / CPU)
├── datasets.py      # Downloads Oxford-IIIT Pet, splits into cats/dogs DataLoaders
├── model.py         # ConvEncoder, ConvDecoder, Autoencoder classes
├── train.py         # Training loop, saves best checkpoint
├── evaluate.py      # Saves reconstruction and cross-decode image grids
├── main.py          # Orchestrates full pipeline
├── requirements.txt
├── docs/            # Example output images (used in this README)
└── data/            # Downloaded dataset (git-ignored, ~800 MB)
```

---

## Data Flow

```
Oxford-IIIT Pet Dataset
        │
        ▼
  datasets.py  ──── binary-category label ──→  0 = cat / 1 = dog
        │
   ┌────┴────┐
   ▼         ▼
cat_loader  dog_loader
   │              │
   ▼              ▼
 train.py       train.py
   │              │
   ▼              ▼
AE_cats         AE_dogs
(encoder +      (encoder +
 decoder)        decoder)
   │              │
   └──────┬───────┘
          │  cross-domain
          ▼
  AE_dogs.encoder  +  AE_cats.decoder
          │
          ▼
   evaluate.py  →  outputs/*.png
```

---

## Network Architecture

Both `AE_cats` and `AE_dogs` use **the identical architecture** — this is what makes cross-domain decoding possible.

### Encoder  (`ConvEncoder`)

Takes a `3 × 64 × 64` RGB image and compresses it to a `512`-dimensional flat latent vector.

```
Input:  3 × 64 × 64

Conv2d(3  → 32,  kernel=4, stride=2, pad=1)  → 32 × 32 × 32
BatchNorm2d + LeakyReLU(0.2)

Conv2d(32 → 64,  kernel=4, stride=2, pad=1)  → 64 × 16 × 16
BatchNorm2d + LeakyReLU(0.2)

Conv2d(64 → 128, kernel=4, stride=2, pad=1)  → 128 × 8 × 8
BatchNorm2d + LeakyReLU(0.2)

Conv2d(128 → 256, kernel=4, stride=2, pad=1) → 256 × 4 × 4
BatchNorm2d + LeakyReLU(0.2)

Flatten  →  Linear(256×4×4, 512)

Output: latent vector  z ∈ ℝ⁵¹²
```

### Decoder  (`ConvDecoder`)

Takes the `512`-dimensional latent vector and reconstructs a `3 × 64 × 64` image.

```
Input: z ∈ ℝ⁵¹²

Linear(512, 256×4×4)  →  Reshape to 256 × 4 × 4

ConvTranspose2d(256 → 128, kernel=4, stride=2, pad=1) → 128 × 8 × 8
BatchNorm2d + ReLU

ConvTranspose2d(128 → 64,  kernel=4, stride=2, pad=1) → 64 × 16 × 16
BatchNorm2d + ReLU

ConvTranspose2d(64  → 32,  kernel=4, stride=2, pad=1) → 32 × 32 × 32
BatchNorm2d + ReLU

ConvTranspose2d(32  → 3,   kernel=4, stride=2, pad=1) → 3 × 64 × 64
Tanh

Output: reconstructed image  x̂ ∈ [-1, 1]³
```

### Training
- **Loss**: Mean Squared Error (MSE) between input and reconstruction
- **Optimizer**: Adam, lr = 1e-3
- **Epochs**: 10
- **Batch size**: 64

---

## Results

### Reconstruction — Cats (original left, reconstructed right per pair)

![Cats reconstruction](docs/cats_reconstruction.png)

### Reconstruction — Dogs (original left, reconstructed right per pair)

![Dogs reconstruction](docs/dogs_reconstruction.png)

### Training Loss Curves

![Loss curves](docs/loss_curves.png)

Both models show a steady loss decrease over 10 epochs. AE_dogs finishes at ~0.047 MSE, AE_cats at ~0.072 MSE. Both curves are still declining at epoch 10 — the models have not converged.

---

## Cross-Domain Results

### Dogs → AE_dogs encoder → AE_cats decoder  ("dog as cat")

Each pair: **original dog (left)** | **cross-decoded through cat decoder (right)**

![Dogs as cats](docs/dogs_as_cats.png)

### Cats → AE_cats encoder → AE_dogs decoder  ("cat as dog")

Each pair: **original cat (left)** | **cross-decoded through dog decoder (right)**

![Cats as dogs](docs/cats_as_dogs.png)

---

## Honest Assessment: This Did Not Work

The experiment **did not produce meaningful results**. Looking at the outputs plainly:

- **Reconstructions are blurry blobs.** Even within the same domain (cat → cat, dog → dog), the network fails to reconstruct recognisable animals after 10 epochs. You can make out a vague central shape at best.
- **Cross-domain outputs are just uniform brownish noise.** The "dogs as cats" and "cats as dogs" images produce a near-identical muddy beige rectangle for every input, regardless of what the input looks like. There is no species transfer happening — the decoder simply outputs its average training colour.
- **The core idea is sound but the implementation is underpowered.** The concept of feeding one encoder's latent vector into another decoder is a legitimate technique, but it requires the individual autoencoders to actually work well first. Here they don't.

### Why it failed

**1. Not enough training (10 epochs)**
Both loss curves are still dropping sharply at epoch 10. The models are nowhere near convergence. A plain convolutional autoencoder on colour pet images typically needs 50–100+ epochs to produce sharp reconstructions. With only 10 epochs the decoder hasn't learned meaningful structure — it outputs a blurred average of all training images.

**2. MSE loss produces blur by design**
MSE minimises the average pixel error across the whole dataset. The mathematically optimal solution to MSE on a diverse set of images is to output the mean of all images — which is a blurry, averaged-out image. This is not a training failure; it is a fundamental property of the loss function. MSE cannot produce sharp images without additional losses.

**3. Latent spaces are completely unaligned**
The two autoencoders are trained independently. Their encoders learn different internal representations — there is no reason a latent vector produced by the dog encoder should mean anything coherent to the cat decoder. The cat decoder receives a vector from a completely foreign distribution and has no idea what to do with it, so it defaults to outputting a near-constant image. This is the core reason cross-domain transfer failed.

**4. The dataset is complex for a basic autoencoder**
Oxford-IIIT Pet contains highly varied photos: different breeds, poses, backgrounds, lighting, image quality. A simple 4-layer convolutional autoencoder with 512-D latent space does not have enough capacity to generalise across this variety in only 10 epochs.

---

## What Needs to Be Done to Make It Work

| Problem | Fix |
|---|---|
| Underfitting / not converged | Train for **50–100 epochs minimum**; watch loss curves and stop when they plateau |
| MSE blur | Add **perceptual loss** (compare VGG16 feature maps of input vs reconstruction, not raw pixels) — this forces the network to match high-frequency structure |
| Unaligned latent spaces | Switch to a **VAE (Variational Autoencoder)** — the KL divergence term forces both encoders to map into the same standard Gaussian distribution, making the latent spaces compatible by construction |
| Cross-domain transfer specifically | Use **CycleGAN** — it explicitly trains two generators (cat→dog, dog→cat) with a cycle-consistency loss ensuring the transformation is reversible and meaningful |
| Architecture too shallow | Add a 5th conv layer (512 channels) and increase latent dim to 1024 |
| Sharp outputs | Replace MSE with **adversarial loss** (GAN discriminator) — a discriminator that judges "does this look like a real cat?" forces the decoder to produce sharp, realistic images |
| Resolution | Train at **128×128** instead of 64×64 — more pixels give the network more signal |

### Recommended next step

The simplest path to actually working cross-domain transfer on this dataset:

1. Train a **VAE** instead of a plain AE (add `mu`, `log_var` heads to the encoder, add KL loss term). This aligns both latent spaces to a standard Gaussian, making cross-decoding principled rather than accidental.
2. Train for **50+ epochs** with a **perceptual loss** (MSE on VGG features).
3. Only then attempt cross-domain decoding.

---

## Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run (downloads dataset automatically ~800 MB on first run)
python main.py
```

Results are saved to `./outputs/`. Checkpoints are cached in `./checkpoints/` — delete them to retrain from scratch.

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.7.0
Pillow>=9.0.0
```

GPU is used automatically if available (CUDA or Apple Silicon MPS).

---

## Dataset

**Oxford-IIIT Pet Dataset**
> O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jadhav, "Cats and Dogs," *IEEE Conference on Computer Vision and Pattern Recognition*, 2012.

Licensed under [Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
The dataset is downloaded automatically via `torchvision.datasets.OxfordIIITPet`.
