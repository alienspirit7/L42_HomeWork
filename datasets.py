import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_cat_dog_loaders(data_dir: str, img_size: int, batch_size: int):
    """
    Downloads Oxford-IIIT Pet dataset and returns separate DataLoaders for
    cats and dogs.

    Uses target_types="binary-category" so labels are: 0 = cat, 1 = dog.
    """
    transform = get_transform(img_size)

    # Download both train and test splits, combine them for more data
    train_set = datasets.OxfordIIITPet(
        root=data_dir, split="trainval", download=True, transform=transform,
        target_types="binary-category",
    )
    test_set = datasets.OxfordIIITPet(
        root=data_dir, split="test", download=True, transform=transform,
        target_types="binary-category",
    )

    # Combine into one dataset via ConcatDataset
    full_dataset = torch.utils.data.ConcatDataset([train_set, test_set])

    # species label: 0 = cat, 1 = dog
    train_labels = [train_set[i][1] for i in range(len(train_set))]
    test_labels = [test_set[i][1] for i in range(len(test_set))]
    all_labels = train_labels + test_labels

    cat_indices = [i for i, lbl in enumerate(all_labels) if lbl == 0]
    dog_indices = [i for i, lbl in enumerate(all_labels) if lbl == 1]

    cat_subset = Subset(full_dataset, cat_indices)
    dog_subset = Subset(full_dataset, dog_indices)

    pin = torch.cuda.is_available()  # pin_memory only works with CUDA
    cat_loader = DataLoader(cat_subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    dog_loader = DataLoader(dog_subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin)

    print(f"Cats: {len(cat_subset)} images | Dogs: {len(dog_subset)} images")
    return cat_loader, dog_loader
