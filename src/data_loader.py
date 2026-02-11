from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os, random

def get_dataloaders(batch_size=32, max_samples=20000):
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor()
    ])

    base = os.path.dirname(os.path.dirname(__file__))
    train_path = os.path.join(base, "dataset", "train")

    dataset = datasets.ImageFolder(train_path, transform)

    indices = list(range(len(dataset)))
    random.shuffle(indices)
    indices = indices[:max_samples]

    dataset = Subset(dataset, indices)

    # 🔴 IMPORTANT FIX: num_workers = 0
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    return loader
