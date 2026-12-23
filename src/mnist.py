import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


class MLP(nn.Module):
    def __init__(self, hidden_dim=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_loader(root, train, shuffle, seed=42, **kwargs):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1

    # Only rank zero downloads and extracts files on shared storage.
    if rank != 0:
        dist.barrier()
    dataset = MNIST(root, train=train, transform=ToTensor(), download=rank == 0)
    if rank == 0 and world > 1:
        dist.barrier()

    if train:
        sampler = DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=shuffle, seed=seed
        )
    else:
        # Uneven validation shards avoid counting padded samples twice.
        indices = range(len(dataset))
        if shuffle:
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(dataset), generator=generator).tolist()
        sampler = indices[rank::world]

    if kwargs.get("num_workers", 0) == 0:
        kwargs.update(persistent_workers=False, prefetch_factor=None)

    return DataLoader(
        dataset, sampler=sampler,
        generator=torch.Generator().manual_seed(seed + rank),
        **kwargs,
    )


def evaluate(outputs, targets):
    return {"accuracy": (outputs.argmax(dim=1) == targets).float().mean()}


def visualize(writer, inputs, outputs, targets, step):
    incorrect = outputs.argmax(dim=1) != targets
    writer.add_images("val/images", inputs[:16], step)
    if incorrect.any():
        writer.add_images("val/mistakes", inputs[incorrect][:16], step)
