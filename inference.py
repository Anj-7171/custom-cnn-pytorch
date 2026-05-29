import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import numpy as np

from model import CNN


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", device)


# CIFAR-10 Classes
classes = (
    'plane',
    'car',
    'bird',
    'cat',
    'deer',
    'dog',
    'frog',
    'horse',
    'ship',
    'truck'
)


# Transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    )
])


# Test Dataset
test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# DataLoader
test_loader = DataLoader(
    test_dataset,
    batch_size=10,
    shuffle=True
)


# Load Model
model = CNN().to(device)

model.load_state_dict(
    torch.load("checkpoints/best_model.pth")
)

model.eval()


# Get One Batch
images, labels = next(iter(test_loader))

images = images.to(device)
labels = labels.to(device)


# Prediction
with torch.no_grad():

    outputs = model(images)

    _, predicted = torch.max(outputs, 1)


# Unnormalize Function
def unnormalize(img):

    img = img * torch.tensor(
        (0.2023, 0.1994, 0.2010)
    ).view(3, 1, 1)

    img = img + torch.tensor(
        (0.4914, 0.4822, 0.4465)
    ).view(3, 1, 1)

    return img


# Plot Images
fig = plt.figure(figsize=(15, 5))

for i in range(10):

    img = unnormalize(images[i].cpu())

    img = np.transpose(img.numpy(), (1, 2, 0))

    ax = fig.add_subplot(2, 5, i + 1)

    ax.imshow(img)

    ax.axis("off")

    true_label = classes[labels[i]]

    pred_label = classes[predicted[i]]

    ax.set_title(
        f"T: {true_label}\nP: {pred_label}"
    )


plt.tight_layout()

plt.savefig("results/inference_results.png")

plt.show()