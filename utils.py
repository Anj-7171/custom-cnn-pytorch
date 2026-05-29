import torch
import matplotlib.pyplot as plt
import numpy as np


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


# Unnormalize Image
def unnormalize(img):

    mean = torch.tensor(
        (0.4914, 0.4822, 0.4465)
    ).view(3, 1, 1)

    std = torch.tensor(
        (0.2023, 0.1994, 0.2010)
    ).view(3, 1, 1)

    img = img * std + mean

    return img


# Show Single Image
def show_image(img, label=None):

    img = unnormalize(img.cpu())

    img = np.transpose(
        img.numpy(),
        (1, 2, 0)
    )

    plt.imshow(img)

    if label is not None:
        plt.title(label)

    plt.axis("off")

    plt.show()


# Calculate Accuracy
def calculate_accuracy(outputs, labels):

    _, predicted = torch.max(outputs, 1)

    correct = (predicted == labels).sum().item()

    accuracy = 100 * correct / labels.size(0)

    return accuracy


# Save Checkpoint
def save_checkpoint(model, path):

    torch.save(
        model.state_dict(),
        path
    )

    print(f"Model saved to {path}")


# Load Checkpoint
def load_checkpoint(model, path, device):

    model.load_state_dict(
        torch.load(path, map_location=device)
    )

    print(f"Model loaded from {path}")

    return model