import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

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
    batch_size=128,
    shuffle=False
)


# Load Model
model = CNN().to(device)

model.load_state_dict(
    torch.load("checkpoints/best_model.pth")
)

model.eval()


# Evaluation Variables
correct = 0
total = 0


# Per-Class Accuracy
class_correct = [0 for _ in range(10)]
class_total = [0 for _ in range(10)]


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        # Per-class stats
        for i in range(labels.size(0)):

            label = labels[i]

            pred = predicted[i]

            if label == pred:
                class_correct[label] += 1

            class_total[label] += 1


# Overall Accuracy
accuracy = 100 * correct / total

print(f"\nTest Accuracy: {accuracy:.2f}%\n")


# Per-Class Accuracy
for i in range(10):

    acc = 100 * class_correct[i] / class_total[i]

    print(f"{classes[i]} Accuracy: {acc:.2f}%")