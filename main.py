from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt 


#converting imgs to tensor
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

print(len(train_dataset))
print(len(test_dataset))

#--------------------------------------

image, label = train_dataset[0]

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"label: {label}")
plt.show()

print(image.shape)

#--------------------------------------

from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

images, labels = next(iter(train_loader))
print(images.shape)
print(labels.shape)

#-------------------------------------

import torch
import torch.nn.functional as F

# initialize learnable parameters
weights = torch.randn(784, 10, requires_grad=True)
bias = torch.randn(10, requires_grad=True)

learning_rate = 0.01
epochs = 3

for epoch in range(epochs):
    total_loss = 0

    for images, labels in train_loader:
        # flatten images
        images = images.view(images.shape[0], -1)

        # forward pass
        outputs = images @ weights + bias

        # compute loss
        loss = F.cross_entropy(outputs, labels)

        # backward pass
        loss.backward()

        # update weights
        with torch.no_grad():
            weights -= learning_rate * weights.grad
            bias -= learning_rate * bias.grad

            weights.grad.zero_()
            bias.grad.zero_()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:

        # flatten
        images = images.view(images.shape[0], -1)

        # forward
        outputs = images @ weights + bias

        # predicted digit
        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total
print("Test Accuracy:", accuracy)