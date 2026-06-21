"""
Projet CNN PyTorch pour Fashion-MNIST

Ce script contient une introduction pédagogique aux CNN, le chargement du dataset,
le préprocessing, la définition d'un modèle CNN, l'entraînement, l'évaluation, la
visualisation des résultats, la sauvegarde/chargement et une comparaison avec un MLP.
"""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# -----------------------------------------------------------------------------
# Configuration générale
# -----------------------------------------------------------------------------

SEED = 42
BATCH_SIZE = 128
EPOCHS = 8
LEARNING_RATE = 1e-3
DATA_DIR = Path("data/fashion")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

for directory in [DATA_DIR, MODEL_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# -----------------------------------------------------------------------------
# 1. Introduction CNN
# -----------------------------------------------------------------------------

INTRODUCTION = """
Les réseaux de neurones convolutionnels (CNN) sont spécialement conçus pour
traiter des images. Ils utilisent des couches de convolution, des filtres et des
opérations de pooling pour extraire des caractéristiques locales et spatiales.

- Convolution : opération glissant un filtre sur l'image pour détecter des motifs.
- Filtres (kernels) : petits noyaux qui apprennent des bords, textures et formes.
- Stride : déplacement du filtre à chaque étape, contrôle la réduction de taille.
- Padding : ajoute des pixels autour de l'image pour préserver les dimensions.
- Pooling : sous-échantillonnage qui réduit la taille et améliore la robustesse.
- CNN vs MLP : les CNN exploitent la structure spatiale des images, alors que les
  MLP traitent chaque pixel indépendamment.
"""

# -----------------------------------------------------------------------------
# 5. Construction du modèle CNN en PyTorch
# -----------------------------------------------------------------------------

class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FashionMLP(nn.Module):
    def __init__(self):
        super(FashionMLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# -----------------------------------------------------------------------------
# 6. Fonction loss et optimizer
# -----------------------------------------------------------------------------

criterion = nn.CrossEntropyLoss()


# -----------------------------------------------------------------------------
# Fonctions d'entraînement et d'évaluation
# -----------------------------------------------------------------------------


def train_epoch(model, loader, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc



def evaluate(model, loader):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)



def train_model(model, train_loader, test_loader, epochs, lr, model_name):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        test_loss, test_acc, _, _ = evaluate(model, test_loader)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        print(
            f"[{model_name}] Epoch {epoch}/{epochs} - "
            f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} - "
            f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}"
        )

    return {
        "train_losses": train_losses,
        "train_accs": train_accs,
        "test_losses": test_losses,
        "test_accs": test_accs,
        "model": model,
    }


def show_sample_images(dataset, n=9, labels=None):
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    indices = np.random.choice(len(dataset), n, replace=False)
    for ax, idx in zip(axes.flatten(), indices):
        image, label = dataset[idx]
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(labels[label])
        ax.axis("off")
    plt.tight_layout()
    plt.suptitle("Exemples du dataset Fashion-MNIST", y=1.02)
    plt.savefig(RESULTS_DIR / "sample_images.png")
    plt.show()


def plot_training_curves(history, model_name):
    epochs = range(1, len(history["train_losses"]) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_losses"], label="Train Loss")
    plt.plot(epochs, history["test_losses"], label="Test Loss")
    plt.title(f"{model_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_accs"], label="Train Acc")
    plt.plot(epochs, history["test_accs"], label="Test Acc")
    plt.title(f"{model_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{model_name.lower()}_training_curves.png")
    plt.show()


def show_predictions(model, loader, labels, n_images=9):
    model.eval()
    images, targets = next(iter(loader))
    images, targets = images.to(DEVICE), targets.to(DEVICE)
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, dim=1)

    images = images.cpu().numpy()
    preds = preds.cpu().numpy()
    targets = targets.cpu().numpy()
    correct_indices = np.where(preds == targets)[0][: n_images // 2]
    incorrect_indices = np.where(preds != targets)[0][: n_images - len(correct_indices)]
    selected = np.concatenate([correct_indices, incorrect_indices])

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for ax, idx in zip(axes.flatten(), selected):
        image = images[idx].squeeze()
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Vrai: {labels[targets[idx]]}\nPrédit: {labels[preds[idx]]}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "cnn_predictions.png")
    plt.show()


def main():
    print(INTRODUCTION)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # Normalisation des pixels
    ])

    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    labels = train_dataset.classes

    show_sample_images(train_dataset, labels=labels)

    print(f"Device utilisé : {DEVICE}")
    print(f"Taille du batch : {BATCH_SIZE}")
    print(f"Nombre d'images train : {len(train_dataset)}")
    print(f"Nombre d'images test : {len(test_dataset)}")

    print("\n=== Entraînement du MLP ===")
    mlp_model = FashionMLP().to(DEVICE)
    mlp_results = train_model(mlp_model, train_loader, test_loader, epochs=5, lr=LEARNING_RATE, model_name="MLP")

    print("\n=== Entraînement du CNN ===")
    cnn_model = FashionCNN().to(DEVICE)
    cnn_results = train_model(cnn_model, train_loader, test_loader, epochs=EPOCHS, lr=LEARNING_RATE, model_name="CNN")

    print("\n=== Évaluation finale du CNN ===")
    cnn_test_loss, cnn_test_acc, cnn_preds, cnn_labels = evaluate(cnn_model, test_loader)
    print(f"CNN test loss: {cnn_test_loss:.4f}")
    print(f"CNN test accuracy: {cnn_test_acc:.4f}")

    cm = confusion_matrix(cnn_labels, cnn_preds)
    report = classification_report(cnn_labels, cnn_preds, target_names=labels)

    print("\nConfusion matrix:")
    print(cm)
    print("\nClassification report:")
    print(report)

    np.savetxt(RESULTS_DIR / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    with open(RESULTS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    plot_training_curves(mlp_results, "MLP")
    plot_training_curves(cnn_results, "CNN")
    show_predictions(cnn_model, test_loader, labels)

    save_path = MODEL_DIR / "cnn_fashion_mnist.pth"
    torch.save(cnn_model.state_dict(), save_path)
    print(f"Modèle CNN sauvegardé dans : {save_path}")

    loaded_cnn = FashionCNN().to(DEVICE)
    loaded_cnn.load_state_dict(torch.load(save_path, map_location=DEVICE))
    loaded_cnn.eval()
    print("Modèle CNN rechargé avec succès.")

    loaded_loss, loaded_acc, _, _ = evaluate(loaded_cnn, test_loader)
    print(f"Après chargement - test accuracy: {loaded_acc:.4f}")

    print("\n=== Comparaison MLP vs CNN ===")
    print(f"MLP test accuracy (approx.) : {mlp_results['test_accs'][-1]:.4f}")
    print(f"CNN test accuracy         : {cnn_test_acc:.4f}")

    print("\nPourquoi le CNN est généralement meilleur pour des images ?")
    print(
        "- Les CNN exploitent les relations spatiales locales dans l'image."
        "\n- Les couches convolutionnelles apprennent des motifs invariants aux translations."
        "\n- Le pooling réduit la dimensionnalité tout en conservant l'information importante."
        "\n- Le MLP traite les pixels comme des entrées non structurées, ce qui perd la structure spatiale."
    )

    print("\nLes résultats sont enregistrés dans le dossier 'results/'.")


if __name__ == "__main__":
    main()
