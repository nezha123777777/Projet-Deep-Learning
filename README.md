# Projet CNN PyTorch - Fashion-MNIST

Ce projet implémente un réseau de neurones convolutionnel (CNN) en PyTorch sur le dataset Fashion-MNIST. L'objectif est de comparer un modèle CNN avec un MLP pour la classification d'images de vêtements.

## Structure du projet

- `main.py` : script principal exécutable pour l'entraînement, l'évaluation, et la comparaison CNN vs MLP.
- `data/` : dossier de stockage du dataset Fashion-MNIST téléchargé automatiquement par `torchvision`.
- `models/` : dossier où le modèle entraîné est sauvegardé.
- `results/` : dossier pour les résultats et visuels générés.
- `requirements.txt` : dépendances Python requises.

## Exécution

1. Installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Lancer le script :

```bash
python main.py
```

Le script télécharge automatiquement Fashion-MNIST, entraîne un MLP et un CNN, affiche les métriques et sauvegarde le modèle CNN dans `models/cnn_fashion_mnist.pth`.
