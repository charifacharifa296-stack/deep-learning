#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-

"""
Partie II : CNN et Vision par Ordinateur
----------------------------------------
Thème : Classification d'images avec réseaux de neurones convolutionnels (CNN) et analyse des opérations.
Ce script implémente les opérations convolutionnelles et de pooling "de zéro" en NumPy,
les compare avec PyTorch, implémente LeNet-5, explore l'influence des hyperparamètres,
visualise les feature maps et compare empiriquement un MLP et un CNN sur Fashion-MNIST.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = "/Users/charifa/Desktop/deep/images"
DATA_OUTPUT_DIR = "/Users/charifa/Desktop/deep/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Programmation de zéro en NumPy
# ---------------------------------------------------------

def corr2d(X, K):
    """
    Calcule la corrélation croisée 2D simple (sans padding ni stride pour la version de base).
    X : Tenseur 2D d'entrée (H, W)
    K : Tenseur 2D de noyau (kh, kw)
    """
    h, w = K.shape
    Y = np.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = np.sum(X[i:i + h, j:j + w] * K)
    return Y

def maxpool2d(X, pool_size=(2, 2), stride=2):
    """
    Calcule le Max-Pooling 2D.
    X : Tenseur 2D d'entrée (H, W)
    pool_size : dimensions du pool (ph, pw)
    stride : pas de glissement
    """
    ph, pw = pool_size
    out_h = (X.shape[0] - ph) // stride + 1
    out_w = (X.shape[1] - pw) // stride + 1
    Y = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r_start = i * stride
            c_start = j * stride
            Y[i, j] = np.max(X[r_start:r_start + ph, c_start:c_start + pw])
    return Y

def avgpool2d(X, pool_size=(2, 2), stride=2):
    """
    Calcule l'Average-Pooling 2D.
    """
    ph, pw = pool_size
    out_h = (X.shape[0] - ph) // stride + 1
    out_w = (X.shape[1] - pw) // stride + 1
    Y = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r_start = i * stride
            c_start = j * stride
            Y[i, j] = np.mean(X[r_start:r_start + ph, c_start:c_start + pw])
    return Y

def verify_custom_layers():
    """
    Vérifie la cohérence des implémentations manuelles avec les couches PyTorch.
    """
    print("\n" + "="*50)
    print("[Partie 2] Vérification des couches manuelles NumPy vs PyTorch...")
    print("="*50)
    
    # 1. Corrélation 2D
    X = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    K = np.array([[0.0, 1.0], [2.0, 3.0]])
    Y_manual = corr2d(X, K)
    
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # (1, 1, 3, 3)
    K_t = torch.tensor(K, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # (1, 1, 2, 2)
    Y_pytorch = np.array(nn.functional.conv2d(X_t, K_t).squeeze().tolist())
    
    diff_conv = np.allclose(Y_manual, Y_pytorch)
    print(f"Convolution manuelle valide ? {diff_conv}")
    print(f"  Manuel :\n{Y_manual}\n  PyTorch :\n{Y_pytorch}")
    
    # 2. Max Pooling
    X_pool = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]])
    Y_pool_manual = maxpool2d(X_pool, pool_size=(2, 2), stride=2)
    
    X_pool_t = torch.tensor(X_pool, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    Y_pool_pytorch = np.array(nn.functional.max_pool2d(X_pool_t, kernel_size=2, stride=2).squeeze().tolist())
    
    diff_pool = np.allclose(Y_pool_manual, Y_pool_pytorch)
    print(f"Max-Pooling manuel valide ? {diff_pool}")
    print(f"  Manuel :\n{Y_pool_manual}\n  PyTorch :\n{Y_pool_pytorch}")
    
    # 3. Avg Pooling
    Y_avg_manual = avgpool2d(X_pool, pool_size=(2, 2), stride=2)
    Y_avg_pytorch = np.array(nn.functional.avg_pool2d(X_pool_t, kernel_size=2, stride=2).squeeze().tolist())
    diff_avg = np.allclose(Y_avg_manual, Y_avg_pytorch)
    print(f"Avg-Pooling manuel valide ? {diff_avg}")
    print(f"  Manuel :\n{Y_avg_manual}\n  PyTorch :\n{Y_avg_pytorch}")
    print("="*50 + "\n")
    
    return diff_conv and diff_pool and diff_avg

# ---------------------------------------------------------
# 2. Définition des Architectures
# ---------------------------------------------------------

# CNN Inspiré de LeNet-5 (Variante améliorée)
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        # LeNet classique modifié pour Fashion-MNIST (1 canal d'entrée, taille 28x28)
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2) # 28x28 -> 28x28
        self.bn1 = nn.BatchNorm2d(6)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)    # 28x28 -> 14x14
        
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)           # 14x14 -> 10x10
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)    # 10x10 -> 5x5
        
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.relu3 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        
        self.fc3 = nn.Linear(84, num_classes)
        
    def forward(self, x):
        # On sauvegarde les activations pour la visualisation
        act1 = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        act2 = self.pool2(self.relu2(self.bn2(self.conv2(act1))))
        
        out = act2.view(act2.size(0), -1)
        out = self.dropout1(self.relu3(self.fc1(out)))
        out = self.dropout2(self.relu4(self.fc2(out)))
        out = self.fc3(out)
        return out, act1, act2

# MLP Simple pour Comparaison
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=784, num_classes=10):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------
# 3. Entraînement et Expérimentation
# ---------------------------------------------------------

def get_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Téléchargement automatique de Fashion-MNIST
    print("[Partie 2] Téléchargement et chargement de Fashion-MNIST...")
    train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    
    # Pour accélérer les calculs tout en maintenant la rigueur scientifique,
    # nous utilisons un sous-ensemble (Subset) représentatif de 6000 images de train et 1000 de test.
    indices_train = list(range(6000))
    indices_test = list(range(1000))
    
    train_subset = Subset(train_dataset, indices_train)
    test_subset = Subset(test_dataset, indices_test)
    
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=64, shuffle=False)
    
    return train_loader, test_loader, test_dataset

def train_epoch(model, loader, criterion, optimizer, device, is_cnn=True):
    model.train()
    running_loss, corrects = 0.0, 0
    total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        
        if is_cnn:
            outputs, _, _ = model(inputs)
        else:
            outputs = model(inputs)
            
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        corrects += torch.sum(preds == targets).item()
        total += inputs.size(0)
        
    return running_loss / total, corrects / total

def evaluate_model(model, loader, criterion, device, is_cnn=True):
    model.eval()
    running_loss, corrects = 0.0, 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            if is_cnn:
                outputs, _, _ = model(inputs)
            else:
                outputs = model(inputs)
                
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == targets).item()
            total += inputs.size(0)
            
    return running_loss / total, corrects / total

# ---------------------------------------------------------
# Expérimentation Architecturale : Variantes CNN
# ---------------------------------------------------------
class CNNVariant(nn.Module):
    def __init__(self, padding=2, stride=1, use_maxpool=True, num_filters=6, use_1x1=False):
        super(CNNVariant, self).__init__()
        self.use_1x1 = use_1x1
        
        # Couche 1
        self.conv1 = nn.Conv2d(1, num_filters, kernel_size=5, padding=padding, stride=stride)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2) if use_maxpool else nn.AvgPool2d(2, 2)
        
        # Détermination dynamique des dimensions de sortie
        # Pour une entrée 28x28
        h1 = (28 - 5 + 2 * padding) // stride + 1
        h1 = h1 // 2  # Après pooling (divisé par 2)
        
        # Couche 2
        self.conv2 = nn.Conv2d(num_filters, num_filters * 2, kernel_size=5, padding=0)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2) if use_maxpool else nn.AvgPool2d(2, 2)
        
        h2 = (h1 - 5) // 1 + 1
        h2 = h2 // 2
        
        self.flat_dim = (num_filters * 2) * h2 * h2
        
        # Optionnel : Convolution 1x1 pour réduire le nombre de canaux avant le Fully Connected
        if use_1x1:
            self.conv1x1 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=1)
            self.flat_dim = num_filters * h2 * h2
            
        self.fc = nn.Linear(self.flat_dim, 10)
        
    def forward(self, x):
        out = self.pool1(self.relu1(self.conv1(x)))
        out = self.pool2(self.relu2(self.conv2(out)))
        if self.use_1x1:
            out = self.conv1x1(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out, None, None

# ---------------------------------------------------------
# Exécution principale de la Partie II
# ---------------------------------------------------------
def run_part2():
    # 1. Vérification des couches manuelles
    layers_valid = verify_custom_layers()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, test_loader, raw_test_dataset = get_loaders()
    
    # 2. Entraînement Comparatif : MLP vs CNN
    print("\n" + "="*50)
    print("[Partie 2] Entraînement Comparatif : MLP vs CNN (LeNet-5)...")
    print("="*50)
    
    epochs = 10
    cnn_model = LeNet5().to(device)
    mlp_model = SimpleMLP().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=0.002)
    optimizer_mlp = optim.Adam(mlp_model.parameters(), lr=0.002)
    
    cnn_history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': []}
    mlp_history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': []}
    
    for epoch in range(epochs):
        # Train CNN
        c_tr_loss, c_tr_acc = train_epoch(cnn_model, train_loader, criterion, optimizer_cnn, device, is_cnn=True)
        c_te_loss, c_te_acc = evaluate_model(cnn_model, test_loader, criterion, device, is_cnn=True)
        cnn_history['train_loss'].append(c_tr_loss)
        cnn_history['train_acc'].append(c_tr_acc)
        cnn_history['test_loss'].append(c_te_loss)
        cnn_history['test_acc'].append(c_te_acc)
        
        # Train MLP
        m_tr_loss, m_tr_acc = train_epoch(mlp_model, train_loader, criterion, optimizer_mlp, device, is_cnn=False)
        m_te_loss, m_te_acc = evaluate_model(mlp_model, test_loader, criterion, device, is_cnn=False)
        mlp_history['train_loss'].append(m_tr_loss)
        mlp_history['train_acc'].append(m_tr_acc)
        mlp_history['test_loss'].append(m_te_loss)
        mlp_history['test_acc'].append(m_te_acc)
        
        print(f"Époque {epoch+1:02d}/{epochs:02d} | CNN Test Acc: {c_te_acc:.4f} | MLP Test Acc: {m_te_acc:.4f}")
        
    # Enregistrement des courbes comparatives
    plt.figure(figsize=(10, 5))
    plt.plot(cnn_history['test_acc'], label='CNN (LeNet-5) Test Acc', color='cyan', linewidth=2)
    plt.plot(mlp_history['test_acc'], label='MLP Test Acc', color='magenta', linewidth=2)
    plt.title("Comparaison de Précision : CNN vs MLP")
    plt.xlabel("Époque")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/part2_cnn_vs_mlp.png", dpi=300)
    plt.close()
    
    # 3. Visualisation de Feature Maps (Activations)
    print("\n[Partie 2] Génération des cartes de caractéristiques (Feature Maps)...")
    cnn_model.eval()
    
    # Prendre une image d'exemple (e.g. un pull ou une chaussure)
    sample_img, sample_label = raw_test_dataset[0]
    sample_tensor = sample_img.unsqueeze(0).to(device)
    
    with torch.no_grad():
        _, act1, act2 = cnn_model(sample_tensor)
        
    act1 = np.array(act1.squeeze().cpu().tolist()) # (6, 14, 14)
    act2 = np.array(act2.squeeze().cpu().tolist()) # (16, 5, 5)
    
    # Enregistrer l'image originale
    plt.imshow(np.array(sample_img.squeeze().tolist()), cmap='gray')
    plt.title(f"Image originale (Classe: {sample_label})")
    plt.axis('off')
    plt.savefig(f"{OUTPUT_DIR}/part2_original.png", bbox_inches='tight')
    plt.close()
    
    # Enregistrer les activations de la première couche de pooling
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(act1[i], cmap='viridis')
        ax.axis('off')
        ax.set_title(f"Filtre {i+1}")
    plt.suptitle("Feature Maps - Conv Couche 1")
    plt.savefig(f"{OUTPUT_DIR}/part2_activations_conv1.png", bbox_inches='tight')
    plt.close()
    
    # 4. Étude Expérimentale des Choix Architecturaux (padding, stride, pooling, filtres, 1x1)
    print("\n[Partie 2] Lancement de l'étude comparative d'hyperparamètres...")
    experiments = {
        'Baseline (Padding=2, Stride=1, MaxPool)': CNNVariant(padding=2, stride=1, use_maxpool=True),
        'No Padding (Padding=0)': CNNVariant(padding=0, stride=1, use_maxpool=True),
        'High Stride (Stride=2, Padding=4)': CNNVariant(padding=4, stride=2, use_maxpool=True),
        'Average Pooling': CNNVariant(padding=2, stride=1, use_maxpool=False),
        'Filtres doublés (12 filtres)': CNNVariant(padding=2, stride=1, use_maxpool=True, num_filters=12),
        'Avec conv 1x1': CNNVariant(padding=2, stride=1, use_maxpool=True, use_1x1=True)
    }
    
    exp_results = {}
    for name, model in experiments.items():
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.003)
        # Entraînement rapide sur 3 époques pour l'analyse d'impact
        tr_loss, tr_acc = 0.0, 0.0
        for _ in range(3):
            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, is_cnn=True)
        te_loss, te_acc = evaluate_model(model, test_loader, criterion, device, is_cnn=True)
        exp_results[name] = {
            'train_acc': float(tr_acc),
            'test_acc': float(te_acc),
            'test_loss': float(te_loss)
        }
        print(f"  {name:<40} | Test Accuracy: {te_acc:.4f}")
        
    # Sauvegarde des métriques pour le Dashboard Web
    dashboard_data = {
        'custom_layers_valid': bool(layers_valid),
        'cnn_final_test_acc': float(cnn_history['test_acc'][-1]),
        'mlp_final_test_acc': float(mlp_history['test_acc'][-1]),
        'cnn_curves': cnn_history,
        'mlp_curves': mlp_history,
        'experiments': exp_results
    }
    with open(f"{DATA_OUTPUT_DIR}/part2_metrics.json", "w") as f:
        json.dump(dashboard_data, f, indent=4)
        
    print("\n[Partie 2] Métriques enregistrées sous data/part2_metrics.json.")

if __name__ == "__main__":
    run_part2()
