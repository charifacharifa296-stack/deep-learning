#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-

"""
Partie I : MLP et Ingénierie PyTorch
------------------------------------
Thème : Classification supervisée sur données tabulaires réelles (Breast Cancer Wisconsin)
Ce script implémente deux versions de Perceptron Multicouche (MLP), compare trois stratégies 
d'initialisation, inspecte les paramètres et évalue rigoureusement les performances.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt

# Définition du dossier de sortie pour les images et données
OUTPUT_DIR = "/Users/charifa/Desktop/deep/images"
DATA_OUTPUT_DIR = "/Users/charifa/Desktop/deep/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Présentation des concepts fondamentaux (en commentaire)
# ---------------------------------------------------------
# - nn.Module : Classe de base pour tous les modules de réseaux de neurones dans PyTorch.
#               Elle encapsule les paramètres, gère les sous-modules et fournit les hooks.
# - paramètres : Représentés par la classe nn.Parameter, ce sont les poids et biais ajustables
#                du modèle, automatiquement enregistrés et optimisés lors de l'apprentissage.
# - gradient : Dérivée partielle de la fonction de perte par rapport à chaque paramètre.
#              Il indique la direction et l'amplitude de la modification requise pour réduire la perte.
# - state_dict : Un dictionnaire Python standard associant chaque couche à son tenseur de paramètres.
#                Idéal pour sauvegarder, charger ou inspecter les poids du modèle.
# - device : Représente le support de calcul (CPU, CUDA ou MPS pour les processeurs Apple).
#            Détermine où les tenseurs et les opérations sont exécutés.
# - propagation avant (Forward propagation) : Passage des données d'entrée à travers le réseau
#                                             pour calculer les prédictions finales.
# - rétropropagation (Backpropagation) : Calcul automatique des gradients en appliquant la règle
#                                         de dérivation en chaîne (Chain Rule) de la sortie vers l'entrée.

# ---------------------------------------------------------
# 2. Préparation des données
# ---------------------------------------------------------
def prepare_data():
    print("[Partie 1] Chargement et préparation des données (Breast Cancer Wisconsin)...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Séparation : 70% Apprentissage, 15% Validation, 15% Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, random_state=42, stratify=y_train_val
    ) # 0.1765 * 0.85 ≈ 0.15 du total
    
    print(f"  Taille Train : {X_train.shape[0]} | Val : {X_val.shape[0]} | Test : {X_test.shape[0]}")
    
    # Normalisation robuste
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Conversion en tenseurs PyTorch
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # Création des DataLoaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset = TensorDataset(X_val_t, y_val_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    return train_loader, val_loader, test_loader, X_train.shape[1], X_test_t, y_test_t

# ---------------------------------------------------------
# 3. Implémentations des MLP
# ---------------------------------------------------------

# Version A : avec nn.Sequential
def build_mlp_sequential(input_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 1),
        nn.Sigmoid()
    )

# Version B : avec classe personnalisée héritant de nn.Module
class MLPClass(nn.Module):
    def __init__(self, input_dim):
        super(MLPClass, self).__init__()
        # Définition explicite des couches
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.2)
        
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)
        
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Définition de la propagation avant
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.drop1(out)
        
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.drop2(out)
        
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out

# ---------------------------------------------------------
# 4. Inspection et commentaire des paramètres
# ---------------------------------------------------------
def inspect_parameters(model):
    print("\n" + "="*50)
    print("[Partie 1] Inspection des paramètres du modèle avec named_parameters() :")
    print("="*50)
    for name, param in model.named_parameters():
        print(f"Nom de couche : {name:<15} | Forme (Shape) : {str(list(param.shape)):<12} | Nécessite gradient : {param.requires_grad}")
    
    print("\nClés du state_dict :")
    print(list(model.state_dict().keys()))
    print("="*50 + "\n")

# ---------------------------------------------------------
# 5. Sélection de l'appareil (Device Utilities de la Synthèse)
# ---------------------------------------------------------
def cpu():
    return torch.device("cpu")

def gpu(i=0):
    return torch.device(f"cuda:{i}")

def num_gpus():
    return torch.cuda.device_count()

def try_gpu(i=0):
    """Renvoie le GPU i s'il existe, sinon renvoie le CPU ou le support MPS."""
    if num_gpus() >= i + 1:
        return gpu(i)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return cpu()

# ---------------------------------------------------------
# 5. Stratégies d'initialisation (Fiche de Synthèse)
# ---------------------------------------------------------
def initialize_weights(model, strategy):
    """
    Applique différentes stratégies d'initialisation sur les poids linéaires du modèle.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if strategy == 'gaussian':
                nn.init.normal_(m.weight, mean=0.0, std=0.01) # Écart-type aligné sur le guide
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif strategy == 'constant':
                nn.init.constant_(m.weight, 1.0) # Valeur alignée sur le guide (1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif strategy == 'xavier':
                nn.init.xavier_uniform_(m.weight) # Xavier Uniform alignée sur le guide
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif strategy == 'custom':
                # Initialisation personnalisée (my_init de la fiche de synthèse)
                nn.init.uniform_(m.weight, -10, 10)
                m.weight.data *= (m.weight.data.abs() >= 5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

# ---------------------------------------------------------
# Entraînement et Validation
# ---------------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=50, device='cpu'):
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_corrects = 0.0, 0
        total_train = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Vérification de cohérence de device
            if inputs.device != next(model.parameters()).device:
                raise ValueError("Incohérence de support de calcul entre tenseurs et modèle !")
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward() # Rétropropagation
            optimizer.step() # Mise à jour des gradients
            
            train_loss += loss.item() * inputs.size(0)
            preds = (outputs >= 0.5).float()
            train_corrects += torch.sum(preds == targets).item()
            total_train += inputs.size(0)
            
        # Phase de validation
        model.eval()
        val_loss, val_corrects = 0.0, 0
        total_val = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                preds = (outputs >= 0.5).float()
                val_corrects += torch.sum(preds == targets).item()
                total_val += inputs.size(0)
                
        epoch_train_loss = train_loss / total_train
        epoch_train_acc = train_corrects / total_train
        epoch_val_loss = val_loss / total_val
        epoch_val_acc = val_corrects / total_val
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
    return history

# ---------------------------------------------------------
# Exécution principale de la Partie I
# ---------------------------------------------------------
def run_part1():
    # Détection automatique du device avec les utilitaires du guide
    device = try_gpu()
    print(f"[Partie 1] Utilisation du support de calcul (device) : {device}")
    
    train_loader, val_loader, test_loader, input_dim, X_test_t, y_test_t = prepare_data()
    
    # Test de la version nn.Sequential (juste pour validation)
    seq_model = build_mlp_sequential(input_dim)
    inspect_parameters(seq_model)
    
    # Comparaison des initialisations sur le modèle Classe Personnalisée (avec la custom du guide !)
    strategies = ['gaussian', 'constant', 'xavier', 'custom']
    results = {}
    best_val_loss = float('inf')
    best_strategy = ''
    best_model_weights = None
    
    plt.figure(figsize=(12, 5))
    
    for strategy in strategies:
        print(f"\nEntraînement avec initialisation : {strategy.upper()}...")
        model = MLPClass(input_dim)
        initialize_weights(model, strategy)
        
        history = train_model(model, train_loader, val_loader, epochs=50, device=device)
        results[strategy] = history
        
        # Tracé des courbes de perte de validation
        plt.plot(history['val_loss'], label=f'Val Loss ({strategy})', linestyle='--')
        plt.plot(history['train_loss'], label=f'Train Loss ({strategy})', linestyle='-')
        
        # Enregistrement du meilleur modèle global
        final_val_loss = history['val_loss'][-1]
        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_strategy = strategy
            best_model_weights = model.state_dict()
            
    plt.title("Comparaison de l'impact de l'initialisation (MLP)")
    plt.xlabel("Époque")
    plt.ylabel("Perte (BCE Loss)")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/part1_init_comparison.png", dpi=300)
    plt.close()
    print(f"\n[Partie 1] Meilleure stratégie d'initialisation : {best_strategy.upper()} (Val Loss: {best_val_loss:.4f})")
    
    # 6. Sauvegarde et rechargement
    best_model_path = "/Users/charifa/Desktop/deep/models/best_mlp_model.pth"
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    torch.save(best_model_weights, best_model_path)
    print(f"[Partie 1] Meilleur modèle sauvegardé sous {best_model_path}")
    
    # Rechargement et évaluation finale
    eval_model = MLPClass(input_dim)
    eval_model.load_state_dict(torch.load(best_model_path))
    eval_model = eval_model.to(device)
    eval_model.eval()
    
    # Vérification cohérence device final
    X_test_t = X_test_t.to(device)
    y_test_t = y_test_t.to(device)
    
    with torch.no_grad():
        outputs = eval_model(X_test_t)
        preds = (outputs >= 0.5).float()
        
    # Transfert vers le CPU pour les calculs de scikit-learn (via tolist() pour contourner l'indisponibilité C-API de Numpy dans PyTorch)
    y_true = np.array(y_test_t.cpu().tolist())
    y_pred = np.array(preds.cpu().tolist())
    
    # 8. Évaluation des performances
    cm = confusion_matrix(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    acc = np.mean(y_true == y_pred)
    
    print("\n" + "="*50)
    print("[Partie 1] RÉSULTATS ÉVALUATION SUR LE JEU DE TEST :")
    print("="*50)
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print("Matrice de confusion :")
    print(cm)
    print("\nRapport complet :")
    print(classification_report(y_true, y_pred, target_names=["Malignant", "Benign"]))
    print("="*50 + "\n")
    
    # Sauvegarde des métriques pour le Dashboard Web
    dashboard_data = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'confusion_matrix': cm.tolist(),
        'best_strategy': best_strategy,
        'strategies_curves': {
            s: {
                'train_loss': results[s]['train_loss'],
                'val_loss': results[s]['val_loss'],
                'train_acc': results[s]['train_acc'],
                'val_acc': results[s]['val_acc']
            } for s in strategies
        }
    }
    with open(f"{DATA_OUTPUT_DIR}/part1_metrics.json", "w") as f:
        json.dump(dashboard_data, f, indent=4)
        
    print("[Partie 1] Métriques enregistrées sous data/part1_metrics.json pour le Dashboard.")

if __name__ == "__main__":
    run_part1()
