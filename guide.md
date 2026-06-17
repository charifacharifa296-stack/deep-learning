# Fiche de Synthèse Structurée : MLP et PyTorch

Cette fiche unifie les concepts fondamentaux de PyTorch pour la conception, l'initialisation, la sauvegarde et l'optimisation des Perceptrons Multicouches (MLP). Elle constitue un guide pédagogique rigoureux et illustré d'exemples pratiques de code.

---

## 1. Vue d'ensemble

En PyTorch, la brique fondamentale de modélisation est la classe `nn.Module`. Un module peut représenter une couche unique, un bloc de calcul réutilisable, ou un réseau de neurones complet. 

Il reçoit un ou plusieurs tenseurs en entrée, calcule une sortie via la méthode **`forward`**, et encapsule :
* Les **paramètres apprenables** (poids et biais).
* Les **sous-modules** (autres couches imbriquées).
* Du code Python standard permettant d'exécuter des opérations dynamiques.

### Objectifs d'apprentissage clés :
1. **Construire** un modèle avec `nn.Sequential` ou via une classe personnalisée héritant de `nn.Module`.
2. **Inspecter et gérer** les paramètres à l'aide de `.weight`, `.bias`, `.state_dict()` et `.named_parameters()`.
3. **Initialiser correctement** les poids et les biais pour stabiliser l'apprentissage et éviter l'explosion ou la disparition des gradients.
4. **Sauvegarder et recharger** des tenseurs ou des états de modèle avec `torch.save` et `torch.load`.
5. **Utiliser le GPU** en s'assurant de la cohérence de support d'exécution (*device*) entre modèle et données.

---

## 2. Définitions essentielles

### 2.1 Module
Un **Module** est un objet dérivé de la classe de base `nn.Module`. Il encapsule une transformation de l'entrée vers la sortie et s'intègre de manière transparente avec le graphe de calcul de rétropropagation (AutoGrad) pour le calcul automatique des gradients.

### 2.2 Paramètre
Un **Paramètre** (`nn.Parameter`) est une variable apprenable du modèle. PyTorch identifie automatiquement tous les objets `nn.Parameter` déclarés comme attributs d'un `nn.Module` et les inclut dans la liste des paramètres à optimiser. En pratique, il s'agit des poids ($W$) et des biais ($b$) des couches linéaires ou convolutives.

### 2.3 Gradient
Le **Gradient** mesure la sensibilité de la fonction de perte par rapport à un paramètre donné. C'est le vecteur des dérivées partielles $\frac{\partial \mathcal{L}}{\partial \theta}$. Il est calculé lors de l'appel à `loss.backward()` et stocké temporairement dans l'attribut `.grad` de chaque paramètre. L'optimiseur utilise ensuite ces gradients pour mettre à jour les poids.

### 2.4 state_dict
Le **`state_dict`** d'un modèle est un dictionnaire Python standard qui associe à chaque couche et nom de paramètre son tenseur de valeurs (poids ou biais). C'est le format recommandé et le plus robuste pour sauvegarder et charger les paramètres appris d'un modèle sans sauvegarder la structure de classe elle-même.

### 2.5 Device
Un **Device** désigne le support matériel et l'emplacement mémoire où les tenseurs d'un modèle ou de données sont alloués et où les calculs s'effectuent. Il peut s'agir du processeur central (`cpu`), d'une carte graphique NVIDIA (`cuda:0`), ou du coprocesseur Apple Silicon (`mps`).

---

## 3. Construction d'un MLP en PyTorch

### 3.1 Avec nn.Sequential
La classe `nn.Sequential` enchaîne les modules dans l'ordre de leur déclaration. L'appel à `Sequential(M1, M2, ...)(X)` applique successivement toutes les transformations définies sur l'entrée $X$. C'est une approche idéale pour les architectures linéaires simples.

```python
import torch
from torch import nn

# Définition d'un MLP avec initialisation tardive nn.LazyLinear
net = nn.Sequential(
    nn.LazyLinear(256), # Dimension d'entrée déduite au premier passage de X
    nn.ReLU(),
    nn.LazyLinear(10)
)

# Passage d'un lot d'entrée fictif (taille de lot = 2, dimension d'entrée = 20)
X = torch.rand(2, 20)
Y = net(X)
print(Y.shape)  # Sortie : torch.Size([2, 10])
```
*Note : `nn.LazyLinear` permet de ne pas spécifier explicitement la dimension d'entrée. PyTorch la déduit automatiquement lors de la première propagation avant.*

### 3.2 Avec une classe personnalisée
Pour plus de flexibilité (branchements, partage de couches, sauts de connexion, ou exécution conditionnelle), on définit une classe héritant de `nn.Module`. On y implémente la méthode `__init__` pour déclarer les couches, et la méthode `forward` pour spécifier le flux d'exécution.

```python
import torch
from torch import nn
from torch.nn import functional as F

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Déclaration des couches
        self.hidden = nn.LazyLinear(256)
        self.out = nn.LazyLinear(10)

    def forward(self, X):
        # Utilisation de la fonction d'activation de torch.nn.functional
        H = F.relu(self.hidden(X))
        return self.out(H)
```

---

## 4. Formules fondamentales

Le tableau ci-dessous regroupe les opérations mathématiques élémentaires qui se déroulent au sein d'un Perceptron Multicouche lors de la propagation avant :

| Concept | Formulation Mathématique / Explication |
| :--- | :--- |
| **Couche linéaire (dense)** | $y = XW^T + b$ <br>*(avec $W$ la matrice des poids et $b$ le vecteur de biais)* |
| **Couche cachée MLP** | $H = \text{ReLU}(XW_1^T + b_1)$ <br>*(introduction de la non-linéarité)* |
| **Sortie MLP** | $Y = HW_2^T + b_2$ <br>*(calcul des logits finaux)* |
| **Activation ReLU** | $\text{ReLU}(z) = \max(0, z)$ <br>*(seuil d'activation à zéro)* |
| **Modèle paramétré** | $f_{\theta}(x)$ <br>*(où $\theta = \{W_1, b_1, W_2, b_2, \dots\}$ représente les paramètres)* |

---

## 5. Gestion des paramètres

### 5.1 Accès à une couche et à ses paramètres
Dans un modèle défini avec `nn.Sequential`, on peut accéder à une couche spécifique via son index entier, comme dans une liste Python standard :

```python
print(net[2])              # Affiche la structure de la couche (e.g. nn.Linear)
print(net[2].state_dict()) # Affiche le dictionnaire de paramètres de cette couche
```

### 5.2 Paramètre, valeur numérique et gradient
On peut inspecter directement les tenseurs de poids et de biais, leurs valeurs numériques sous-jacentes, ainsi que les gradients accumulés :

```python
print(net[2].weight)      # Objet Parameter (contient le tenseur et requiert_grad=True)
print(net[2].weight.data) # Tenseur brut contenant les valeurs numériques des poids
print(net[2].weight.grad) # Tenseur de gradient (vaut None avant loss.backward())
```

### 5.3 Inspection globale
Pour inspecter la totalité des paramètres d'un modèle (pratique pour le débogage de dimensions et la vérification des gradients) :

```python
for name, param in net.named_parameters():
    print(f"Nom : {name:<15} | Forme : {str(list(param.shape)):<12} | Requiert Gradient : {param.requires_grad}")
```

### 5.4 Partage de paramètres
PyTorch permet de partager très simplement les poids et biais d'une même couche entre plusieurs étapes d'un réseau. Il suffit de réutiliser la même instance de couche à plusieurs endroits dans la définition du modèle :

```python
# Définition d'une couche partagée
shared = nn.LazyLinear(8)

net = nn.Sequential(
    nn.LazyLinear(8), nn.ReLU(),
    shared, nn.ReLU(),  # Utilisation 1
    shared, nn.ReLU(),  # Utilisation 2 (partage les mêmes poids et biais)
    nn.LazyLinear(1)
)
```
*Le partage de paramètres réduit le nombre de paramètres totaux à apprendre, économise de la mémoire et impose une contrainte de cohérence géométrique forte.*

---

## 6. Initialisation des paramètres

L'initialisation des poids est cruciale pour stabiliser les signaux dans le réseau et éviter les phénomènes de **disparition du gradient** (gradients proches de zéro) ou **d'explosion du gradient** (valeurs tendant vers l'infini).

### 6.1 Initialisation gaussienne (normale)
Initialise les poids selon une loi normale centrée en 0 avec un faible écart-type.

```python
def init_normal(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```
*Avantage : Garde les poids petits au départ pour éviter des activations trop grandes qui satureraient les fonctions d'activation.*

### 6.2 Initialisation constante
Initialise tous les poids avec une valeur identique prédéfinie.

```python
def init_constant(module):
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 1.0)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```
> [!WARNING]
> **Problème de symétrie** : Initialiser les poids avec une constante est une mauvaise pratique pour l'apprentissage. Tous les neurones cachés d'une même couche calculent exactement la même valeur et reçoivent les mêmes gradients, empêchant le réseau d'apprendre des caractéristiques différentes.

### 6.3 Initialisation de Xavier (Glorot)
Xavier cherche à maintenir la variance des activations constante d'une couche à l'autre en adaptant l'échelle des poids au nombre de connexions d'entrée ($n_{in}$) et de sortie ($n_{out}$).

```python
def init_xavier(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```
*Avantage : Stratégie standard extrêmement efficace pour les MLP et réseaux profonds utilisant des activations sigmoid ou tanh.*

### 6.4 Initialisation personnalisée
PyTorch permet d'implémenter des règles d'initialisation sur mesure pour insérer des contraintes métiers ou mathématiques spécifiques :

```python
def my_init(module):
    if isinstance(module, nn.Linear):
        # Initialisation uniforme entre -10 et 10
        nn.init.uniform_(module.weight, -10, 10)
        # Application d'un masque de parcimonie (on ne garde que les poids >= 5 en valeur absolue)
        module.weight.data *= (module.weight.data.abs() >= 5)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

---

## 7. Sauvegarde et rechargement

### 7.1 Sauvegarder un tenseur individuel
```python
x = torch.arange(4)
torch.save(x, 'x-file')
x2 = torch.load('x-file')
print(x2)  # Sortie : tensor([0, 1, 2, 3])
```

### 7.2 Sauvegarder plusieurs tenseurs ou listes
```python
x = torch.arange(4)
y = torch.zeros(4)
torch.save([x, y], 'x-files')
x2, y2 = torch.load('x-files')
```

### 7.3 Sauvegarder un modèle complet (Recommandé : state_dict)
La meilleure pratique consiste à ne sauvegarder que les paramètres appris (poids et biais) plutôt que l'objet modèle entier. Cela évite les erreurs de sérialisation et les dépendances rigides au code source.

```python
# Sauvegarde
torch.save(net.state_dict(), 'mlp.params')
```

### 7.4 Recharger un modèle
Pour restaurer un modèle, on doit d'abord instancier sa classe avec la structure exacte, puis charger les poids sauvegardés :

```python
# 1. Instancier le modèle d'abord
clone = MLP()

# 2. Charger les paramètres
clone.load_state_dict(torch.load('mlp.params'))

# 3. Mettre en mode évaluation (désactive le Dropout et la Batch Normalization)
clone.eval()
```

---

## 8. Utilisation du GPU ( MPS / CUDA )

Le processeur graphique (GPU) permet d'accélérer massivement les opérations matricielles en parallélisant les calculs. 

> [!IMPORTANT]
> **Règle absolue** : PyTorch n'effectue pas de transfert automatique. Toutes les données impliquées dans une même opération (le tenseur d'entrée ET les paramètres du modèle) doivent résider sur le **même device** sous peine de lever une erreur d'exécution.

### Fonctions utilitaires de sélection automatique du Device :
```python
import torch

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
    # Support Apple Silicon (MPS)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return cpu()
```

### Exemple minimal de calcul sur GPU :
```python
# Détection et assignation du device
device = try_gpu()
print(f"Support utilisé : {device}")

# 1. Allouer l'entrée directement sur le device cible
X = torch.randn(16, 10, device=device)

# 2. Définir le réseau et l'envoyer sur le device
net = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
).to(device)

# 3. Exécuter le calcul
Y = net(X)
print(f"Device de l'entrée : {X.device} | Device de la sortie : {Y.device}")
```

---

## 9. Exemples simples à retenir

* **Une couche unique** : `nn.LazyLinear(8)` transforme une entrée de taille arbitraire vers 8 dimensions en sortie.
* **Un MLP de démonstration** : La séquence `Linear -> ReLU -> Linear` est l'architecture minimale pour introduire des séparations non linéaires.
* **Condition d'existence du gradient** : Le gradient `.grad` n'est calculé qu'après une propagation avant, le calcul de la fonction de perte, et l'appel à `.backward()`.
* **Partage de poids** : Réutiliser une même variable de couche `shared` à plusieurs endroits synchronise automatiquement leurs poids lors de l'apprentissage.
* **Coherence matérielle** : Si un message d'erreur mentionne `RuntimeError: Expected all tensors to be on the same device...`, vérifiez que vous avez bien appliqué `.to(device)` sur le modèle ET sur vos tenseurs d'entrée.
