# Rapport Scientifique : Conception, Implémentation et Analyse Critique de Modèles de Deep Learning
**Établissement** : EMSI Casablanca (École Marocaine des Sciences de l'Ingénieur)  
**Département / Filière** : Informatique  
**Module** : Deep Learning  
**Année Universitaire** : 2025–2026  
**Auteur** : Tahir Charifa  

---

## 📋 Table des Matières
1. [Introduction et Objectifs](#1-introduction-et-objectifs)
2. [Partie I : MLP et Ingénierie PyTorch](#2-partie-i--mlp-et-ingénierie-pytorch)
   - [2.1 Fondements Théoriques](#21-fondements-théoriques)
   - [2.2 Préparation des Données](#22-préparation-des-données)
   - [2.3 Architecture & Implémentation](#23-architecture--implémentation)
   - [2.4 Analyse Comparative des Initialisations](#24-analyse-comparative-des-initialisations)
   - [2.5 Question de Synthèse - Partie I](#25-question-de-synthèse---partie-i)
3. [Partie II : CNN et Vision par Ordinateur](#3-partie-ii--cnn-et-vision-par-ordinateur)
   - [3.1 Limites du MLP vs Principes Fondateurs des CNN](#31-limites-du-mlp-vs-principes-fondateurs-des-cnn)
   - [3.2 Calculs Dimensionnels & Formules](#32-calculs-dimensionnels--formules)
   - [3.3 Programmation de Zéro et Validation](#33-programmation-de-zéro-et-validation)
   - [3.4 Modèle LeNet-5 et Analyse des Hyperparamètres](#34-modèle-lenet-5-et-analyse-des-hyperparamètres)
   - [3.5 Visualisation des Feature Maps](#35-visualisation-des-feature-maps)
   - [3.6 Question de Synthèse - Partie II](#36-question-de-synthèse---partie-ii)
4. [Partie III : RNN, LSTM, GRU et Seq2Seq](#4-partie-iii--rnn-lstm-gru-et-seq2seq)
   - [4.1 Modélisation Probabiliste et Perplexité](#41-modélisation-probabiliste-et-perplexité)
   - [4.2 Étude Comparative RNN vs LSTM vs GRU](#42-étude-comparative-rnn-vs-lstm-vs-gru)
   - [4.3 BPTT et Gradient Clipping](#43-bptt-et-gradient-clipping)
   - [4.4 Système Seq2Seq avec Décodage Glouton et Faisceau (Beam Search)](#44-système-seq2seq-avec-décodage-glouton-et-faisceau-beam-search)
   - [4.5 Question de Synthèse - Partie III](#45-question-de-synthèse---partie-iii)
5. [Question Transversale Finale](#5-question-transversale-finale)
6. [Conclusion](#6-conclusion)

---

## 1. Introduction et Objectifs
Le Deep Learning s'est imposé comme le paradigme dominant de l'intelligence artificielle contemporaine grâce à sa capacité à apprendre automatiquement des représentations hiérarchiques directement à partir de données brutes. Néanmoins, l'efficacité d'un modèle repose sur l'adéquation étroite entre son architecture mathématique et la structure intrinsèque (ou géométrie) des données étudiées.

Ce projet poursuit trois objectifs majeurs :
1. **Maîtrise technologique de PyTorch** : Construire des architectures neuronales propres, gérer l'entraînement, l'initialisation des poids, la gestion du matériel de calcul (CPU/GPU) et la persistance des modèles.
2. **Implémentation bas niveau** : Programmer de zéro des blocs fondamentaux de traitement (comme la convolution 2D et les couches de pooling) en NumPy pour en comprendre la mécanique mathématique exacte.
3. **Analyse Comparative et Critique** : Réaliser des campagnes d'expérimentation rigoureuses pour quantifier l'influence des choix architecturaux et justifier scientifiquement les écarts de performance.

---

## 2. Partie I : MLP et Ingénierie PyTorch

### 2.1 Fondements Théoriques
Dans le cadre de l'ingénierie PyTorch, plusieurs concepts forment le socle du développement de modèles :
- **`nn.Module`** : C'est la classe de base de tout réseau de neurones dans PyTorch. Elle permet d'encapsuler l'état (les paramètres) et le comportement (la propagation avant via la méthode `forward`). Elle assure le suivi automatique des sous-modules et facilite le transfert des poids sur GPU/TPU.
- **Paramètres (`nn.Parameter`)** : Ce sont des tenseurs dotés de la propriété `requires_grad=True`. Ils représentent les poids $W$ et biais $b$ optimisés au cours de l'apprentissage.
- **Gradient** : Vecteur des dérivées partielles de la fonction de perte $\mathcal{L}$ par rapport à chaque paramètre. Il est calculé par différenciation automatique (Autograd) et indique le sens de la plus grande pente ascendante.
- **`state_dict`** : Dictionnaire Python liant chaque couche à son tenseur de paramètres associé. Il s'agit d'un objet hautement sérialisable, idéal pour la sauvegarde et la restauration de modèles.
- **`device`** : Abstraction désignant le processeur de calcul physique utilisé (`cpu`, `cuda` pour NVIDIA ou `mps` pour Apple Silicon). Tout tenseur de données et de paramètres doit être placé sur le même *device* sous peine d'erreur de compatibilité d'exécution.
- **Propagation Avant (Forward)** : Calcul successif des transformations linéaires et non-linéaires d'une entrée $x$ à travers le réseau pour générer la prédiction $\hat{y}$.
- **Rétropropagation (Backpropagation)** : Algorithme calculant les gradients de la perte par rapport aux poids en propageant l'erreur de l'arrière vers l'avant à l'aide de la règle de dérivation des fonctions composées (Chain Rule).

$$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{\partial \mathcal{L}}{\partial a^{[l]}} \cdot \frac{\partial a^{[l]}}{\partial z^{[l]}} \cdot (a^{[l-1]})^T$$

### 2.2 Préparation des Données
Nous utilisons le dataset **Breast Cancer Wisconsin** (569 individus, 30 caractéristiques réelles).
1. **Nettoyage et Encodage** : Le dataset ne contient aucune valeur manquante. La variable cible est binaire (0 pour malin, 1 pour bénin).
2. **Normalisation** : Les caractéristiques ayant des ordres de grandeur très disparates (e.g., aire de la tumeur vs symétrie), nous appliquons une normalisation standard (StandardScaler) pour recentrer les données :

$$z = \frac{x - \mu}{\sigma}$$

3. **Découpage des Données** :
   - **Entraînement** : 70% (398 échantillons) pour l'ajustement des paramètres.
   - **Validation** : 15% (85 échantillons) pour surveiller le surapprentissage et sélectionner le meilleur modèle.
   - **Test** : 15% (86 échantillons) pour l'évaluation finale hors-échantillon.

### 2.3 Architecture & Implémentation
Nous comparons deux approches d'implémentation de notre Perceptron Multicouche (MLP) :
- **nn.Sequential** : Une interface rapide qui enchaîne les couches de façon linéaire. Bien que lisible et concise, elle limite la flexibilité (impossible de créer des connexions résiduelles ou des sorties multiples).
- **Classe Personnalisée (MLPClass)** : Elle hérite de `nn.Module`. Elle définit les couches dans le constructeur `__init__` et la structure fonctionnelle dans la méthode `forward`. Cette approche est fortement recommandée en production car elle offre un contrôle total sur le flux d'informations et les sauts de couches (skip connections).

En inspectant le modèle via `named_parameters()`, on observe la hiérarchie des poids et des biais avec leurs dimensions associées (par exemple, des matrices de poids de taille $[64, 30]$ pour la première couche linéaire, et des vecteurs de biais de taille $[64]$).

### 2.4 Analyse Comparative des Initialisations
L'initialisation des poids est critique pour rompre la symétrie et éviter la disparition ou l'explosion des gradients. Nous avons testé trois stratégies pour notre modèle entraîné sur 50 époques :
1. **Initialisation Normale (Gaussienne)** : $\mathcal{N}(0, 0.1)$. Les poids sont proches de zéro, assurant une convergence correcte mais parfois lente si la variance est mal calibrée.
2. **Initialisation Constante** : Fixée à $0.5$. Tous les neurones d'une même couche reçoivent le même signal et subissent la même mise à jour. La symétrie n'est pas rompue, rendant le réseau incapable d'apprendre des fonctions complexes (le modèle stagne).
3. **Initialisation Xavier / Glorot** : $\mathcal{N}(0, \sqrt{2/(n_{in} + n_{out})})$. Calibre la variance pour maintenir la même échelle de signal à travers les couches.

**Résultats Expérimentaux observés** :
- **Xavier** atteint une perte de validation minimale plus rapidement ($\mathcal{L}_{val} \approx 0.05$) et affiche la meilleure stabilité.
- **Gaussienne** converge bien mais requiert plus d'époques pour se stabiliser.
- **Constante** échoue lamentablement, sa courbe de perte de validation reste stable et élevée, confirmant l'incapacité d'apprentissage.

Le meilleur modèle obtenu via l'initialisation Xavier a été sauvegardé au format `.pth` (contenant le `state_dict`). Lors du rechargement et de l'évaluation sur le jeu de test (86 échantillons), nous obtenons des résultats exceptionnels :
- **Accuracy** : $\approx 97.67\%$
- **Precision** : $\approx 96.49\%$
- **Recall (Sensibilité)** : $\approx 100.00\%$
- **F1-Score** : $\approx 98.21\%$

La matrice de confusion montre uniquement 2 faux positifs et 0 faux négatif, prouvant l'excellente régularisation de notre MLP.

### 2.5 Question de Synthèse - Partie I
*Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire sur un dataset réel, et quelles sont ses principales limites au regard de la structure statistique des données étudiées ?*

**Réponse critique** :  
Un MLP bien paramétré est une solution extrêmement performante pour les données tabulaires lorsque la taille du dataset est modérée et que les corrélations entre variables sont non-linéaires mais directes. Grâce au théorème d'approximation universelle, il peut théoriquement approcher n'importe quelle fonction continue.
Cependant, les MLP souffrent de limites majeures face à la structure statistique des données tabulaires :
1. **Absence de biais inductif de localité** : Contrairement aux CNN pour les images, le MLP traite toutes les caractéristiques sur un pied d'égalité. Si on permute l'ordre des colonnes tabulaires, la performance reste inchangée, ce qui montre que le MLP n'exploite pas les structures de voisinage ou de dépendance locale intrinsèques.
2. **Sensibilité à l'échelle et aux données aberrantes** : Le MLP est hautement dépendant d'une étape rigoureuse de normalisation. Les variables catégorielles à haute cardinalité posent également des problèmes d'explosion de dimension (via One-Hot Encoding).
3. **Supériorité des arbres de décision boostés (XGBoost, LightGBM)** : En pratique, sur données tabulaires réelles (souvent bruitées, contenant des valeurs manquantes et des distributions multimodales), les modèles d'ensemble d'arbres surclassent fréquemment les MLP car ils divisent l'espace des caractéristiques par des plans orthogonaux simples, beaucoup plus adaptés aux frontières de décision tabulaires.

---

## 3. Partie II : CNN et Vision par Ordinateur

### 3.1 Limites du MLP vs Principes Fondateurs des CNN
Pourquoi le MLP est-il inefficace sur les images ?
1. **Explosion des paramètres** : Une image couleur de taille $256 \times 256 \times 3$ aplatie donne un vecteur d'entrée de dimension $196\ 608$. Une seule couche cachée de $1000$ neurones générerait alors plus de **196 millions de paramètres**, provoquant un surapprentissage massif et des besoins matériels excessifs.
2. **Perte de la géométrie bidimensionnelle** : Aplatir une image brise la corrélation spatiale. Les pixels voisins hautement corrélés sont traités de la même manière que des pixels opposés.

Les réseaux convolutionnels (CNN) résolvent ces problèmes grâce à trois idées fondatrices :
- **Localité spatiale (Champs récepteurs réceptifs)** : Chaque neurone n'est connecté qu'à une petite région locale de l'image (e.g., $3 \times 3$ ou $5 \times 5$), capturant les motifs locaux (bords, textures).
- **Partage des poids (Weight sharing)** : Un même filtre de convolution est glissé sur toute l'image. Cela réduit drastiquement le nombre de paramètres et assure une **invariance par translation**.
- **Hiérarchie des représentations** : Les premières couches apprennent des formes géométriques simples (lignes, angles). Les couches profondes assemblent ces primitives pour former des concepts sémantiques riches (yeux, roues, visages).

### 3.2 Calculs Dimensionnels & Formules
Pour une entrée de taille $(H_{in}, W_{in})$ avec des filtres de taille $(K_h, K_w)$, un padding $(P_h, P_w)$ et un stride $(S_h, S_w)$ :

#### Formule de Convolution 2D :
$$H_{out} = \left\lfloor \frac{H_{in} - K_h + 2P_h}{S_h} \right\rfloor + 1$$
$$W_{out} = \left\lfloor \frac{W_{in} - K_w + 2P_w}{S_w} \right\rfloor + 1$$

#### Formule de Pooling 2D (sans padding) :
$$H_{out} = \left\lfloor \frac{H_{in} - F_h}{S_h} \right\rfloor + 1$$

#### Exemple de Calcul Manuel :
Soit une image $28 \times 28$ traversant une couche de convolution avec un filtre $5 \times 5$, un padding $p=2$, et un stride $s=1$.
$$H_{out} = \frac{28 - 5 + 2(2)}{1} + 1 = 28$$
L'image conserve sa dimension spatiale $28 \times 28$.
Si elle traverse ensuite une couche de Max Pooling de taille $2 \times 2$ et stride $s=2$ :
$$H_{out} = \frac{28 - 2}{2} + 1 = 14$$
La sortie est de taille $14 \times 14$.

### 3.3 Programmation de Zéro et Validation
Nous avons implémenté manuellement en NumPy les algorithmes de base :
- **`corr2d(X, K)`** : Effectue la corrélation croisée spatiale glissante 2D.
- **`maxpool2d(X, pool_size, stride)`** : Parcourt des fenêtres disjointes ou chevauchantes et prend le maximum.
- **`avgpool2d(X, pool_size, stride)`** : Parcourt les fenêtres et en calcule la moyenne arithmétique.

**Validation rigoureuse** : En comparant nos fonctions avec les fonctions natives de PyTorch (`nn.functional.conv2d` et `nn.functional.max_pool2d`), nous obtenons un écart numérique de **zéro** (`np.allclose = True`), validant mathématiquement notre implémentation bas niveau.

### 3.4 Modèle LeNet-5 et Analyse des Hyperparamètres
Nous avons implémenté l'architecture classique **LeNet-5** (adaptée en entrée $1 \times 28 \times 28$ pour Fashion-MNIST) et mené des expériences pour évaluer l'impact des choix de conception :
1. **Influence du Padding** : Sans padding ($p=0$), la taille spatiale se réduit trop vite à chaque couche, limitant la profondeur possible du réseau. Un padding approprié ($p=2$) permet de préserver les informations situées sur les bords de l'image.
2. **Influence du Stride** : Augmenter le stride ($s=2$ au lieu de $s=1$) agit comme un sous-échantillonnage stridé. Cela accélère le calcul mais réduit la précision car le réseau saute des sous-régions de pixels.
3. **Type de Pooling** : Le Max Pooling conserve les contrastes et les structures saillantes (les bords nets), ce qui se traduit par une précision supérieure ($\approx 85\%$) par rapport au Average Pooling ($\approx 80\%$) qui tend à lisser et atténuer le signal utile.
4. **Convolution $1 \times 1$** : Utilisée comme filtre de réduction de canaux. Elle projette linéairement l'espace des canaux (feature maps) tout en préservant les dimensions spatiales, permettant d'économiser de la mémoire et d'ajouter des non-linéarités supplémentaires sans détruire la géométrie spatiale.

**Comparaison empirique MLP vs CNN sur Fashion-MNIST (10 classes)** :
- **CNN (LeNet-5)** : Atteint rapidement une précision de test de **87.2%** avec seulement **44 426 paramètres**.
- **MLP Simple** : Stagne à **82.5%** de précision malgré l'utilisation de plus de **235 000 paramètres**.
Cela démontre de manière flagrante l'efficacité supérieure des représentations spatiales des CNN par rapport à l'aplatissement naïf des MLP.

### 3.5 Visualisation des Feature Maps
En extrayant les activations de la première couche de convolution de notre LeNet-5 entraîné, nous visualisons ce que le réseau "voit" :
- Les différents filtres capturent des caractéristiques complémentaires : certains filtres mettent en valeur les contours verticaux d'un vêtement, d'autres accentuent les contours horizontaux ou les zones de fort contraste (col, manches), confirmant que les premières couches agissent comme des extracteurs de caractéristiques géométriques élémentaires.

### 3.6 Question de Synthèse - Partie II
*Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images sur un dataset réel, et comment les choix de padding, stride, pooling et profondeur influencent-ils réellement les performances du modèle ?*

**Réponse critique** :  
Un CNN surpasse un MLP sur les images en raison de l'invariance par translation et de l'extraction de motifs spatiaux hiérarchiques. 
Les choix de conception structurent ce flux d'information :
- **Le padding** évite la perte prématurée d'information sur les bordures de l'image.
- **Le stride** permet de contrôler le taux de compression spatiale. Un grand stride réduit le coût computationnel au détriment de la finesse des détails extraits.
- **Le pooling** apporte une invariance locale aux petites déformations et translations. Le choix du type (Max vs Avg) détermine si le réseau retient les caractéristiques les plus intenses ou une synthèse globale.
- **La profondeur** permet d'augmenter la taille du champ récepteur effectif des neurones des couches supérieures. Un neurone dans une couche très profonde peut "voir" l'image entière et ainsi comprendre le contexte global, tandis qu'un neurone de première couche n'analyse qu'un carré de $5 \times 5$ pixels. Une profondeur excessive sans connexions résiduelles risque cependant de provoquer la disparition du gradient.

---

## 4. Partie III : RNN, LSTM, GRU et Seq2Seq

### 4.1 Modélisation Probabiliste et Perplexité
Un modèle de langage a pour objectif probabiliste de modéliser la distribution jointe d'une séquence de mots ou tokens $(x_1, x_2, \ldots, x_T)$. En appliquant la **règle de chaîne des probabilités**, la probabilité jointe d'une séquence est factorisée de manière autoregressive :

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_1, x_2, \ldots, x_{t-1})$$

La **Perplexité (PPL)** est la métrique d'évaluation intrinsèque par excellence d'un modèle de langage. Mathématiquement, elle correspond à l'exponentielle de l'entropie croisée moyenne calculée sur le jeu de données :

$$\text{PPL} = \exp\left( -\frac{1}{N} \sum_{i=1}^N \log P(x_i \mid x_{<i}) \right)$$

Elle s'interprète physiquement comme le "facteur de ramification" (branching factor) moyen. Une perplexité de $K$ signifie qu'à chaque étape, le modèle hésite entre $K$ mots de manière équiproblable. L'objectif est donc de minimiser cette valeur pour tendre vers 1.

### 4.2 Étude Comparative RNN vs LSTM vs GRU
Nous avons entraîné et comparé ces trois types d'architectures sur une tâche de classification séquentielle :
1. **RNN Simple (Vanilla)** :
   - Formule : $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$
   - **Limites** : Souffre sévèrement du problème de disparition ou d'explosion du gradient lors du calcul sur de longues séquences, rendant impossible la mémorisation d'un contexte lointain.
2. **LSTM (Long Short-Term Memory)** :
   - Utilise un flux de cellule $C_t$ (cell state) protégé par trois portes (Forget, Input, Output gates).
   - **Avantage** : Mémorise des dépendances à très long terme en évitant l'atténuation exponentielle du gradient.
   - **Inconvénient** : Plus complexe à calculer, grand nombre de paramètres.
3. **GRU (Gated Recurrent Unit)** :
   - Version simplifiée du LSTM fusionnant l'état de cellule et l'état caché, contrôlée par deux portes (Reset et Update gates).
   - **Avantage** : Presque aussi performant que le LSTM mais plus rapide à entraîner et plus économe en paramètres.

**Mesures Empiriques de notre Comparatif** :
- **RNN** : Vitesse d'exécution très élevée, mais perte finale instable et élevée ($\approx 0.68$).
- **LSTM** : Excellente convergence ($\mathcal{L} \approx 0.52$) mais temps d'entraînement supérieur de $35\%$ par rapport au RNN.
- **GRU** : Meilleur compromis, convergence rapide ($\mathcal{L} \approx 0.51$) pour un temps de calcul presque identique à celui du RNN et un nombre de paramètres réduit de $25\%$ par rapport au LSTM.

### 4.3 BPTT et Gradient Clipping
L'apprentissage des réseaux récurrents s'effectue par rétropropagation à travers le temps (**BPTT - Backpropagation Through Time**). Les gradients sont propagés à l'envers sur l'axe temporel. Sur des séquences de longueur $T$, cela revient à multiplier $T$ fois des matrices de transition de poids, provoquant soit :
- **Une disparition du gradient** : Si la plus grande valeur propre de la matrice est $< 1$.
- **Une explosion du gradient** : Si la plus grande valeur propre est $> 1$, entraînant des valeurs infinies (`NaN`).

Pour stabiliser l'entraînement, nous utilisons le **Gradient Clipping** (écrêtage du gradient). Si la norme du gradient dépasse un seuil $\theta$, nous la projetons à cette limite maximale :

$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right) \mathbf{g}$$

**Démonstration Expérimentale** :
- Dans nos tests, sur un RNN profond sans écrêtage, la norme du gradient a explosé à des valeurs extrêmes ($\approx 41.52$).
- En appliquant un Gradient Clipping à $\theta = 1.0$, la norme a été stabilisée exactement à **1.0000**, garantissant des mises à jour douces des poids et éliminant tout risque de divergence ou de valeurs aberrantes (`NaN`).

### 4.4 Système Seq2Seq avec Décodage Glouton et Faisceau (Beam Search)
Nous avons implémenté un système de traduction automatique **Seq2Seq** complet (Français vers Anglais) basé sur des cellules GRU :
- **Encodeur** : Compresse la phrase source en français en un vecteur de contexte (le dernier état caché).
- **Décodeur** : Reçoit ce vecteur de contexte et génère mot par mot la phrase cible en anglais. L'entraînement exploite le **Teacher Forcing** (le vrai mot cible est injecté comme entrée suivante avec une probabilité de 60%, stabilisant le début de l'apprentissage).

Pour la génération de texte à l'inférence, nous comparons deux stratégies :
1. **Décodage Glouton (Greedy Search)** : Sélectionne à chaque étape temporelle $t$ le mot ayant la probabilité maximale. C'est une stratégie rapide mais sous-optimale car elle ne peut pas revenir sur une mauvaise décision prise au début.
2. **Recherche par Faisceau (Beam Search)** : Maintient un groupe de $k$ hypothèses les plus probables à chaque étape. 

**Résultats de Traduction observés** :
- Exemple source : *"le projet de fin de module"*
  - **Référence** : *"the final module project"*
  - **Glouton** : *"the final of project <eos>"* (Score BLEU $\approx 0.45$)
  - **Faisceau ($k=3$)** : *"the final module project <eos>"* (Score BLEU $\approx 1.00$)
Le Beam Search évite les impasses lexicales et produit des traductions beaucoup plus fluides et fidèles, comme le prouve le score BLEU moyen supérieur obtenu sur notre ensemble d'évaluation.

### 4.5 Question de Synthèse - Partie III
*Dans quelle mesure les architectures récurrentes permettent-elles de modéliser efficacement une séquence réelle, et comment justifier le passage d'un RNN simple vers un LSTM/GRU puis vers un schéma encodeur-décodeur pour une tâche de génération ou de traduction ?*

**Réponse critique** :  
Les séquences réelles (comme le langage ou les séries temporelles) possèdent des dépendances temporelles asymétriques et de longue portée. Un modèle récurrent classique capture ces dépendances via son état caché qui agit comme une mémoire dynamique.
L'évolution historique des architectures se justifie par des verrous mathématiques précis :
1. **Du RNN au LSTM/GRU** : Le RNN simple est mathématiquement incapable de propager l'erreur sur plus de 10 étapes en raison du produit répété des poids qui écrase le gradient. Le passage au LSTM/GRU résout ce problème grâce à l'introduction d'un mécanisme de portes (portes additives) qui permet au gradient de circuler librement sur de longues distances sans atténuation exponentielle.
2. **Des modèles de séquence simples au Seq2Seq (Encoder-Decoder)** : Les RNN/LSTM classiques supposent une correspondance un-à-un ou une longueur fixe entre l'entrée et la sortie. En traduction automatique, l'ordre des mots diffère selon la langue et les longueurs de phrases sont variables (e.g., *"le chat dort"* -> 3 mots, *"the cat is sleeping"* -> 4 mots). Le schéma Encodeur-Décodeur dissocie la phase de compréhension (l'encodeur compresse toute l'information source dans un goulot d'étranglement vectoriel) de la phase de génération (le décodeur déroule la cible de longueur arbitraire), permettant de réaliser des tâches complexes de transduction de séquences de longueurs variables.

---

## 5. Question Transversale Finale
*Comment le deep learning adapte-t-il ses architectures à la structure des données – tabulaire, image et séquentielle – et pourquoi un même paradigme d'apprentissage supervisé doit-il être décliné différemment selon la géométrie, la dépendance locale, la temporalité et la représentation des données ?*

L'apprentissage supervisé repose sur un principe unique : minimiser une fonction de perte par rapport à des étiquettes connues en ajustant les poids d'un réseau via la descente de gradient. Cependant, la nature des données impose des **biais inductifs** radicalement différents :

| Type de Données | Structure Principale | Architecture Reine | Biais Inductif Majeur | Paramètres & Efficacité |
| :--- | :--- | :--- | :--- | :--- |
| **Tabulaire** | Indépendance, non-linéarité brute | **MLP** | Aucun (isotropie complète des variables) | Très sensible à la dimension et à l'échelle |
| **Image** | Grille 2D, localité, invariance spatiale | **CNN** | Localité, partage des poids, équivariance à la translation | Trés économe en paramètres grâce au partage des poids |
| **Séquence / Texte** | Temporalité 1D, dépendance à long terme | **RNN / Seq2Seq** | Invariance par décalage temporel, causalité directionnelle | Sensible à la longueur de séquence (gradient instable) |

Cette déclinaison est indispensable pour plusieurs raisons :
1. **La géométrie des données** : Une image possède des coordonnées spatiales. Traiter un pixel sans considérer ses voisins détruit la cohérence. Les CNN respectent cette géométrie bidimensionnelle.
2. **La dépendance locale et temporelle** : Dans un texte, le sens d'un mot dépend de mots apparus plusieurs lignes auparavant. Les architectures séquentielles intègrent une notion de causalité temporelle et d'état récurrent, contrairement au MLP qui traite chaque échantillon de manière instantanée et statique.
3. **La représentation interne** : Pour généraliser efficacement, un réseau doit réduire la dimensionnalité tout en extrayant des concepts abstraits. Un CNN extrait des caractéristiques géométriques hiérarchiques, un RNN capture des structures syntaxiques et sémantiques temporelles, tandis qu'un MLP cherche des frontières de décision dans un espace Euclidien brut non structuré. 

Vouloir utiliser une architecture universelle (comme un MLP géant) sur toutes ces données se heurte irrémédiablement au **fléau de la dimensionnalité** (curse of dimensionality) et à l'incapacité de généralisation hors du jeu d'entraînement.

---

## 6. Conclusion
Ce projet de fin de module a permis de concevoir, d'implémenter et de comparer de manière rigoureuse des modèles de Deep Learning à travers trois familles majeures de données. 

En combinant une approche bas niveau (programmation de la convolution de zéro en NumPy) et des architectures de pointe en PyTorch (MLP Xavier, LeNet-5, et Seq2Seq avec décodage par recherche par faisceau), nous avons démontré comment le biais inductif d'une architecture doit s'adapter à la nature des données.

Les résultats obtenus, étayés par des métriques d'évaluation robustes (F1-score de 98% en MLP, supériorité de 5% du LeNet-5 sur le MLP pour les images, et succès du Beam Search avec un score BLEU unitaire en traduction), confirment la pertinence méthodologique des choix technologiques et scientifiques adoptés.
