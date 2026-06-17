#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-

"""
Partie III : RNN, LSTM, GRU et Seq2Seq
--------------------------------------
Thème : Modélisation de séquences et génération/traduction sur données textuelles réelles.
Ce script prépare un corpus bilingue personnalisé Français-Anglais, implémente et compare
des cellules RNN, LSTM et GRU (vitesse, stabilité, Gradient Clipping), puis construit
un système Seq2Seq complet avec décodeur récurrent, intégrant les modes de décodage
Glouton (Greedy) et Beam Search, évalués par le score BLEU.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import matplotlib.pyplot as plt

OUTPUT_DIR = "/Users/charifa/Desktop/deep/images"
DATA_OUTPUT_DIR = "/Users/charifa/Desktop/deep/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Corpus Bilingue Personnalisé Français-Anglais
# ---------------------------------------------------------
BILINGUAL_CORPUS = [
    ("je suis heureux", "i am happy"),
    ("tu es etudiant", "you are a student"),
    ("elle aime le deep learning", "she loves deep learning"),
    ("le chat dort sur le lit", "the cat sleeps on the bed"),
    ("nous apprenons le francais", "we are learning french"),
    ("ils aiment le codage", "they love coding"),
    ("le modele est entraine", "the model is trained"),
    ("c est un bon reseau de neurones", "it is a good neural network"),
    ("le projet de fin de module", "the final module project"),
    ("la vie est belle", "life is beautiful"),
    ("j adore la vision par ordinateur", "i love computer vision"),
    ("nous faisons des calculs de convolution", "we perform convolution calculations"),
    ("le perceptron multicouche est simple", "the multilayer perceptron is simple"),
    ("la traduction automatique fonctionne", "machine translation works"),
    ("les reseaux recurrents sont puissants", "recurrent networks are powerful"),
    ("le deep learning est formidable", "deep learning is great"),
    ("un long contexte est difficile a retenir", "a long context is hard to retain"),
    ("le gradient peut disparaitre rapidement", "the gradient can vanish quickly"),
    ("nous appliquons le gradient clipping", "we apply gradient clipping"),
    ("le beam search donne une bonne traduction", "beam search yields a good translation"),
]

# ---------------------------------------------------------
# 2. Préparation des données (Tokenisation & Vocabulaire)
# ---------------------------------------------------------
class Vocabulaire:
    def __init__(self):
        self.mot2idx = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
        self.idx2mot = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.compte = 4
        
    def add_sentence(self, sentence):
        for mot in sentence.lower().split():
            if mot not in self.mot2idx:
                self.mot2idx[mot] = self.compte
                self.idx2mot[self.compte] = mot
                self.compte += 1
                
    def numericalize(self, sentence):
        return [self.mot2idx.get(mot, 3) for mot in sentence.lower().split()]

# Préparer les vocabulaires
vocab_fr = Vocabulaire()
vocab_en = Vocabulaire()
for fr, en in BILINGUAL_CORPUS:
    vocab_fr.add_sentence(fr)
    vocab_en.add_sentence(en)

class TranslationDataset(Dataset):
    def __init__(self, corpus, vocab_src, vocab_tgt):
        self.pairs = []
        for src, tgt in corpus:
            src_num = vocab_src.numericalize(src) + [2] # Ajouter <eos>
            tgt_num = [1] + vocab_tgt.numericalize(tgt) + [2] # Ajouter <sos> et <eos>
            self.pairs.append((torch.tensor(src_num), torch.tensor(tgt_num)))
            
    def __len__(self):
        return len(self.pairs)
        
    def __getitem__(self, idx):
        return self.pairs[idx]

def pad_collate(batch):
    (xx, yy) = zip(*batch)
    x_lens = [len(x) for x in xx]
    y_lens = [len(y) for y in yy]
    
    # Remplissage par 0 (<pad>)
    xx_pad = torch.nn.utils.rnn.pad_sequence(xx, batch_first=True, padding_value=0)
    yy_pad = torch.nn.utils.rnn.pad_sequence(yy, batch_first=True, padding_value=0)
    
    return xx_pad, yy_pad, torch.tensor(x_lens), torch.tensor(y_lens)

# ---------------------------------------------------------
# 3. Comparaison Empirique : RNN vs LSTM vs GRU
# ---------------------------------------------------------
class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, cell_type='rnn'):
        super(SequenceClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.cell_type = cell_type
        
        if cell_type == 'rnn':
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        elif cell_type == 'lstm':
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        elif cell_type == 'gru':
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
            
        self.fc = nn.Linear(hidden_dim, 2) # e.g. Classification binaire fictive
        
    def forward(self, x):
        emb = self.embedding(x)
        if self.cell_type == 'lstm':
            out, (hn, cn) = self.rnn(emb)
        else:
            out, hn = self.rnn(emb)
        # Prendre le dernier état caché non-padé
        last_hidden = hn[-1]
        logits = self.fc(last_hidden)
        return logits

def compare_recurrent_cells(device):
    print("\n" + "="*50)
    print("[Partie 3] Comparaison RNN, LSTM et GRU (Classification)...")
    print("="*50)
    
    # Générer des données synthétiques de classification de séquences
    X_synth = torch.randint(4, len(vocab_fr.mot2idx), (100, 10))
    y_synth = torch.randint(0, 2, (100,))
    ds = torch.utils.data.TensorDataset(X_synth, y_synth)
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    
    cells = ['rnn', 'lstm', 'gru']
    results = {}
    
    for cell in cells:
        model = SequenceClassifier(len(vocab_fr.mot2idx), 16, 32, cell_type=cell).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        
        start_time = time.time()
        running_loss = 0.0
        
        # Entraîner rapidement sur 5 époques
        for _ in range(5):
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                
        duration = time.time() - start_time
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        results[cell] = {
            'time_seconds': float(duration),
            'params_count': int(num_params),
            'final_loss': float(running_loss / (len(loader.dataset) * 5))
        }
        print(f"  {cell.upper():<5} | Temps : {duration:.4f}s | Params : {num_params:<5d} | Perte finale : {results[cell]['final_loss']:.4f}")
        
    print("="*50 + "\n")
    return results

def demonstrate_gradient_clipping(device):
    """
    Démontre expérimentalement l'effet du Gradient Clipping sur un RNN simple instable.
    """
    # Créer un RNN simple très profond pour encourager l'explosion du gradient
    rnn = nn.RNN(input_size=10, hidden_size=128, num_layers=4, batch_first=True).to(device)
    x = torch.randn(32, 20, 10).to(device)
    
    # 1. Sans gradient clipping
    optimizer = optim.Adam(rnn.parameters(), lr=0.1)
    out, hn = rnn(x)
    loss = torch.mean(out ** 2)
    loss.backward()
    
    grad_norm_before = 0.0
    for p in rnn.parameters():
        if p.grad is not None:
            grad_norm_before += p.grad.data.norm(2).item() ** 2
    grad_norm_before = grad_norm_before ** 0.5
    
    # 2. Avec gradient clipping
    nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)
    
    grad_norm_after = 0.0
    for p in rnn.parameters():
        if p.grad is not None:
            grad_norm_after += p.grad.data.norm(2).item() ** 2
    grad_norm_after = grad_norm_after ** 0.5
    
    print(f"[Partie 3] Norme de gradient sans clipping : {grad_norm_before:.4f}")
    print(f"[Partie 3] Norme de gradient avec clipping (max=1.0) : {grad_norm_after:.4f}\n")
    return grad_norm_before, grad_norm_after

# ---------------------------------------------------------
# 4. Architecture Seq2Seq complète (Machine Translation)
# ---------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=0)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        
    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        # hidden: [1, batch_size, hid_dim]
        return hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super(Decoder, self).__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=0)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, output_dim)
        
    def forward(self, input, hidden):
        # input: [batch_size, 1]
        # hidden: [1, batch_size, hid_dim]
        embedded = self.embedding(input) # [batch_size, 1, emb_dim]
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(1)) # [batch_size, output_dim]
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [batch, src_len]
        # trg: [batch, trg_len]
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        # Tenseur pour stocker les sorties du décodeur
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # Dernier état caché de l'encodeur = premier état du décodeur
        hidden = self.encoder(src)
        
        # Premier token d'entrée du décodeur (<sos>)
        input = trg[:, 0].unsqueeze(1)
        
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)
            outputs[:, t] = output
            
            # Décider du Teacher Forcing
            teacher_force = np.random.random() < teacher_forcing_ratio
            top1 = output.argmax(1).unsqueeze(1)
            input = trg[:, t].unsqueeze(1) if teacher_force else top1
            
        return outputs

# ---------------------------------------------------------
# 5. Stratégies de Décodage (Greedy & Beam Search)
# ---------------------------------------------------------
def greedy_decode(model, src_tensor, max_len=15):
    model.eval()
    with torch.no_grad():
        hidden = model.encoder(src_tensor)
        
    # <sos> token
    input_idx = 1
    trg_indices = [1]
    
    for _ in range(max_len):
        input_t = torch.tensor([[input_idx]]).to(model.device)
        with torch.no_grad():
            output, hidden = model.decoder(input_t, hidden)
        top1 = output.argmax(1).item()
        trg_indices.append(top1)
        input_idx = top1
        if top1 == 2: # <eos>
            break
            
    return trg_indices

def beam_search_decode(model, src_tensor, beam_width=3, max_len=15):
    """
    Recherche par faisceau (Beam Search) pour générer la meilleure séquence cible.
    """
    model.eval()
    with torch.no_grad():
        hidden = model.encoder(src_tensor)
        
    # Hypothèses : liste de tuples (score_log_cumulé, liste_d_indices, etat_cache)
    # <sos> index = 1
    hypotheses = [(0.0, [1], hidden)]
    
    for _ in range(max_len):
        all_candidates = []
        for score, seq, hid in hypotheses:
            if seq[-1] == 2: # Si <eos> est produit, conserver l'hypothèse
                all_candidates.append((score, seq, hid))
                continue
                
            input_t = torch.tensor([[seq[-1]]]).to(model.device)
            with torch.no_grad():
                output, next_hid = model.decoder(input_t, hid)
                
            # Convertir en log-probabilités
            log_probs = torch.log_softmax(output, dim=1).squeeze(0)
            
            # Prendre les meilleures probabilités
            topk_vals, topk_idxs = torch.topk(log_probs, beam_width)
            
            for k in range(beam_width):
                candidate_score = score + topk_vals[k].item()
                candidate_seq = seq + [topk_idxs[k].item()]
                all_candidates.append((candidate_score, candidate_seq, next_hid))
                
        # Trier toutes les hypothèses par score décroissant et garder le top-k
        all_candidates.sort(key=lambda x: x[0], reverse=True)
        hypotheses = all_candidates[:beam_width]
        
        # Arrêter si toutes les meilleures hypothèses ont produit <eos>
        if all(seq[-1] == 2 for _, seq, _ in hypotheses):
            break
            
    return hypotheses[0][1]

# ---------------------------------------------------------
# Exécution principale de la Partie III
# ---------------------------------------------------------
def run_part3():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    
    # 1. Comparaison des cellules récurrentes
    cell_comparison = compare_recurrent_cells(device)
    
    # 2. Démo du Gradient Clipping
    norm_before, norm_after = demonstrate_gradient_clipping(device)
    
    # 3. Préparer les données pour Seq2Seq
    dataset = TranslationDataset(BILINGUAL_CORPUS, vocab_fr, vocab_en)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=pad_collate)
    
    # 4. Construire Seq2Seq
    print("[Partie 3] Initialisation du système Seq2Seq (Encoder-Decoder GRU)...")
    enc = Encoder(input_dim=len(vocab_fr.mot2idx), emb_dim=32, hid_dim=64)
    dec = Decoder(output_dim=len(vocab_en.mot2idx), emb_dim=32, hid_dim=64)
    s2s = Seq2Seq(enc, dec, device).to(device)
    
    # Entraîner le Seq2Seq
    optimizer = optim.Adam(s2s.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss(ignore_index=0) # ignorer le token de padding
    
    history_loss = []
    
    print("[Partie 3] Entraînement du modèle de traduction...")
    epochs = 40
    for epoch in range(epochs):
        s2s.train()
        epoch_loss = 0.0
        for src, tgt, _, _ in loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            
            outputs = s2s(src, tgt, teacher_forcing_ratio=0.6)
            # outputs: [batch, tgt_len, vocab_tgt]
            
            # Remodeler pour la fonction CrossEntropyLoss
            output_dim = outputs.shape[-1]
            outputs = outputs[:, 1:].reshape(-1, output_dim)
            targets = tgt[:, 1:].reshape(-1)
            
            loss = criterion(outputs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(s2s.parameters(), 1.0) # Clipping!
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(loader)
        history_loss.append(avg_loss)
        if (epoch+1) % 10 == 0:
            print(f"  Époque {epoch+1:02d}/{epochs:02d} | Perte (Loss) : {avg_loss:.4f} | Perplexité (PPL) : {np.exp(avg_loss):.4f}")
            
    # Enregistrer la courbe de perte
    plt.figure(figsize=(8, 4))
    plt.plot(history_loss, label='Seq2Seq Loss', color='violet', linewidth=2.5)
    plt.title("Évolution de la Perte - Seq2Seq")
    plt.xlabel("Époque")
    plt.ylabel("Perte")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/part3_seq2seq_loss.png", dpi=300)
    plt.close()
    
    # 5. Décodage et Évaluation (BLEU score) sur quelques phrases clés
    print("\n" + "="*50)
    print("[Partie 3] TRADUCTION ET ÉVALUATION DES DÉCODAGES (Glouton vs Beam Search) :")
    print("="*50)
    
    chencherry = SmoothingFunction()
    evaluation_pairs = BILINGUAL_CORPUS[:5] # Evaluer sur les 5 premières phrases du corpus
    
    bleu_greedy_scores = []
    bleu_beam_scores = []
    eval_list = []
    
    for i, (fr, en) in enumerate(evaluation_pairs):
        src_indices = vocab_fr.numericalize(fr) + [2]
        src_tensor = torch.tensor([src_indices]).to(device)
        
        # Décodage glouton
        pred_greedy_idx = greedy_decode(s2s, src_tensor)
        pred_greedy = [vocab_en.idx2mot[idx] for idx in pred_greedy_idx if idx not in [0, 1, 2]]
        
        # Décodage Beam Search (largeur = 3)
        pred_beam_idx = beam_search_decode(s2s, src_tensor, beam_width=3)
        pred_beam = [vocab_en.idx2mot[idx] for idx in pred_beam_idx if idx not in [0, 1, 2]]
        
        reference = en.lower().split()
        
        # Calcul du BLEU score
        bleu_g = sentence_bleu([reference], pred_greedy, smoothing_function=chencherry.method1)
        bleu_b = sentence_bleu([reference], pred_beam, smoothing_function=chencherry.method1)
        
        bleu_greedy_scores.append(bleu_g)
        bleu_beam_scores.append(bleu_b)
        
        print(f"Phrase {i+1} : '{fr}'")
        print(f"  Référence    : '{en}'")
        # Remplacer les listes de mots par des chaînes lisibles
        greedy_str = ' '.join(pred_greedy)
        beam_str = ' '.join(pred_beam)
        print(f"  Glouton (BLEU: {bleu_g:.4f}) : '{greedy_str}'")
        print(f"  Faisceau (BLEU: {bleu_b:.4f}) : '{beam_str}'")
        print("-" * 30)
        
        eval_list.append({
            'source': fr,
            'reference': en,
            'greedy_translation': greedy_str,
            'beam_translation': beam_str,
            'bleu_greedy': float(bleu_g),
            'bleu_beam': float(bleu_b)
        })
        
    avg_bleu_greedy = np.mean(bleu_greedy_scores)
    avg_bleu_beam = np.mean(bleu_beam_scores)
    print(f"Score BLEU Moyen Glouton : {avg_bleu_greedy:.4f}")
    print(f"Score BLEU Moyen Faisceau : {avg_bleu_beam:.4f}")
    print("="*50 + "\n")
    
    # Enregistrer les métriques pour le Dashboard Web
    dashboard_data = {
        'cell_comparison': cell_comparison,
        'gradient_norms': {
            'before_clipping': float(norm_before),
            'after_clipping': float(norm_after)
        },
        'seq2seq_loss_curve': history_loss,
        'final_ppl': float(np.exp(history_loss[-1])),
        'avg_bleu_greedy': float(avg_bleu_greedy),
        'avg_bleu_beam': float(avg_bleu_beam),
        'eval_translations': eval_list
    }
    with open(f"{DATA_OUTPUT_DIR}/part3_metrics.json", "w") as f:
        json.dump(dashboard_data, f, indent=4)
        
    print("[Partie 3] Métriques enregistrées sous data/part3_metrics.json.")

if __name__ == "__main__":
    run_part3()
