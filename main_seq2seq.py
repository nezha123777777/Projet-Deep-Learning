import os
import re
import unicodedata
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import random
import math
import time

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

# =============================================================================
# HYPERPARAMÈTRES ET CONFIGURATION
# =============================================================================
DATA_PATH = "fra-eng/fra.txt"
NUM_SAMPLES = 15000     # Nombre de paires à charger pour éviter un entraînement trop long
MAX_LENGTH = 15         # Longueur maximale des phrases
BATCH_SIZE = 64
EMBEDDING_DIM = 256
HIDDEN_DIM = 256
LEARNING_RATE = 0.001
EPOCHS = 15
CLIP = 1.0              # Valeur pour le Gradient Clipping
TEACHER_FORCING_RATIO = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tokens spéciaux
PAD_token = 0
SOS_token = 1
EOS_token = 2
UNK_token = 3

# =============================================================================
# 1. PRÉPROCESSING NLP ET DATASET
# =============================================================================
def unicodeToAscii(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

def normalizeString(s):
    s = unicodeToAscii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    return s.strip()

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {"<PAD>": PAD_token, "<SOS>": SOS_token, "<EOS>": EOS_token, "<UNK>": UNK_token}
        self.word2count = {}
        self.index2word = {PAD_token: "<PAD>", SOS_token: "<SOS>", EOS_token: "<EOS>", UNK_token: "<UNK>"}
        self.n_words = 4  # Initial tokens

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

def readLangs(data_path, num_samples):
    print(f"Lecture des {num_samples} premières lignes du dataset...")
    with open(data_path, encoding='utf-8') as f:
        lines = f.read().strip().split('\n')
    
    pairs = []
    for l in lines[:num_samples]:
        parts = l.split('\t')
        if len(parts) >= 2:
            pairs.append([normalizeString(parts[0]), normalizeString(parts[1])])
            
    input_lang = Lang("eng")
    output_lang = Lang("fra")
    
    # Filtrer par MAX_LENGTH
    filtered_pairs = []
    for pair in pairs:
        if len(pair[0].split(' ')) < MAX_LENGTH and len(pair[1].split(' ')) < MAX_LENGTH:
            filtered_pairs.append(pair)
            input_lang.addSentence(pair[0])
            output_lang.addSentence(pair[1])
            
    return input_lang, output_lang, filtered_pairs

class TatoebaDataset(Dataset):
    def __init__(self, pairs, input_lang, output_lang):
        self.pairs = pairs
        self.input_lang = input_lang
        self.output_lang = output_lang

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        input_tensor = [self.input_lang.word2index[w] for w in pair[0].split(' ')] + [EOS_token]
        output_tensor = [self.output_lang.word2index[w] for w in pair[1].split(' ')] + [EOS_token]
        return torch.tensor(input_tensor, dtype=torch.long), torch.tensor(output_tensor, dtype=torch.long)

def collate_fn(batch):
    src_batch, trg_batch = [], []
    for src_sample, trg_sample in batch:
        src_batch.append(src_sample)
        trg_batch.append(trg_sample)
        
    src_batch = pad_sequence(src_batch, padding_value=PAD_token, batch_first=True)
    trg_batch = pad_sequence(trg_batch, padding_value=PAD_token, batch_first=True)
    return src_batch, trg_batch

# =============================================================================
# 2. ARCHITECTURES DES MODÈLES (RNN, LSTM, GRU)
# =============================================================================
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, rnn_type='GRU'):
        super().__init__()
        self.rnn_type = rnn_type
        self.embedding = nn.Embedding(input_dim, emb_dim)
        
        if rnn_type == 'RNN':
            self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        # hidden représente le Context Vector
        return hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, rnn_type='GRU'):
        super().__init__()
        self.rnn_type = rnn_type
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        
        if rnn_type == 'RNN':
            self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
            
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden):
        # input: [batch_size] -> on ajoute la dimension seq_len=1
        input = input.unsqueeze(1)
        embedded = self.embedding(input)
        
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(1))
        
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        assert encoder.rnn_type == decoder.rnn_type, "L'encodeur et le décodeur doivent être du même type"

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        hidden = self.encoder(src)
        
        input = trg[:, 0]  # token <SOS>
        
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)
            outputs[:, t, :] = output
            
            top1 = output.argmax(1)
            # Teacher Forcing : probabilité d'utiliser la vérité terrain
            teacher_force = random.random() < teacher_forcing_ratio
            input = trg[:, t] if teacher_force else top1
            
        return outputs

# =============================================================================
# 3. ENTRAÎNEMENT AVEC BPTT ET GRADIENT CLIPPING
# =============================================================================
def train(model, iterator, optimizer, criterion, clip):
    model.train()
    epoch_loss = 0
    
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(DEVICE), trg.to(DEVICE)
        
        optimizer.zero_grad()
        output = model(src, trg, TEACHER_FORCING_RATIO)
        
        # Ignorer le <SOS> dans le calcul de la loss
        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)
        
        loss = criterion(output, trg)
        loss.backward()  # BPTT
        
        # Gradient Clipping pour éviter l'Exploding Gradient
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        
        optimizer.step()
        epoch_loss += loss.item()
        
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for i, (src, trg) in enumerate(iterator):
            src, trg = src.to(DEVICE), trg.to(DEVICE)
            output = model(src, trg, 0) # Pas de teacher forcing
            
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
            
    return epoch_loss / len(iterator)

# =============================================================================
# 4. STRATÉGIES DE DÉCODAGE ET ÉVALUATION
# =============================================================================
def decode_greedy(model, sentence, input_lang, output_lang, max_len=MAX_LENGTH):
    model.eval()
    tokens = [input_lang.word2index[w] for w in sentence.split(' ')] + [EOS_token]
    src_tensor = torch.tensor(tokens).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        hidden = model.encoder(src_tensor)
        
    trg_indexes = [SOS_token]
    
    for i in range(max_len):
        trg_tensor = torch.tensor([trg_indexes[-1]]).to(DEVICE)
        with torch.no_grad():
            output, hidden = model.decoder(trg_tensor, hidden)
        pred_token = output.argmax(1).item()
        trg_indexes.append(pred_token)
        if pred_token == EOS_token:
            break
            
    trg_words = [output_lang.index2word[i] for i in trg_indexes if i not in (SOS_token, EOS_token)]
    return ' '.join(trg_words)

def calculate_bleu(data, model, input_lang, output_lang):
    if not HAS_NLTK:
        return 0.0
    targets = []
    predictions = []
    
    for pair in data:
        src = pair[0]
        trg = pair[1]
        prediction = decode_greedy(model, src, input_lang, output_lang)
        targets.append([trg.split()])
        predictions.append(prediction.split())
        
    smoothie = SmoothingFunction().method1
    bleu_score = 0
    for i in range(len(targets)):
        bleu_score += sentence_bleu(targets[i], predictions[i], smoothing_function=smoothie)
        
    return (bleu_score / len(targets)) * 100

# =============================================================================
# SCRIPT PRINCIPAL
# =============================================================================
def main():
    print("--- DÉBUT DU PROJET SEQ2SEQ ---")
    input_lang, output_lang, pairs = readLangs(DATA_PATH, NUM_SAMPLES)
    print(f"Nombre de paires filtrées : {len(pairs)}")
    print(f"Vocabulaire Anglais : {input_lang.n_words} mots")
    print(f"Vocabulaire Français : {output_lang.n_words} mots")
    
    # Split Train/Test
    random.shuffle(pairs)
    train_size = int(len(pairs) * 0.8)
    train_pairs = pairs[:train_size]
    test_pairs = pairs[train_size:]
    
    train_dataset = TatoebaDataset(train_pairs, input_lang, output_lang)
    test_dataset = TatoebaDataset(test_pairs, input_lang, output_lang)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_token)
    
    architectures = ['RNN', 'LSTM', 'GRU']
    results = {}
    
    for arch in architectures:
        print(f"\n=========================================")
        print(f"ENTRAÎNEMENT DU MODÈLE SEQ2SEQ - {arch}")
        print(f"=========================================")
        
        enc = Encoder(input_lang.n_words, EMBEDDING_DIM, HIDDEN_DIM, rnn_type=arch)
        dec = Decoder(output_lang.n_words, EMBEDDING_DIM, HIDDEN_DIM, rnn_type=arch)
        model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
        
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
        best_valid_loss = float('inf')
        
        for epoch in range(EPOCHS):
            start_time = time.time()
            
            train_loss = train(model, train_loader, optimizer, criterion, CLIP)
            valid_loss = evaluate(model, test_loader, criterion)
            
            # Calcul Perplexité
            train_ppl = math.exp(train_loss) if train_loss < 50 else float('inf')
            valid_ppl = math.exp(valid_loss) if valid_loss < 50 else float('inf')
            
            elapsed = time.time() - start_time
            print(f"Epoch: {epoch+1:02} | Time: {elapsed:.2f}s")
            print(f"\tTrain Loss: {train_loss:.3f} | Train PPL: {train_ppl:7.3f}")
            print(f"\t Val. Loss: {valid_loss:.3f} |  Val. PPL: {valid_ppl:7.3f}")
            
        print("\n--- Exemples de traduction ---")
        for i in range(3):
            pair = random.choice(test_pairs)
            print(f"Source   : {pair[0]}")
            print(f"Cible    : {pair[1]}")
            print(f"Prédit   : {decode_greedy(model, pair[0], input_lang, output_lang)}")
            print("-")
            
        bleu = calculate_bleu(test_pairs[:200], model, input_lang, output_lang)
        print(f"BLEU Score approximatif sur 200 phrases de test: {bleu:.2f}")
        results[arch] = bleu
        
    print("\n================ COMPARAISON FINALE ================")
    for arch in architectures:
        print(f"Modèle {arch} - Score BLEU : {results[arch]:.2f}")

if __name__ == '__main__':
    main()
