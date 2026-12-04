# Yamo LLM — Journal de bord

Projet d'apprentissage : construction d'un mini-LLM de type GPT (10 à 100 M de paramètres) *from scratch* avec PyTorch, suivant [ROADMAP.md](./ROADMAP.md).

## Journal des expériences

| Étape | Expérience | Config | Loss train | Loss val | Ce qu'on en a appris |
| --- | --- | --- | --- | --- | --- |
| 0 | Bigramme caractère (*Le Comte de Monte-Cristo*, 35 chapitres) | `configs/step0_bigram.toml` | 2.3896 | 2.3974 | Loss passée de 5.26 à 2.40 (plafond du bigramme). Échantillons avec structure française (tirets, apostrophes, syllabes), sans mémoire du contexte. |
| 1 | Tokenizer BPE sur octets + tokens spéciaux | `src/tokenizer.py` | — | — | Roundtrip sans perte sur 1 000 textes variés, compression 2,01 car./token (vocab=512). |
| 2 | Dataset binaire `memmap` (*Monte-Cristo*, 35 chapitres) | `src/prepare_data.py` | — | — | 31 docs train (255 515 tokens) / 4 docs val (60 602 tokens), `vocab_size = 1024`, `uint16`. |
| 3 | Architecture Transformer `GPT` | `src/model.py` | — | — | Causalité, shapes, loss initiale (~6,97 ≈ ln 1024) et sur-apprentissage d'un mini-batch (0,028) validés. |
| 4 | Premier entraînement GPT (~1 M params, *Monte-Cristo* 35 ch.) | `configs/step4_gpt_test.toml` | 3.4149 | 3.9595 | Décroissance régulière de 6,96 à 3,96 en 2 000 pas (`bf16`, AdamW, cosinus). Premiers noms et phrases françaises cohérentes. |
