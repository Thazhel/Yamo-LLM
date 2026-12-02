# Yamo LLM — Journal de bord

Projet d'apprentissage : construction d'un mini-LLM de type GPT (10 à 100 M de paramètres) *from scratch* avec PyTorch, suivant [ROADMAP.md](./ROADMAP.md).

## Journal des expériences

| Étape | Expérience | Config | Loss train | Loss val | Ce qu'on en a appris |
| --- | --- | --- | --- | --- | --- |
| 0 | Bigramme caractère (*Le Comte de Monte-Cristo*, 35 chapitres) | `configs/step0_bigram.toml` | 2.3896 | 2.3974 | Loss passée de 5.26 à 2.40 (plafond du bigramme). Échantillons avec structure française (tirets, apostrophes, syllabes), sans mémoire du contexte. |
