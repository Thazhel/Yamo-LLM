# Feuille de route : mon mini-LLM

## Objectif et périmètre

Construire et entraîner de A à Z un petit modèle de langage de type GPT (10 à 100 millions de paramètres) sur ton PC fixe, en comprenant chaque brique. Le projet a deux paliers, avec chacun son critère de réussite :

1. **Palier 1, modèle de base.** Le modèle continue un texte de façon cohérente (une petite histoire, par exemple). Critère : la loss de validation baisse nettement et les échantillons générés sont lisibles.
2. **Palier 2, modèle de chat.** Après un fine-tuning sur des paires question/réponse, il répond à des phrases simples. Critère : des réponses sur le sujet à un jeu de 30 questions de test fixé à l'avance.

Hors périmètre : un modèle généraliste type ChatGPT. À cette taille, il n'aura ni connaissances fiables ni raisonnement poussé, et c'est normal.

Une décision à prendre tôt : la langue. L'anglais (TinyStories) donne des résultats vite ; le français demande de trouver ou de construire un corpus, mais le résultat est plus personnel.

## Prérequis allégés

Il faut moins de théorie que dans la version précédente : PyTorch calcule les gradients à ta place, et la rétropropagation se comprend mieux en codant qu'avant de coder.

**À avoir avant de commencer**

- Python solide et bases de PyTorch : tenseurs, `nn.Module`, `DataLoader`, boucle d'entraînement.
- Produit matriciel et notion de shape : la majorité des bugs d'un Transformer sont des erreurs de dimensions.
- Softmax et entropie croisée, au niveau de l'intuition : transformer des scores en probabilités, mesurer l'écart avec la bonne réponse.

**À apprendre en route**

- Rétropropagation : refaite à la main dans « micrograd » de Karpathy si tu veux creuser.
- Optimisation (AdamW, learning rate, warmup) : découverte à l'étape 4.
- Mixed precision et gestion de la mémoire GPU : découvertes dès que le modèle grossit.

## Matériel et environnement

Le PC fixe suffit largement pour des modèles de 10 à 100 millions de paramètres ; le portable sert à prototyper, et Colab n'est qu'un secours.

| Machine | Rôle dans le projet | À savoir |
| --- | --- | --- |
| PC fixe (Ryzen 9 7900X, RTX 4070 Ti Super) | Entraînements réels | 16 Go de VRAM, mixed precision en bf16 |
| Portable (Ryzen 5 3350H, GTX 1650) | Prototypes, tests, modèles minuscules | 4 Go de VRAM, pas de bf16, entraîner en fp16 |
| Google Colab (GPU T4 gratuit) | Secours si le fixe est occupé | Sessions limitées, penser aux checkpoints |

**Dimensionner les modèles.** Ordre de grandeur : un entraînement avec AdamW en fp32 coûte environ 16 octets par paramètre (poids, gradients, deux moments), avant les activations. Un modèle de 100 millions de paramètres tient donc très bien dans 16 Go ; ce qui limite, ce sont la longueur de contexte et la taille de batch.

**Environnement.**

- Python 3.11 ou plus, un environnement virtuel dédié, PyTorch avec CUDA.
- Git dès le premier jour, avec un commit par étape validée.
- TensorBoard ou Weights & Biases pour suivre les courbes de loss.
- Un fichier de configuration unique (taille du modèle, learning rate, chemins) pour ne jamais modifier le code afin de changer un hyperparamètre.

## Méthode de travail avec un assistant de code IA

L'assistant (Claude Code, Antigravity ou autre) accélère le projet, mais si tu lui laisses tout écrire, tu repartiras avec un modèle qui marche sans l'avoir compris. La règle : tu écris les briques qui portent l'apprentissage, il s'occupe du reste.

| Tu écris toi-même | Tu délègues |
| --- | --- |
| L'attention causale multi-têtes | Le boilerplate (arguments en ligne de commande, chargement de config) |
| Le bloc Transformer et le modèle complet | Les scripts de visualisation et de logs |
| La boucle d'entraînement | Le nettoyage et le formatage des données |
| La génération (température, top-k) | La recherche de bugs de shape, une fois ton diagnostic fait |

**Boucle de travail par brique.**

1. Demande à l'assistant de t'expliquer la brique et sa formule, sans écrire le code.
2. Écris ta version.
3. Fais-la relire : demande-lui de chercher les erreurs et de justifier chaque remarque.
4. Écris un test qui prouve que la brique fait ce qu'elle doit (voir ci-dessous).
5. Commit.

**Tests à écrire pour valider le modèle.**

- L'attention est causale : modifier un token futur ne change pas la sortie des positions précédentes.
- Le modèle sait sur-apprendre un mini-batch : sur 8 phrases, la loss tombe presque à zéro en quelques centaines de pas.
- La loss initiale vaut environ ln(taille du vocabulaire), signe que les poids sont bien initialisés.
- Les shapes en entrée et en sortie de chaque couche correspondent à ce que tu attends.

## Étape 0 : échauffement et structure du repo

Avant le Transformer, passe un week-end sur un modèle ridiculement simple. Il te donne la boucle complète (données, modèle, loss, génération) sans la difficulté de l'attention.

1. **Modèle bigramme** au niveau caractère : une seule table d'embeddings, qui prédit le caractère suivant à partir du caractère courant. Entraîne-le sur un petit texte (Shakespeare, ou un livre libre de droits en français).
2. **Génération** : échantillonne quelques centaines de caractères. Ce sera mauvais, et c'est la référence à battre.
3. **Micrograd (optionnel)** : la vidéo de Karpathy qui reconstruit la rétropropagation à la main, pour démystifier `loss.backward()`.

**Structure du repo proposée.**

```text
mini-llm/
  configs/        # un fichier par expérience
  data/           # corpus bruts et tokenisés (hors git)
  src/
    tokenizer.py
    model.py
    train.py
    generate.py
    eval.py
  tests/          # attention causale, sur-apprentissage d'un batch...
  runs/           # checkpoints et logs (hors git)
  README.md       # journal de bord : une entrée par expérience
```

**Critère de réussite** : un bigramme entraîné dont la loss passe nettement sous celle d'un tirage au hasard uniforme, ln(taille du vocabulaire), et dont les échantillons ressemblent vaguement à la langue du corpus.

## Étape 1 : tokenisation

Objectif : convertir le texte en suites d'entiers et inversement, sans perte. Le tokenizer est une pièce à part, entraînée avant le modèle, et son choix pèse sur la taille et la qualité de ce dernier.

1. **Tokenizer par caractères.** Un vocabulaire de quelques dizaines à quelques centaines de symboles. Simple, et suffisant pour l'étape 0 et un premier Transformer.
2. **BPE écrit à la main.** Part des octets, fusionne à chaque itération la paire la plus fréquente, jusqu'à la taille de vocabulaire voulue. Karpathy détaille l'algorithme dans « Let's build the GPT Tokenizer ».
3. **Vocabulaire adapté à la taille du modèle.** Pour un modèle de quelques dizaines de millions de paramètres, vise un vocabulaire de 4 000 à 16 000 tokens : au-delà, la couche d'embedding devient une part trop lourde du modèle.
4. **Tokenizer de production (optionnel).** Compare ton BPE à `tiktoken` ou à `tokenizers` (Hugging Face) pour valider ton implémentation.

**Points d'attention.**

- Réserve des tokens spéciaux : fin de texte, et plus tard les marqueurs de rôle pour le chat (utilisateur, assistant).
- Pour le français, partir des octets (UTF-8) évite les problèmes d'accents et de caractères rares.
- Entraîne le tokenizer uniquement sur le split d'entraînement, pour ne pas faire fuiter de l'information de validation.

**Critère de réussite** : `decode(encode(texte)) == texte` sur 1 000 textes variés, et un ratio de compression mesuré (caractères par token) supérieur à celui du tokenizer par caractères.

## Étape 2 : dataset

Pour un petit modèle, des données simples et homogènes valent mieux que des données variées : c'est l'idée de TinyStories, où des histoires au vocabulaire limité suffisent à obtenir un texte cohérent avec très peu de paramètres. Le choix du corpus dépend donc surtout de la langue.

| Corpus | Langue | Pour quoi faire |
| --- | --- | --- |
| TinyStories | Anglais | Obtenir vite un modèle cohérent à très petite taille |
| Textes libres de droits (Gutenberg, Wikisource) | Anglais, français | Étape 0 et tests rapides |
| Wikipédia FR (dump) | Français | Corpus généraliste, nettoyage nécessaire |
| Sous-ensemble français de FineWeb-2 | Français | Web filtré, volumineux, qualité inégale pour un petit modèle |
| Histoires générées par un autre modèle | Au choix | Équivalent maison de TinyStories en français |

**Préparation.**

1. Nettoyer : retirer le balisage, les doublons, les textes trop courts ou en mauvaise langue.
2. Séparer **par document** en entraînement et validation (90/10 pour un petit corpus, 99/1 pour un gros), avant toute tokenisation.
3. Tokeniser une fois pour toutes et stocker en binaire (`numpy.memmap`, en `uint16` tant que le vocabulaire fait moins de 65 536 tokens).
4. Tirer les batches au hasard dans ce fichier : des fenêtres de longueur fixe, sans `DataLoader` complexe.

**Critère de réussite** : le split de validation n'a aucun document en commun avec l'entraînement, et tu connais le nombre total de tokens d'entraînement. Il sert à fixer le rapport tokens/paramètres de l'étape 4.

## Étape 3 : architecture Transformer

Objectif : un Transformer décodeur seul (type GPT) qui, à chaque position, produit une distribution de probabilités sur le token suivant.

&#91;embedded content: trajet d'un token · 10 étapes dont un bloc répété N fois\]

Le token traverse les mêmes blocs de haut en bas ; les deux sommes résiduelles ajoutent l'entrée de chaque sous-couche à son résultat.

**Composants à écrire, dans cet ordre.**

1. **Embeddings** : un embedding de token plus un embedding de position, appris. Les positions rotatives (RoPE) viendront à l'étape 6.
2. **Auto-attention causale multi-têtes** : projections Q, K, V, découpage en têtes, masque triangulaire, projection de sortie.
3. **MLP** : couche linéaire, GELU, couche linéaire, avec une couche cachée quatre fois plus large que d\_model.
4. **Bloc Transformer** : normalisation avant chaque sous-couche (pre-norm) et connexions résiduelles autour de l'attention et du MLP.
5. **Modèle complet** : N blocs empilés, une LayerNorm finale, une tête linéaire vers le vocabulaire, avec poids partagés entre embedding et tête (weight tying).
6. **Initialisation** : écart-type de 0,02 pour les poids, et projections de sortie des sous-couches réduites d'un facteur 1/√(2N), comme dans GPT-2.

L'attention est la formule clé :

```latex
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right) V
```

M est le masque causal : 0 sur la diagonale et en dessous, −∞ au-dessus, si bien qu'une position ne voit jamais le futur. Le facteur √d\_k garde les scores à une variance proche de 1, ce qui évite un softmax saturé.

**Configurations de départ.** Nombre de paramètres ≈ 12 × couches × d\_model² + vocabulaire × d\_model.

| Config | Couches | Têtes | d\_model | Contexte | Vocabulaire | Paramètres |
| --- | --- | --- | --- | --- | --- | --- |
| Mini | 6 | 6 | 384 | 256 | 8 000 | environ 14 M |
| Moyenne | 8 | 8 | 512 | 512 | 8 000 | environ 30 M |
| Grande | 12 | 12 | 768 | 1 024 | 16 000 | environ 100 M |

**Critère de réussite** : le modèle passe les quatre tests de la section sur la méthode de travail, et son nombre de paramètres correspond au calcul ci-dessus. Avec un vocabulaire de 8 000 tokens, la loss initiale vaut environ 9 (ln 8 000).

## Étape 4 : entraînement

Objectif : apprendre au modèle à prédire le token suivant (modélisation causale du langage) en minimisant l'entropie croisée. Chaque exemple est une fenêtre de texte ; la cible est cette même fenêtre décalée d'un token.

**La boucle, pas à pas.**

1. Tirer un batch de fenêtres au hasard dans le fichier d'entraînement.
2. Calculer les logits (passe avant), puis l'entropie croisée avec les cibles.
3. Rétropropager, couper les gradients à une norme de 1,0, appliquer l'optimiseur.
4. Mettre à jour le learning rate selon le planning.
5. Toutes les quelques centaines de pas : mesurer la loss de validation, sauvegarder un checkpoint, générer un échantillon.

**Hyperparamètres de départ.** Des valeurs courantes, à ajuster d'après tes courbes.

| Paramètre | Valeur de départ |
| --- | --- |
| Optimiseur | AdamW, bêtas (0,9 ; 0,95), weight decay 0,1 (pas sur les biais ni les LayerNorm) |
| Learning rate max | 6e-4 pour la config Mini, plus bas (3e-4) quand le modèle grossit |
| Planning | Warmup linéaire sur 1 à 5 % des pas, puis décroissance en cosinus jusqu'à 10 % du max |
| Batch | Quelques dizaines de milliers de tokens par pas ; gradient accumulation si la VRAM manque |
| Précision | bf16 en autocast sur le PC fixe ; fp16 avec GradScaler sur le portable |

**Budget de données.** Règle empirique (Chinchilla) : environ 20 tokens d'entraînement par paramètre pour un usage optimal du calcul. Pour 14 millions de paramètres, cela donne environ 280 millions de tokens. Pour un petit modèle destiné à servir ensuite, dépasser cette valeur est courant et utile.

**Checkpoints.** Sauvegarde le modèle, l'état de l'optimiseur, le numéro de pas et les graines aléatoires, pour pouvoir reprendre un entraînement interrompu. Garde aussi le meilleur modèle selon la loss de validation.

**À suivre pendant l'entraînement.** Loss d'entraînement et de validation, learning rate, norme des gradients, tokens traités par seconde.

**Critère de réussite** : la loss de validation décroît régulièrement, l'écart avec la loss d'entraînement reste faible, et une reprise depuis un checkpoint reproduit la même courbe. Avant tout long run, vérifie que le modèle sait sur-apprendre un seul batch.

## Étape 5 : évaluation et génération

Sans mesure, tu ne sauras pas si le modèle apprend ou s'il mémorise. Cette étape ajoute les chiffres et la génération contrôlée.

**Mesurer.**

- **Loss de validation** : la mesure principale, calculée sur des documents jamais vus à l'entraînement.
- **Perplexité** : exp(loss). Elle se lit comme le nombre de tokens parmi lesquels le modèle hésite en moyenne. Elle ne se compare qu'entre modèles qui utilisent le même tokenizer, la même validation et le même contexte.
- **Signe de surapprentissage** : la loss d'entraînement continue de baisser pendant que celle de validation remonte. Remède : plus de données, plus de weight decay, ou un modèle plus petit.
- **Jeu de prompts fixe** : 20 à 30 débuts de texte, toujours les mêmes, générés à chaque checkpoint. C'est le meilleur détecteur de régression à l'œil.

**Générer.** Le modèle renvoie une distribution ; la manière de tirer dans cette distribution change beaucoup la qualité perçue.

| Réglage | Effet |
| --- | --- |
| Température | Sous 1, texte plus prévisible ; au-dessus de 1, plus varié et plus incohérent |
| Top-k | Tirage limité aux k tokens les plus probables |
| Top-p (nucleus) | Tirage limité au plus petit ensemble de tokens dont la probabilité cumulée atteint p |
| Pénalité de répétition | Décourage les boucles du type « il était une fois il était une fois » |

Point de départ : température de 0,8 et top-k de 50. À l'étape 0, la génération sert de référence ; ici, compare les échantillons du bigramme à ceux du Transformer.

**Critère de réussite** : un script `eval.py` qui, à partir d'un checkpoint, affiche loss, perplexité et les échantillons du jeu de prompts fixe, de façon reproductible grâce à une graine.

## Étape 6 : modernisation

Une fois le GPT de base validé, remplace ses pièces une à une par celles des modèles récents. Le but est d'apprendre pourquoi chaque changement existe, en mesurant son effet sur ton propre modèle.

| Amélioration | Remplace | Ce qu'elle apporte |
| --- | --- | --- |
| RoPE (positions rotatives) | Embeddings de position appris | Position relative encodée directement dans Q et K, meilleure extrapolation à des contextes plus longs |
| RMSNorm | LayerNorm | Normalisation plus simple (sans centrage ni biais) et un peu plus rapide |
| SwiGLU | MLP avec GELU | Activation à porte, généralement meilleure à budget égal ; réduire la couche cachée à environ 8/3 de d\_model pour garder le même nombre de paramètres |
| Attention groupée (GQA) | Têtes K/V propres à chaque tête | Plusieurs têtes de requête partagent une tête K/V, ce qui réduit fortement la mémoire du KV-cache |
| KV-cache | Recalcul du contexte à chaque token | À la génération, on garde les K et V déjà calculés et on ne traite que le nouveau token |
| `torch.compile` et attention fusionnée (`scaled_dot_product_attention`) | Attention écrite à la main | Entraînement et inférence plus rapides à résultat équivalent |

**Méthode.** Une modification à la fois, à budget d'entraînement identique et avec la même graine. Note la loss de validation obtenue dans le journal du README : c'est une ablation, et c'est ce qui transforme l'exercice en vraie expérience.

**Critère de réussite** : la génération avec KV-cache produit les mêmes tokens que sans cache (à la précision numérique près, en mode déterministe), et tu mesures le gain en tokens par seconde. Chaque amélioration conservée a une ligne de résultat chiffrée dans le journal.

## Étape 7 : fine-tuning pour obtenir un modèle de chat

Un modèle de base continue un texte, il ne répond pas. Pour qu'il réponde à des phrases simples, il faut le fine-tuner sur des dialogues : c'est le fine-tuning supervisé (SFT), absent de la feuille de route d'origine alors que l'objectif d'un modèle qui répond le demande.

1. **Définir un format de conversation.** Des tokens spéciaux pour les rôles et la fin de tour, par exemple utilisateur, assistant, fin de réponse. Ils doivent être réservés dans le tokenizer dès l'étape 1.
2. **Masquer la loss.** Calculer l'entropie croisée seulement sur les tokens de la réponse de l'assistant, pas sur la question.
3. **Choisir les données.** Un petit jeu écrit à la main (quelques centaines de paires de bonne qualité valent mieux que des milliers de paires bruitées), des paires générées par un autre modèle, ou un jeu public de consignes adapté aux petits modèles, comme la variante avec consignes de TinyStories.
4. **Régler l'entraînement.** Un learning rate environ dix fois plus bas que le pré-entraînement, un à trois passages sur les données, et une surveillance étroite de la loss de validation : le surapprentissage arrive vite sur un petit jeu.
5. **Évaluer.** Le jeu fixe de 30 questions de test, noté à la main (acceptable ou non), comparé avant et après le fine-tuning.

**Option : DPO.** Une fois le SFT stable, tu peux affiner avec des paires « réponse préférée, réponse rejetée ». La perte DPO compare le modèle à une copie figée de lui-même, avec un paramètre β d'environ 0,1 à régler. À réserver à un deuxième temps.

**À garder en tête.** À 14 ou 100 millions de paramètres, on obtient un modèle qui répond bien dans le domaine de ses données de fine-tuning, pas un assistant généraliste.

**Critère de réussite** : fixe le seuil avant de lancer l'évaluation (par exemple 20 réponses acceptables sur 30) et vérifie que le modèle fine-tuné le franchit alors que le modèle de base ne le franchit pas.

## Étape 8 : pour aller plus loin

Quand le modèle tourne et que le journal d'expériences est rempli, voici des prolongements, du plus accessible au plus lourd.

- **Modèle spécialisé aux échecs.** Entraîner le même code sur des parties en notation PGN ou en coups UCI, pour prédire le coup suivant. Une mesure simple et parlante : le pourcentage de coups légaux générés, que tu peux vérifier avec ton propre moteur.
- **Quantification.** Convertir les poids en int8, puis en int4, et mesurer la perte de qualité (perplexité) contre le gain de mémoire et de vitesse.
- **Tokenizer en C++.** Réécrire l'encodage BPE de l'étape 1 et comparer sa vitesse à la version Python.
- **Moteur d'inférence maison en C++.** Charger les poids exportés et générer du texte sans PyTorch ; le projet llama2.c de Karpathy est une bonne référence de taille.
- **LoRA.** Fine-tuner en n'entraînant que de petites matrices additionnelles, ce qui permet de tester plusieurs spécialisations à bas coût.
- **Contexte plus long.** Augmenter la longueur de contexte avec RoPE et observer l'impact sur la mémoire et la qualité.

## Pièges courants

La plupart des échecs d'un premier entraînement tiennent à quelques causes connues. Voici le symptôme, la cause la plus probable et le premier test à faire.

| Symptôme | Cause probable | Premier diagnostic |
| --- | --- | --- |
| Loss initiale très éloignée de ln(vocabulaire) | Softmax appliqué avant l'entropie croisée, ou mauvaise initialisation | `cross_entropy` attend des logits bruts ; compare la loss à ln(V) au pas 0 |
| Loss qui tombe presque à zéro dès le début | Fuite du futur : masque causal absent ou cibles mal décalées | Test de causalité ; vérifier que la cible est l'entrée décalée d'un token |
| Loss à NaN | Learning rate trop haut, fp16 sans GradScaler, log de zéro | Baisser le learning rate, couper les gradients, passer en bf16 |
| Loss qui reste plate | Learning rate trop bas, gradients coupés par un `detach`, paramètres absents de l'optimiseur | Surapprendre un batch ; afficher la norme des gradients par couche |
| Loss de validation qui remonte | Surapprentissage | Plus de données, plus de weight decay, arrêt anticipé |
| Texte qui boucle sur les mêmes mots | Température trop basse, ou modèle sous-entraîné | Tester top-k, top-p et une pénalité de répétition ; comparer à un checkpoint plus tardif |
| Résultats absurdes sans erreur | Bug de shape silencieux (diffusion, `view` ou `transpose` mal placé) | Tests avec des dimensions toutes différentes (batch 3, contexte 5, têtes 2) |
| Entraînement lent | Données rechargées à chaque pas, pas de précision mixte | `memmap`, autocast, `torch.compile`, mesure des tokens par seconde |
| Manque de mémoire GPU | Batch ou contexte trop grand | Gradient accumulation, contexte réduit, recalcul des activations |

## Calendrier indicatif et ressources

Le projet se découpe en sept jalons, chacun avec son critère de passage : on n'attaque l'étape suivante que quand le critère est atteint. Les durées ci-dessous sont mes estimations pour un rythme de loisir (quelques soirées par semaine), pas des mesures.

&#91;embedded content: feuille de route · 8 phases, un critère de passage chacune\]

Les phases 0 à 5 mènent au palier 1 (modèle de base) ; la phase 7 atteint le palier 2 (modèle de chat).

**Ressources de référence.**

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), le cours de Karpathy : micrograd, bigramme, GPT, tokenizer.
- [nanoGPT](https://github.com/karpathy/nanoGPT), l'implémentation de référence pour vérifier la tienne.
- [llama2.c](https://github.com/karpathy/llama2.c), un moteur d'inférence minimal en C, utile pour l'étape 8.
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759), l'article qui justifie le choix d'un corpus simple.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), l'article d'origine du Transformer.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), l'article Chinchilla derrière la règle des 20 tokens par paramètre.
- [RoFormer](https://arxiv.org/abs/2104.09864), l'article sur les positions rotatives (RoPE).
