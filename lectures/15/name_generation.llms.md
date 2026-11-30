# De la prédiction du prochain caractère à la génération de prénoms (facultatif)

Un carnet complémentaire aux présentations 14 et 15

Auteur·rice

Marcel Turcotte

Date de publication

30 novembre 2026

**Cette matière ne fera pas partie des évaluations du cours.**

Comment un classificateur pourrait-il inventer un prénom? Entraînons-le à prédire le prochain caractère, échantillonnons sa prédiction, puis utilisons ce caractère pour effectuer la prédiction suivante.

Les étudiants demandent souvent si CSI 4506 aborde les grands modèles de langage (large language models, LLMs). L’étude approfondie des modèles de langage fait appel à l’apprentissage de représentations, aux plongements lexicaux, aux réseaux de neurones récurrents, aux transformeurs, au préentraînement et à l’ajustement fin. Ces carnets utilisent les réseaux à propagation avant et les réseaux convolutifs des présentations 14 et 15 pour illustrer l’**apprentissage autosupervisé (self-supervised learning)** et la **génération autorégressive (autoregressive generation)**, deux idées à la base des LLMs.

Le second carnet applique la même approche à des passages de Shakespeare. [Carnet Tiny Shakespeare](https://turcotte.xyz/teaching/csi-4506/lectures/15/shakespeare_generation.html)

## D’un prénom aux exemples d’entraînement

Un contexte contient les caractères qui précèdent la cible. Au début d’un prénom, remplissons le contexte avec `.`. Après la dernière lettre, utilisons `.` comme cible pour que le modèle puisse apprendre quand s’arrêter. Avec un contexte de trois caractères, `emma` donne les exemples suivants.

| Contexte | Cible |
|----------|-------|
| `...`    | `e`   |
| `..e`    | `m`   |
| `.em`    | `m`   |
| `emm`    | `a`   |
| `mma`    | `.`   |

Les prénoms fournissent leurs propres cibles de prédiction, y compris le symbole de délimitation que nous ajoutons après chaque prénom. Il s’agit de l’**apprentissage autosupervisé**.

## Préparer les données

Exécutez ce carnet dans un noyau neuf avec NumPy, Matplotlib et TensorFlow avec Keras. La préparation charge les graphies distinctes d’une liste issue des données de 2018 de la Social Security Administration des États-Unis. Elle utilise le fichier fourni ou télécharge la copie associée à une version précise. Nous répartissons les prénoms complets avant de construire les contextes pour que tous les exemples d’un même prénom restent ensemble. [Jeu de données makemore](https://github.com/karpathy/makemore)

Afficher la préparation et le chargement des données

``` python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

SEED = 42
CONTEXT_LENGTH = 8
HIDDEN_UNITS = 128
FILTERS = 32
KERNEL_SIZE = 3
EPOCHS = 12
BATCH_SIZE = 256
LEARNING_RATE = 0.003

keras.utils.set_random_seed(SEED)
print(f"TensorFlow {tf.__version__}, moteur Keras {keras.backend.backend()}")

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/makemore/"
    "988aa59e4d8fefa526d06f3b453ad116258398d4/names.txt"
)
DATA_HASH = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
data_path = keras.utils.get_file(
    fname="makemore_names.txt", origin=DATA_URL, file_hash=DATA_HASH,
    cache_dir=".", cache_subdir="data"
)
raw_names = Path(data_path).read_text(encoding="utf-8").splitlines()
names = np.array(sorted(set(raw_names)))

rng = np.random.default_rng(SEED)
names = rng.permutation(names)
train_end = int(0.8 * len(names))
valid_end = int(0.9 * len(names))
train_names = names[:train_end]
valid_names = names[train_end:valid_end]
test_names = names[valid_end:]

print(f"Répartition par prénoms complets — {len(train_names):,} pour l'entraînement, "
      f"{len(valid_names):,} pour la validation, {len(test_names):,} pour le test")
```

    TensorFlow 2.21.0, moteur Keras tensorflow
    Répartition par prénoms complets — 23,595 pour l'entraînement, 2,949 pour la validation, 2,950 pour le test

Le modèle utilise huit caractères de contexte. Chaque caractère possède un identifiant entier et un vecteur d’encodage indicateur (one-hot encoding), dont une entrée vaut 1. La forme d’entrée `(8, 27)` correspond à huit positions et à 27 canaux pour les lettres et `.`. La cible est l’identifiant du caractère suivant.

``` python
vocabulary = ".abcdefghijklmnopqrstuvwxyz"
VOCAB_SIZE = len(vocabulary)
char_to_id = {char: index for index, char in enumerate(vocabulary)}
BOUNDARY = char_to_id["."]

def make_examples(words, context_length):
    contexts, targets = [], []
    for word in words:
        context = [BOUNDARY] * context_length
        for char in word + ".":
            target = char_to_id[char]
            contexts.append(context)
            targets.append(target)
            context = context[1:] + [target]
    return np.asarray(contexts, dtype="int32"), np.asarray(targets, dtype="int32")

train_contexts, y_train = make_examples(train_names, CONTEXT_LENGTH)
valid_contexts, y_valid = make_examples(valid_names, CONTEXT_LENGTH)
test_contexts, y_test = make_examples(test_names, CONTEXT_LENGTH)

one_hot = np.eye(VOCAB_SIZE, dtype="float32")
X_train = one_hot[train_contexts]
X_valid = one_hot[valid_contexts]
X_test = one_hot[test_contexts]
print("Entrées d'entraînement", X_train.shape, "Cibles", y_train.shape)
```

    Entrées d'entraînement (168962, 8, 27) Cibles (168962,)

## Prédire le prochain caractère

Le modèle à propagation avant aplatit le contexte, applique une couche ReLU et produit un logit pour chaque caractère suivant possible. L’entropie croisée favorise l’attribution d’une probabilité élevée au caractère suivant observé. Les cibles sont des identifiants entiers et Keras reçoit directement les logits.

Un modèle de langage neuronal influent utilisait un nombre fixe de mots précédents et apprenait les vecteurs de mots conjointement avec son réseau de prédiction. Nous appliquons ici cette idée de contexte fixe à des caractères encodés par des vecteurs indicateurs. [Bengio, Ducharme, Vincent et Jauvin (2003)](https://www.jmlr.org/papers/v3/bengio03a.html)

``` python
mlp = keras.Sequential([
    keras.layers.Input(shape=(CONTEXT_LENGTH, VOCAB_SIZE)),
    keras.layers.Flatten(),
    keras.layers.Dense(HIDDEN_UNITS, activation="relu"),
    keras.layers.Dense(VOCAB_SIZE)
], name="feedforward")

def train_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    )
    model.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0
    )
    print(f"{model.name} — {model.count_params():,} paramètres")

train_model(mlp)
```

    feedforward — 31,259 paramètres

Quel caractère pourrait suivre `mar`? Softmax transforme les scores en une distribution de probabilités. La barre `fin` représente le symbole de délimitation.

``` python
def next_probabilities(model, prefix, temperature=1.0):
    context = [BOUNDARY] * CONTEXT_LENGTH + [char_to_id[char] for char in prefix]
    context = np.array([context[-CONTEXT_LENGTH:]], dtype="int32")
    logits = model(one_hot[context], training=False)
    probabilities = keras.ops.softmax(logits / temperature, axis=-1)
    return keras.ops.convert_to_numpy(probabilities)[0]
```

Afficher le code du graphique des probabilités

``` python
prompt = "mar"
probabilities = next_probabilities(mlp, prompt)
top = np.argsort(probabilities)[-8:][::-1]
labels = ["fin" if index == BOUNDARY else vocabulary[index] for index in top]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(labels, probabilities[top])
ax.set(xlabel="Prochain caractère", ylabel="Probabilité", title=f"Après '{prompt}'")
fig.tight_layout()
plt.show()
```

![](name_generation_files/figure-html/cell-6-output-1.png)

## Échantillonner un prénom

Pendant l’entraînement, le contexte provient des données. Pendant la génération, ajoutons un caractère échantillonné et utilisons les huit caractères les plus récents pour prédire de nouveau. Cette boucle de rétroaction constitue la **génération autorégressive**. Chaque prénom se termine lorsque nous échantillonnons `.` ou atteignons la limite de nouveaux caractères.

``` python
def generate_name(model, rng, prefix, temperature=1.0, max_new_characters=24):
    name = prefix
    for _ in range(max_new_characters):
        probabilities = next_probabilities(model, name, temperature)
        token = rng.choice(VOCAB_SIZE, p=probabilities)
        if token == BOUNDARY:
            break
        name += vocabulary[token]
    return name

def show_samples(model, prefix, temperature=1.0, count=6):
    rng = np.random.default_rng(SEED)
    names = [generate_name(model, rng, prefix, temperature) for _ in range(count)]
    print(f"{model.name}: {', '.join(names)}")

show_samples(mlp, prompt)
```

    feedforward: marritl, marymi, mariclio, mareles, marriyah, mariaan

## Ajouter une convolution unidimensionnelle

Un filtre de largeur trois recherche des motifs dans les caractères voisins et réutilise ses poids dans tout le contexte. La convolution transforme `(8, 27)` en `(6, 32)`. L’aplatissement conserve les positions des réponses des filtres pour les couches Dense. Les deux modèles s’entraînent pendant douze époques sur les mêmes exemples.

``` python
keras.utils.set_random_seed(SEED)
cnn = keras.Sequential([
    keras.layers.Input(shape=(CONTEXT_LENGTH, VOCAB_SIZE)),
    keras.layers.Conv1D(FILTERS, KERNEL_SIZE, padding="valid", activation="relu"),
    keras.layers.Flatten(),
    keras.layers.Dense(HIDDEN_UNITS, activation="relu"),
    keras.layers.Dense(VOCAB_SIZE)
], name="convolutional")

train_model(cnn)
show_samples(cnn, prompt)
```

    convolutional — 30,811 paramètres
    convolutional: marrish, marylyn, mariyah, marchar, marquovi, maria

## Essayer une autre température d’échantillonnage

Les échantillons précédents utilisent une température de 1. Une température plus basse concentre la probabilité sur les choix les mieux classés, tandis qu’une température plus élevée la répartit davantage. Quel réglage produit des continuations plus variées de `mar`?

``` python
for temperature in (0.6, 1.4):
    print(f"Température {temperature}")
    show_samples(mlp, prompt, temperature=temperature)
```

    Température 0.6
    feedforward: marley, marcylie, marius, marian, marose, marynn
    Température 1.4
    feedforward: marshos, marynn, marietti, marelas, marrhyni, marj

## Comparer les prédictions sur les données réservées

Le tableau donne l’entropie croisée en nats par cible sur les mêmes prénoms réservés pour les deux réseaux. Une valeur plus faible est préférable. Le modèle de référence à bigrammes prédit le prochain caractère à partir du nombre d’occurrences des caractères qui suivent le caractère précédent dans les données d’entraînement.

Afficher le code de l’évaluation finale

``` python
bigram_counts = np.ones((VOCAB_SIZE, VOCAB_SIZE))
np.add.at(bigram_counts, (train_contexts[:, -1], y_train), 1)
bigram_probabilities = bigram_counts / bigram_counts.sum(axis=1, keepdims=True)
bigram_test_loss = -np.log(bigram_probabilities[test_contexts[:, -1], y_test]).mean()

test_losses = {"Bigram": bigram_test_loss}
for label, model in (("Feedforward", mlp), ("Conv1D", cnn)):
    test_losses[label] = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=0)

display_labels = {"Bigram": "Bigramme", "Feedforward": "Réseau dense", "Conv1D": "Conv1D"}
print(f"{'Modèle':<15} {'Entropie croisée test (nats/cible)':>33}")
for label, loss in test_losses.items():
    print(f"{display_labels[label]:<15} {loss:>33.3f}")
```

    Modèle          Entropie croisée test (nats/cible)
    Bigramme                                    2.449
    Réseau dense                                2.049
    Conv1D                                      2.051

## Références

- Bengio, Y., Ducharme, R., Vincent, P., et Jauvin, C. (2003). *Journal of Machine Learning Research*, **3**, 1137–1155. [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html).
- Karpathy, A. [makemore](https://github.com/karpathy/makemore).
