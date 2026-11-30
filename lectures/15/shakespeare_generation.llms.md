# Apprendre à générer du texte, un caractère à la fois (facultatif)

Un carnet complémentaire sur Tiny Shakespeare pour les présentations 14 et 15

Auteur·rice

Marcel Turcotte

Date de publication

30 novembre 2026

**Cette matière ne figurera pas dans les évaluations du cours.**

Quelle part d’une pièce de théâtre un réseau pourrait-il apprendre en prédisant son prochain caractère? Nous comparons un réseau à propagation avant (*feedforward*) et un réseau de neurones convolutif à une dimension (CNN) sur du texte continu, en examinant l’orthographe, la mise en forme des dialogues et la cohérence. L’expérience relie l’entropie croisée de la présentation 14 à la convolution de la présentation 15.

Ce carnet prolonge l’exercice de génération de prénoms et peut être exécuté de façon autonome. [Carnet sur la génération de prénoms](https://turcotte.xyz/teaching/csi-4506/lectures/15/name_generation.html)

## Préparation

Exécutez les cellules dans l’ordre à partir d’un noyau fraîchement démarré, avec NumPy, Matplotlib et TensorFlow avec Keras. Chaque appel d’entraînement indique le temps écoulé.

Afficher la configuration

``` python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

SEED = 42
CONTEXT_LENGTH = 32
HIDDEN_UNITS = 128
FILTERS = 64
KERNEL_SIZE = 3
EPOCHS = 12
BATCH_SIZE = 256
LEARNING_RATE = 0.003

keras.utils.set_random_seed(SEED)
print(f"TensorFlow {tf.__version__}, moteur de calcul Keras : {keras.backend.backend()}")
```

    TensorFlow 2.21.0, moteur de calcul Keras : tensorflow

## Le corpus et ses partitions

**Tiny Shakespeare** contient environ 1,1 million de caractères tirés des œuvres de Shakespeare. Les majuscules, la ponctuation, les espaces et les sauts de ligne contribuent tous aux motifs que le modèle apprend. [Corpus Tiny Shakespeare](https://github.com/karpathy/char-rnn#data)

La configuration utilise le fichier fourni `data/tiny_shakespeare.txt` ou télécharge la copie correspondant à une révision fixée.

Afficher le chargement et le partitionnement des données

``` python
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"
)
DATA_HASH = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
data_path = keras.utils.get_file(
    fname="tiny_shakespeare.txt", origin=DATA_URL, file_hash=DATA_HASH,
    cache_dir=".", cache_subdir="data"
)
text = Path(data_path).read_text(encoding="utf-8")
train_end = int(0.8 * len(text))
valid_end = int(0.9 * len(text))
train_text = text[:train_end]
valid_text = text[train_end:valid_end]
test_text = text[valid_end:]

print(f"Corpus : {len(text):,} caractères")
print(f"Partitions : {len(train_text):,} pour l'entraînement, "
      f"{len(valid_text):,} pour la validation, {len(test_text):,} pour le test")
```

    Corpus : 1,115,394 caractères
    Partitions : 892,315 pour l'entraînement, 111,539 pour la validation, 111,540 pour le test

Nous divisons le texte en blocs contigus de 80 %, 10 % et 10 % avant de créer les exemples. Chaque fenêtre et sa cible restent dans le même bloc. Les blocs suivants peuvent contenir d’autres pièces et personnages.

## Du texte aux exemples d’entraînement

L’entrée est une fenêtre de caractères. La cible est le caractère qui la suit immédiatement. Décaler la fenêtre d’un caractère donne un autre exemple.

``` python
print("Premier contexte", repr(train_text[:CONTEXT_LENGTH]))
print("Caractère suivant", repr(train_text[CONTEXT_LENGTH]))
```

    Premier contexte 'First Citizen:\nBefore we proceed'
    Caractère suivant ' '

Chaque caractère est un jeton (*token*). Nous attribuons des identifiants entiers aux 65 caractères du bloc d’entraînement et réutilisons ce vocabulaire partout. L’encodage indicateur (*one-hot encoding*) met à 1 le canal du caractère courant et à 0 tous les autres canaux. Par défaut, l’entrée a la forme `(32, 65)` et la cible reste un identifiant entier.

``` python
vocabulary = sorted(set(train_text))
VOCAB_SIZE = len(vocabulary)
char_to_id = {char: index for index, char in enumerate(vocabulary)}

def encode(passage):
    return np.array([char_to_id[char] for char in passage], dtype="int32")

train_ids = encode(train_text)
valid_ids = encode(valid_text)
test_ids = encode(test_text)

print("Taille du vocabulaire", VOCAB_SIZE)
```

    Taille du vocabulaire 65

Le texte fournit les cibles. Pour limiter l’utilisation de la mémoire, nous stockons les identifiants des caractères et construisons les entrées encodées un lot à la fois. Les `CONTEXT_LENGTH` premiers caractères de chaque bloc fournissent le contexte du premier exemple.

Afficher la construction des lots

``` python
def make_dataset(token_ids, training=False):
    tokens = tf.constant(token_ids)
    starts = tf.data.Dataset.from_tensor_slices(
        np.arange(len(token_ids) - CONTEXT_LENGTH, dtype="int32")
    )
    if training:
        starts = starts.shuffle(len(token_ids) - CONTEXT_LENGTH, seed=SEED)

    def make_batch(start_positions):
        positions = start_positions[:, None] + tf.range(CONTEXT_LENGTH)[None, :]
        contexts = tf.gather(tokens, positions)
        targets = tf.gather(tokens, start_positions + CONTEXT_LENGTH)
        return tf.one_hot(contexts, depth=VOCAB_SIZE), targets

    return starts.batch(BATCH_SIZE).map(
        make_batch, num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)

valid_data = make_dataset(valid_ids)
```

## Un réseau à propagation avant pour prédire le caractère suivant

Le réseau à propagation avant aplatit le contexte et utilise une couche `Dense` pour combiner ses positions. Il renvoie un logit par caractère suivant possible. L’entropie croisée calcule la moyenne du logarithme négatif de la probabilité des cibles observées. `from_logits=True` indique à Keras que le modèle renvoie les scores avant softmax.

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
    start = perf_counter()
    history = model.fit(
        make_dataset(train_ids, training=True), validation_data=valid_data,
        epochs=EPOCHS, verbose=2
    )
    print(f"{model.name} : {model.count_params():,} paramètres, "
          f"{perf_counter() - start:.1f} s d'entraînement")
    return history
```

## Transformer le classificateur en générateur

La **génération autorégressive** (*autoregressive generation*) échantillonne un caractère, l’ajoute au texte, puis recommence avec le contexte mis à jour. Les poids du modèle restent fixes. Utilisez une invite (*prompt*) contenant au moins `CONTEXT_LENGTH` caractères du vocabulaire. Nous générons un nombre fixe de caractères, y compris la ponctuation et les sauts de ligne échantillonnés.

``` python
PROMPT = train_text[:max(64, CONTEXT_LENGTH)]

def next_probabilities(model, prefix, temperature=1.0):
    context = encode(prefix[-CONTEXT_LENGTH:])[None, :]
    inputs = tf.one_hot(context, depth=VOCAB_SIZE)
    logits = model(inputs, training=False)
    probabilities = keras.ops.softmax(logits / temperature, axis=-1)
    return keras.ops.convert_to_numpy(probabilities)[0]

def generate_text(model, prefix, new_characters=240, temperature=0.8, seed=SEED):
    if len(prefix) < CONTEXT_LENGTH:
        raise ValueError("L'invite doit contenir au moins CONTEXT_LENGTH caractères.")
    rng = np.random.default_rng(seed)
    passage = prefix
    for _ in range(new_characters):
        probabilities = next_probabilities(model, passage, temperature)
        token = rng.choice(VOCAB_SIZE, p=probabilities)
        passage += vocabulary[token]
    return passage[len(prefix):]

untrained_sample = generate_text(mlp, PROMPT)
```

Nous conservons une continuation produite par le modèle avant son entraînement, puis nous l’entraînons sur les exemples de prédiction du caractère suivant.

``` python
mlp_history = train_model(mlp)
```

    Epoch 1/12

    /Users/turcotte/.virtualenvs/csi4106/lib/python3.12/site-packages/keras/src/trainers/epoch_iterator.py:74: UserWarning: `shuffle=True` was passed, but will be ignored since the data `x` was provided as a tf.data.Dataset. The Dataset is expected to already be shuffled (via `.shuffle(buffer_size)`).
      self.data_adapter = data_adapters.get_data_adapter(

    3486/3486 - 9s - 2ms/step - loss: 1.9955 - val_loss: 1.9192
    Epoch 2/12
    3486/3486 - 8s - 2ms/step - loss: 1.7225 - val_loss: 1.8559
    Epoch 3/12
    3486/3486 - 8s - 2ms/step - loss: 1.6448 - val_loss: 1.8459
    Epoch 4/12
    3486/3486 - 8s - 2ms/step - loss: 1.6014 - val_loss: 1.8358
    Epoch 5/12
    3486/3486 - 9s - 3ms/step - loss: 1.5716 - val_loss: 1.8527
    Epoch 6/12
    3486/3486 - 8s - 2ms/step - loss: 1.5501 - val_loss: 1.8553
    Epoch 7/12
    3486/3486 - 8s - 2ms/step - loss: 1.5329 - val_loss: 1.8572
    Epoch 8/12
    3486/3486 - 8s - 2ms/step - loss: 1.5195 - val_loss: 1.8633
    Epoch 9/12
    3486/3486 - 9s - 3ms/step - loss: 1.5073 - val_loss: 1.8739
    Epoch 10/12
    3486/3486 - 8s - 2ms/step - loss: 1.4976 - val_loss: 1.8811
    Epoch 11/12
    3486/3486 - 8s - 2ms/step - loss: 1.4891 - val_loss: 1.8904
    Epoch 12/12
    3486/3486 - 8s - 2ms/step - loss: 1.4817 - val_loss: 1.8932
    feedforward : 274,753 paramètres, 100.0 s d'entraînement

## Un classificateur convolutif pour prédire le caractère suivant

Le CNN applique des filtres partagés à des triplets de caractères avant l’aplatissement. La couche `Dense` combine ces réponses sur toute la fenêtre. Avec la longueur de contexte par défaut, les deux modèles ont un nombre semblable de paramètres. Ils s’entraînent sur les mêmes exemples avec les mêmes réglages.

``` python
keras.utils.set_random_seed(SEED)
cnn = keras.Sequential([
    keras.layers.Input(shape=(CONTEXT_LENGTH, VOCAB_SIZE)),
    keras.layers.Conv1D(FILTERS, KERNEL_SIZE, padding="valid", activation="relu"),
    keras.layers.Flatten(),
    keras.layers.Dense(HIDDEN_UNITS, activation="relu"),
    keras.layers.Dense(VOCAB_SIZE)
], name="convolutional")

cnn_history = train_model(cnn)
```

    Epoch 1/12
    3486/3486 - 16s - 5ms/step - loss: 1.9632 - val_loss: 1.8902
    Epoch 2/12
    3486/3486 - 15s - 4ms/step - loss: 1.7196 - val_loss: 1.8357
    Epoch 3/12
    3486/3486 - 16s - 5ms/step - loss: 1.6602 - val_loss: 1.8236
    Epoch 4/12
    3486/3486 - 16s - 4ms/step - loss: 1.6267 - val_loss: 1.8192
    Epoch 5/12
    3486/3486 - 15s - 4ms/step - loss: 1.6028 - val_loss: 1.8192
    Epoch 6/12
    3486/3486 - 16s - 5ms/step - loss: 1.5857 - val_loss: 1.8176
    Epoch 7/12
    3486/3486 - 16s - 4ms/step - loss: 1.5726 - val_loss: 1.8238
    Epoch 8/12
    3486/3486 - 16s - 5ms/step - loss: 1.5612 - val_loss: 1.8206
    Epoch 9/12
    3486/3486 - 16s - 5ms/step - loss: 1.5516 - val_loss: 1.8274
    Epoch 10/12
    3486/3486 - 16s - 5ms/step - loss: 1.5444 - val_loss: 1.8349
    Epoch 11/12
    3486/3486 - 17s - 5ms/step - loss: 1.5375 - val_loss: 1.8402
    Epoch 12/12
    3486/3486 - 16s - 5ms/step - loss: 1.5314 - val_loss: 1.8372
    convolutional : 266,817 paramètres, 191.0 s d'entraînement

## Comparer trois continuations

Les trois échantillons utilisent la même invite, 240 caractères générés, la même température et le même germe.

- Quelles graphies et courtes expressions semblent plausibles?
- Où la ponctuation, les sauts de ligne et les noms de personnages évoquent-ils un dialogue?
- Les personnages et les sujets restent-ils cohérents d’une phrase à l’autre?

``` python
print("Invite\n")
print(PROMPT)
for label, sample in (
    ("Réseau dense avant entraînement", untrained_sample),
    ("Réseau dense après entraînement", generate_text(mlp, PROMPT)),
    ("Conv1D après entraînement", generate_text(cnn, PROMPT)),
):
    print(f"\n{label}\n")
    print(sample)
```

    Invite

    First Citizen:
    Before we proceed any further, hear me speak.

    Al

    Réseau dense avant entraînement

    lPqf,xkm.QLuboPBX$obkLysl?R!3dixILS?.RCePogHpmLGe3?
    mdglPW3-eRXkbXWF!OANpC$FGdWmeNn: 'gR:T3fOLHbJ'-xtfExlhPF,sQAGY?qjgObZc'N!TJ3,Z;uXJZ xRl'RTvYSEIUO os3W-eFeil,uC!XKonIwFUDv;$PzsjssVHldL,iEvD-p3;aq?HlxT.
    C3f-UeY?ngj..vNGSdwGu Xb,3NxZvnQm
    -

    Réseau dense après entraînement

    l: new, and steat the would beet
    Lest Tobsens. France, sish resties,
    Let hath my homb, if guil of cruretand blood,
    Which save in thus nawns live can Now nessaxe ther to the wailus.

    DORSET:
    Ye parns inia a bill of thank in werarge not;
    My b

    Conv1D après entraînement

    l:
    Now, and the marriay. He have lie less.

    QUEEN ELIZABETH:
    I shall leave if the sea.

    CORIOLANUS:
    What, make he from the hand and please and plaenided
    The quick and thrife. Amy, to must revent coungly a denance to cere those
    Than your sai

## Suivre l’apprentissage sur du texte réservé

La perte de validation mesure la prédiction du caractère suivant sur des passages inédits. Comparez-la à la perte d’entraînement au fil des époques.

Afficher le code des courbes d’apprentissage

``` python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, history, title in zip(
    axes, (mlp_history, cnn_history), ("Réseau dense", "Conv1D")
):
    epochs = np.arange(1, len(history.history["loss"]) + 1)
    ax.plot(epochs, history.history["loss"], label="Entraînement")
    ax.plot(epochs, history.history["val_loss"], label="Validation")
    ax.set(title=title, xlabel="Époque")
    ax.legend()
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Entropie croisée moyenne (nats par cible)")
fig.tight_layout()
plt.show()
```

![](shakespeare_generation_files/figure-html/cell-12-output-1.png)

## Une limite visible du contexte

Chaque modèle voit seulement les `CONTEXT_LENGTH` derniers caractères. Qu’arrive-t-il lorsque deux invites partagent ce suffixe en entier? Comparez les deux prédictions pour chaque modèle.

``` python
shared_context = PROMPT[-CONTEXT_LENGTH:]
prefix_a = "The king is angry.\n" + shared_context
prefix_b = "The king is pleased.\n" + shared_context
print("Contexte commun", repr(shared_context))
for model in (mlp, cnn):
    probabilities_a = next_probabilities(model, prefix_a)
    probabilities_b = next_probabilities(model, prefix_b)
    difference = np.max(np.abs(probabilities_a - probabilities_b))
    print(f"{model.name} plus grand écart de probabilité {difference:.1e}")
```

    Contexte commun ' any further, hear me speak.\n\nAl'
    feedforward plus grand écart de probabilité 0.0e+00
    convolutional plus grand écart de probabilité 0.0e+00

Les deux appels fournissent la même entrée à chaque modèle, donc ses prédictions concordent exactement.

## Essayer une autre longueur de contexte

Pour une expérience facultative, passez `CONTEXT_LENGTH` de 32 à 8, redémarrez le noyau et réexécutez les cellules jusqu’aux graphiques de validation. Comparez les échantillons et la perte de validation. Le contexte plus court réduit aussi le nombre de paramètres.

## Évaluation finale sur le bloc de test

Exécutez cette cellule une fois après avoir choisi les réglages. Le tableau présente l’entropie croisée moyenne en nats par cible. Le modèle de référence à bigrammes utilise seulement le caractère immédiatement précédent.

Afficher le code de l’évaluation finale

``` python
bigram_counts = np.ones((VOCAB_SIZE, VOCAB_SIZE))
np.add.at(bigram_counts, (train_ids[:-1], train_ids[1:]), 1)
bigram_probabilities = bigram_counts / bigram_counts.sum(axis=1, keepdims=True)
previous = test_ids[CONTEXT_LENGTH - 1:-1]
targets = test_ids[CONTEXT_LENGTH:]
bigram_loss = -np.log(bigram_probabilities[previous, targets]).mean()

test_losses = {"Bigram": bigram_loss}
test_data = make_dataset(test_ids)
for label, model in (("Feedforward", mlp), ("Conv1D", cnn)):
    test_losses[label] = model.evaluate(test_data, verbose=0)

display_labels = {"Bigram": "Bigramme", "Feedforward": "Réseau dense", "Conv1D": "Conv1D"}
print(f"{'Modèle':<15} {'Entropie croisée (nats par cible)':>32}")
for label, loss in test_losses.items():
    print(f"{display_labels[label]:<15} {loss:>32.3f}")
```

    Modèle          Entropie croisée (nats par cible)
    Bigramme                                   2.503
    Réseau dense                               2.348
    Conv1D                                     2.372

## Références

- Shakespeare, W. Texte compilé sous le nom Tiny Shakespeare dans Karpathy, A., [char-rnn](https://github.com/karpathy/char-rnn#data). La cellule de chargement précise la révision exacte du corpus et sa somme de contrôle.
