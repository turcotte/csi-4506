# Conception de séquences avec un algorithme génétique et une fonction d’adaptation fondée sur un CNN

Document complémentaire aux présentations 20 et 21

Auteur·rice

Marcel Turcotte

Date de publication

Version: nov. 24, 2026 11h42

# 1 De la prédiction à la conception de séquences

Dans la [présentation 15](../../lectures/15/tang_cnn_tutorial.llms.md), un réseau de neurones convolutionnel (CNN) a appris à prédire la **charge ribosomique moyenne (*mean ribosome load*, MRL)** à partir d’une séquence de 50 nucléotides. La MRL est une mesure expérimentale liée à l’efficacité de la traduction : l’efficacité avec laquelle une molécule d’ARN est utilisée pour produire une protéine. Les séquences décrivent sa **région 5′ non traduite (*5′ untranslated region*, 5′ UTR)**, qui précède la région codant la protéine.

Le problème de prédiction posait la question : *Quelle MRL le modèle prédit-il pour cette séquence ?* Nous posons maintenant une autre question :

> Pouvons-nous utiliser ce prédicteur pour rechercher une séquence dont la MRL prédite est plus élevée ?

Ce carnet d’autoformation associe le régresseur CNN de la présentation 15 aux algorithmes génétiques (AG) introduits dans la [présentation 20](../../lectures/20/index.llms.md) et la [présentation 21](../../lectures/21/index.llms.md). Le théorème d’approximation universelle (*Universal Approximation Theorem*, UAT) fournit un fondement théorique à la capacité de représentation des réseaux de neurones sous certaines hypothèses, mais ne garantit pas qu’un CNN entraîné approxime fidèlement un objectif donné. Ici, le CNN entraîné sert de **fonction objectif de substitution (*surrogate objective function*)** : il fournit une approximation apprise d’un objectif difficile ou coûteux à évaluer directement. L’AG explore les séquences d’entrée pendant que les poids du CNN restent fixes.

L’exemple adapte l’AG de référence de [***AUGMENT**: A Graph-Based Reinforcement Learning Framework for the Targeted Optimization of 5’ UTR Translation Efficiency*](https://github.com/turcotte/augment_paper), un manuscrit en cours d’évaluation de Siavash Khalaj et Marcel Turcotte. Il utilise le CNN Keras et la partition aléatoire des données de la présentation 15, sans reproduire l’ensemble du protocole expérimental du manuscrit.

## 1.1 Objectifs d’apprentissage

À la fin de ce carnet, vous devriez pouvoir :

- utiliser un régresseur entraîné comme évaluateur fixe de la valeur d’adaptation (*fitness*) ;
- choisir une représentation des séquences et des opérateurs génétiques compatibles ;
- expliquer un compromis entre le gain prédit et la distance par rapport à une séquence de référence ;
- distinguer l’optimisation réussie d’un modèle de substitution d’une preuve d’amélioration de l’objectif réel recherché.

## 1.2 Exécution et coût de calcul

Exécutez les cellules dans l’ordre. La préparation des données et l’entraînement du CNN nécessaires figurent dans des cellules de code repliées avant l’AG. Elles utilisent TensorFlow/Keras, NumPy, pandas, Matplotlib et scikit-learn, comme dans la présentation 15. Aucune installation d’AUGMENT, aucun point de contrôle issu de la recherche et aucune exécution préalable d’un autre carnet ne sont nécessaires.

La première exécution télécharge les données expérimentales et entraîne le CNN sur 220 000 séquences, avec un arrêt précoce et un maximum de 50 époques. Cette étape est coûteuse ; sa durée dépend du matériel disponible. Un cache local conserve les données téléchargées, le modèle entraîné, la transformation de standardisation de la cible et la configuration d’entraînement. Les exécutions suivantes réutilisent un modèle compatible. La section sur l’entraînement explique comment demander un nouvel entraînement.

La démonstration effectue ensuite deux exécutions modestes de l’AG. Chacune évalue une population par lot ; le CNN n’est réentraîné ni entre les générations ni entre les exécutions. L’[annexe](#further-experiments) propose des prolongements après l’exemple principal.

# 2 Préparation de la fonction d’adaptation fondée sur le CNN

Nous reprenons la première expérience de la présentation 15 : conserver les 275 000 séquences ayant le plus grand nombre de lectures, les répartir aléatoirement et entraîner le même CNN à prédire la charge ribosomique moyenne (MRL). Le code nécessaire figure ci-dessous pour que ce carnet puisse s’exécuter de manière autonome. Dépliez un bloc de code pour revoir l’implémentation.

La première exécution télécharge les données et entraîne le CNN. Les suivantes réutilisent le modèle local et sa transformation de la cible lorsque les paramètres et la standardisation de la cible correspondent. Définissez `FORCE_RETRAIN = True` pour entraîner de nouveau le modèle. Le cache local est stocké dans `.ga_cnn_cache`, dans le répertoire de travail ; il ne contient aucun résultat de l’AG.

## 2.1 Importations et paramètres reproductibles

Utilisez un environnement Python avec TensorFlow, pandas, NumPy et scikit-learn. L’entraînement sur 220 000 séquences constitue l’étape coûteuse ; un GPU est utile, mais n’est pas requis. La graine fixe la partition des données et initialise les générateurs de nombres aléatoires. Les résultats numériques peuvent néanmoins varier selon le matériel.

Importations, paramètres d’entraînement et chemins du cache local

``` python
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import callbacks, layers

SEED = 42
SEQUENCE_LENGTH = 50
N_RETAINED = 275_000
N_TRAIN = 220_000
N_VALIDATION = 27_500
N_TEST = 27_500
BATCH_SIZE = 512
MAX_EPOCHS = 50
PATIENCE = 5
FORCE_RETRAIN = False

CACHE_DIR = Path(".ga_cnn_cache")
DATA_DIR = CACHE_DIR / "data"
MODEL_DIR = CACHE_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILENAME = "GSM3130435_egfp_unmod_1.csv.gz"
DATA_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/"
    "GSM3130nnn/GSM3130435/suppl/" + DATA_FILENAME
)

keras.utils.set_random_seed(SEED)
```

## 2.2 Téléchargement et préparation des mesures

Nous uniformisons les noms des colonnes d’entrée en `utr`, `mrl` et `read_count`, vérifions le format des séquences et conservons exactement 275 000 mesures. Un tri stable départage les égalités au seuil du nombre de lectures de la même manière que dans la présentation 15.

Télécharger, valider et conserver les mesures ayant le plus de lectures

``` python
def load_utr_dataset(path, expected_length=SEQUENCE_LENGTH):
    """Charger un jeu de données avec les colonnes utr, mrl et read_count."""
    data = pd.read_csv(path)

    if "utr" not in data.columns and "UTR" in data.columns:
        data = data.rename(columns={"UTR": "utr"})

    if "total_reads" in data.columns:
        read_column = "total_reads"
    elif "total" in data.columns:
        read_column = "total"
    else:
        raise ValueError("Le jeu de données ne contient ni colonne total_reads ni colonne total.")

    required = {"utr", "rl", read_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Colonnes requises manquantes : {sorted(missing)}")

    data = (
        data.loc[:, ["utr", "rl", read_column]]
        .rename(columns={"rl": "mrl", read_column: "read_count"})
        .copy()
    )
    data["utr"] = data["utr"].astype("string").str.upper()
    data["mrl"] = pd.to_numeric(data["mrl"], errors="coerce")
    data["read_count"] = pd.to_numeric(data["read_count"], errors="coerce")

    if data[["utr", "mrl", "read_count"]].isna().any().any():
        raise ValueError("Des valeurs manquantes ou non numériques ont été trouvées.")

    valid_sequence = data["utr"].str.fullmatch(
        rf"[ACGTN]{{{expected_length}}}"
    )
    if not valid_sequence.all():
        n_invalid = int((~valid_sequence).sum())
        raise ValueError(
            f"Il y a {n_invalid} séquences qui ne respectent pas la longueur "
            f"{expected_length} ou l’alphabet A, C, G, T et N."
        )

    if (data["read_count"] < 0).any():
        raise ValueError("Le nombre de lectures doit être non négatif.")
    if data["utr"].duplicated().any():
        raise ValueError("Le jeu de données contient des séquences UTR en double.")

    return data.reset_index(drop=True)


def select_top_by_reads(data, n):
    """Renvoyer les n lignes ayant le plus de lectures et le seuil correspondant."""
    if not 0 < n <= len(data):
        raise ValueError("n doit être compris entre 1 et le nombre de lignes.")

    ranked = data.sort_values(
        "read_count", ascending=False, kind="stable"
    ).reset_index(drop=True)
    cutoff = float(ranked.loc[n - 1, "read_count"])
    return ranked.iloc[:n].copy(), cutoff


data_path = DATA_DIR / DATA_FILENAME
if not data_path.exists():
    data_path = Path(
        keras.utils.get_file(
            fname=DATA_FILENAME,
            origin=DATA_URL,
            cache_dir=str(CACHE_DIR.resolve()),
            cache_subdir="data",
        )
    )

main_data = load_utr_dataset(data_path)
retained_data, read_cutoff = select_top_by_reads(main_data, N_RETAINED)

print(f"Séquences conservées : {len(retained_data):,}.")
print(f"Seuil du nombre de lectures : {read_cutoff:,.0f}")
```

    Séquences conservées : 275,000.
    Seuil du nombre de lectures : 294

Nous utilisons 220 000 séquences pour l’apprentissage, 27 500 pour la validation et 27 500 pour le test. Seul l’ensemble d’apprentissage détermine la moyenne et l’écart-type de la cible. L’ensemble de validation contrôle l’arrêt précoce. L’ensemble de test reste réservé ; ce carnet ne répète pas l’évaluation de la présentation 15.

Chaque séquence de longueur 50 devient un tableau de 50 \times 4, dont les canaux sont ordonnés A, C, G, T. Un nucléotide inconnu (`N`) est représenté par quatre zéros.

Créer les partitions, les entrées one-hot et les cibles standardisées

``` python
def random_partition(data, seed=SEED):
    """Créer les partitions aléatoires prévues pour l’apprentissage, la validation et le test."""
    if len(data) != N_RETAINED:
        raise ValueError(f"Exactement {N_RETAINED:,} lignes conservées sont attendues.")

    shuffled = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    train = shuffled.iloc[:N_TRAIN].copy()
    validation = shuffled.iloc[N_TRAIN:N_TRAIN + N_VALIDATION].copy()
    test = shuffled.iloc[N_TRAIN + N_VALIDATION:].copy()

    if (len(train), len(validation), len(test)) != (
        N_TRAIN, N_VALIDATION, N_TEST
    ):
        raise AssertionError("Les tailles des partitions sont inattendues.")

    train_sequences = set(train["utr"])
    validation_sequences = set(validation["utr"])
    test_sequences = set(test["utr"])
    if not train_sequences.isdisjoint(validation_sequences):
        raise AssertionError("Les ensembles d’apprentissage et de validation se chevauchent.")
    if not train_sequences.isdisjoint(test_sequences):
        raise AssertionError("Les ensembles d’apprentissage et de test se chevauchent.")
    if not validation_sequences.isdisjoint(test_sequences):
        raise AssertionError("Les ensembles de validation et de test se chevauchent.")

    return train, validation, test


def one_hot_encode(sequences, sequence_length=SEQUENCE_LENGTH):
    """Encoder les chaînes de nucléotides dans un tableau (n, sequence_length, 4)."""
    sequences = pd.Series(sequences, dtype="string").str.upper()
    valid = sequences.str.fullmatch(rf"[ACGTN]{{{sequence_length}}}")
    if not valid.all():
        raise ValueError("Chaque séquence doit respecter le format attendu.")

    characters = np.frombuffer(
        "".join(sequences).encode("ascii"), dtype=np.uint8
    ).reshape(-1, sequence_length)
    channel_lookup = np.full(256, -1, dtype=np.int8)
    for channel, nucleotide in enumerate("ACGT"):
        channel_lookup[ord(nucleotide)] = channel

    channels = channel_lookup[characters]
    encoded = np.zeros(
        (len(sequences), sequence_length, 4), dtype=np.float32
    )
    rows, positions = np.nonzero(channels >= 0)
    encoded[rows, positions, channels[rows, positions]] = 1.0
    return encoded


train_data, validation_data, test_data = random_partition(retained_data)

target_scaler = StandardScaler()
y_train = target_scaler.fit_transform(
    train_data[["mrl"]]
).astype(np.float32)
y_validation = target_scaler.transform(
    validation_data[["mrl"]]
).astype(np.float32)
x_train = one_hot_encode(train_data["utr"])
x_validation = one_hot_encode(validation_data["utr"])

print(
    f"Apprentissage : {len(train_data):,} ; "
    f"validation : {len(validation_data):,} ; "
    f"test (réservé) : {len(test_data):,}."
)
```

    Apprentissage : 220,000 ; validation : 27,500 ; test (réservé) : 27,500.

## 2.3 Construction et entraînement du CNN

L’architecture est inchangée depuis la présentation 15 : quatre couches convolutionnelles avec 160, 160, 160 et 80 filtres de largeur huit, suivies d’une couche dense de 80 unités et d’une sortie linéaire. La sortie est la MRL standardisée. Nous inverserons ensuite la transformation de la cible pour exprimer la valeur d’adaptation en unités de MRL.

L’architecture CNN de la présentation 15

``` python
def build_mrl_cnn(
    sequence_length=SEQUENCE_LENGTH,
    n_filters=160,
    kernel_size=8,
    latent_dimension=80,
):
    """Construire le CNN 1D utilisé pour prédire la MRL standardisée."""
    model = keras.Sequential(
        [
            keras.Input(shape=(sequence_length, 4), name="one_hot_utr"),
            layers.Conv1D(
                n_filters, kernel_size, padding="same", activation="relu",
                name="convolution_1",
            ),
            layers.Conv1D(
                n_filters, kernel_size, padding="same", activation="relu",
                name="convolution_2",
            ),
            layers.BatchNormalization(name="batch_normalization_1"),
            layers.Dropout(0.2, name="dropout_1"),
            layers.Conv1D(
                n_filters, kernel_size, padding="same", activation="relu",
                name="convolution_3",
            ),
            layers.BatchNormalization(name="batch_normalization_2"),
            layers.Dropout(0.4, name="dropout_2"),
            layers.Conv1D(
                n_filters // 2, kernel_size, padding="same", activation="relu",
                name="convolution_4",
            ),
            layers.BatchNormalization(name="batch_normalization_3"),
            layers.Dropout(0.2, name="dropout_3"),
            layers.Flatten(name="flatten"),
            layers.Dense(
                latent_dimension, activation="relu",
                name="latent_representation",
            ),
            layers.Dense(1, name="scaled_mrl"),
        ],
        name="mrl_cnn",
    )
    return model
```

Nous minimisons l’erreur quadratique moyenne avec Adam, un taux d’apprentissage de 10^{-3} et des lots de 512. L’entraînement s’arrête après au plus 50 époques, ou après cinq époques sans amélioration de la perte de validation. Les poids de la meilleure époque de validation sont restaurés.

Le cache regroupe trois fichiers : le CNN, la moyenne et le facteur d’échelle de la cible, et les paramètres utilisés pour les obtenir. Il est réutilisé uniquement lorsque les trois fichiers sont présents et correspondent aux paramètres actuels et à la transformation de la cible. Les fichiers sont enregistrés à la fin de l’entraînement.

Entraîner le CNN ou charger le modèle local correspondant

``` python
training_config = {
    "schema_version": 1,
    "dataset": DATA_FILENAME,
    "seed": SEED,
    "n_retained": N_RETAINED,
    "n_train": N_TRAIN,
    "n_validation": N_VALIDATION,
    "n_test": N_TEST,
    "architecture": "lecture-15-mrl-cnn-v1",
    "sequence_length": SEQUENCE_LENGTH,
    "n_filters": 160,
    "kernel_size": 8,
    "latent_dimension": 80,
    "learning_rate": 1e-3,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
}


def fit_or_load_model(
    x_train,
    y_train,
    x_validation,
    y_validation,
    target_scaler,
    config,
    model_dir=MODEL_DIR,
    force_retrain=False,
):
    """Renvoyer le CNN et son historique d’entraînement (None lors du chargement)."""
    model_dir = Path(model_dir)
    model_path = model_dir / "model.keras"
    scaler_path = model_dir / "scaler.npz"
    config_path = model_dir / "config.json"
    cache_complete = all(
        path.exists() for path in (model_path, scaler_path, config_path)
    )

    if cache_complete and not force_retrain:
        saved_config = json.loads(config_path.read_text())
        with np.load(scaler_path) as saved_scaler:
            scaler_matches = (
                np.array_equal(saved_scaler["mean"], target_scaler.mean_)
                and np.array_equal(saved_scaler["scale"], target_scaler.scale_)
            )
        if saved_config == config and scaler_matches:
            model = keras.models.load_model(model_path, compile=False)
            print("CNN en cache et transformation de la cible correspondante chargés.")
            return model, None

    keras.utils.set_random_seed(config["seed"])
    model = build_mrl_cnn(
        sequence_length=config["sequence_length"],
        n_filters=config["n_filters"],
        kernel_size=config["kernel_size"],
        latent_dimension=config["latent_dimension"],
    )
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="mean_squared_error",
    )
    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=config["patience"],
        restore_best_weights=True,
        verbose=1,
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=config["max_epochs"],
        batch_size=config["batch_size"],
        callbacks=[early_stopping],
        shuffle=True,
        verbose=2,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    np.savez(
        scaler_path,
        mean=target_scaler.mean_,
        scale=target_scaler.scale_,
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True))
    return model, history


model, training_history = fit_or_load_model(
    x_train,
    y_train,
    x_validation,
    y_validation,
    target_scaler,
    training_config,
    force_retrain=FORCE_RETRAIN,
)

if training_history is not None:
    best_validation_mse = min(training_history.history["val_loss"])
    n_epochs = len(training_history.history["loss"])
    print(f"Entraînement terminé après {n_epochs} époques.")
    print(f"Meilleure erreur quadratique moyenne de validation (cibles standardisées) : {best_validation_mse:.4f}")
```

    CNN en cache et transformation de la cible correspondante chargés.

Le modèle est maintenant fixe. Un AG peut modifier une séquence candidate et demander sa MRL prédite, mais il ne peut ni améliorer le CNN ni créer de nouvelles étiquettes mesurées.

# 3 Transformer les prédictions en valeurs d’adaptation

## 3.1 Un prédicteur fixe

Le CNN a été entraîné sur des cibles standardisées. Nous devons inverser cette transformation pour obtenir des prédictions dans les **unités de MRL originales** avant de les combiner à une pénalité. `model.predict` utilise le comportement d’inférence : le dropout est désactivé et la normalisation par lots utilise ses statistiques apprises.

``` python
model.trainable = False


def predict_mrl(sequences):
    """Renvoyer les prédictions du CNN en unités de MRL originales pour un lot de chaînes."""
    encoded = one_hot_encode(sequences)
    scaled_predictions = model.predict(
        encoded, batch_size=BATCH_SIZE, verbose=0
    )
    return target_scaler.inverse_transform(scaled_predictions).ravel()
```

L’AG n’utilise ni gradients ni mises à jour des poids. La fonction de prédiction accepte une liste de chaînes et renvoie un score par chaîne ; l’algorithme de recherche n’a donc pas besoin de connaître l’architecture du CNN.

## 3.2 Un objectif guidé par une référence

Choisissons une séquence de référence s_0. Pour une candidate s, définissons

F(s) = \widehat{\operatorname{MRL}}(s) - \widehat{\operatorname{MRL}}(s_0) - \lambda\\d_H(s,s_0),

où \widehat{\operatorname{MRL}} est la prédiction du CNN fixe et d_H(s,s_0) est la **distance de Hamming** : le nombre de positions où les deux séquences de longueur 50 diffèrent. Nous autorisons les substitutions, sans insertions ni suppressions. Le coefficient \lambda\geq0 s’exprime en unités de MRL par position modifiée.

- Avec \lambda=0, maximiser la valeur d’adaptation maximise la MRL prédite.
- Avec \lambda\>0, un gain prédit doit compenser les modifications par rapport à la référence. La pénalité encourage moins de modifications ; elle n’impose aucun maximum strict.

La prédiction de référence soustraite est constante au cours d’une exécution ; elle ne modifie donc pas le classement des candidates. Elle donne à la référence une valeur d’adaptation nulle et rend explicite le gain prédit. Les deux prédictions proviennent du **même modèle** ; soustraire une MRL de référence mesurée d’une prédiction pour une séquence générée mêlerait l’erreur de prédiction à l’effet de la recherche.

**Prédisez avant d’exécuter :** avec \lambda=0.1, quelle candidate possède la plus grande valeur d’adaptation ?

| Candidate | Gain prédit par rapport à la référence | Positions modifiées | Valeur d’adaptation |
|:---|---:|---:|---:|
| A | 0.8 | 4 | 0.4 |
| B | 0.6 | 1 | 0.5 |

La candidate B l’emporte malgré sa MRL prédite plus faible. L’historique enregistrera donc la prédiction de la **candidate ayant la meilleure valeur d’adaptation**, qui n’est pas nécessairement la plus grande MRL prédite dans la population. La pénalité ne démontre ni que le CNN est fiable au voisinage de la référence ni qu’une séquence générée améliorera la MRL expérimentale.

# 4 Recherche avec un algorithme génétique

## 4.1 Représentation des séquences candidates

Un chromosome est un tableau de longueur 50 contenant des valeurs catégorielles : `0`, `1`, `2` et `3` représentent A, C, G et T. Les répétitions de nucléotides sont valides. Contrairement à une tournée du voyageur de commerce, une séquence **n’est pas une permutation** : le croisement uniforme et les substitutions de nucléotides préservent sa représentation sans étape de réparation.

Les fonctions de conversion suivantes relient les tableaux d’entiers de l’AG aux chaînes acceptées par la fonction de prédiction du CNN.

``` python
GA_ALPHABET = np.array(list("ACGT"))


def encode_sequence(sequence):
    """Encoder une référence non ambiguë de longueur 50 par des entiers de 0 à 3."""
    if len(sequence) != SEQUENCE_LENGTH or set(sequence) - set("ACGT"):
        raise ValueError("La référence doit contenir exactement 50 bases A/C/G/T.")
    return np.array(["ACGT".index(base) for base in sequence], dtype=np.uint8)


def decode_population(population):
    """Convertir chaque chromosome entier en chaîne de nucléotides."""
    return ["".join(GA_ALPHABET[row]) for row in population]
```

## 4.2 Évaluation d’une population

Le prédicteur renvoie la MRL dans ses unités originales. Pour chaque candidate, nous soustrayons la prédiction de référence et la pénalité associée au nombre de positions modifiées. La prédiction du CNN est une composante de la valeur d’adaptation ; avec une pénalité positive, la candidate ayant la plus grande MRL prédite n’a pas nécessairement la plus grande valeur d’adaptation.

``` python
def evaluate_sequence_population(population, reference, reference_prediction,
                                 predict_fn, fitness_lambda):
    """Renvoyer la valeur d’adaptation, la MRL prédite et la distance de Hamming de chaque ligne."""
    predictions = np.asarray(predict_fn(decode_population(population)), dtype=float)
    if predictions.shape != (len(population),) or not np.isfinite(predictions).all():
        raise ValueError("predict_fn doit renvoyer une valeur de MRL finie par séquence.")
    edit_counts = np.count_nonzero(population != reference, axis=1)
    # Réutiliser la même prédiction de référence pour éviter les écarts d’arrondi entre lots.
    predictions[edit_counts == 0] = reference_prediction
    fitness = predictions - reference_prediction - fitness_lambda * edit_counts
    return fitness, predictions, edit_counts
```

## 4.3 Sélection, croisement, mutation et élitisme

**Prédisez avant d’exécuter :** si la probabilité de mutation est de 0.02 par position, combien de substitutions attend-on chez un descendant de longueur 50 ? L’espérance est 50 \times 0.02 = 1 ; un descendant peut subir zéro, une ou plusieurs substitutions.

La sélection par tournoi fonctionne avec des valeurs d’adaptation positives, nulles ou négatives. Chaque tournoi échantillonne des participants distincts et choisit sa candidate ayant le score le plus élevé. Le croisement uniforme échange les positions correspondantes d’une paire sélectionnée. La mutation remplace un nucléotide sélectionné par l’un des trois autres nucléotides : un événement de mutation modifie donc toujours cette position.

L’élitisme copie un petit nombre de chromosomes distincts ayant une grande valeur d’adaptation dans la population suivante. Éviter les élites en double laisse davantage de places aux descendants ; cela ne garantit pas une population diversifiée. En cas d’égalité des valeurs d’adaptation, nous privilégions moins de positions modifiées pour ordonner les élites et retenir la réponse.

``` python
def select_sequence_parents(population, fitness, tournament_size, rng):
    """Sélectionner un parent par membre de la population, avec remise entre les tournois."""
    selected = []
    for _ in range(len(population)):
        participants = rng.choice(len(population), tournament_size, replace=False)
        winner = participants[np.argmax(fitness[participants])]
        selected.append(winner)
    return population[selected].copy()


def uniform_sequence_crossover(parents, crossover_rate, rng):
    """Appliquer le croisement avec la probabilité donnée par paire de parents."""
    shuffled = parents[rng.permutation(len(parents))]
    offspring = shuffled.copy()
    for index in range(0, len(parents) - 1, 2):
        if rng.random() < crossover_rate:
            mask = rng.random(parents.shape[1]) < 0.5
            offspring[index, mask] = shuffled[index + 1, mask]
            offspring[index + 1, mask] = shuffled[index, mask]
    return offspring  # Un dernier parent non apparié, s’il existe, est copié sans modification.


def mutate_sequences(offspring, mutation_rate, rng):
    """Substituer chaque nucléotide indépendamment avec la probabilité donnée."""
    mutated = offspring.copy()
    mask = rng.random(offspring.shape) < mutation_rate
    offsets = rng.integers(1, 4, size=offspring.shape, dtype=np.uint8)
    mutated[mask] = (mutated[mask] + offsets[mask]) % 4
    return mutated


def unique_sequence_elites(population, fitness, edit_counts, elite_size):
    """Copier au plus elite_size chromosomes distincts, classés par valeur d’adaptation."""
    ranked = np.lexsort((edit_counts, -fitness))
    elites = []
    seen = set()
    for index in ranked:
        chromosome = population[index]
        key = chromosome.tobytes()
        if key not in seen:
            elites.append(chromosome.copy())
            seen.add(key)
        if len(elites) == elite_size:
            break
    return np.asarray(elites, dtype=np.uint8)
```

## 4.4 Exécution de l’algorithme génétique

La population initiale est aléatoire, et la référence est insérée comme premier membre. Nous conservons la meilleure candidate rencontrée séparément de la population en évolution. La référence commence avec une valeur d’adaptation nulle ; sous ce prédicteur fixe, la réponse retournée ne peut donc pas avoir une valeur d’adaptation inférieure à celle de la référence.

La génération 0 est la population initialisée. Avec une population de taille P et G générations de remplacement, l’algorithme évalue P(G+1) candidates, y compris la population finale, plus une prédiction de la référence. Le budget est donc de

1 + P(G+1)

évaluations individuelles de séquences. Un appel au CNN par lot évalue plusieurs séquences ; nous comptons les séquences, et non les appels. Les chromosomes répétés sont réévalués dans cette implémentation simple. Supprimer les doublons du tableau final ne réduit pas ce budget.

L’historique enregistre la **meilleure valeur d’adaptation rencontrée**, la MRL prédite et le nombre de modifications de la candidate retenue, ainsi que la valeur d’adaptation moyenne de la population courante. La prédiction de la candidate retenue n’augmente pas nécessairement de façon monotone lorsque la pénalité de modification est positive.

Afficher l’AG complet pour les séquences

``` python
def run_sequence_ga(predict_fn, reference_sequence, *, rng,
                    population_size=64, generations=20, fitness_lambda=0.1,
                    tournament_size=3, crossover_rate=0.8, mutation_rate=0.02,
                    elite_fraction=0.05):
    """Maximiser le gain prédit moins une pénalité par substitution.

    predict_fn accepte une liste de chaînes et renvoie un tableau 1D de
    prédictions en unités de MRL originales. Son modèle et son prétraitement
    restent fixes pendant la recherche. Renvoie un tableau de candidates
    distinctes et un historique des générations 0 à G.
    """
    reference = encode_sequence(reference_sequence)
    if population_size < 2 or not 1 <= tournament_size <= population_size:
        raise ValueError("Utiliser au moins deux individus et une taille de tournoi valide.")
    if generations < 0 or not np.isfinite(fitness_lambda) or fitness_lambda < 0:
        raise ValueError("Le nombre de générations et la pénalité finie de modification doivent être non négatifs.")
    if not all(0 <= rate <= 1 for rate in (crossover_rate, mutation_rate)):
        raise ValueError("Les probabilités de croisement et de mutation doivent appartenir à [0, 1].")
    if not 0 < elite_fraction < 1:
        raise ValueError("La proportion d’élites doit être strictement comprise entre 0 et 1.")

    reference_prediction = float(np.asarray(predict_fn([reference_sequence]))[0])
    if not np.isfinite(reference_prediction):
        raise ValueError("La prédiction de référence doit être finie.")
    population = rng.integers(0, 4, size=(population_size, len(reference)),
                              dtype=np.uint8)
    population[0] = reference
    elite_size = min(population_size - 1,
                     max(1, int(population_size * elite_fraction)))

    best_sequence = reference_sequence
    best_prediction = reference_prediction
    best_fitness = 0.0
    best_edits = 0
    history = []

    for generation in range(generations + 1):
        fitness, predictions, edit_counts = evaluate_sequence_population(
            population, reference, reference_prediction, predict_fn, fitness_lambda
        )
        winner = np.lexsort((edit_counts, -fitness))[0]
        # À adaptation égale, préférer moins de substitutions ; une égalité complète conserve la réponse.
        if (fitness[winner], -edit_counts[winner]) > (best_fitness, -best_edits):
            best_sequence = decode_population(population[winner:winner + 1])[0]
            best_prediction = float(predictions[winner])
            best_fitness = float(fitness[winner])
            best_edits = int(edit_counts[winner])

        history.append({
            "generation": generation,
            "best_fitness": best_fitness,
            "winner_predicted_mrl": best_prediction,
            "winner_edits": best_edits,
            "mean_fitness": float(fitness.mean()),
            "sequence_evaluations": 1 + population_size * (generation + 1),
        })
        if generation == generations:
            break  # La population finale a maintenant été évaluée et enregistrée.

        elites = unique_sequence_elites(population, fitness, edit_counts, elite_size)
        parents = select_sequence_parents(population, fitness, tournament_size, rng)
        offspring = uniform_sequence_crossover(parents, crossover_rate, rng)
        offspring = mutate_sequences(offspring, mutation_rate, rng)
        population = np.vstack((elites, offspring[:population_size - len(elites)]))

    results = pd.DataFrame({
        "sequence": decode_population(population),
        "predicted_mrl": predictions,
        "predicted_gain": predictions - reference_prediction,
        "edit_count": edit_counts,
        "fitness": fitness,
    })
    # Conserver la référence et la réponse retenue même si elles quittent la population.
    retained = pd.DataFrame([
        {"sequence": reference_sequence, "predicted_mrl": reference_prediction,
         "predicted_gain": 0.0, "edit_count": 0, "fitness": 0.0},
        {"sequence": best_sequence, "predicted_mrl": best_prediction,
         "predicted_gain": best_prediction - reference_prediction,
         "edit_count": best_edits, "fitness": best_fitness},
    ])
    results = pd.concat((retained, results), ignore_index=True)
    results = results.drop_duplicates("sequence").sort_values(
        ["fitness", "edit_count"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    return results, pd.DataFrame(history)
```

# 5 Une petite expérience reproductible

## 5.1 Choisir une référence et fixer le budget de recherche

Nous prenons la première séquence composée uniquement de A/C/G/T dans la partition d’apprentissage. Cette règle choisit un point de départ sans rechercher une valeur mesurée ou prédite favorable. Ce choix convient à une démonstration d’optimisation ; il ne constitue pas un test indépendant de la précision prédictive du CNN. La partition de test reste réservée et ne sert ni à choisir la référence ni à ajuster l’AG.

Les données utilisent `T` dans leurs chaînes de nucléotides, et nous conservons cette convention ; le nucléotide correspondant dans l’ARN s’écrit habituellement `U`. Bien que l’encodeur d’apprentissage accepte aussi le symbole inconnu `N`, l’AG utilise uniquement les quatre symboles non ambigus A/C/G/T.

Nous comparons \lambda=0 à \lambda=0.10. La valeur positive sert d’illustration ; ce n’est pas un seuil biologique étalonné. Les deux exécutions utilisent la même taille de population, le même nombre de générations et la même graine aléatoire initiale. Elles commencent ainsi avec la même population ; la sélection peut faire diverger les populations suivantes.

``` python
reference_sequence = next(
    sequence
    for sequence in train_data["utr"]
    if set(sequence) <= set("ACGT")
)

GA_SEED = 4106
POPULATION_SIZE = 64
GENERATIONS = 20
PENALTIES = (0.0, 0.10)

ga_runs = {}
for penalty in PENALTIES:
    candidates, history = run_sequence_ga(
        predict_mrl,
        reference_sequence,
        rng=np.random.default_rng(GA_SEED),
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        fitness_lambda=penalty,
        tournament_size=3,
        crossover_rate=0.8,
        mutation_rate=0.02,
        elite_fraction=0.05,
    )
    ga_runs[penalty] = {"candidates": candidates, "history": history}

evaluations_per_run = 1 + POPULATION_SIZE * (GENERATIONS + 1)
print(f"Évaluations individuelles de séquences par exécution : {evaluations_per_run:,}")
print(f"Total pour {len(PENALTIES)} exécutions : "
      f"{len(PENALTIES) * evaluations_per_run:,}")
```

    Évaluations individuelles de séquences par exécution : 1,345
    Total pour 2 exécutions : 2,690

Il s’agit d’**évaluations individuelles de séquences**, et non du nombre d’appels au CNN par lot ni du nombre de séquences distinctes. Chaque exécution comprend une prédiction de la référence et les populations des générations 0 à 20 : 1+64\times21=1\\345 évaluations. L’implémentation ne possède volontairement aucun cache de prédictions ; les candidates répétées sont donc comptées de nouveau. L’entraînement du CNN est distinct de ce budget de recherche.

## 5.2 Examiner les trajectoires

Avant d’afficher le résultat, prédisez laquelle des trois courbes ci-dessous doit être non décroissante. La meilleure valeur d’adaptation rencontrée ne peut pas diminuer. La prédiction de MRL et le nombre de modifications qui lui sont associés peuvent évoluer dans les deux sens lorsqu’une autre candidate devient la meilleure selon la valeur d’adaptation.

Tracer l’adaptation, la MRL prédite et les modifications de la référence

``` python
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
panels = [
    ("best_fitness", "Meilleure valeur d’adaptation rencontrée"),
    ("winner_predicted_mrl", "MRL prédite de la candidate retenue"),
    ("winner_edits", "Positions modifiées de la candidate retenue"),
]
for penalty, run in ga_runs.items():
    history = run["history"]
    for axis, (column, title) in zip(axes, panels):
        axis.plot(history["generation"], history[column],
                  label=fr"$\lambda={penalty:.2f}$")
        axis.set(xlabel="Génération", ylabel=title)
        axis.grid(alpha=0.25)

axes[0].legend()
fig.tight_layout()
plt.show()
```

![](ga_cnn_sequence_design_files/figure-html/sequence-ga-trajectories-output-1.png)

Pour \lambda=0, la MRL prédite et la valeur d’adaptation diffèrent d’une constante ; la prédiction de la candidate retenue est donc elle aussi non décroissante. Pour \lambda\>0, une amélioration de la valeur d’adaptation peut plutôt provenir d’une réduction du nombre de positions modifiées. Des exécutions utilisant des pénalités différentes ont des objectifs différents ; comparez leurs gains prédits et leurs nombres de modifications, ainsi que leurs scores.

## 5.3 Examiner les séquences sélectionnées

Résumer la meilleure candidate selon l’adaptation pour chaque exécution

``` python
summary_rows = []
for penalty, run in ga_runs.items():
    winner = run["candidates"].iloc[0]
    reference = run["candidates"].loc[
        run["candidates"]["sequence"] == reference_sequence
    ].iloc[0]
    summary_rows.append({
        "lambda": penalty,
        "reference_predicted_mrl": reference["predicted_mrl"],
        "winner_predicted_mrl": winner["predicted_mrl"],
        "predicted_gain": winner["predicted_gain"],
        "changed_positions": int(winner["edit_count"]),
        "fitness": winner["fitness"],
        "sequence_evaluations": int(run["history"].iloc[-1][
            "sequence_evaluations"
        ]),
    })

summary = pd.DataFrame(summary_rows)
summary.round(3).rename(columns={
    "lambda": "λ",
    "reference_predicted_mrl": "MRL prédite de référence",
    "winner_predicted_mrl": "MRL prédite de la candidate retenue",
    "predicted_gain": "Gain prédit",
    "changed_positions": "Positions modifiées",
    "fitness": "Valeur d’adaptation",
    "sequence_evaluations": "Évaluations de séquences",
})
```

|  | λ | MRL prédite de référence | MRL prédite de la candidate retenue | Gain prédit | Positions modifiées | Valeur d’adaptation | Évaluations de séquences |
|----|----|----|----|----|----|----|----|
| 0 | 0.0 | 7.55 | 9.576 | 2.026 | 37 | 2.026 | 1345 |
| 1 | 0.1 | 7.55 | 8.064 | 0.514 | 3 | 0.214 | 1345 |

Le tableau compare chaque candidate retenue à la prédiction de référence, sans traiter des mesures expérimentales comme des résultats obtenus pour les séquences générées. La meilleure solution rencontrée inclut la référence ; une exécution peut donc retourner celle-ci lorsqu’elle ne trouve aucune candidate ayant un meilleur score.

Afficher les séquences et marquer les positions modifiées

``` python
print("Référence :", reference_sequence)
for penalty, run in ga_runs.items():
    winner_sequence = run["candidates"].iloc[0]["sequence"]
    changes = "".join(
        "^" if candidate != original else " "
        for candidate, original in zip(winner_sequence, reference_sequence)
    )
    print(f"\nlambda = {penalty:.2f}")
    print("Générée : ", winner_sequence)
    print("Modifiées:", changes)
```

    Référence : GAGGCTAAAGGGAAACCAGCCGCAAGTGACACGCTCAACAAGACACATAC

    lambda = 0.00
    Générée :  TTGCTAAGATTTAGATGATGATCATTAATTTCAATAGAATGAAAGTAATG
    Modifiées: ^^ ^^^ ^ ^^^ ^ ^^ ^^^^  ^^^^^^^ ^^ ^^ ^^^^ ^^^ ^^^

    lambda = 0.10
    Générée :  GAGGATAAAGGGAAACCAGTCGCAAGTGACACGCTCAACAAGACACAGAC
    Modifiées:     ^              ^                           ^  

Le tableau de candidates retourné supprime les doublons pour faciliter l’examen. La population de l’AG peut contenir des doublons : éviter les élites en double ne rend pas tous les descendants distincts.

# 6 Qu’a établi l’expérience ?

L’AG explore un espace de 4^{50} séquences possibles avec un budget limité. Sa progression montre comment la sélection et la variation peuvent améliorer une **fonction d’adaptation apprise et spécifiée**. Ni le meilleur score observé ni une trajectoire stable ne prouvent que l’AG a trouvé un optimum global.

Plus fondamentalement, l’AG observe des prédictions, et non la MRL expérimentale. Il peut sélectionner des séquences pour lesquelles le CNN est trop confiant ou imprécis. Un prédicteur performant sur des données tenues à l’écart provenant de la distribution d’échantillonnage initiale peut se comporter différemment sur des candidates délibérément choisies pour leurs scores extrêmes. Garder une candidate proche de la référence peut exprimer une préférence de conception ; cela ne garantit pas la précision des prédictions.

**Discussion :** quelles données supplémentaires appuieraient une affirmation d’amélioration de l’efficacité de traduction ? Des vérifications prédictives indépendantes peuvent révéler certains problèmes, mais établir une amélioration de la MRL expérimentale exige des mesures appropriées. L’accord d’un second modèle appris resterait un accord entre modèles de substitution.

Le lien principal est maintenant établi : un CNN peut fournir l’objectif numérique d’un AG, tandis que la représentation et les opérateurs déterminent les séquences candidates explorées par la recherche. La qualité de la conception obtenue dépend à la fois de la recherche et de la validité du modèle de substitution dans la région explorée.

# 7 Annexe

## 7.1 Expériences complémentaires

Ces prolongements utilisent le CNN déjà entraîné ; ils ne nécessitent pas de nouvel entraînement.

- **Pénalité :** essayez quelques valeurs de \lambda déclarées à l’avance. Comparez le gain prédit et les positions modifiées à budgets d’évaluation égaux. Une pénalité plus forte produit-elle toujours moins de modifications dans une exécution stochastique finie ? Expliquez pourquoi la pénalité exprime une préférence plutôt qu’une contrainte stricte.
- **Aléa :** répétez les deux configurations avec une courte liste de graines appariées. Gardez la référence et tous les autres paramètres fixes. Résumez la variabilité au lieu de tirer une conclusion générale d’une seule paire de trajectoires.
- **Une méthode de référence :** comparez l’AG à une recherche aléatoire qui inclut la référence et utilise le même nombre d’évaluations individuelles de séquences. Que révélerait cette comparaison sur l’apport de la sélection et de la variation ?

N’ajustez pas ces choix à partir des étiquettes de test réservées. L’évaluation de la précision du modèle de substitution sur les données originales est une expérience différente du test des séquences générées.

## 7.2 Sources et attribution

- [Tutoriel CNN de la présentation 15](../../lectures/15/tang_cnn_tutorial.llms.md) : préparation des données, partition aléatoire, standardisation de la cible et architecture Keras.
- Khalaj, S., et Turcotte, M. *AUGMENT: A Graph-Based Reinforcement Learning Framework for the Targeted Optimization of 5′ UTR Translation Efficiency*. Manuscrit en cours d’évaluation. Ce carnet adapte son AG de référence guidé par une séquence de référence à des fins pédagogiques ; il ne reproduit pas l’intégralité de l’étude de recherche.
- Sample, P. J., et al. (2019). [Human 5′ UTR design and variant effect prediction from a massively parallel translation assay](https://doi.org/10.1038/s41587-019-0164-5). *Nature Biotechnology*, **37**, 803–809. Source du jeu de données expérimental.
- Tang, X., et al. (2024). [A novel deep generative model for mRNA vaccine development: Designing 5′ UTRs with N1-methyl-pseudouridine modification](https://doi.org/10.1016/j.apsb.2023.11.003). *Acta Pharmaceutica Sinica B*, **14**(4), 1814–1826. Contexte architectural du tutoriel de la présentation 15.
