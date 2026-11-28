# Algorithmes gloutons et génétiques pour le problème du sac à dos 0/1

Document complémentaire aux présentations 20 et 21

Auteur·rice

Affiliations

Marcel Turcotte [](mailto:marcel.turcotte@uottawa.ca)

École de génie électrique et d’informatique

Université d’Ottawa

Date de publication

24 novembre 2026

Ce carnet d’autoapprentissage accompagne la [présentation 20](slides.llms.md) et la [présentation 21](../21/slides.llms.md). Il contient les implémentations complètes des algorithmes gloutons et génétiques (AG) utilisées dans ces présentations, suivies d’une petite comparaison reproductible. Il s’exécute indépendamment des carnets des présentations.

## Problème

Dans le **problème du sac à dos 0/1**, chaque objet possède un poids et une valeur. Il faut sélectionner des objets pour **maximiser la valeur totale** sans dépasser une **capacité fixe**. Chaque objet est inclus une fois ou exclu.

![](../../assets/images/knapsack_girl_scout.png)

**Attribution :** Image générée par DALL-E, via ChatGPT (GPT-4), OpenAI, le 10 novembre 2024.

La comparaison principale utilise une instance fixe. L’[annexe](#additional-instances) conserve la procédure permettant d’étudier la collection initiale de 25 instances de référence.

## Données et préparation

L’instance suivante provient de [Google OR-Tools](https://developers.google.com/optimization/pack/knapsack). Une solution candidate est un tableau binaire : l’entrée `i` indique si l’objet `i` est sélectionné.

Code

``` python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

values = np.array([
    360, 83, 59, 130, 431, 67, 230, 52, 93, 125, 670, 892, 600, 38, 48, 147,
    78, 256, 63, 17, 120, 164, 432, 35, 92, 110, 22, 42, 50, 323, 514, 28,
    87, 73, 78, 15, 26, 78, 210, 36, 85, 189, 274, 43, 33, 10, 19, 389, 276,
    312])

weights = np.array([
    7, 0, 30, 22, 80, 94, 11, 81, 70, 64, 59, 18, 0, 36, 3, 8, 15, 42, 9, 0,
    42, 47, 52, 32, 26, 48, 55, 6, 29, 84, 2, 4, 18, 56, 7, 29, 93, 44, 71,
    3, 86, 66, 31, 65, 0, 79, 20, 65, 52, 13])

capacity = 850
```

## Méthodes gloutonnes de référence

Chaque méthode trie les objets, puis les examine dans cet ordre et inclut un objet si la capacité le permet :

- **Par poids :** les objets les plus légers en premier.
- **Par valeur :** les objets de plus grande valeur en premier.
- **Par rapport valeur/poids :** les plus grands rapports en premier, en commençant par les objets de poids nul et de valeur positive.

Ces méthodes constituent des références déterministes, sans garantir une solution optimale au problème 0/1. Écarter un objet qui ne tient pas laisse la possibilité d’inclure un objet examiné plus tard. Le tri par rapport valeur/poids résout la variante fractionnaire sous ses hypothèses habituelles ; le problème avec des objets indivisibles est différent.

Code

``` python
def greedy_knapsack_weight(weights, values, capacity):
    """Examiner les objets les plus légers en premier ; retourner une solution binaire réalisable."""
    items = sorted(zip(weights, values, range(len(weights))))
    solution = np.zeros(len(weights), dtype=int)
    total_value, total_weight = 0, 0
    for weight, value, index in items:
        if total_weight + weight <= capacity:
            solution[index] = 1
            total_weight += weight
            total_value += value
    return solution, total_value, total_weight


def greedy_knapsack_value(weights, values, capacity):
    """Examiner les objets de plus grande valeur en premier et écarter ceux qui ne tiennent pas."""
    items = sorted(zip(values, weights, range(len(weights))), reverse=True)
    solution = np.zeros(len(weights), dtype=int)
    total_value, total_weight = 0, 0
    for value, weight, index in items:
        if total_weight + weight <= capacity:
            solution[index] = 1
            total_weight += weight
            total_value += value
    return solution, total_value, total_weight


def greedy_knapsack_ratio(weights, values, capacity):
    """Examiner les rapports valeur/poids, en prenant d’abord les objets sans poids de valeur positive."""
    ratios = np.divide(values, weights, out=np.full(len(weights), np.inf),
                       where=weights != 0)
    items = sorted(zip(ratios, values, weights, range(len(weights))), reverse=True)
    solution = np.zeros(len(weights), dtype=int)
    total_value, total_weight = 0, 0
    for ratio, value, weight, index in items:
        if total_weight + weight <= capacity:
            solution[index] = 1
            total_weight += weight
            total_value += value
    return solution, total_value, total_weight
```

``` python
greedy_methods = {
    "Glouton par poids": greedy_knapsack_weight,
    "Glouton par valeur": greedy_knapsack_value,
    "Glouton par rapport valeur/poids": greedy_knapsack_ratio,
}
greedy_rows = []
for name, method in greedy_methods.items():
    solution, value, weight = method(weights, values, capacity)
    greedy_rows.append({"Method": name, "Value": value, "Weight": weight})
greedy_results = pd.DataFrame(greedy_rows)
greedy_results.rename(columns={
    "Method": "Méthode", "Value": "Valeur", "Weight": "Poids",
})
```

|     | Méthode                          | Valeur | Poids |
|-----|----------------------------------|--------|-------|
| 0   | Glouton par poids                | 5891   | 817   |
| 1   | Glouton par valeur               | 7339   | 849   |
| 2   | Glouton par rapport valeur/poids | 7534   | 850   |

## Algorithme génétique

L’implémentation ci-dessous utilise les mêmes composants que les présentations. La représentation binaire n’impose pas la contrainte de capacité. Une pénalité attribue un score de sélection aux candidats trop lourds, tandis qu’un enregistrement distinct conserve la **meilleure solution réalisable rencontrée**. Le sac vide fournit une première solution réalisable de référence.

La valeur et le poids retournés décrivent cette meilleure solution réalisable. Les historiques des valeurs d’adaptation (*fitness*) décrivent les **scores de sélection** de la population, qui peut comprendre des candidats pénalisés non réalisables. Ils contiennent la population initiale à la génération 0 et chaque génération terminée, y compris la dernière.

Toutes les opérations stochastiques reçoivent le même objet `numpy.random.Generator` au cours d’une exécution. Créez un nouveau générateur pour chaque exécution indépendante.

Code

``` python
def initialize_population(pop_size, num_items, rng):
    """Générer des candidats binaires aléatoires ; la faisabilité est évaluée séparément."""
    return rng.integers(2, size=(pop_size, num_items))


def evaluate_fitness(population, weights, values, capacity, penalty_factor=10):
    """Attribuer les scores de sélection ; une pénalité finie n’impose pas la capacité."""
    total_weights = population @ weights
    total_values = population @ values
    penalties = penalty_factor * np.maximum(0, total_weights - capacity)
    return total_values - penalties


def roulette_selection(population, fitness, rng):
    """Échantillonner les parents avec remise, proportionnellement aux valeurs d’adaptation décalées."""
    adjusted_fitness = fitness - np.min(fitness) + 1e-6
    probabilities = adjusted_fitness / np.sum(adjusted_fitness)
    selected_indices = rng.choice(len(population), size=len(population),
                                  replace=True, p=probabilities)
    return population[selected_indices]


def tournament_selection(population, fitness, tournament_size, rng):
    """Sélectionner un gagnant par tournoi ; les scores élevés sont préférables ici."""
    selected_indices = []
    for _ in range(len(population)):
        participants = rng.choice(len(population), tournament_size, replace=False)
        winner = participants[np.argmax(fitness[participants])]
        selected_indices.append(winner)
    return population[selected_indices]


def single_point_crossover(parents, crossover_rate, rng):
    """Recombiner les parents binaires et retourner le même nombre de descendants."""
    num_parents, num_genes = parents.shape
    parents = parents[rng.permutation(num_parents)]
    offspring = []
    for i in range(0, num_parents, 2):
        parent1 = parents[i]
        parent2 = parents[(i + 1) % num_parents]
        child1, child2 = parent1.copy(), parent2.copy()
        if num_genes > 1 and rng.random() < crossover_rate:
            point = rng.integers(1, num_genes)
            child1[:point], child2[:point] = parent2[:point], parent1[:point]
        offspring.extend((child1, child2))
    return np.array(offspring[:num_parents])


def uniform_crossover(parents, crossover_rate, rng):
    """Choisir indépendamment le parent qui fournit chaque gène binaire."""
    num_parents, num_genes = parents.shape
    parents = parents[rng.permutation(num_parents)]
    offspring = []
    for i in range(0, num_parents, 2):
        parent1 = parents[i]
        parent2 = parents[(i + 1) % num_parents]
        child1, child2 = parent1.copy(), parent2.copy()
        if rng.random() < crossover_rate:
            mask = rng.integers(2, size=num_genes).astype(bool)
            child1[mask], child2[mask] = parent2[mask], parent1[mask]
        offspring.extend((child1, child2))
    return np.array(offspring[:num_parents])


def mutation(offspring, mutation_rate, rng):
    """Inverser chaque bit indépendamment avec la probabilité indiquée par gène."""
    mutation_matrix = rng.random(offspring.shape) < mutation_rate
    offspring[mutation_matrix] = 1 - offspring[mutation_matrix]
    return offspring


def elitism(population, fitness, elite_size):
    """Copier les individus aux scores les plus élevés dans la population suivante."""
    if elite_size == 0:
        return population[:0].copy()
    elite_indices = np.argsort(fitness)[-elite_size:]
    return population[elite_indices].copy()
```

Code

``` python
def genetic_algorithm(weights, values, capacity, *, rng, pop_size=100,
                      num_generations=100, crossover_rate=0.8,
                      mutation_rate=0.05, elite_percent=0.02,
                      selection_type='roulette', tournament_size=3,
                      crossover_type='single_point', penalty_factor=10):
    """Exécuter un AG binaire et retourner sa meilleure solution réalisable et ses traces.

    Les historiques contiennent les générations 0 à num_generations. Le budget
    de population est de pop_size * (num_generations + 1) évaluations. Les valeurs
    et poids sont non négatifs ; le sac vide est réalisable.
    """
    population = initialize_population(pop_size, len(weights), rng)
    elite_size = int(pop_size * elite_percent)
    best_solution = np.zeros(len(weights), dtype=int)
    best_value, best_weight = 0, 0
    average_fitness_history, best_fitness_history = [], []

    for generation in range(num_generations + 1):
        fitness = evaluate_fitness(population, weights, values, capacity,
                                   penalty_factor)
        average_fitness_history.append(float(np.mean(fitness)))
        best_fitness_history.append(float(np.max(fitness)))

        # Les scores de sélection peuvent favoriser des candidats trop lourds. Conserver
        # la meilleure solution réalisable par sa valeur, indépendamment de la sélection.
        total_weights = population @ weights
        total_values = population @ values
        feasible_indices = np.flatnonzero(total_weights <= capacity)
        if len(feasible_indices) > 0:
            index = feasible_indices[np.argmax(total_values[feasible_indices])]
            if total_values[index] > best_value:
                best_solution = population[index].copy()
                best_value = total_values[index]
                best_weight = total_weights[index]

        if generation == num_generations:
            break  # La dernière population a été évaluée et enregistrée.

        elites = elitism(population, fitness, elite_size)
        if selection_type == 'roulette':
            parents = roulette_selection(population, fitness, rng)
        elif selection_type == 'tournament':
            parents = tournament_selection(population, fitness, tournament_size, rng)
        else:
            raise ValueError("Choisir la sélection 'roulette' ou 'tournament'.")

        if crossover_type == 'single_point':
            offspring = single_point_crossover(parents, crossover_rate, rng)
        elif crossover_type == 'uniform':
            offspring = uniform_crossover(parents, crossover_rate, rng)
        else:
            raise ValueError("Choisir le croisement 'single_point' ou 'uniform'.")
        offspring = mutation(offspring, mutation_rate, rng)
        population = np.vstack((elites, offspring[:pop_size - elite_size]))

    return (best_solution, best_value, best_weight,
            average_fitness_history, best_fitness_history)
```

## Une exécution reproductible

Cette exécution utilise la sélection par tournoi et le croisement à un point (*single-point crossover*). Pour les chromosomes binaires, `mutation_rate` est une probabilité **par bit**. Dans le devoir 4, la probabilité d’appliquer une inversion est plutôt définie **par descendant**.

Avec une population de taille P et G générations, l’implémentation évalue P(G+1) candidats, y compris la population initiale. Conserver la meilleure solution réalisable et enregistrer les traces ne crée pas de recherches indépendantes supplémentaires.

``` python
pop_size = 100
num_generations = 100
run_settings = dict(
    pop_size=pop_size, num_generations=num_generations,
    crossover_rate=0.8, mutation_rate=0.05, elite_percent=0.02,
    selection_type="tournament", tournament_size=3,
    crossover_type="single_point",
)

example_result = genetic_algorithm(
    weights, values, capacity, rng=np.random.default_rng(4106), **run_settings)
solution, value, weight, average_history, best_history = example_result
print("Meilleure solution réalisable :", solution)
print("Valeur :", value)
print("Poids :", weight, "/", capacity)
print("Évaluations de la fonction d’adaptation :", pop_size * (num_generations + 1))
```

    Meilleure solution réalisable : [1 1 0 1 1 0 1 0 0 0 1 1 1 0 1 1 1 1 1 1 1 1 1 0 1 1 0 1 0 1 1 0 1 0 1 0 0
     0 1 1 0 0 1 0 1 0 0 1 1 1]
    Valeur : 7497
    Poids : 841 / 850
    Évaluations de la fonction d’adaptation : 10100

Code

``` python
def plot_fitness_over_generations(avg_fitness_history, best_fitness_history):
    """Afficher les scores de sélection, de la génération 0 à la dernière population."""
    generations = np.arange(len(avg_fitness_history))
    plt.figure(figsize=(6, 5))
    plt.plot(generations, avg_fitness_history, label='Valeur d’adaptation moyenne')
    plt.plot(generations, best_fitness_history, label='Valeur d’adaptation maximale')
    plt.xlabel('Génération')
    plt.ylabel('Valeur d’adaptation pénalisée')
    plt.title('Valeurs d’adaptation au fil des générations')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_fitness_over_generations(average_history, best_history)
```

![](knapsack_files/figure-html/cell-8-output-1.png)

La valeur d’adaptation maximale n’est pas nécessairement égale à la meilleure valeur réalisable : la sélection peut favoriser un candidat trop lourd auquel une pénalité modeste est appliquée. Conserver séparément la meilleure solution réalisable garantit que le résultat annoncé respecte la capacité même dans ce cas.

## Exécutions répétées

Une graine aléatoire produit une trajectoire. Les cinq exécutions indépendantes suivantes gardent fixes l’instance, les paramètres et le budget d’évaluations par exécution. Le premier résultat provient de l’exécution déjà illustrée ; seules quatre recherches supplémentaires sont donc nécessaires. Les méthodes gloutonnes sont déterministes et ne sont exécutées qu’une fois par instance.

``` python
seeds = [4106, 4107, 4108, 4109, 4110]
solution, value, weight, average_history, best_history = example_result
run_rows = [{
    "Seed": seeds[0], "Value": value, "Weight": weight,
    "Fitness evaluations": pop_size * (num_generations + 1),
}]
for seed in seeds[1:]:
    solution, value, weight, average_history, best_history = genetic_algorithm(
        weights, values, capacity, rng=np.random.default_rng(seed), **run_settings)
    run_rows.append({
        "Seed": seed, "Value": value, "Weight": weight,
        "Fitness evaluations": pop_size * (num_generations + 1),
    })
run_results = pd.DataFrame(run_rows)
run_results.rename(columns={
    "Seed": "Graine", "Value": "Valeur", "Weight": "Poids",
    "Fitness evaluations": "Évaluations de la fonction d’adaptation",
})
```

|     | Graine | Valeur | Poids | Évaluations de la fonction d’adaptation |
|-----|--------|--------|-------|-----------------------------------------|
| 0   | 4106   | 7497   | 841   | 10100                                   |
| 1   | 4107   | 7434   | 850   | 10100                                   |
| 2   | 4108   | 7526   | 848   | 10100                                   |
| 3   | 4109   | 7496   | 850   | 10100                                   |
| 4   | 4110   | 7493   | 847   | 10100                                   |

Code

``` python
run_values = run_results["Value"].to_numpy()
q1, median, q3 = np.quantile(run_values, [0.25, 0.5, 0.75])
print(f"Valeur réalisable médiane : {median:.1f}")
print(f"Écart interquartile : {q3 - q1:.1f}")
print(f"Meilleure valeur réalisable parmi {len(seeds)} exécutions : {np.max(run_values)}")
print("Total des évaluations de la fonction d’adaptation pour ces exécutions :",
      int(run_results["Fitness evaluations"].sum()))

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(np.arange(1, len(seeds) + 1), run_values, label="Exécutions de l’AG", zorder=3)
for row in greedy_rows:
    ax.axhline(row["Value"], linestyle="--", label=row["Method"])
ax.set_xticks(np.arange(1, len(seeds) + 1), labels=seeds)
ax.set_xlabel("Graine de l’exécution")
ax.set_ylabel("Valeur réalisable du sac à dos")
ax.set_title("Cinq exécutions de l’AG et références gloutonnes déterministes")
ax.legend()
fig.tight_layout()
plt.show()
```

    Valeur réalisable médiane : 7496.0
    Écart interquartile : 4.0
    Meilleure valeur réalisable parmi 5 exécutions : 7526
    Total des évaluations de la fonction d’adaptation pour ces exécutions : 50500

![](knapsack_files/figure-html/cell-10-output-2.png)

La meilleure valeur parmi cinq exécutions consomme cinq budgets d’exécution. Elle doit être distinguée de la performance médiane d’une exécution. Ces observations concernent cette instance et cette configuration ; elles ne démontrent pas qu’un AG surpasse toujours les méthodes gloutonnes.

## Questions à explorer

1.  Une valeur d’adaptation élevée garantit-elle la faisabilité ? Quel résultat l’algorithme retourne-t-il réellement ?
2.  Quelle variation observe-t-on entre les graines ? Présenter uniquement la meilleure exécution changerait-il l’impression donnée par les résultats ?
3.  Si la population double et que le budget d’évaluations reste fixe, comment faut-il modifier le nombre de générations ?
4.  L’ordre utilisé par une méthode gloutonne de référence explique-t-il les objets qu’elle omet ?

Pour comparer des configurations, utilisez la même liste de graines et modifiez un seul paramètre à la fois. Choisissez les paramètres sur des instances de développement avant d’évaluer leur transfert à d’autres instances.

## Ressources

- [Présentation 20](slides.llms.md) : l’AG binaire et l’exemple du sac à dos.
- [Présentation 21](../21/slides.llms.md) : les opérateurs dépendant de la représentation et les comparaisons contrôlées.
- [Exemple du sac à dos de DEAP](https://deap.readthedocs.io/en/master/examples/ga_knapsack.html) : une implémentation dans un cadre de calcul évolutionnaire.

# Annexe

## Instances de référence supplémentaires

La collection initiale de la [page de données du sac à dos de Donald Kreher](https://pages.mtu.edu/~kreher/cages/data/knapsack/) contient 25 instances de tailles différentes. Le code ci-dessous télécharge une instance uniquement en l’absence de copie locale, exécute chaque méthode gloutonne une fois et enregistre un résultat d’AG distinct pour chaque graine.

L’étude comparative s’exécute **manuellement**, car elle combine des téléchargements et de nombreuses exécutions. Définissez `RUN_BENCHMARK` à `True` pour la lancer. Les fichiers des instances sont mis en cache dans `knapsack-data` et les résultats sont écrits dans un nouveau fichier `knapsack_benchmark_seeded.csv`, en conservant les anciens fichiers de sortie. Une exécution ordinaire de toutes les cellules lance l’exemple principal sans télécharger cette collection.

Code

``` python
from pathlib import Path
import requests

BASE_URL = "https://pages.mtu.edu/~kreher/cages/data/knapsack/"

def read_knapsack_data(filename, cache_dir=Path("knapsack-data")):
    """Lire une instance de référence en cache et la télécharger à la première utilisation."""
    path = cache_dir / filename
    if not path.exists():
        response = requests.get(BASE_URL + filename, timeout=30)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text)
    lines = path.read_text().strip().splitlines()
    num_items = int(lines[0])
    values = np.array(list(map(int, lines[1].split())))
    weights = np.array(list(map(int, lines[2].split())))
    capacity = int(lines[3])
    if len(values) != num_items or len(weights) != num_items:
        raise ValueError("Le nombre d’objets de l’instance ne correspond pas à ses données.")
    return values, weights, capacity


def benchmark_instances(filenames, seeds, run_settings):
    """Retourner les références déterministes et les exécutions individuelles d’AG avec graines."""
    rows = []
    evaluations = run_settings["pop_size"] * (run_settings["num_generations"] + 1)
    for filename in filenames:
        values, weights, capacity = read_knapsack_data(filename)
        for name, method in greedy_methods.items():
            solution, value, weight = method(weights, values, capacity)
            rows.append({
                "Instance": filename, "Method": name, "Seed": None,
                "Value": value, "Weight": weight, "Capacity": capacity,
                "GA fitness evaluations": None,
            })
        for seed in seeds:
            solution, value, weight, average_history, best_history = genetic_algorithm(
                weights, values, capacity, rng=np.random.default_rng(seed), **run_settings)
            rows.append({
                "Instance": filename, "Method": "GA", "Seed": seed,
                "Value": value, "Weight": weight, "Capacity": capacity,
                "GA fitness evaluations": evaluations,
            })
    return pd.DataFrame(rows)
```

Code

``` python
datasets = [
    "ks_8a.dat", "ks_8b.dat", "ks_8c.dat", "ks_8d.dat", "ks_8e.dat",
    "ks_12a.dat", "ks_12b.dat", "ks_12c.dat", "ks_12d.dat", "ks_12e.dat",
    "ks_16a.dat", "ks_16b.dat", "ks_16c.dat", "ks_16d.dat", "ks_16e.dat",
    "ks_20a.dat", "ks_20b.dat", "ks_20c.dat", "ks_20d.dat", "ks_20e.dat",
    "ks_24a.dat", "ks_24b.dat", "ks_24c.dat", "ks_24d.dat", "ks_24e.dat",
]
RUN_BENCHMARK = False

if RUN_BENCHMARK:
    benchmark_results = benchmark_instances(datasets, seeds, run_settings)
    benchmark_results.to_csv("knapsack_benchmark_seeded.csv", index=False)
    print(benchmark_results.groupby(["Instance", "Method"])["Value"].agg(
        ["count", "median", "min", "max"]))
```

Comparez les algorithmes sur chaque instance plutôt que de moyenner des valeurs brutes provenant d’instances d’échelles différentes. Présentez les distributions des résultats de l’AG et les budgets d’évaluations. Le tri glouton et une évaluation de la fonction d’adaptation d’un AG sont des opérations différentes ; la colonne des évaluations de l’AG ne mesure donc pas le travail des méthodes gloutonnes. Une affirmation générale de supériorité exige un protocole de comparaison explicite et des observations allant au-delà d’une seule exécution gagnante.
