# Échecs : jeu aléatoire et recherche alpha–bêta

Un carnet complémentaire sur la recherche adversariale pour la présentation 22

Auteur·rice

Marcel Turcotte

Ce carnet facultatif d’étude autonome accompagne la [présentation 22](slides.llms.md). Nous comparons un **joueur aléatoire** à une **recherche alpha–bêta à profondeur limitée**, en utilisant un décompte pondéré des pièces pour évaluer les positions non terminales. Nous étudions ensuite, dans cet ordre, l’ordre des coups, la profondeur de recherche, un budget de temps facultatif et une limite de l’heuristique fondée sur le matériel.

Le [carnet de la présentation 16](../../lectures/16/chess-search.llms.md) utilisait les règles de déplacement des échecs pour un problème à un seul joueur : les Blancs jouaient à répétition et les Noirs ne répondaient jamais. Ici, les deux joueurs choisissent leurs coups, les rois sont présents et les règles habituelles des coups légaux s’appliquent. Les réponses possibles de l’adversaire font partie de la recherche.

À la fin, nous pourrons :

- distinguer l’utilité d’une partie terminée d’une évaluation heuristique;
- expliquer comment l’anticipation des coups modifie une décision;
- comparer l’ordre des coups à position et profondeur fixes;
- comparer des joueurs de profondeurs différentes dans les deux couleurs;
- utiliser l’approfondissement itératif pour choisir un coup dans un budget de temps;
- identifier les informations absentes du décompte du matériel;
- interpréter les résultats et le coût du calcul sans prétendre jouer de façon optimale.

## Les notions d’échecs nécessaires

La bibliothèque fournit les coups légaux et reconnaît les fins de partie. Les expériences utilisent quelques termes d’échecs :

| Terme | Signification |
|----|----|
| Prise (capture) | Retirer une pièce adverse en jouant un coup légal. |
| Matériel (material) | Les pièces qu’un joueur possède encore, comptées selon leur poids. |
| Échec (check) | Un roi est attaqué. |
| Échec et mat (checkmate) | Un roi est attaqué et aucun coup légal ne permet de le sauver. L’autre joueur gagne. |
| Pat (stalemate) | Un joueur n’a aucun coup légal, mais son roi n’est pas attaqué. La partie est nulle. |

Les Blancs jouent en premier, puis les Noirs. Les algorithmes peuvent jouer l’une ou l’autre couleur. Les cases sont désignées par une colonne (`a` à `h`) et une rangée (`1` à `8`), comme indiqué sur les échiquiers. Par exemple, `d8` désigne une case.

## Préparation

Ce carnet s’exécute indépendamment de celui de la présentation. Dans votre environnement Python, installez les dépendances une seule fois, puis sélectionnez le noyau de cet environnement. Le paquet nommé `chess` fournit la bibliothèque `python-chess`.

``` bash
python -m pip install chess resvg-py ipykernel
```

``` python
from dataclasses import dataclass
from itertools import combinations
import math
import random
from time import perf_counter

import chess
import chess.svg
import resvg_py
from IPython.display import Image, display

SEED = 4106
```

Affichage des échiquiers et des tableaux compacts

``` python
def board_image(position, size=360, lastmove=None):
    """Retourne un PNG, comme dans le carnet de la présentation 16."""
    svg = chess.svg.board(board=position, size=size, lastmove=lastmove)
    png = resvg_py.svg_to_bytes(svg_string=svg)
    return Image(data=png, width=size)


def boards_image(positions, size=240, gap=12):
    """Affiche ensemble des échiquiers étiquetés dans un PNG compact."""
    width = len(positions) * (size + gap) - gap
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{size + 32}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for index, (name, position) in enumerate(positions.items()):
        x = index * (size + gap)
        parts.append(
            f'<text x="{x + size / 2}" y="21" '
            f'font-family="sans-serif" font-size="17" '
            f'text-anchor="middle">{name}</text>'
        )
        board_svg = chess.svg.board(board=position, size=size)
        parts.append(
            board_svg.replace('<svg ', f'<svg x="{x}" y="32" ', 1)
        )
    parts.append('</svg>')
    png = resvg_py.svg_to_bytes(svg_string="".join(parts))
    return Image(data=png, width=width)


def describe_move(position, move):
    """Nomme la pièce et les cases sans notation échiquéenne."""
    piece = position.piece_at(move.from_square)
    piece_names = {
        chess.PAWN: "pion", chess.KNIGHT: "cavalier",
        chess.BISHOP: "fou", chess.ROOK: "tour",
        chess.QUEEN: "dame", chess.KING: "roi",
    }
    name = piece_names[piece.piece_type]
    start = chess.square_name(move.from_square)
    end = chess.square_name(move.to_square)
    action = "prend" if position.is_capture(move) else "vers"
    description = f"{name} {start} {action} {end}"
    if move.promotion:
        description += f", promotion en {piece_names[move.promotion]}"
    return description


def print_table(rows, columns):
    """Affiche un tableau conservé dans le carnet et le PDF."""
    widths = [len(column) for column in columns]
    for row in rows:
        for index, column in enumerate(columns):
            widths[index] = max(widths[index], len(str(row[column])))

    def line(values):
        return " | ".join(
            str(value).ljust(width)
            for value, width in zip(values, widths)
        )

    print(line(columns))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(line([row[column] for column in columns]))
```

## Que doit évaluer la recherche?

Tous les scores utilisent **le point de vue des Blancs** : les Blancs maximisent et les Noirs minimisent. Cela correspond au point de vue fixe de X dans la présentation 22.

Pour les positions non terminales, nous comptons le matériel de chaque camp à l’aide de valeurs conventionnelles et approximatives. Les scores sont exprimés en unités de pion : un pion a un poids de 1.

| Pièce | Pion | Cavalier | Fou | Tour | Dame |
|-------|-----:|---------:|----:|-----:|-----:|
| Poids |    1 |        3 |   3 |    5 |    9 |

Si N_W(p,s) et N_B(p,s) comptent les pièces de type p, notre heuristique est

h_W(s)=\sum_p w_p\bigl(N_W(p,s)-N_B(p,s)\bigr).

Ces poids constituent une référence simple, et non une mesure exacte de la force d’une position. Les rois sont omis : ils ne peuvent pas être capturés dans une partie légale, et l’échec et mat est traité comme une issue terminale.

``` python
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material_score(position):
    """Matériel pondéré des Blancs moins celui des Noirs."""
    return sum(
        weight * (
            len(position.pieces(piece_type, chess.WHITE))
            - len(position.pieces(piece_type, chess.BLACK))
        )
        for piece_type, weight in PIECE_VALUES.items()
    )


assert material_score(chess.Board()) == 0
```

**Le matériel seul permet-il de distinguer une pièce active d’une pièce inactive?** Qu’en est-il de deux positions qui comportent les mêmes pièces, mais où la sécurité des rois diffère? Gardez ces limites à l’esprit en interprétant les parties.

Un score non terminal de **zéro signifie un matériel pondéré égal**, et non une partie nulle. Un score de **+9 signifie que les Blancs ont un avantage de neuf unités de pion**, et non qu’ils sont certains de gagner. Les issues terminales sont traitées séparément ci-dessous.

## Utilité terminale et limite de profondeur

Un **demi-coup** (*ply*) est un coup joué par un seul joueur. La profondeur 2 considère notre coup et la réponse de l’adversaire. Elle ne signifie pas deux coups de chaque joueur.

| Point d’arrêt de la recherche | Score retourné, du point de vue des Blancs |
|----|----|
| Les Blancs gagnent | +1000 |
| Les Noirs gagnent | -1000 |
| Partie nulle | 0 |
| Limite de profondeur dans une position non terminale | Matériel pondéré, h_W(s) |

Les scores de victoire et de défaite dominent tout score matériel possible. Leur grandeur est une convention d’utilité, et non une prédiction du nombre de pièces qui seront gagnées. **Vérifiez l’issue terminale avant d’appliquer la limite de profondeur.** Un échec et mat à l’horizon reste un échec et mat.

Nous utilisons `position.outcome()` pour demander à la bibliothèque si la partie est terminée. Les mêmes règles de fin de partie s’appliquent à la recherche et aux parties jouées. L’[annexe](#game-ending-rules) précise les règles de partie nulle.

La fonction auxiliaire ci-dessous propose trois **ordres des coups** : l’ordre généré par la bibliothèque, un mélange aléatoire avec une graine fixe et les prises avant les autres coups. Elle modifie le premier coup légal examiné, et non les coups autorisés. Nous comparerons ces ordres après le tournoi de référence.

Ordres généré, mélangé et avec priorité aux prises

``` python
def ordered_moves(position, ordering, rng, shuffle=False):
    """Ordonne les coups légaux sans modifier la position."""
    moves = list(position.legal_moves)
    if shuffle or ordering == "shuffled":
        rng.shuffle(moves)
    if ordering == "captures":
        moves.sort(key=position.is_capture, reverse=True)
    return moves
```

``` python
WIN_SCORE = 1000


@dataclass
class SearchStats:
    nodes: int = 0
    evaluations: int = 0


class SearchTimeout(Exception):
    """Arrête une itération en conservant ses décomptes de travail."""
    def __init__(self, stats):
        super().__init__("Le budget de temps de recherche est épuisé.")
        self.stats = stats


def alpha_beta(
    position, depth, alpha, beta, evaluate, stats,
    ordering="generated", rng=None, deadline=None,
):
    """Retourne une valeur à profondeur limitée pour les Blancs."""
    if deadline is not None and perf_counter() >= deadline:
        raise SearchTimeout(stats)
    stats.nodes += 1
    outcome = position.outcome()
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return WIN_SCORE if outcome.winner == chess.WHITE else -WIN_SCORE

    if depth == 0:
        stats.evaluations += 1
        return evaluate(position)

    if position.turn == chess.WHITE:
        value = -math.inf
        for move in ordered_moves(position, ordering, rng):
            position.push(move)
            try:
                child_value = alpha_beta(
                    position, depth - 1, alpha, beta, evaluate, stats,
                    ordering, rng, deadline,
                )
            finally:
                position.pop()
            value = max(value, child_value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value

    value = math.inf
    for move in ordered_moves(position, ordering, rng):
        position.push(move)
        try:
            child_value = alpha_beta(
                position, depth - 1, alpha, beta, evaluate, stats,
                ordering, rng, deadline,
            )
        finally:
            position.pop()
        value = min(value, child_value)
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value
```

`push()` applique un coup; le `pop()` correspondant rétablit l’état précédent. Cela évite de copier l’échiquier à chaque nœud et conserve l’historique nécessaire aux règles de répétition. Les blocs `finally` rétablissent l’échiquier même lorsqu’une limite de temps interrompt la recherche. Avec `deadline=None`, les exemples à profondeur fixe n’ont pas de limite de temps; l’expérience facultative de budget de temps utilise ce paramètre. Contrairement au problème à un seul joueur, la position des pièces ne constitue pas à elle seule un état complet : le joueur au trait, les droits de roque, les informations de prise en passant, les compteurs de coups et l’historique pertinent peuvent modifier les possibilités futures.

Alpha et bêta sont transmis aux appels récursifs. Seule la racine commence avec une fenêtre non bornée. L’ordre choisi s’applique dans tout l’arbre. La recherche ne réutilise pas les résultats de visites antérieures d’une position et ne dépasse pas la profondeur configurée.

## Deux joueurs, une interface de choix de coup

Les deux joueurs implémentent `select_move(position)`. Cette méthode retourne un coup et quelques statistiques sans modifier la position fournie.

Le joueur aléatoire choisit uniformément parmi les coups légaux. Le joueur alpha–bêta évalue chaque coup à la racine, sauf lorsqu’une recherche prouve que certains de ses descendants ne sont pas pertinents. Dans les parties, il mélange les coups de la **racine** avec son propre générateur initialisé par une graine avant d’appliquer l’ordre choisi. Il conserve le premier coup strictement meilleur. Lorsque les prises sont prioritaires, le mélange fait varier les égalités dans les groupes de prises et d’autres coups. Les comparaisons contrôlées désactivent ce mélange supplémentaire à la racine.

Joueurs aléatoire et alpha–bêta

``` python
@dataclass
class MoveChoice:
    move: chess.Move
    value: float | None = None
    nodes: int = 0
    evaluations: int = 0


class RandomPlayer:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def select_move(self, position):
        """Choisit un coup sans modifier la position non terminale."""
        moves = list(position.legal_moves)
        return MoveChoice(self.rng.choice(moves))


class AlphaBetaPlayer:
    def __init__(
        self, seed, depth=2, evaluate=material_score,
        ordering="generated", shuffle_root=True,
    ):
        if depth < 1:
            raise ValueError("La profondeur minimale est un demi-coup.")
        if ordering not in ("generated", "shuffled", "captures"):
            raise ValueError("Ordre des coups inconnu.")
        self.rng = random.Random(seed)
        self.depth = depth
        self.evaluate = evaluate
        self.ordering = ordering
        self.shuffle_root = shuffle_root

    def select_move(self, position, deadline=None):
        """Explore une position non terminale sans la modifier."""
        moves = ordered_moves(
            position, self.ordering, self.rng, self.shuffle_root
        )
        maximizing = position.turn == chess.WHITE
        best_value = -math.inf if maximizing else math.inf
        best_move = None
        alpha, beta = -math.inf, math.inf
        stats = SearchStats(nodes=1)  # Inclure la racine.

        for move in moves:
            position.push(move)
            try:
                value = alpha_beta(
                    position, self.depth - 1, alpha, beta,
                    self.evaluate, stats, self.ordering, self.rng,
                    deadline,
                )
            finally:
                position.pop()

            if (maximizing and value > best_value) or (
                not maximizing and value < best_value
            ):
                best_value, best_move = value, move

            if maximizing:
                alpha = max(alpha, best_value)
            else:
                beta = min(beta, best_value)

        return MoveChoice(
            best_move, best_value, stats.nodes, stats.evaluations
        )
```

L’argument `evaluate` permet de remplacer l’heuristique à la limite de profondeur. Les issues terminales et la règle de décision alpha–bêta restent indépendantes de ce choix.

## Prédiction : les Blancs doivent-ils prendre la tour?

Cette position contient **quatre pièces** : la dame blanche en `d1` et le roi blanc en `e1`, ainsi que la tour noire en `d8` et le roi noir en `e8`. **Que choisira une recherche à un demi-coup? Considérer une réponse de plus pourrait-il modifier ce choix?**

Construire la position à quatre pièces

``` python
trap = chess.Board("3rk3/8/8/8/8/8/8/3QK3 w - - 0 1")
display(board_image(trap))
```

![](chess-tournament_files/figure-html/lookahead-position-output-1.png)

``` python
lookahead_results = []
for depth in (1, 2):
    player = AlphaBetaPlayer(seed=SEED, depth=depth)
    choice = player.select_move(trap)
    lookahead_results.append({
        "plies": depth,
        "move": describe_move(trap, choice.move),
        "value": choice.value,
        "nodes": choice.nodes,
    })

print_table(lookahead_results, ["plies", "move", "value", "nodes"])
```

    plies | move             | value | nodes
    ------+------------------+-------+------
    1     | dame d1 prend d8 | 9     | 21   
    2     | dame d1 vers a4  | 4     | 44   

À la profondeur 1, la dame blanche va directement de `d1` à `d8` et prend la tour noire. Les pièces restantes donnent aux Blancs un avantage apparent de 9. Considérer une réponse de plus révèle le problème : le roi noir peut passer de la case voisine `e8` à `d8` et prendre la dame blanche. Il ne reste que les rois, et la bibliothèque reconnaît une partie nulle. Garder à la fois la dame et la tour sur l’échiquier permet plutôt de conserver l’avantage des Blancs de 9-5=4.

La recherche plus profonde n’a pas modifié l’heuristique. Elle l’applique après avoir considéré la réponse adverse. Un problème semblable peut survenir à tout horizon fixe lorsqu’une continuation importante se trouve juste au-delà.

Les vérifications repliées utilisent aussi une position à **neuf pièces** où un coup gagne par échec et mat, dans les deux orientations de couleurs, ainsi qu’un pat à **trois pièces**. Ce sont des vérifications individuelles de correction, et non des parties de tournoi.

Vérifier les signes, les issues et la restauration des états

``` python
assert material_score(trap) == 4
assert material_score(trap.mirror()) == -4
assert lookahead_results[0]["move"] == "dame d1 prend d8"
assert lookahead_results[0]["value"] == 9
assert lookahead_results[1]["value"] == 4

mate_in_one = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
for position in (mate_in_one, mate_in_one.mirror()):
    initial_fen = position.fen()
    initial_history = list(position.move_stack)
    moving_colour = position.turn
    choice = AlphaBetaPlayer(seed=SEED, depth=1).select_move(position)
    assert position.fen() == initial_fen
    assert position.move_stack == initial_history
    position.push(choice.move)
    assert position.outcome().winner == moving_colour
    expected = WIN_SCORE if moving_colour == chess.WHITE else -WIN_SCORE
    assert alpha_beta(
        position, 0, -math.inf, math.inf, material_score, SearchStats()
    ) == expected

stalemate = chess.Board("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1")
assert material_score(stalemate) == 9
assert alpha_beta(
    stalemate, 0, -math.inf, math.inf, material_score, SearchStats()
) == 0
print("Vérifications de recherche réussies.")
```

    Vérifications de recherche réussies.

## Jouer une partie

Le gestionnaire alterne les tours et s’arrête à une issue automatique ou après `max_plies` **demi-coups supplémentaires** à partir de la position de départ. Atteindre cette limite expérimentale produit une partie **inachevée**, notée `*`. Un avantage matériel à ce moment n’est pas une victoire aux échecs.

Nous comptons les appels récursifs de recherche, y compris les racines, les positions terminales et les états répétés. Les évaluations heuristiques comptent seulement les états non terminaux à la limite de profondeur. Le joueur aléatoire n’effectue aucune recherche récursive; ses compteurs de recherche sont donc nuls.

Alterner les coups et consigner le résultat et le coût du calcul

``` python
def play_game(start, white, black, max_plies=120):
    position = start.copy()  # Conserver l’historique de l’ouverture.
    players = {chess.WHITE: white, chess.BLACK: black}
    totals = {
        colour: {
            "moves": 0, "nodes": 0,
            "evaluations": 0, "seconds": 0.0,
        }
        for colour in players
    }
    plies = 0
    for _ in range(max_plies):
        if position.outcome() is not None:
            break
        colour = position.turn
        before = perf_counter()
        choice = players[colour].select_move(position)
        totals[colour]["seconds"] += perf_counter() - before
        totals[colour]["moves"] += 1
        totals[colour]["nodes"] += choice.nodes
        totals[colour]["evaluations"] += choice.evaluations
        assert choice.move in position.legal_moves
        position.push(choice.move)
        plies += 1

    outcome = position.outcome()
    record = {
        "result": outcome.result() if outcome else "*",
        "reason": (
            outcome.termination.name.lower().replace("_", " ")
            if outcome else "limite de coups"
        ),
        "winner": outcome.winner if outcome else None,
        "plies": plies,
        "white_moves": totals[chess.WHITE]["moves"],
        "black_moves": totals[chess.BLACK]["moves"],
        "white_nodes": totals[chess.WHITE]["nodes"],
        "black_nodes": totals[chess.BLACK]["nodes"],
        "white_evaluations": totals[chess.WHITE]["evaluations"],
        "black_evaluations": totals[chess.BLACK]["evaluations"],
        "white_seconds": totals[chess.WHITE]["seconds"],
        "black_seconds": totals[chess.BLACK]["seconds"],
        "start_fen": start.fen(),
    }
    return record, position
```

## Un petit tournoi

**Prédiction :** anticiper les coups permettra-t-il toujours de battre le jeu aléatoire? Conserver des pièces de plus grande valeur suffit-il pour gagner par échec et mat?

Nous comparons deux joueurs informatiques. `Aléatoire` choisit au hasard un coup autorisé. `AB-matériel` utilise la recherche alpha–bêta et le décompte pondéré des pièces. À la profondeur 2, il considère à chaque tour son coup candidat et la réponse possible de l’adversaire.

Nous utilisons trois échiquiers de départ qui possèdent chacun **les 32 pièces**. Chaque échiquier sert deux fois, en échangeant les couleurs des algorithmes. **Les Blancs jouent en premier**; les couleurs désignent des rôles dans la partie, et non des algorithmes particuliers.

| Échiquier de départ | Aléatoire joue les Blancs; alpha–bêta joue les Noirs | Alpha–bêta joue les Blancs; Aléatoire joue les Noirs |
|----|----|----|
| Initiale | Partie 1 | Partie 2 |
| Jeu ouvert | Partie 3 | Partie 4 |
| Pion dame | Partie 5 | Partie 6 |

Cela produit **six parties**, soit une partie pour chaque attribution échiquier/couleurs. Il n’y a pas de répétition supplémentaire dans cette première expérience. Les trois échiquiers apportent de la variété, sans constituer un échantillon représentatif du jeu d’échecs.

| Paramètre | Signification |
|----|----|
| `SEARCH_DEPTH = 2` | Considérer un coup candidat et une réponse adverse. |
| `MAX_PLIES = 120` | Autoriser au plus 120 coups individuels supplémentaires au total, en comptant les deux joueurs. |

Chaque partie crée de nouveaux joueurs avec des graines aléatoires fixes et indépendantes. Ces graines déterminent les choix du joueur aléatoire et le départage des égalités du joueur effectuant une recherche. Réexécuter la même configuration reproduit les six mêmes parties et les mêmes décomptes de recherche; les temps écoulés varient.

``` python
SEARCH_DEPTH = 2
MAX_PLIES = 120
```

La préparation repliée crée les échiquiers de départ et les fonctions servant à créer de nouveaux joueurs. Les séquences d’ouverture préparent simplement les échiquiers affichés ci-dessous; les algorithmes choisissent les coups suivants.

Positions de départ et fonctions de création de joueurs

``` python
OPENINGS = {
    "Initiale": (),
    "Jeu ouvert": ("e2e4", "e7e5", "g1f3", "b8c6"),
    "Pion dame": ("d2d4", "d7d5", "c2c4", "e7e6"),
}

PLAYER_FACTORIES = {
    "Aléatoire": RandomPlayer,
    "AB-matériel": lambda seed: AlphaBetaPlayer(
        seed=seed, depth=SEARCH_DEPTH, evaluate=material_score
    ),
}
```

### Nos trois échiquiers de départ

Les trois échiquiers possèdent **32 pièces**, et **les Blancs ont le trait**. Dans les deux derniers, chaque camp a déjà joué deux coups prédéterminés. Aucune pièce n’a été prise. Les joueurs informatiques prennent la relève à partir de ces positions.

Construire et afficher les trois échiquiers de départ

``` python
starting_positions = {}
for name, opening_moves in OPENINGS.items():
    position = chess.Board()
    for move in opening_moves:
        position.push_uci(move)
    assert len(position.piece_map()) == 32
    assert position.turn == chess.WHITE
    starting_positions[name] = position

display(boards_image(starting_positions))
```

![Trois échiquiers étiquetés comportant chacun les 32 pièces.](chess-tournament_files/figure-html/starting-boards-output-1.png)

- **Initiale :** la position initiale habituelle; aucun coup n’a été joué.
- **Jeu ouvert :** une position classique d’**ouverture du cavalier roi** (*King’s Knight Opening*). Chaque camp a avancé un pion et déplacé un cavalier. [Classification des ouvertures de Lichess](https://github.com/lichess-org/chess-openings/blob/master/c.tsv).
- **Pion dame :** le **gambit dame refusé** (*Queen’s Gambit Declined*). Chaque camp a avancé deux pions. [Classification des ouvertures de Lichess](https://github.com/lichess-org/chess-openings/blob/master/d.tsv).

Les noms des ouvertures servent d’étiquettes pour ces échiquiers de départ. Les comparaisons ne nécessitent aucune connaissance de la théorie des ouvertures.

Le gestionnaire ci-dessous joue chaque paire avec échange des couleurs. Une fonction de création de joueur retourne un nouveau joueur avec sa propre graine pour chaque partie.

Jouer chaque paire dans les deux couleurs depuis chaque position

``` python
def run_tournament(openings, factories, seed, max_plies):
    records, final_positions = [], []
    for opening_index, opening_name in enumerate(openings):
        start = chess.Board()
        for move in openings[opening_name]:
            start.push_uci(move)

        pairings = combinations(factories, 2)
        for pair_index, (first, second) in enumerate(pairings):
            for leg, (white_name, black_name) in enumerate(
                ((first, second), (second, first))
            ):
                game_seed = (
                    seed + 1000 * opening_index + 10 * pair_index + leg
                )
                white = factories[white_name](seed=2 * game_seed)
                black = factories[black_name](seed=2 * game_seed + 1)
                record, final_position = play_game(
                    start, white, black, max_plies
                )
                record.update({
                    "opening": opening_name,
                    "white": white_name,
                    "black": black_name,
                    "seed": game_seed,
                })
                records.append(record)
                final_positions.append(final_position)

    return records, final_positions
```

### Lire les résultats

Les codes de résultat désignent **les Blancs et les Noirs**, et non les noms des algorithmes :

| Résultat  | Signification                                         |
|-----------|-------------------------------------------------------|
| `1-0`     | Les Blancs ont gagné.                                 |
| `0-1`     | Les Noirs ont gagné.                                  |
| `1/2-1/2` | La partie est nulle.                                  |
| `*`       | L’expérience s’est arrêtée avant la fin de la partie. |

Par exemple, si les Blancs sont `Aléatoire`, les Noirs `AB-matériel` et le résultat `0-1`, **alpha–bêta a gagné**. Le motif `limite de coups` indique que la partie a atteint notre limite expérimentale : elle est inachevée, et non nulle.

Les intitulés techniques des colonnes sont conservés dans le code : `opening` indique la position de départ, `white` et `black` les joueurs, `result` le résultat, `reason` le motif d’arrêt et `plies` le nombre de demi-coups.

``` python
before = perf_counter()
records, final_positions = run_tournament(
    OPENINGS, PLAYER_FACTORIES, seed=SEED, max_plies=MAX_PLIES
)
print_table(
    records, ["opening", "white", "black", "result", "reason", "plies"]
)
print(f"\nDurée du tournoi : {perf_counter() - before:.2f} secondes")
```

    opening    | white       | black       | result | reason    | plies
    -----------+-------------+-------------+--------+-----------+------
    Initiale   | Aléatoire   | AB-matériel | 0-1    | checkmate | 36   
    Initiale   | AB-matériel | Aléatoire   | 1-0    | checkmate | 57   
    Jeu ouvert | Aléatoire   | AB-matériel | 0-1    | checkmate | 30   
    Jeu ouvert | AB-matériel | Aléatoire   | 1-0    | checkmate | 69   
    Pion dame  | Aléatoire   | AB-matériel | 0-1    | checkmate | 118  
    Pion dame  | AB-matériel | Aléatoire   | 1-0    | checkmate | 41   

    Durée du tournoi : 0.45 secondes

### Résultats et travail de recherche

Une partie inachevée est comptée séparément et ne rapporte aucun point de partie terminée. Parmi les parties terminées, une victoire rapporte un point et une nulle un demi-point. Comparez le nombre de parties terminées ainsi que les points. Les colonnes `wins`, `draws`, `losses` et `unfinished` comptent respectivement les victoires, les nulles, les défaites et les parties inachevées.

Résumer les résultats et le travail de recherche par joueur

``` python
def summarize_tournament(records, names):
    """Distingue les issues, les arrêts et le coût de recherche."""
    standings, effort = [], []
    for name in names:
        row = {
            "player": name, "wins": 0, "draws": 0,
            "losses": 0, "unfinished": 0,
        }
        moves, nodes, evaluations, seconds = 0, 0, 0, 0.0
        for record in records:
            if name not in (record["white"], record["black"]):
                continue
            side = "white" if record["white"] == name else "black"
            colour = chess.WHITE if side == "white" else chess.BLACK
            moves += record[f"{side}_moves"]
            nodes += record[f"{side}_nodes"]
            evaluations += record[f"{side}_evaluations"]
            seconds += record[f"{side}_seconds"]
            if record["result"] == "*":
                row["unfinished"] += 1
            elif record["winner"] is None:
                row["draws"] += 1
            elif record["winner"] == colour:
                row["wins"] += 1
            else:
                row["losses"] += 1
        row["points"] = row["wins"] + 0.5 * row["draws"]
        standings.append(row)
        effort.append({
            "player": name,
            "moves": moves,
            "nodes": nodes,
            "evals": evaluations,
            "seconds": round(seconds, 3),
            "ms/move": round(1000 * seconds / moves, 3) if moves else 0,
        })
    return standings, effort
```

``` python
standings, effort = summarize_tournament(records, PLAYER_FACTORIES)
print_table(
    standings,
    ["player", "wins", "draws", "losses", "unfinished", "points"],
)
print()
print_table(
    effort,
    ["player", "moves", "nodes", "evals", "seconds", "ms/move"],
)
```

    player      | wins | draws | losses | unfinished | points
    ------------+------+-------+--------+------------+-------
    Aléatoire   | 0    | 0     | 6      | 0          | 0.0   
    AB-matériel | 6    | 0     | 0      | 0          | 6.0   

    player      | moves | nodes | evals | seconds | ms/move
    ------------+-------+-------+-------+---------+--------
    Aléatoire   | 174   | 0     | 0     | 0.003   | 0.018  
    AB-matériel | 177   | 29729 | 23189 | 0.44    | 2.486  

Ici, `nodes` compte les appels récursifs de recherche et `evals` les évaluations non terminales à la limite de profondeur. `ms/move` est le temps moyen de choix d’un coup en millisecondes.

Il s’agit d’observations tirées d’une petite expérience fixe, et non d’une estimation Elo ou d’une garantie contre tous les adversaires. Les totaux de recherche décrivent les décisions prises dans ces parties, où les joueurs ont rencontré des positions différentes. Ce n’est pas une mesure contrôlée de l’efficacité de l’élagage.

## Examiner la première partie

Nous affichons les échiquiers initial et final de la première partie prévue, quelle que soit son issue. Cela réutilise une partie enregistrée, sans en jouer une nouvelle. Comparez les pièces restantes et lisez le résultat indiqué. L’[annexe](#complete-game-record) conserve son relevé complet pour les personnes qui souhaitent examiner les coups individuels.

Afficher les échiquiers initial et final de la première partie

``` python
example = records[0]
final_position = final_positions[0]
print(f"Blancs : {example['white']}; Noirs : {example['black']}")
print("Position de départ :")
display(board_image(chess.Board(example["start_fen"])))
print(f"Position finale : {example['result']} ({example['reason']})")
last_move = final_position.peek() if final_position.move_stack else None
display(board_image(final_position, lastmove=last_move))
```

    Blancs : Aléatoire; Noirs : AB-matériel
    Position de départ :

![](chess-tournament_files/figure-html/inspect-game-output-2.png)

    Position finale : 0-1 (checkmate)

![](chess-tournament_files/figure-html/inspect-game-output-4.png)

## L’ordre des coups change-t-il la réponse ou le travail?

Nous gardons maintenant **la position, la profondeur et la fonction d’évaluation fixes**, en modifiant l’ordre dans lequel alpha–bêta examine les coups.

**Prédiction :** quelles quantités devraient être identiques : la valeur, le coup choisi, le nombre de nœuds visités et le temps écoulé?

Les trois ordres sont :

- `generated` : l’ordre des coups légaux de la bibliothèque;
- `shuffled` : un mélange avec une graine fixe à chaque nœud développé;
- `captures` : les prises avant les autres coups, en conservant l’ordre de la bibliothèque dans chaque groupe.

Une recherche avec un ordre mélangé utilise toujours alpha–bêta pour choisir un coup. Elle diffère du joueur aléatoire, qui sélectionne un coup légal sans recherche. Pour cette comparaison, `shuffle_root=False` désactive le mélange supplémentaire à la racine utilisé dans les parties; chaque ordre nommé s’applique donc aussi à la racine.

### Mêmes positions, même profondeur

`Initiale` possède les **32 pièces** sur leurs cases initiales habituelles. `Centre` possède aussi les **32 pièces**, après que chaque camp a avancé un pion et déplacé un cavalier et un fou. `Piège` réutilise l’exemple de la dame et de la tour à **quatre pièces**. Chaque ligne est une recherche, et non une partie jouée ou une moyenne de recherches répétées.

``` python
centre = chess.Board()
for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"):
    centre.push_uci(uci)

ORDERING_POSITIONS = {
    "Initiale": chess.Board(),
    "Centre": centre,
    "Piège": trap.copy(),
}
ORDERING_DEPTH = 3
```

Comparer trois ordres sur les mêmes positions

``` python
ordering_rows = []
for name, position in ORDERING_POSITIONS.items():
    values = []
    for ordering in ("generated", "shuffled", "captures"):
        player = AlphaBetaPlayer(
            seed=SEED, depth=ORDERING_DEPTH,
            ordering=ordering, shuffle_root=False,
        )
        before = perf_counter()
        choice = player.select_move(position)
        elapsed = perf_counter() - before
        values.append(choice.value)
        ordering_rows.append({
            "position": name,
            "order": ordering,
            "move": describe_move(position, choice.move),
            "value": choice.value,
            "nodes": choice.nodes,
            "evals": choice.evaluations,
            "ms": round(1000 * elapsed, 2),
        })
    assert len(set(values)) == 1

print_table(
    ordering_rows,
    ["position", "order", "move", "value", "nodes", "evals", "ms"],
)
```

    position | order     | move                | value | nodes | evals | ms   
    ---------+-----------+---------------------+-------+-------+-------+------
    Initiale | generated | cavalier g1 vers h3 | 0     | 581   | 519   | 6.93 
    Initiale | shuffled  | pion b2 vers b3     | 0     | 545   | 484   | 6.86 
    Initiale | captures  | cavalier g1 vers h3 | 0     | 581   | 519   | 7.02 
    Centre   | generated | fou c4 vers d5      | 1     | 2500  | 2288  | 33.14
    Centre   | shuffled  | roi e1 vers f1      | 1     | 2432  | 2285  | 30.87
    Centre   | captures  | fou c4 vers d5      | 1     | 1495  | 1354  | 19.94
    Piège    | generated | dame d1 vers h5     | 4     | 913   | 816   | 11.85
    Piège    | shuffled  | dame d1 vers a4     | 4     | 706   | 648   | 9.95 
    Piège    | captures  | dame d1 vers h5     | 4     | 316   | 270   | 4.28 

La **valeur remontée est identique** pour les trois ordres dans chaque position. Plusieurs coups peuvent partager cette valeur, de sorte que le premier meilleur coup retourné peut changer. Le travail de recherche peut varier, car les options examinées plus tôt établissent des bornes qui permettent des coupures différentes.

Examiner les prises en premier est une heuristique d’ordre peu coûteuse, sans garantir moins de nœuds dans toutes les positions. Comparez le temps écoulé et les décomptes : établir l’ordre a aussi un coût. À profondeur fixe, l’ordre vise à économiser du travail tout en préservant la valeur minimax. Avec un budget de temps fixe, ces économies pourraient permettre une recherche plus profonde.

## Voir plus loin améliore-t-il le jeu?

L’ordre des coups modifie le travail nécessaire pour obtenir une valeur à profondeur fixe. Nous changeons maintenant **la profondeur elle-même**, en gardant fixes l’évaluation du matériel pondéré et la priorité aux prises.

**Prédiction :** une recherche plus profonde choisira-t-elle le même coup? Sa valeur indiquée doit-elle augmenter? Combien de calculs supplémentaires nécessitera-t-elle?

### Examiner une décision à plusieurs profondeurs

Le tableau suivant effectue une recherche à chacune des profondeurs 2, 3 et 4 depuis chacune de nos trois positions de départ. Ce sont **neuf recherches individuelles de coup**, et non neuf parties. Les trois positions conservent les 32 pièces, avec les Blancs au trait.

``` python
depth_rows = []
for name, opening_moves in OPENINGS.items():
    position = chess.Board()
    for move in opening_moves:
        position.push_uci(move)
    for depth in (2, 3, 4):
        player = AlphaBetaPlayer(
            seed=SEED, depth=depth, ordering="captures"
        )
        before = perf_counter()
        choice = player.select_move(position)
        seconds = perf_counter() - before
        depth_rows.append({
            "position": name,
            "plies": depth,
            "move": describe_move(position, choice.move),
            "value": choice.value,
            "nodes": choice.nodes,
            "evals": choice.evaluations,
            "ms": round(1000 * seconds, 1),
        })

print_table(
    depth_rows,
    ["position", "plies", "move", "value", "nodes", "evals", "ms"],
)
```

    position   | plies | move             | value | nodes | evals | ms   
    -----------+-------+------------------+-------+-------+-------+------
    Initiale   | 2     | pion b2 vers b3  | 0     | 60    | 39    | 1.0  
    Initiale   | 3     | pion b2 vers b3  | 0     | 581   | 519   | 7.6  
    Initiale   | 4     | pion b2 vers b3  | 0     | 1470  | 944   | 24.3 
    Jeu ouvert | 2     | pion d2 vers d3  | 0     | 116   | 88    | 1.9  
    Jeu ouvert | 3     | pion g2 vers g3  | 1     | 1149  | 986   | 16.7 
    Jeu ouvert | 4     | fou f1 vers b5   | 0     | 6283  | 4697  | 103.2
    Pion dame  | 2     | pion c4 prend d5 | 0     | 95    | 64    | 1.9  
    Pion dame  | 3     | dame d1 vers a4  | 1     | 1109  | 1005  | 15.1 
    Pion dame  | 4     | pion e2 vers e3  | -1    | 5006  | 3743  | 87.7 

Chaque profondeur évalue un arbre tronqué différent. La valeur indiquée n’est pas une mesure de précision du joueur. Augmenter la profondeur peut révéler une menace ou faire disparaître une occasion apparente; ni la valeur ni la force de jeu ne sont donc garanties de s’améliorer de façon monotone avec une heuristique imparfaite à la limite de profondeur.

Il existe aussi un **effet d’horizon pair/impair**. Du point de vue du joueur actuel, la profondeur 2 s’arrête après la réponse adverse, tandis que la profondeur 3 peut s’arrêter après notre prise suivante, mais avant la reprise adverse. Comparez les valeurs entre profondeurs avant d’interpréter un demi-coup de plus comme un progrès. Les profondeurs 2 et 4 se terminent toutes deux après une réponse adverse.

### Profondeur 2 contre profondeur 3

Le joueur aléatoire est une référence utile, mais discrimine peu les joueurs une fois que celui qui effectue une recherche gagne la plupart des parties. Nous comparons maintenant deux joueurs effectuant une recherche, avec **la même heuristique et la même règle d’ordre des coups**.

Nous utilisons les trois échiquiers de départ à 32 pièces, échangeons les couleurs et répétons avec des graines distinctes. Avec les deux répétitions prévues par défaut, cela donne **douze parties**. Chaque joueur recherche jusqu’à sa profondeur configurée à chaque tour. Augmentez `DEPTH_REPEATS` pour une expérience plus grande; réexécuter la même configuration reproduit les mêmes parties.

``` python
DEPTH_REPEATS = 2
```

Comparer les profondeurs avec échange de couleurs et graines distinctes

``` python
def compare_depths(shallow_depth, deep_depth, repeats):
    factories = {
        f"AB-d{shallow_depth}": lambda seed: AlphaBetaPlayer(
            seed=seed, depth=shallow_depth, ordering="captures"
        ),
        f"AB-d{deep_depth}": lambda seed: AlphaBetaPlayer(
            seed=seed, depth=deep_depth, ordering="captures"
        ),
    }
    match_records = []
    for repeat in range(repeats):
        repeat_seed = SEED + 10000 * (repeat + 1)
        batch, _ = run_tournament(
            OPENINGS, factories, seed=repeat_seed,
            max_plies=MAX_PLIES,
        )
        for record in batch:
            record["repeat"] = repeat + 1
        match_records.extend(batch)
    return match_records, factories
```

``` python
depth_records, depth_factories = compare_depths(2, 3, DEPTH_REPEATS)
print_table(
    depth_records,
    ["repeat", "opening", "white", "black", "result", "reason", "plies"],
)
depth_standings, depth_effort = summarize_tournament(
    depth_records, depth_factories
)
print()
print_table(
    depth_standings,
    ["player", "wins", "draws", "losses", "unfinished", "points"],
)
print()
print_table(
    depth_effort,
    [
        "player", "moves", "nodes", "evals", "seconds", "ms/move",
    ],
)
```

    repeat | opening    | white | black | result | reason          | plies
    -------+------------+-------+-------+--------+-----------------+------
    1      | Initiale   | AB-d2 | AB-d3 | *      | limite de coups | 120  
    1      | Initiale   | AB-d3 | AB-d2 | *      | limite de coups | 120  
    1      | Jeu ouvert | AB-d2 | AB-d3 | 0-1    | checkmate       | 40   
    1      | Jeu ouvert | AB-d3 | AB-d2 | 1-0    | checkmate       | 55   
    1      | Pion dame  | AB-d2 | AB-d3 | 0-1    | checkmate       | 118  
    1      | Pion dame  | AB-d3 | AB-d2 | 1-0    | checkmate       | 49   
    2      | Initiale   | AB-d2 | AB-d3 | 0-1    | checkmate       | 112  
    2      | Initiale   | AB-d3 | AB-d2 | *      | limite de coups | 120  
    2      | Jeu ouvert | AB-d2 | AB-d3 | 0-1    | checkmate       | 68   
    2      | Jeu ouvert | AB-d3 | AB-d2 | 1-0    | checkmate       | 89   
    2      | Pion dame  | AB-d2 | AB-d3 | 0-1    | checkmate       | 54   
    2      | Pion dame  | AB-d3 | AB-d2 | 1-0    | checkmate       | 53   

    player | wins | draws | losses | unfinished | points
    -------+------+-------+--------+------------+-------
    AB-d2  | 0    | 0     | 9      | 3          | 0.0   
    AB-d3  | 9    | 0     | 0      | 3          | 9.0   

    player | moves | nodes  | evals  | seconds | ms/move
    -------+-------+--------+--------+---------+--------
    AB-d2  | 497   | 46797  | 37206  | 0.823   | 1.655  
    AB-d3  | 501   | 903958 | 820543 | 13.072  | 26.092 

Le joueur plus profond bénéficie d’un horizon de recherche plus grand, qui nécessite généralement davantage de calculs. Interprétez les résultats avec le travail de recherche et le temps écoulé. Une partie inachevée reste inachevée, même si un camp a gagné du matériel. Ces quelques parties illustrent le compromis; elles n’établissent pas une cote Elo et ne garantissent pas que le joueur plus profond gagnera toujours.

### Expérience supplémentaire : profondeur 2 contre profondeur 4

L’interrupteur ci-dessous contrôle cette comparaison plus longue. Réglez `RUN_DEPTH_FOUR` sur `True` pour l’inclure, ou sur `False` pour la sauter. Les profondeurs 2 et 4 se terminent toutes deux après une réponse adverse. Le code complet de l’expérience reste disponible ci-dessous.

Activer l’expérience profondeur 2 contre profondeur 4

``` python
RUN_DEPTH_FOUR = True

if RUN_DEPTH_FOUR:
    deeper_records, deeper_factories = compare_depths(
        2, 4, DEPTH_REPEATS
    )
    print_table(
        deeper_records,
        [
            "repeat", "opening", "white", "black",
            "result", "reason", "plies",
        ],
    )
    deeper_standings, deeper_effort = summarize_tournament(
        deeper_records, deeper_factories
    )
    print()
    print_table(
        deeper_standings,
        ["player", "wins", "draws", "losses", "unfinished", "points"],
    )
    print()
    print_table(
        deeper_effort,
        [
            "player", "moves", "nodes", "evals", "seconds", "ms/move",
        ],
    )
else:
    print("Comparaison 2 contre 4 disponible, mais non exécutée.")
```

    repeat | opening    | white | black | result | reason          | plies
    -------+------------+-------+-------+--------+-----------------+------
    1      | Initiale   | AB-d2 | AB-d4 | 0-1    | checkmate       | 80   
    1      | Initiale   | AB-d4 | AB-d2 | *      | limite de coups | 120  
    1      | Jeu ouvert | AB-d2 | AB-d4 | *      | limite de coups | 120  
    1      | Jeu ouvert | AB-d4 | AB-d2 | 1-0    | checkmate       | 99   
    1      | Pion dame  | AB-d2 | AB-d4 | 0-1    | checkmate       | 68   
    1      | Pion dame  | AB-d4 | AB-d2 | *      | limite de coups | 120  
    2      | Initiale   | AB-d2 | AB-d4 | *      | limite de coups | 120  
    2      | Initiale   | AB-d4 | AB-d2 | *      | limite de coups | 120  
    2      | Jeu ouvert | AB-d2 | AB-d4 | *      | limite de coups | 120  
    2      | Jeu ouvert | AB-d4 | AB-d2 | 1-0    | checkmate       | 25   
    2      | Pion dame  | AB-d2 | AB-d4 | 0-1    | checkmate       | 88   
    2      | Pion dame  | AB-d4 | AB-d2 | 1-0    | checkmate       | 59   

    player | wins | draws | losses | unfinished | points
    -------+------+-------+--------+------------+-------
    AB-d2  | 0    | 0     | 6      | 6          | 0.0   
    AB-d4  | 6    | 0     | 0      | 6          | 6.0   

    player | moves | nodes   | evals   | seconds | ms/move
    -------+-------+---------+---------+---------+--------
    AB-d2  | 568   | 49292   | 38726   | 0.878   | 1.545  
    AB-d4  | 571   | 3055395 | 1986283 | 58.358  | 102.204

### Expérience supplémentaire : jusqu’où chercher en 20 secondes?

Au lieu de choisir une profondeur à l’avance, supposons que nous accordions **20 secondes pour choisir un coup**. Jusqu’où la même recherche peut-elle anticiper? Atteindra-t-elle la même profondeur depuis chaque échiquier de départ?

Nous utilisons l’**approfondissement itératif** (*iterative deepening*) : chercher à la profondeur 1, puis 2, puis 3, et ainsi de suite. Nous gardons la décision de la dernière itération **entièrement terminée**. Si le temps expire pendant l’itération suivante, nous rejetons son résultat partiel : certains coups à la racine n’ont peut-être pas été examinés. La décision complète précédente reste disponible. Si même la profondeur 1 ne se termine pas, nous signalons qu’aucune décision complète n’a été obtenue.

Le budget couvre **l’ensemble des itérations**, et non 20 secondes à chaque profondeur. C’est un budget par décision de coup, et non une horloge pour une partie entière. Pour un exemple d’interface d’échecs proposant une limite de temps par coup, consultez la [documentation des moteurs dans python-chess](https://python-chess.readthedocs.io/en/latest/engine.html#playing).

**Prédiction :** combien de temps supplémentaire nécessitera chaque demi-coup de plus? Un meilleur ordre des coups pourrait-il permettre une plus grande profondeur avec le même budget?

L’implémentation ci-dessous réutilise notre recherche alpha–bêta. Son paramètre facultatif `deadline` est vérifié à chaque appel récursif. Une exception `SearchTimeout` arrête l’itération inachevée; `finally` annule chaque coup appliqué à mesure que les appels retournent. Vérifier le temps seulement *entre* les profondeurs pourrait dépasser le budget de toute la durée d’une recherche plus profonde. Nos vérifications permettent un léger dépassement pendant que l’opération en cours se termine et que les appels retournent.

Garder la dernière recherche terminée avant l’échéance

``` python
def iterative_deepening(position, seconds):
    """Explore un échiquier avec un budget de temps commun."""
    if seconds <= 0:
        raise ValueError("Le budget de temps doit être positif.")
    started = perf_counter()
    deadline = started + seconds
    best_choice = None
    iterations = []

    while True:
        depth = len(iterations) + 1
        player = AlphaBetaPlayer(
            seed=SEED, depth=depth, ordering="captures",
            shuffle_root=False,
        )
        before = perf_counter()
        status = "complete"
        try:
            work = player.select_move(position, deadline=deadline)
            best_choice = work
        except SearchTimeout as timeout:
            status = "interrupted"
            work = timeout.stats

        iterations.append({
            "depth": depth,
            "status": status,
            "nodes": work.nodes,
            "evals": work.evaluations,
            "seconds": round(perf_counter() - before, 3),
        })
        if status == "interrupted":
            return best_choice, iterations, perf_counter() - started
```

L’interrupteur ci-dessous active **trois recherches individuelles de coup**, et non trois parties : une depuis chacun de nos échiquiers de départ à 32 pièces, avec les Blancs au trait. À 20 secondes par échiquier, prévoyez environ **une minute**. Réglez `RUN_TIME_BUDGET` sur `True` pour mesurer votre machine, ou sur `False` pour sauter l’expérience et raccourcir une exécution ordinaire du carnet. Le budget reste visible lorsque le code auxiliaire est replié.

``` python
RUN_TIME_BUDGET = True
BUDGET_SECONDS = 20
```

Mesurer les profondeurs terminées avec un temps limité par position

``` python
if RUN_TIME_BUDGET:
    budget_rows = []
    for name, position in starting_positions.items():
        choice, iterations, elapsed = iterative_deepening(
            position, BUDGET_SECONDS
        )
        print(f"\n{name}: {BUDGET_SECONDS} secondes pour une décision")
        print_table(
            iterations, ["depth", "status", "nodes", "evals", "seconds"]
        )
        if choice is None:
            print("Aucune profondeur terminée; aucun coup n’est indiqué.")
        else:
            print("Coup choisi :", describe_move(position, choice.move))
            print("Valeur du point de vue des Blancs :", choice.value)
        budget_rows.append({
            "position": name,
            "depth": len(iterations) - 1,
            "seconds": round(elapsed, 3),
            "nodes": sum(row["nodes"] for row in iterations),
            "evals": sum(row["evals"] for row in iterations),
        })

    print("\nDernière profondeur terminée; travail interrompu inclus :")
    print_table(
        budget_rows, ["position", "depth", "seconds", "nodes", "evals"]
    )
else:
    print("Réglez RUN_TIME_BUDGET = True pour lancer l’expérience.")
```

    Initiale: 20 secondes pour une décision
    depth | status      | nodes  | evals  | seconds
    ------+-------------+--------+--------+--------
    1     | complete    | 21     | 20     | 0.0    
    2     | complete    | 60     | 39     | 0.001  
    3     | complete    | 581    | 519    | 0.007  
    4     | complete    | 1495   | 966    | 0.025  
    5     | complete    | 21060  | 17978  | 0.281  
    6     | complete    | 208037 | 158634 | 3.109  
    7     | complete    | 797710 | 683105 | 11.851 
    8     | interrupted | 323132 | 249822 | 4.725  
    Coup choisi : cavalier g1 vers f3
    Valeur du point de vue des Blancs : 1

    Jeu ouvert: 20 secondes pour une décision
    depth | status      | nodes  | evals  | seconds
    ------+-------------+--------+--------+--------
    1     | complete    | 28     | 27     | 0.0    
    2     | complete    | 116    | 88     | 0.002  
    3     | complete    | 1143   | 980    | 0.017  
    4     | complete    | 4842   | 3726   | 0.077  
    5     | complete    | 33619  | 28353  | 0.482  
    6     | complete    | 250999 | 188519 | 4.113  
    7     | interrupted | 971601 | 792547 | 15.31  
    Coup choisi : cavalier f3 vers g1
    Valeur du point de vue des Blancs : -1

    Pion dame: 20 secondes pour une décision
    depth | status      | nodes   | evals  | seconds
    ------+-------------+---------+--------+--------
    1     | complete    | 31      | 30     | 0.0    
    2     | complete    | 95      | 64     | 0.002  
    3     | complete    | 1109    | 1005   | 0.015  
    4     | complete    | 5431    | 4130   | 0.099  
    5     | complete    | 46547   | 42502  | 0.609  
    6     | complete    | 159041  | 106706 | 3.388  
    7     | interrupted | 1109716 | 977872 | 15.886 
    Coup choisi : pion c4 prend d5
    Valeur du point de vue des Blancs : -1

    Dernière profondeur terminée; travail interrompu inclus :
    position   | depth | seconds | nodes   | evals  
    -----------+-------+---------+---------+--------
    Initiale   | 7     | 20.0    | 1352096 | 1111083
    Jeu ouvert | 6     | 20.0    | 1262348 | 1014240
    Pion dame  | 6     | 20.0    | 1321970 | 1132309

Chaque ligne détaillée décrit une profondeur tentée; la dernière est interrompue (`interrupted`), les précédentes étant terminées (`complete`). Dans le résumé, `depth` est la **dernière profondeur terminée** (`0` indique qu’aucune n’a terminé). Le travail total comprend les recherches terminées précédentes et le travail rejeté de l’itération interrompue. Nous gardons volontairement la priorité aux prises et désactivons le mélange à la racine. Cette version simple recommence chaque itération à zéro; elle ne réutilise pas les résultats précédents pour ordonner les recherches suivantes.

Il n’existe **aucune profondeur maximale raisonnable universelle**. Le résultat dépend de la position, de l’ordre des coups, du coût de l’évaluation, du matériel informatique et des autres tâches en cours. Une graine fixe ne peut pas rendre un résultat limité dans le temps identique d’une machine à l’autre, ni même d’une exécution à l’autre. De plus, terminer la profondeur d ici ne montre pas qu’une recherche unique à la profondeur d+1, lancée de zéro, ne pourrait jamais respecter le budget : l’approfondissement itératif a consacré une partie du temps aux recherches moins profondes.

**Limites de ce carnet.** Il s’agit d’une implémentation pédagogique lisible, et non d’un moteur d’échecs optimisé. La récursion Python, les opérations sur l’échiquier et les évaluations répétées ajoutent un coût. La conception compte aussi : nous utilisons un seul fil de recherche, une simple priorité aux prises et aucun cache de résultats de recherche antérieurs. Les moteurs optimisés combinent une implémentation efficace, des techniques de recherche supplémentaires et une évaluation plus forte. Les profondeurs qu’ils annoncent peuvent inclure des branches explorées à des profondeurs différentes; elles ne sont donc pas directement comparables à nos itérations à profondeur fixe. Consultez [l’explication de la profondeur par Stockfish](https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.html#what-is-depth). Nos temps caractérisent **cette implémentation sur ces échiquiers**; ils ne constituent ni une limite de la recherche alpha–bêta ni un banc d’essai de Python seul. Davantage de temps n’élimine pas non plus toutes les faiblesses de l’heuristique matérielle.

## Que ne distingue pas le matériel?

Ce dernier exemple utilise **trois pièces** : le roi et la dame des Blancs, ainsi que le roi des Noirs. Il n’y a ni pions ni autres pièces. Les Blancs possèdent un avantage matériel de 9.

**Prédiction :** l’heuristique matérielle peut-elle distinguer un coup qui restreint le roi noir d’un coup qui lui laisse davantage de liberté?

Construire la finale à trois pièces

``` python
endgame = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
display(board_image(endgame))
```

![](chess-tournament_files/figure-html/quiet-endgame-output-1.png)

Comparez trois coups légaux sans prise. Aucun ne donne échec ni ne termine la partie. Comme les Noirs n’ont que leur roi, le nombre de réponses légales mesure sa liberté de mouvement immédiate.

``` python
endgame_rows = []
for uci in ("d1c2", "d1d5", "e1e2"):
    move = chess.Move.from_uci(uci)
    name = describe_move(endgame, move)
    endgame.push(move)
    endgame_rows.append({
        "Coup blanc": name,
        "material": material_score(endgame),
        "Réponses noires": endgame.legal_moves.count(),
    })
    endgame.pop()

print_table(endgame_rows, ["Coup blanc", "material", "Réponses noires"])
```

    Coup blanc      | material | Réponses noires
    ----------------+----------+----------------
    dame d1 vers c2 | 9        | 5              
    dame d1 vers d5 | 9        | 2              
    roi e1 vers e2  | 9        | 3              

Les trois positions reçoivent **le même score matériel**, alors que les Noirs disposent de choix différents. Le nombre de réponses est un indicateur présenté pour la discussion; il ne fait pas partie de notre évaluateur. Moins de réponses ne signifie pas automatiquement mieux : aucune réponse légale sans échec correspondrait à un pat, donc à une partie nulle.

L’utilité terminale distingue toujours l’échec et mat du pat. La recherche peut trouver un mat dans son horizon, mais le matériel guide peu la progression lorsque le mat se trouve au-delà de cet horizon.

### Une courte continuation

**Prédiction :** la recherche à profondeur 2 gagnera-t-elle par échec et mat en 24 coups individuels? Utilisez la même graine qu’avant et jouez une courte continuation, et non un tournoi.

Jouer une continuation limitée depuis la finale à trois pièces

``` python
endgame_record, endgame_final = play_game(
    endgame,
    AlphaBetaPlayer(seed=SEED, depth=2, ordering="captures"),
    RandomPlayer(seed=SEED + 1),
    max_plies=24,
)
print_table(
    [endgame_record], ["result", "reason", "plies"]
)
print("Score matériel final :", material_score(endgame_final))
```

    result | reason          | plies
    -------+-----------------+------
    *      | limite de coups | 24   
    Score matériel final : 9

Avec ces paramètres, la continuation est inachevée à la limite, même si les Blancs conservent leur avantage matériel. C’est une observation reproductible; une autre graine ou une recherche plus profonde pourrait produire une continuation différente.

**Quelles informations supplémentaires pourraient aider le joueur à reconnaître des progrès utiles?** On pourrait proposer la coopération entre les pièces ou l’espace accessible au roi adverse. Un évaluateur plus riche, incluant une correction apprise, peut exprimer des préférences que le matériel seul ne peut pas représenter.

## Interpréter et expérimenter

1.  Le tournoi appuie-t-il votre prédiction? Distinguez les victoires, les nulles et les parties inachevées avant de tirer une conclusion.
2.  Dans la comparaison des ordres, quelles quantités sont restées fixes et lesquelles ont changé? Moins de nœuds visités a-t-il toujours réduit le temps écoulé?
3.  Comparez les valeurs aux profondeurs 2, 3 et 4. Repérez une prise et une reprise possibles. Pourquoi une valeur indiquée plus élevée ne prouve-t-elle pas une meilleure précision?
4.  Répétez la comparaison des profondeurs avec de nouvelles graines. L’avantage observé persiste-t-il? Gardez les positions de départ et les autres paramètres inchangés.
5.  Dans l’expérience facultative de budget de temps, la dernière profondeur terminée est-elle la même sur les trois échiquiers? Essayez l’ordre `generated` plutôt que `captures` dans la fonction auxiliaire, en gardant la position et le budget fixes.
6.  Dans la finale à trois pièces, quelles informations pourraient distinguer une progression au-delà du matériel? Un autre évaluateur peut être passé à `AlphaBetaPlayer` sans modifier la recherche ni le gestionnaire de tournoi.

Un avantage matériel n’indique pas au joueur comment coordonner ses pièces, progresser lorsqu’il reste peu de pièces ou éviter tous les pièges tactiques au-delà de la limite. L’expérience relie l’argument exact d’élagage de la présentation aux limites pratiques d’un joueur guidé par une heuristique et une profondeur limitée.

## Annexe

### Relevé complet de la partie

Il s’agit de la première partie du tournoi, déjà montrée ci-dessus, et non d’une partie supplémentaire. Le format **PGN** (*Portable Game Notation*) conserve la séquence complète des coups. Il sert à rejouer ou à exporter une partie, mais n’est pas nécessaire pour interpréter les échiquiers et les tableaux expérimentaux.

Le relevé comprend les coups d’ouverture prédéterminés. Le décompte des coups du tournoi commence après ces coups. Les codes de résultat ont le même sens que dans les tableaux principaux.

Exporter la première partie enregistrée en PGN

``` python
import chess.pgn

pgn = chess.pgn.Game.from_board(final_positions[0])
pgn.headers["White"] = records[0]["white"]
pgn.headers["Black"] = records[0]["black"]
pgn.headers["Result"] = records[0]["result"]
pgn.headers["Termination"] = (
    "unterminated" if records[0]["result"] == "*" else "normal"
)
print(pgn)
```

    [Event "?"]
    [Site "?"]
    [Date "????.??.??"]
    [Round "?"]
    [White "Aléatoire"]
    [Black "AB-matériel"]
    [Result "0-1"]
    [Termination "normal"]

    1. e3 c6 2. h3 d6 3. f3 b6 4. Na3 a5 5. Bb5 cxb5 6. d4 b4 7. Nb1 Bf5 8. a3 bxa3 9. c4 axb2 10. Qc2 bxa1=Q 11. Qd1 Bxb1 12. Qb3 Bf5 13. c5 Qxc1+ 14. Ke2 dxc5 15. Qa2 cxd4 16. Qa3 Qxa3 17. Kf1 dxe3 18. Ne2 Qd1# 0-1

### Règles de fin de partie

`position.outcome()` reconnaît les fins automatiques, notamment l’échec et mat, le pat, le matériel insuffisant, la répétition quintuple et la règle des 75 coups. Les deux dernières empêchent certaines parties de se prolonger indéfiniment par des positions répétées ou de longues séquences sans mouvement de pion ni prise.

Les joueurs ne réclament pas les nulles facultatives pour triple répétition ou selon la règle des 50 coups. La même politique s’applique à la recherche et aux parties : elle utilise la valeur par défaut `claim_draw=False` de la bibliothèque. Consultez la [documentation de outcome dans python-chess](https://python-chess.readthedocs.io/en/latest/core.html#chess.Board.outcome).
