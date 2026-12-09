# Recherche arborescente de Monte-Carlo : implémentation et expériences

CSI 4506 Introduction à l’intelligence artificielle

> **IMPORTANT:**
>
> **Échéance :** le devoir 4 doit être remis individuellement au plus tard le 9 décembre 2026 à 23 h. Consultez l’énoncé publié et les consignes d’accès sur Brightspace.

## Se préparer

- Revoir la [présentation 23](../../lectures/23/index.llms.md) : les quatre étapes de MCTS, les points de vue associés aux retours, UCT et le choix du coup final.
- Revoir le [cadre de jeu de la présentation 22](../22/slides.llms.md#/framework-example).
- Russell et Norvig ([2020](#ref-Russell:2020aa)), pages 161-164.

## Participer

- [présentation](slides.llms.md) ([PDF](slides.pdf), [carnet Jupyter](slides.ipynb))

## S’exercer

- Relier la sélection, le développement, la simulation et la remontée du résultat aux quatre méthodes de l’implémentation fournie.
- Mettre à jour les nombres de visites et les retours cumulés le long d’un chemin mémorisé après une victoire de X, une victoire de O ou une partie nulle.
- Prédire comment le budget de simulations et la constante d’exploration modifient la répartition des visites à la racine.
- Comparer les valeurs minimax des premiers coups, les probabilités des issues sous jeu aléatoire uniforme et les cartes thermiques des visites de MCTS.
- Comparer MCTS aux joueurs aléatoire et Minimax dans les deux rôles. Distinguer les observations stochastiques des garanties de Minimax.
- Comparer une nouvelle recherche à la conservation des statistiques de recherche à l’aide des exemples fournis.
- Expliquer quelles informations la recherche persistante peut réutiliser entre les coups et les parties, et distinguer les nouveaux calculs des statistiques accumulées.
- Explorer les diagrammes d’arbres de recherche, les réglages d’exploration, les budgets de simulations, les décomptes des séquences de jeu complètes et les comparaisons de joueurs dans la section Implémentation. Consulter l’annexe pour des lectures complémentaires.

## Devoir 4

Le devoir publié porte sur le recuit simulé et les algorithmes génétiques appliqués au problème du voyageur de commerce. Ces expériences MCTS renforcent les comparaisons contrôlées, l’utilisation de germes et les budgets de calcul; elles n’ajoutent aucune exigence au devoir.

## Fin du cours

Consultez le site du cours et Brightspace pour les renseignements sur l’examen final.

## Les références

Russell, Stuart, et Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4ᵉ éd. Pearson. <http://aima.cs.berkeley.edu/>.
