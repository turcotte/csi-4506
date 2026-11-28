# Algorithmes génétiques : représentations et expériences

CSI 4506 Introduction à l’intelligence artificielle

> **IMPORTANT:**
>
> **Échéance :** Le devoir 4 doit être remis individuellement au plus tard le 9 décembre 2026 à 23 h. Consultez l’énoncé et les consignes d’accès sur Brightspace.
>
> Cette présentation traite des opérateurs sur les permutations et des comparaisons contrôlées utilisés dans le devoir.

## Se préparer

- Russell et Norvig ([2020](#ref-Russell:2020aa)), pages 115–119.
- Révisez la [présentation 20](../../lectures/20/index.llms.md), en particulier la représentation, la valeur d’adaptation, la sélection, le croisement, la mutation et l’élitisme.
- Rappelez-vous les mouvements d’échange et d’inversion pour les tournées du voyageur de commerce de la [présentation 19](../../lectures/19/index.llms.md).

## Participer

- [présentation](slides.llms.md) ([PDF](slides.pdf), [Carnet Jupyter](slides.ipynb))

## S’exercer

- [Algorithmes gloutons et génétiques pour le problème du sac à dos 0/1 ](../20/knapsack.llms.md) ([PDF](../20/knapsack.pdf), [Carnet Jupyter](../20/knapsack.ipynb)) — Réutilisez le document complémentaire autonome de la présentation 20.
- [Conception de séquences avec un algorithme génétique et une fonction d’adaptation fondée sur un CNN ](../../lectures/20/ga_cnn_sequence_design.llms.md) ([PDF](../20/ga_cnn_sequence_design.pdf), [Carnet Jupyter](../20/ga_cnn_sequence_design.ipynb)) — Explorez les séquences à valeurs catégorielles, le croisement uniforme et une fonction d’adaptation apprise.
- Retracez à la main le croisement OX1 à remplissage circulaire et expliquez comment il préserve une tournée valide.
- Expliquez la différence entre une mutation par gène et une mutation par descendant.
- Comparez des tailles de population sous un budget fixe d’évaluations de la fonction d’adaptation. Lorsque le budget lui-même est le facteur étudié, gardez les autres paramètres fixes.

## Présentation suivante

La [présentation 22](../../lectures/22/index.llms.md) introduit la recherche adversariale avec minimax et l’élagage alpha–bêta.

## Les références

Russell, Stuart, et Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4ᵉ éd. Pearson. <http://aima.cs.berkeley.edu/>.
