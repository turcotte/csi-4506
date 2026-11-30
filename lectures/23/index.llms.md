# Recherche arborescente de Monte-Carlo : échantillonnage et exploration guidée

CSI 4506 Introduction à l’intelligence artificielle

> **IMPORTANT:**
>
> Pour obtenir des renseignements détaillés sur l’**évaluation du cours CSI 4506**, consultez la page Web sur l’[évaluation du cours](../../course-eval). La période d’évaluation du trimestre d’automne est prévue du **23 novembre au 4 décembre 2026**.
>
> **Échéance :** Le devoir 4 doit être remis individuellement au plus tard le 9 décembre 2026 à 23 h. Consultez l’énoncé publié et les instructions d’accès sur Brightspace.

## Se préparer

- Russell et Norvig ([2020](#ref-Russell:2020aa)), pages 161-164

## Participer

- [diapositives](slides.llms.md) ([PDF](slides.pdf), [carnet Jupyter](slides.ipynb))

## S’exercer

- Distinguer la politique d’arbre, la politique de simulation et la valeur d’une position.
- Prédire quel enfant reçoit la prochaine simulation, puis mettre à jour les nombres de visites et les retours cumulés le long du chemin visité.
- Expliquer en quoi l’augmentation du nombre de visites d’un enfant diffère de celle de son parent dans le terme d’exploration de UCT.
- Distinguer la sélection d’un enfant pendant la recherche du choix du coup à jouer à l’expiration du budget.
- Expliquer pourquoi un retour moyen actuel est une estimation plutôt qu’une garantie minimax.
- Discuter de la manière dont le bruit des simulations et un budget fixe peuvent favoriser différentes constantes d’exploration.
- Consulter l’annexe pour la discussion détaillée sur l’échelle des récompenses, l’analogie avec le recuit simulé et l’exemple de calibration de la température, ainsi que les exemples d’intégration numérique.

## Prochaine présentation

La [présentation 24](../../lectures/24/index.llms.md) relie les quatre étapes à une implémentation, à des expériences contrôlées et à des statistiques de recherche persistantes.

## Les références

Russell, Stuart, et Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4ᵉ éd. Pearson. <http://aima.cs.berkeley.edu/>.
