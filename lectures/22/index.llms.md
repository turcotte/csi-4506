# Recherche adversariale

CSI 4506 Introduction à l’intelligence artificielle

> **IMPORTANT:**
>
> Pour des renseignements détaillés sur **l’évaluation du cours CSI 4506**, veuillez consulter la page [évaluation du cours](../../course-eval). La période d’évaluation du trimestre d’automne se déroule du **23 novembre au 4 décembre 2026**.
>
> **Échéance :** le devoir 4 doit être remis individuellement au plus tard le 9 décembre 2026 à 23 h. Consultez l’énoncé du devoir et les consignes d’accès sur Brightspace.

## Préparer

- Russell et Norvig ([2020](#ref-Russell:2020aa)), pages 146-156

## Participer

- [présentation](slides.llms.md) ([PDF](slides.pdf), [Jupyter Notebook](slides.ipynb))

Les définitions du cadre de jeu restent disponibles pour l’étude. L’[exemple de partie](slides.llms.md#/framework-example) montre comment les règles du jeu, les solveurs et le gestionnaire de partie s’articulent.

## Pratiquer

- [Échecs : jeu aléatoire et recherche alpha–bêta ](../../lectures/22/chess-tournament.llms.md) — Document d’accompagnement facultatif pour l’étude autonome : jeu aléatoire contre recherche alpha–bêta, comparaisons contrôlées de l’ordre des coups, profondeur de recherche, expérience facultative avec un budget de temps et limites de l’évaluation pondérée du matériel.
- Prédisez les résultats de minimax contre un joueur aléatoire dans les deux rôles, puis de deux joueurs optimaux. Distinguez une garantie d’un taux de victoire empirique.
- Dans l’exemple alpha–bêta, expliquez quelle solution de rechange d’un ancêtre rend chaque branche élaguée sans incidence sur sa décision.
- Comparez les appels récursifs à partir du même plateau, avec le même joueur au trait et le même ordre des coups. Expliquez pourquoi une partie entre deux joueurs n’isole pas l’efficacité de l’élagage.
- Consultez l’annexe pour la mise en cache, les symétries, les vidéos et les détails d’implémentation.

## Prochaine présentation

La [présentation 23](../../lectures/23/index.llms.md) introduit la recherche arborescente Monte-Carlo.

## Les références

Russell, Stuart, et Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4ᵉ éd. Pearson. <http://aima.cs.berkeley.edu/>.
