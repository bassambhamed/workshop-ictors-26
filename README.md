<p align="center">
  <img src="tors.jpeg" alt="TORS — Tunisian Operational Research Society" width="260">
</p>

<h1 align="center">Apprendre à décider : l'IA au service de l'optimisation</h1>

<p align="center">
  <b>Atelier pratique en Python — du sac à dos classique à l'apprentissage orienté décision</b><br>
  <i>Learning to Decide: AI in support of Optimization</i>
</p>

<p align="center">
  Workshop de la <a href="https://ic-tors26.tilda.ws">IC-TORS'26</a> — 8th International Conference of the Tunisian Operational Research Society<br>
  Sousse, Tunisie · 20–22 décembre 2026
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white">
  <img alt="Google Colab" src="https://img.shields.io/badge/Google%20Colab-compatible-F9AB00?logo=googlecolab&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Durée" src="https://img.shields.io/badge/dur%C3%A9e-3%20h-c8102e">
  <img alt="Langue" src="https://img.shields.io/badge/langue-fran%C3%A7ais-555555">
  <a href="LICENSE"><img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-2e7d32"></a>
</p>

---

## Sommaire

- [À propos](#à-propos)
- [Informations pratiques](#informations-pratiques)
- [Auteur](#auteur)
- [Le problème fil rouge](#le-problème-fil-rouge)
- [Programme](#programme)
- [Contenu du dépôt](#contenu-du-dépôt)
- [Démarrage rapide](#démarrage-rapide)
- [Le module `knapsack.py`](#le-module-knapsackpy)
- [Les données](#les-données)
- [Objectifs d'apprentissage](#objectifs-dapprentissage)
- [Références](#références)
- [Citer cet atelier](#citer-cet-atelier)
- [Licence](#licence)

---

## À propos

Cet atelier montre, code à l'appui, **ce que l'apprentissage automatique apporte — ou n'apporte pas — à la résolution d'un problème d'optimisation**.

Un seul problème sert de fil rouge pendant trois heures : **charger un camion** sur une plateforme logistique. Chaque produit a un poids et une marge, le camion a une capacité limitée : quels produits charger pour maximiser la marge ? On l'aborde de trois façons, de plus en plus intégrées :

| Séquence | Question | Rôle de l'IA |
|---|---|---|
| **1 · Résoudre** | Comment trouver le meilleur chargement ? | aucun : cinq méthodes classiques de recherche opérationnelle |
| **2 · Apprendre à optimiser** | Un modèle peut-il imiter un algorithme exact ? | le ML **remplace**, **réduit** ou **guide** la recherche |
| **3 · Prédire pour décider** | Faut-il bien prédire, ou bien décider ? | le solveur entre **dans** l'apprentissage (SPO+) |

L'atelier alterne de courts rappels sur slides et des labs sur Google Colab, qui occupent environ **75 % du temps**. Chaque séquence correspond à **un notebook complet**, déjà exécuté, où chaque résultat est suivi de son interprétation.

> **Message central.** L'IA ne remplace pas la recherche opérationnelle : la RO **nourrit** l'IA, l'IA peut **guider** l'optimisation, et l'optimisation peut devenir un **composant** de l'apprentissage.

## Informations pratiques

| | |
|---|---|
| **Conférence** | IC-TORS'26 — 8th International Conference of the Tunisian Operational Research Society |
| **Lieu et dates** | Sousse, Tunisie · 20–22 décembre 2026 |
| **Durée** | 3 heures |
| **Format** | rappels courts sur slides, puis labs guidés sur Google Colab, trois fois |
| **Prérequis** | bases de Python et de recherche opérationnelle ; **aucune** connaissance préalable en apprentissage automatique |
| **Matériel** | un ordinateur portable avec un navigateur ; aucun logiciel à installer si l'on utilise Google Colab |
| **Langue** | français |

## Auteur

**Bassem Ben Hamed**
ENET'Com — École Nationale d'Électronique et des Télécommunications de Sfax, Université de Sfax, Tunisie
✉️ [bassem.benhamed@enetcom.usf.tn](mailto:bassem.benhamed@enetcom.usf.tn)

## Le problème fil rouge

Pour chaque produit $i = 1, \dots, n$ : un poids $w_i$, une marge $p_i$ (prix de vente moins coût de revient) et une décision binaire $x_i$ (1 = chargé, 0 = non chargé). Le camion a une capacité $C$.

$$
\max_{x} \sum_{i=1}^{n} p_i\,x_i
\qquad \text{sous la contrainte} \qquad
\sum_{i=1}^{n} w_i\,x_i \le C, \qquad x_i \in \{0, 1\}.
$$

C'est le **problème du sac à dos 0/1**. Il y a $2^n$ chargements possibles : chaque produit ajouté double le nombre de combinaisons.

## Programme

| Partie | Durée | Rappels (slides) | Labs (Colab) |
|---|---:|---:|---:|
| Introduction et mise en situation | 10 min | 10 min | — |
| Séquence 1 · Résoudre : les méthodes classiques | 55 min | 8 min | 47 min |
| Séquence 2 · Apprendre à optimiser | 60 min | 8 min | 52 min |
| Séquence 3 · Prédire pour décider | 45 min | 10 min | 35 min |
| Synthèse et conclusion | 10 min | 10 min | — |
| **Total** | **180 min** | **46 min** | **134 min** |

Les résultats cités ci-dessous viennent des notebooks exécutés. Les marges, les écarts et les regrets sont reproductibles (graines fixes) ; les temps de calcul dépendent de la machine et ne valent que comme ordres de grandeur.

### Séquence 1 · Résoudre — `01_resoudre.ipynb`

*Plusieurs algorithmes résolvent le même problème, avec des garanties, des coûts et des limites différents.*

| Lab | Contenu | Durée |
|---|---|---:|
| Lab 1 | Construire le problème : les données et la fonction d'évaluation | 5 min |
| Lab 2 | Cinq algorithmes : force brute, glouton, programmation dynamique, branch-and-bound, recuit simulé | 27 min |
| Lab 3 | Banc d'essai : temps de calcul, qualité, écart à l'optimum | 15 min |

**À retenir**
- Pour $n = 20$, la force brute prend environ une seconde ; pour $n = 100$, elle est impraticable.
- Pour $n = 100$, le branch-and-bound explore 424 nœuds sur $2{,}5 \times 10^{30}$ chargements possibles.
- Le glouton (1,3 % d'écart moyen à l'optimum) et le recuit simulé (1,4 %) sont rapides, mais sans garantie.
- Il n'y a pas de méthode universelle : on arbitre entre garantie, temps de calcul et taille de l'instance.

### Séquence 2 · Apprendre à optimiser — `02_apprendre_a_optimiser.ipynb`

*Un modèle apprend des solutions optimales produites par la programmation dynamique, puis intervient dans la résolution.*

| Lab | Contenu | Durée |
|---|---|---:|
| Lab 4 | Le dataset : 500 instances résolues à l'optimum, une ligne par produit | 12 min |
| Lab 5 | Entraîner et évaluer un classifieur (forêt aléatoire) | 12 min |
| Lab 6 | Trois usages du modèle : **remplacer**, **réduire**, **guider** | 20 min |
| Lab 7 | Comparer : temps, qualité, garantie, instances jamais vues | 8 min |

**À retenir**
- **Bien classer ≠ bien décider** : le classifieur classe 91 % des produits correctement, mais 29 % des chargements qu'il propose dépassent la capacité.
- **Remplacer** l'algorithme, même avec une réparation, fait moins bien que le simple glouton.
- **Réduire** le problème (seuil 0,02) écarte un quart des produits et conserve l'optimum dans 98 % des cas, sans garantie.
- **Guider** le branch-and-bound conserve toujours l'optimum : le modèle change l'ordre d'exploration, pas les règles d'élagage.

### Séquence 3 · Prédire pour décider — `03_predire_pour_decider.ipynb`

*Les marges sont inconnues au moment de charger : il faut les prédire à partir du contexte (saison, prix, météo).*

| Lab | Contenu | Durée |
|---|---|---:|
| Lab 8 | Les données contextuelles : un historique de 500 journées | 8 min |
| Lab 9 | *Predict-then-Optimize* : bien prédire, puis optimiser ; le regret | 9 min |
| Lab 10 | Apprentissage orienté décision avec la perte SPO+ | 14 min |
| Lab 11 | Comparaison finale : erreur de prédiction contre qualité de la décision | 4 min |

**À retenir** : résultats sur les 100 journées de test.

| Modèle | Entraîné pour | MSE | Regret moyen |
|---|---|---:|---:|
| Régression linéaire | bien prédire | 72 | 1,24 % |
| Forêt aléatoire | bien prédire | 34 | 0,96 % |
| **Linéaire entraîné avec SPO+** | **bien décider** | **320** | **0,56 %** |
| Référence (vraies marges espérées) | — | 25 | 0,51 % |

Le modèle SPO+ a la **pire** erreur de prédiction et le **meilleur** regret : il ignore ce qui ne change pas la décision. Le notebook montre aussi le cas inverse : quand le modèle de prédiction est déjà bien adapté aux données, SPO+ n'apporte rien.

## Contenu du dépôt

```text
.
├── README.md
├── LICENSE                              # licence MIT
├── tors.jpeg                            # logo de la TORS
├── slides/
│   └── workshop_ictors26.pdf            # les slides de l'atelier (49 slides)
└── notebooks/
    ├── 01_resoudre.ipynb                # séquence 1 · Labs 1–3
    ├── 02_apprendre_a_optimiser.ipynb   # séquence 2 · Labs 4–7
    ├── 03_predire_pour_decider.ipynb    # séquence 3 · Labs 8–11
    ├── knapsack.py                      # fonctions communes aux trois notebooks
    └── data/
        ├── dataset_sequence2.csv        # 500 instances résolues à l'optimum
        └── historique_sequence3.csv     # 500 journées de marges en contexte
```

Les notebooks sont **complets** et enregistrés **avec leurs résultats** : on peut les lire sans rien exécuter. Chaque cellule de code est précédée d'une explication, commentée ligne à ligne et suivie d'une interprétation des résultats.

| Repère | Type de cellule |
|---|---|
| 📖 | explication : la méthode et les notions utiles |
| ▶️ | code, commenté ligne à ligne |
| ✅ | vérification automatique |
| 🔎 | interprétation des résultats obtenus |

## Démarrage rapide

Téléchargez d'abord le dépôt (**Code → Download ZIP**) et décompressez-le **sans changer l'organisation des dossiers**. Les notebooks lisent `knapsack.py` et les données **en local** : ils ne téléchargent rien.

### Sur Google Colab (recommandé pendant l'atelier)

1. Ouvrez [Google Colab](https://colab.research.google.com), puis **Fichier → Importer le notebook** et choisissez un notebook du dossier `notebooks/`.
2. Exécutez la première cellule, **Mise en place**. Une fenêtre s'ouvre : sélectionnez les fichiers demandés dans le dossier décompressé.

   | Notebook | Fichiers à sélectionner |
   |---|---|
   | `01_resoudre.ipynb` | `knapsack.py` |
   | `02_apprendre_a_optimiser.ipynb` | `knapsack.py` et `data/dataset_sequence2.csv` |
   | `03_predire_pour_decider.ipynb` | `knapsack.py` et `data/historique_sequence3.csv` |

3. Exécutez ensuite les cellules dans l'ordre (`Maj + Entrée`). Après une déconnexion de Colab, les fichiers et les variables sont perdus : reprenez depuis la première cellule.

### Sur votre ordinateur

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook notebooks/
```

Gardez `knapsack.py` à côté des notebooks et les fichiers CSV dans le sous-dossier `data/`. Chaque notebook s'exécute en quelques secondes sur un ordinateur portable récent.

Versions utilisées pour exécuter les notebooks : Python 3.13, NumPy 2.5, pandas 3.1, Matplotlib 3.10, scikit-learn 1.7.

## Le module `knapsack.py`

Les fonctions de référence, communes aux trois notebooks. Le module ne dépend que de NumPy et de la bibliothèque standard.

| Fonction | Rôle |
|---|---|
| `reference_instance()` | l'instance de référence du cours : 5 produits, capacité 50, optimum 240 |
| `generate_instance(n, seed)` | une instance aléatoire reproductible : poids de 5 à 49, marges de 10 à 149, capacité égale à 40 % du poids total |
| `evaluate(x, weights, profits, capacity)` | le poids, la marge et la faisabilité d'un chargement |
| `brute_force(...)` | la force brute : tous les chargements possibles |
| `greedy(...)` | le glouton, par ratio marge/poids décroissant |
| `dynamic_programming(...)` | la programmation dynamique ; elle accepte des marges décimales ou négatives et sert d'**oracle** en séquence 3 |
| `branch_and_bound(..., order=None, return_stats=False)` | le branch-and-bound avec la borne de la relaxation linéaire ; `order` permet de le guider par un modèle |
| `simulated_annealing(..., T0=100, alpha=0.95, n_iter=20000, seed=0)` | le recuit simulé (voisinage : ajouter ou retirer un produit) |
| `lp_relaxation(...)` | la relaxation linéaire (borne supérieure) |
| `gap_to_optimum(value, optimum)` | l'écart relatif à l'optimum, en % |
| `check_solver(solver, exact=True)` | des tests automatiques, à appliquer à une fonction de résolution |
| `solve_and_time`, `format_seconds`, `show_solution` | des utilitaires de mesure et d'affichage |

## Les données

Les deux jeux de données sont **synthétiques**, générés avec des graines fixes. Les notebooks 02 et 03 contiennent le code qui les produit, une option `REGENERATE` pour les recalculer, et une cellule qui vérifie que le fichier fourni correspond bien à ce code.

| Fichier | Contenu | Colonnes |
|---|---|---|
| `dataset_sequence2.csv` | 500 instances de 15 produits (graines 0 à 499), résolues à l'optimum par la programmation dynamique : 7 500 lignes, une par produit | `instance`, `produit`, `capacite`, `poids`, `marge`, `ratio`, `poids_rel`, `rang_ratio`, `rang_rel`, `x_lp`, `label` |
| `historique_sequence3.csv` | 500 journées de 15 produits (graine 42) : le contexte du matin et la marge observée le lendemain, soit 7 500 lignes | `jour`, `produit`, `saison`, `meteo`, `prix`, `poids`, `capacite`, `marge` |

En séquence 3, la marge suit la relation suivante, que le modèle ne connaît pas :

$$
p_i = (60 - 0{,}5\cdot\text{prix}_i) \times (1 + 0{,}3\cdot\text{saison}) \times (0{,}6 + 0{,}8\cdot\text{météo}) + \text{bruit}
$$

## Objectifs d'apprentissage

À la fin de l'atelier, les participants sauront :

- implémenter et comparer plusieurs algorithmes de résolution du sac à dos ;
- construire un dataset à partir d'instances résolues à l'optimum, sans fuite de données ;
- entraîner un classifieur pour prédire des décisions de sélection ;
- intégrer un modèle de ML dans une procédure d'optimisation, et mesurer ce qu'il fait gagner ou perdre ;
- distinguer *Predict-then-Optimize* et apprentissage orienté décision ;
- comprendre le rôle de la perte SPO+ et de l'oracle d'optimisation ;
- évaluer une approche d'IA avec des métriques **décisionnelles** (regret), et pas seulement statistiques ;
- reconnaître les situations où l'IA apporte un gain, n'apporte rien, ou dégrade la décision.

**La règle du jeu.** Chaque fois que l'on introduit de l'IA, on répond à trois questions :
1. Qu'est-ce qui a changé, dans le code et dans la méthode ?
2. Qu'est-ce que cette modification doit améliorer ?
3. L'amélioration est-elle mesurable sur des instances de test ?

## Références

- H. Kellerer, U. Pferschy, D. Pisinger. *Knapsack Problems*. Springer, 2004.
- S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi. Optimization by simulated annealing. *Science*, 220(4598):671–680, 1983. [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
- Y. Bengio, A. Lodi, A. Prouvost. Machine learning for combinatorial optimization: a methodological tour d'horizon. *European Journal of Operational Research*, 290(2):405–421, 2021. [arXiv:1811.06128](https://arxiv.org/abs/1811.06128)
- A. N. Elmachtoub, P. Grigas. Smart "Predict, then Optimize". *Management Science*, 68(1):9–26, 2022. [arXiv:1710.08005](https://arxiv.org/abs/1710.08005)
- J. Mandi, J. Kotary, S. Berden, M. Mulamba, V. Bucarey, T. Guns, F. Fioretto. Decision-focused learning: foundations, state of the art, benchmark and future opportunities. *Journal of Artificial Intelligence Research*, 80:1623–1701, 2024. [arXiv:2307.13565](https://arxiv.org/abs/2307.13565)
- B. Tang, E. B. Khalil. PyEPO: a PyTorch-based end-to-end predict-then-optimize library for linear and integer programming. *Mathematical Programming Computation*, 16:297–335, 2024. [arXiv:2206.14234](https://arxiv.org/abs/2206.14234)

## Citer cet atelier

```bibtex
@misc{benhamed2026apprendre,
  author       = {Ben Hamed, Bassem},
  title        = {Apprendre à décider : l'{IA} au service de l'optimisation},
  howpublished = {Atelier, 8th International Conference of the Tunisian Operational Research Society (IC-TORS'26)},
  address      = {Sousse, Tunisie},
  month        = dec,
  year         = {2026}
}
```

## Licence

Les notebooks, le module `knapsack.py`, les données et les slides de cet atelier sont distribués sous **licence MIT** : vous pouvez les utiliser, les modifier et les redistribuer librement, y compris pour vos propres cours, à condition de conserver la mention de copyright et le texte de la licence. Voir le fichier [`LICENSE`](LICENSE).

© 2026 Bassem Ben Hamed

Ne sont **pas** couverts par cette licence :

- le **logo de la TORS** (`tors.jpeg`), propriété de la Tunisian Operational Research Society ;
- les **articles cités**, qui restent la propriété de leurs auteurs et de leurs éditeurs.

---

<p align="center">
  Atelier proposé dans le cadre d'<a href="https://ic-tors26.tilda.ws">IC-TORS'26</a>, conférence de la Tunisian Operational Research Society (TORS).
</p>
