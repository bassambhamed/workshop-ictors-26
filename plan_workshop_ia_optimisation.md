# Apprendre à décider : l'IA au service de l'optimisation

## Atelier pratique en Python --- du sac à dos classique à l'apprentissage

**Durée :** 3 heures\
**Prérequis :** bases de Python et de recherche opérationnelle ; aucune
connaissance préalable en apprentissage automatique.\
**Matériel :** ordinateur portable avec navigateur et accès à Google
Colab ; aucun logiciel à installer.

------------------------------------------------------------------------

## 1. Positionnement pédagogique

L'atelier est conçu comme un **workshop de programmation guidée**, avec
environ 75 à 80 % du temps consacré au coding et le reste aux rappels
théoriques, aux échanges et à l'interprétation des résultats.

Le fil conducteur est un problème unique : **optimiser le chargement
d'un camion sur une plateforme logistique**. Chaque produit possède un
poids et une marge ; le camion a une capacité maximale. Il faut choisir
les produits à charger afin de maximiser la marge sans dépasser cette
capacité.

L'objectif n'est pas seulement de présenter des algorithmes. Les
participants doivent implémenter, exécuter, modifier les paramètres,
comparer les résultats et comprendre précisément ce que l'apprentissage
automatique apporte --- ou n'apporte pas --- à la résolution.

### Répartition indicative du temps

  Séquence                                    Durée   Rappels / slides   Coding et expérimentation
  ----------------------------------- ------------- ------------------ ---------------------------
  Introduction et mise en situation          10 min             10 min                         ---
  1\. Résolution classique                   55 min              8 min                      47 min
  2\. Apprendre à optimiser                  60 min              8 min                      52 min
  3\. Prédire pour décider                   45 min             10 min                      35 min
  Synthèse et conclusion                     10 min             10 min                         ---
  **Total**                             **180 min**         **46 min**                 **134 min**

La durée de coding est volontairement dominante. Les notebooks doivent
être préparés et testés en amont afin d'éviter les pertes de temps liées
à l'environnement ou à des erreurs techniques non pédagogiques.

------------------------------------------------------------------------

## 2. Introduction et mise en situation --- 10 min

**Format :** quelques slides et une discussion courte.

### Objectifs

-   Présenter le scénario métier du chargement d'un camion.
-   Faire émerger la difficulté combinatoire du problème.
-   Introduire les trois étapes de l'atelier : optimiser, apprendre à
    optimiser, prédire pour décider.

### Slides suggérées

1.  **Le scénario logistique :** une liste de produits, des poids, des
    marges et une capacité limitée.
2.  **La décision à prendre :** quels produits charger ?
3.  **Pourquoi le problème est difficile :** le nombre de combinaisons
    augmente rapidement.
4.  **Le parcours de l'atelier :** optimisation classique, apprentissage
    pour guider l'optimisation, apprentissage orienté décision.

### Formulation du problème

Pour chaque produit (i) :

-   (w_i) : poids du produit ;
-   (p_i) : marge associée ;
-   (x_i) : variable binaire indiquant si le produit est chargé ou non ;
-   \(C\) : capacité maximale du camion.

Le problème du sac à dos 0/1 s'écrit :

\[ `\max `{=tex}`\sum`{=tex}\_{i=1}\^{n} p_i x_i \]

sous la contrainte :

\[ `\sum`{=tex}\_{i=1}\^{n} w_i x_i `\leq `{=tex}C, `\qquad `{=tex}x_i
`\in `{=tex}{0,1}. \]

**Question de lancement :** comment programmer une décision optimale
sans utiliser de solveur externe ?

------------------------------------------------------------------------

# 3. Séquence 1 --- Résolution classique du problème du sac à dos

**Durée : 55 minutes**\
**Objectif :** comprendre que plusieurs algorithmes peuvent résoudre le
même problème, mais avec des garanties, des coûts et des limites
différents.

## 3.1. Rappels théoriques --- 8 min

Slides courtes :

1.  Définition du sac à dos 0/1.
2.  Complexité combinatoire : (2\^n) sous-ensembles possibles.
3.  Différence entre méthode exacte et heuristique.
4.  Principe des cinq méthodes étudiées.

Les rappels doivent rester synthétiques : les participants ont déjà des
bases en recherche opérationnelle.

## 3.2. Coding Lab 1 --- Construire le problème --- 5 min

**Notebook :** `01_knapsack_problem.ipynb`

Démarrer avec une petite instance :

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

weights = np.array([10, 20, 30, 15, 25])
profits = np.array([60, 100, 120, 80, 90])

capacity = 50
n = len(weights)
```

### Travail demandé

1.  Construire un tableau des produits.
2.  Afficher les poids et les marges.
3.  Définir une fonction qui évalue une solution.
4.  Vérifier si la capacité est respectée.
5.  Calculer la marge totale du chargement.

Les participants doivent comprendre la représentation des données et la
fonction d'évaluation avant d'implémenter les algorithmes.

## 3.3. Coding Lab 2 --- Implémenter les algorithmes --- 27 min

Les cinq méthodes sont abordées progressivement.

  -----------------------------------------------------------------------
  Algorithme                          Travail de programmation
  ----------------------------------- -----------------------------------
  Force brute                         Énumérer les combinaisons et
                                      conserver la meilleure solution
                                      faisable

  Glouton                             Trier les produits selon le ratio
                                      marge/poids

  Programmation dynamique             Construire la table des
                                      sous-problèmes

  Branch-and-bound                    Construire l'arbre de recherche et
                                      exploiter des bornes

  Recuit simulé                       Définir le voisinage, la
                                      température et la règle
                                      d'acceptation
  -----------------------------------------------------------------------

### Exemple de squelette à compléter

``` python
def brute_force(weights, profits, capacity):
    best_profit = 0
    best_solution = None

    # TODO 1 : parcourir les combinaisons

    # TODO 2 : vérifier la contrainte de capacité

    # TODO 3 : conserver la meilleure solution faisable

    return best_solution, best_profit
```

### Consignes pédagogiques

Pour chaque algorithme :

-   fournir une cellule de départ avec la signature de la fonction ;
-   demander aux participants de compléter les parties essentielles ;
-   exécuter la fonction sur la même instance de référence ;
-   vérifier la faisabilité et la valeur de la solution ;
-   comparer le résultat avec celui des autres méthodes.

**Point d'attention :** le glouton basé sur le ratio marge/poids ne
garantit pas l'optimum pour le sac à dos 0/1. Le recuit simulé est une
méthode approchée. La programmation dynamique et le branch-and-bound
peuvent fournir une solution exacte si leur implémentation et leurs
conditions d'arrêt sont correctes.

## 3.4. Coding Lab 3 --- Banc d'essai --- 15 min

**Notebook :** `02_algorithm_benchmark.ipynb`

Faire varier la taille des instances :

``` python
problem_sizes = [5, 10, 15, 20, 25, 30, 50, 100]
```

Pour chaque algorithme, mesurer :

-   le temps d'exécution ;
-   la valeur de la solution ;
-   l'écart par rapport à l'optimum lorsque celui-ci est connu ;
-   le comportement lorsque le nombre de produits augmente.

### Visualisations à produire

1.  Temps d'exécution en fonction du nombre de produits.
2.  Valeur des solutions obtenues par les différentes méthodes.
3.  Compromis entre qualité de solution et temps de calcul.

### Questions de discussion

-   Pourquoi le glouton est-il souvent rapide ?
-   Pourquoi sa solution n'est-elle pas toujours optimale ?
-   À partir de quelle taille la force brute devient-elle impraticable ?
-   Dans quels cas le branch-and-bound peut-il être efficace ?
-   Quels paramètres influencent le recuit simulé ?

**Livrable de la séquence :** un premier tableau comparatif des cinq
méthodes, avec des mesures issues des notebooks.

------------------------------------------------------------------------

# 4. Séquence 2 --- Apprendre à optimiser avec le Machine Learning

**Durée : 60 minutes**\
**Objectif :** comprendre comment un modèle de ML peut apprendre à
partir d'instances résolues à l'optimum, puis intervenir dans le
processus d'optimisation.

## 4.1. Rappels théoriques --- 8 min

Slides :

1.  Principe de l'apprentissage supervisé.
2.  Dataset d'instances d'optimisation et de solutions de référence.
3.  Features et labels.
4.  Classification binaire : sélectionner ou ne pas sélectionner un
    produit.
5.  Trois usages du modèle : remplacer, réduire, guider.

Faire comprendre que le modèle apprend à partir de décisions produites
par un algorithme exact. Il ne découvre pas automatiquement une garantie
d'optimalité.

## 4.2. Coding Lab 4 --- Générer le dataset --- 12 min

**Notebook :** `03_learning_to_optimize.ipynb`

### Étape 1 : générer des instances

``` python
import numpy as np

def generate_instance(n, seed=None):
    rng = np.random.default_rng(seed)

    weights = rng.integers(5, 50, n)
    profits = rng.integers(10, 150, n)
    capacity = int(weights.sum() * 0.4)

    return weights, profits, capacity
```

### Étape 2 : résoudre les instances

Générer plusieurs centaines d'instances et les résoudre à l'optimum avec
la programmation dynamique.

``` python
dataset = []

for i in range(500):
    weights, profits, capacity = generate_instance(
        n=15,
        seed=i
    )

    solution, optimum = dynamic_programming(
        weights, profits, capacity
    )

    # Construire une ligne par objet.
    # Ajouter les caractéristiques et le label de sélection.
```

### Étape 3 : construire les variables explicatives

Caractéristiques possibles :

-   poids du produit ;
-   marge du produit ;
-   ratio marge/poids ;
-   capacité totale ou capacité résiduelle, selon la représentation
    retenue ;
-   caractéristiques issues de la relaxation linéaire ;
-   rang ou position selon le ratio marge/poids.

Le label correspond à la décision de sélection de l'objet dans la
solution optimale.

**Précaution méthodologique :** ne pas utiliser comme variable
explicative une information qui provient directement de la solution
optimale à prédire. Cela créerait une fuite de données (*data leakage*).
Les caractéristiques doivent être calculables à partir de l'instance
disponible avant la décision.

## 4.3. Coding Lab 5 --- Entraîner le classifieur --- 12 min

Utiliser Scikit-learn et un Random Forest comme premier modèle.

``` python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))
```

### Analyse demandée

-   Accuracy.
-   Precision.
-   Recall.
-   Matrice de confusion.

**Question centrale :** une bonne précision de classification
signifie-t-elle que le modèle produit une bonne solution d'optimisation
?

Non nécessairement. Une erreur sur un produit peut avoir un impact
important sur la marge globale ou sur le respect de la capacité. Il faut
donc évaluer la qualité de la décision finale, et pas uniquement la
qualité de classification.

## 4.4. Coding Lab 6 --- Trois usages de l'IA --- 20 min

### Approche 1 : le ML remplace l'optimisation

Le classifieur prédit directement les produits à sélectionner.

Travail demandé :

1.  Prédire les décisions de sélection.
2.  Construire le chargement correspondant.
3.  Vérifier la capacité.
4.  Calculer la marge réelle obtenue.
5.  Comparer avec la solution optimale.

Le modèle peut produire une solution infaisable : il faut donc prévoir
une règle de réparation ou de contrôle, et mesurer son effet.

### Approche 2 : le ML réduit le problème

Le classifieur identifie un sous-ensemble de produits candidats. Un
algorithme exact est ensuite appliqué à ce sous-ensemble.

Travail demandé :

1.  Définir un seuil de sélection à partir des probabilités prédites.
2.  Construire le sous-ensemble candidat.
3.  Résoudre exactement le problème réduit.
4.  Comparer le temps de calcul et la marge obtenue avec la résolution
    exacte du problème complet.

**Point important :** cette réduction ne garantit pas de conserver
l'optimum global. Si un produit de la solution optimale est éliminé,
l'optimum du problème réduit peut être inférieur à celui du problème
initial.

### Approche 3 : le ML guide le branch-and-bound

Le modèle attribue une priorité aux objets ou aux branches à explorer.
Il peut aider à visiter plus tôt des branches prometteuses.

Travail demandé :

1.  Produire un score ou un ordre de priorité avec le modèle.
2.  Modifier l'ordre d'exploration du branch-and-bound.
3.  Conserver les bornes et les règles d'élagage valides.
4.  Comparer le nombre de nœuds explorés et le temps de calcul.

**Garantie d'optimalité :** le ML peut modifier l'ordre de visite, mais
ne doit pas supprimer arbitrairement des branches. Si les règles exactes
de branch-and-bound sont préservées, l'algorithme peut conserver sa
garantie d'optimalité.

## 4.5. Coding Lab 7 --- Comparaison expérimentale --- 8 min

Construire un tableau de synthèse :

  Méthode                   Temps    Qualité de la solution   Optimalité garantie
  ------------------------- -------- ------------------------ ---------------------------
  Programmation dynamique   Mesuré   Référence                Oui
  ML seul                   Mesuré   À mesurer                Non
  ML + réduction            Mesuré   À mesurer                Non en général
  ML + B&B guidé            Mesuré   À mesurer                Oui si le B&B reste exact

Réaliser les tests sur des instances différentes de celles utilisées
pour l'entraînement. Discuter la généralisation et les situations dans
lesquelles le modèle n'apporte aucun gain.

------------------------------------------------------------------------

# 5. Séquence 3 --- Prédire pour décider : Decision-Focused Learning

**Durée : 45 minutes**\
**Objectif :** dépasser la prédiction classique et comprendre comment
entraîner un modèle en tenant compte de la qualité de la décision
finale.

## 5.1. Rappels théoriques --- 10 min

Slides :

1.  Les marges sont inconnues au moment de la décision.
2.  Elles dépendent d'un contexte : saison, prix, météo, demande, etc.
3.  Approche classique *Predict-Then-Optimize*.
4.  Limites d'une perte de prédiction comme la MSE.
5.  Principe de l'apprentissage orienté décision et de SPO+.

### Question à poser

Faut-il chercher à prédire les marges le plus précisément possible, ou à
prendre les meilleures décisions possibles à partir des marges prédites
?

Introduire la distinction entre erreur statistique de prédiction et
regret décisionnel.

## 5.2. Coding Lab 8 --- Générer les données contextuelles --- 10 min

**Notebook :** `04_decision_focused_learning.ipynb`

Créer un jeu de données synthétique dans lequel la marge dépend de
variables contextuelles.

``` python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500

season = rng.integers(0, 4, n)
price = rng.uniform(10, 100, n)
weather = rng.uniform(0, 1, n)

true_profit = (
    50
    - 0.3 * price
    + 10 * season
    + 15 * weather
    + rng.normal(0, 5, n)
)
```

Travail demandé :

-   générer les contextes ;
-   calculer les marges réelles ;
-   construire les variables explicatives ;
-   séparer les données d'entraînement et de test.

Pour un véritable problème multi-produit, chaque instance devra contenir
un vecteur de marges, un vecteur de poids et une capacité commune. Le
notebook doit conserver cette structure afin que l'oracle d'optimisation
puisse traiter chaque instance complète.

## 5.3. Coding Lab 9 --- Predict-Then-Optimize --- 12 min

Première approche :

1.  Entraîner un modèle de régression pour prédire les marges.
2.  Prédire les marges sur les instances de test.
3.  Injecter les marges prédites dans le problème du sac à dos.
4.  Résoudre le problème avec l'algorithme exact.
5.  Évaluer la décision avec les marges réelles.

Exemple de modèle :

``` python
from sklearn.ensemble import RandomForestRegressor

regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

regressor.fit(X_train, y_train)
predicted_profit = regressor.predict(X_test)
```

Pour chaque instance de test, appeler ensuite l'algorithme de sac à dos
avec les marges prédites. Évaluer la sélection obtenue en utilisant les
marges réelles correspondantes.

Mesurer :

-   l'erreur de prédiction ;
-   la marge réelle de la décision ;
-   le regret par rapport à la décision optimale calculée avec les
    marges réelles.

## 5.4. Coding Lab 10 --- Apprentissage orienté décision avec SPO+ --- 18 min

C'est la partie la plus avancée du workshop.

### Notions à rappeler

-   Une perte MSE mesure l'écart entre les marges réelles et prédites.
-   Une perte orientée décision mesure l'impact de la prédiction sur la
    décision optimale.
-   SPO+ est une perte surrogate conçue pour permettre l'apprentissage
    de prédicteurs en tenant compte d'un problème d'optimisation en
    aval.

Pour une formulation de minimisation avec vecteur de coûts (c),
prédiction (`\hat `{=tex}c) et ensemble de décisions faisables (S), une
écriture de la perte SPO+ est :

\[ L\_{SPO+}(`\hat `{=tex}c,c) =
`\max`{=tex}\_{w`\in `{=tex}S}(c-2`\hat `{=tex}c)\^T w
+2`\hat `{=tex}c\^T w\^*(c) -c\^T w\^*(c), \]

où (w\^\*(c)) désigne une solution optimale pour les coûts réels.

### Travail de coding

1.  Définir l'oracle d'optimisation : l'algorithme exact du sac à dos.
2.  Formuler le problème en coûts, par exemple en utilisant l'opposé des
    marges pour passer d'une maximisation à une minimisation.
3.  Implémenter la perte SPO+ avec la convention choisie.
4.  Calculer le sous-gradient.
5.  Construire une boucle d'entraînement avec une mise à jour des
    paramètres.
6.  Comparer le modèle SPO+ au modèle entraîné avec la MSE.

**Préparation recommandée :** fournir une implémentation de l'oracle et
un squelette de la boucle d'apprentissage. Les apprenants complètent les
étapes essentielles, exécutent le code et interprètent les résultats.
Coder toute l'architecture mathématique depuis zéro serait trop
ambitieux dans le temps disponible.

La convention de signe, le sens de l'optimisation et le calcul du
sous-gradient doivent être vérifiés ensemble dans le notebook. L'oracle
doit résoudre le problème correspondant exactement à la formulation
utilisée.

## 5.5. Coding Lab 11 --- Comparaison finale --- 5 min

Comparer les deux approches sur les mêmes instances de test.

  Indicateur                     Predict-Then-Optimize   SPO+
  ------------------------------ ----------------------- ---------------
  Erreur de prédiction           MSE                     MSE à mesurer
  Valeur réelle de la décision   À mesurer               À mesurer
  Regret décisionnel             À mesurer               À mesurer

Pour une formulation de maximisation, le regret peut s'écrire :

\[ Regret = f(w\^\*(p),p)-f(w(`\hat `{=tex}p),p), \]

où (p) représente les marges réelles, (w\^\*(p)) la décision optimale
avec les marges réelles et (w(`\hat `{=tex}p)) la décision obtenue à
partir des marges prédites.

L'objectif est de vérifier si une meilleure prédiction produit
réellement une meilleure décision, et si l'apprentissage orienté
décision améliore le résultat sur les instances testées.

------------------------------------------------------------------------

# 6. Synthèse et conclusion --- 10 min

Prévoir trois slides.

### Slide 1 --- Ce que nous avons appris

-   L'optimisation classique fournit des solutions et des garanties.
-   Le ML peut accélérer ou guider la recherche.
-   L'apprentissage orienté décision cherche à améliorer directement la
    qualité des décisions.

### Slide 2 --- Trois niveaux d'intégration de l'IA

1.  **Prédiction :** le ML prédit les variables nécessaires à la
    décision.
2.  **Assistance à l'optimisation :** le ML guide l'algorithme ou aide à
    réduire l'espace de recherche.
3.  **Apprentissage orienté décision :** l'algorithme d'optimisation
    intervient dans la boucle d'apprentissage.

### Slide 3 --- Message final

L'IA ne remplace pas la recherche opérationnelle. La recherche
opérationnelle nourrit l'IA, l'IA peut guider l'optimisation, et
l'algorithme d'optimisation peut lui-même servir à entraîner le modèle.

------------------------------------------------------------------------

# 7. Organisation des notebooks Python

Les notebooks sont à fournir dans un dossier ou dépôt accessible aux
participants.

``` text
atelier-ia-optimisation/
│
├── 00_introduction.ipynb
├── 01_knapsack_problem.ipynb
├── 02_algorithm_benchmark.ipynb
├── 03_learning_to_optimize.ipynb
├── 04_decision_focused_learning.ipynb
├── 05_experiment_analysis.ipynb
│
├── knapsack.py
└── README.md
```

### Rôle des notebooks

  --------------------------------------------------------------------------
  Notebook                               Contenu
  -------------------------------------- -----------------------------------
  `00_introduction.ipynb`                Présentation du scénario, données
                                         et formulation

  `01_knapsack_problem.ipynb`            Représentation du problème et
                                         premières fonctions

  `02_algorithm_benchmark.ipynb`         Cinq algorithmes et comparaison
                                         expérimentale

  `03_learning_to_optimize.ipynb`        Génération du dataset,
                                         classification et trois usages du
                                         ML

  `04_decision_focused_learning.ipynb`   Predict-Then-Optimize et SPO+

  `05_experiment_analysis.ipynb`         Consolidation des mesures,
                                         graphiques et interprétation

  `knapsack.py`                          Fonctions communes de génération,
                                         évaluation et résolution

  `README.md`                            Instructions d'ouverture et
                                         d'exécution dans Google Colab
  --------------------------------------------------------------------------

## Structure pédagogique obligatoire de chaque notebook

Chaque notebook doit respecter la même organisation :

1.  **Contexte métier :** situation à résoudre.
2.  **Rappel théorique :** notions indispensables, en quelques lignes.
3.  **Code de départ :** imports, environnement et données.
4.  **Coding guidé :** cellules à compléter par les participants.
5.  **Exécution :** tester le code et observer les résultats.
6.  **Expérimentation :** modifier les paramètres et les données.
7.  **Analyse :** interpréter les résultats.
8.  **Challenge :** petite extension à réaliser de manière autonome.

### Conception des cellules de coding

Pour favoriser l'apprentissage actif :

-   ne pas afficher immédiatement le code complet ;
-   fournir d'abord le contexte, les objectifs et les signatures des
    fonctions ;
-   laisser les participants compléter les parties importantes ;
-   proposer des indices progressifs ;
-   fournir une solution de référence après la phase de recherche ;
-   inclure des tests automatiques simples pour vérifier les résultats.

------------------------------------------------------------------------

# 8. Modalités d'animation

L'atelier doit rester centré sur l'activité des participants, et non sur
une démonstration continue du formateur.

  Activité                                        Part indicative
  --------------------------------------------- -----------------
  Explications et rappels du formateur                       20 %
  Coding individuel ou en binôme                             60 %
  Comparaison et interprétation des résultats                15 %
  Challenges et discussion                                    5 %

### Rôle du formateur

-   Présenter brièvement le problème et les objectifs de chaque
    séquence.
-   Expliquer les notions nécessaires au moment où elles deviennent
    utiles.
-   Laisser les participants coder et expérimenter.
-   Intervenir avec des indices plutôt qu'en donnant immédiatement la
    solution.
-   Organiser des comparaisons collectives des résultats.
-   Insister sur les limites, les hypothèses et les garanties des
    méthodes.

### Règle pédagogique centrale

Chaque fois qu'un participant introduit de l'IA, il doit pouvoir
répondre à trois questions :

1.  Qu'est-ce qui a changé dans le code et dans la méthode ?
2.  Qu'est-ce que cette modification est censée améliorer ?
3.  L'amélioration est-elle réellement mesurable sur des instances de
    test ?

------------------------------------------------------------------------

# 9. Résultats d'apprentissage attendus

À la fin des trois heures, les participants doivent être capables de :

-   implémenter et comparer plusieurs algorithmes de résolution du sac à
    dos ;
-   générer un dataset à partir d'instances résolues à l'optimum ;
-   entraîner un classifieur pour prédire des décisions de sélection ;
-   intégrer un modèle ML dans une procédure d'optimisation ;
-   distinguer Predict-Then-Optimize de l'apprentissage orienté décision
    ;
-   comprendre le rôle de SPO+ et de l'oracle d'optimisation ;
-   évaluer une approche IA avec des métriques décisionnelles, et pas
    uniquement statistiques ;
-   identifier les situations dans lesquelles l'IA apporte un gain,
    n'apporte rien ou dégrade la qualité de la décision.

------------------------------------------------------------------------

# 10. Préparation technique et points de vigilance

Pour assurer le bon déroulement de l'atelier :

1.  Tester tous les notebooks dans Google Colab avant la séance.
2.  Préparer des instances de taille adaptée à la durée de chaque
    exercice.
3.  Fournir une version de référence des fonctions de résolution pour
    les étapes qui en dépendent.
4.  Vérifier les temps d'exécution sur les tailles d'instances
    proposées.
5.  Préparer les jeux de données et les graines aléatoires pour rendre
    les résultats reproductibles.
6.  Prévoir des cellules de secours si un participant prend du retard.
7.  Vérifier la cohérence des conventions de maximisation/minimisation
    dans la partie SPO+.
8.  Prévoir des tests de faisabilité pour chaque solution produite.
9.  Séparer les données d'entraînement et de test au niveau des
    instances, afin d'évaluer correctement la généralisation.
10. Mesurer le temps total de calcul, y compris le coût de prédiction du
    modèle lorsque cela est pertinent.

**Attention au périmètre :** les cinq algorithmes, les trois usages du
ML et SPO+ représentent un programme dense pour trois heures. Pour tenir
le timing, les notebooks doivent être fortement préparés : les
participants codent les fonctions centrales et les expériences, tandis
que les infrastructures répétitives et les fonctions auxiliaires sont
déjà disponibles.

------------------------------------------------------------------------

## Message à retenir

Le véritable apport de cet atelier est la comparaison expérimentale.
L'objectif n'est pas de montrer que l'IA est systématiquement meilleure,
mais de faire comprendre dans quelles conditions elle peut améliorer la
résolution d'un problème d'optimisation.

**La recherche opérationnelle nourrit l'IA, l'IA guide la recherche
opérationnelle, et l'optimisation peut devenir un composant de
l'apprentissage lui-même.**
