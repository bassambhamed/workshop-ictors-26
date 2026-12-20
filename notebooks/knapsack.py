"""
knapsack.py — Fonctions de référence du workshop IC-TORS'26
============================================================

« Apprendre à décider : l'IA au service de l'optimisation »
Atelier pratique en Python — du sac à dos classique à l'apprentissage
Bassem Ben Hamed — ENET'Com, Université de Sfax
IC-TORS'26, Sousse, 20–22 décembre 2026


À QUOI SERT CE FICHIER ?
------------------------
Ce module regroupe les fonctions communes aux trois notebooks du workshop.
Les notebooks réécrivent les algorithmes pas à pas, pour les expliquer ; ce
fichier en contient des versions DE RÉFÉRENCE, testées et commentées. Il sert à :

  1. Fournir    : l'instance du cours et un générateur d'instances aléatoires
                  reproductibles.
  2. Vérifier   : les fonctions écrites dans un notebook sont comparées à
                  l'optimum calculé ici (voir check_solver).
  3. Réutiliser : les séquences 2 et 3 s'appuient sur ces fonctions
                  (programmation dynamique, branch-and-bound, etc.).


CHARGEMENT
----------
Ce fichier doit se trouver dans le même dossier que les notebooks, qui le
chargent avec « import knapsack as kp ». Sur Google Colab, la première cellule
de chaque notebook demande de choisir ce fichier sur votre ordinateur.


CONTENU
-------
  1. Données ................ reference_instance, generate_instance
  2. Évaluation ............. evaluate, gap_to_optimum
  3. Relaxation linéaire .... lp_relaxation
  4. Méthodes exactes ....... brute_force, dynamic_programming, branch_and_bound
  5. Heuristiques ........... greedy, simulated_annealing
  6. Outils du notebook ..... solve_and_time, format_seconds, show_solution,
                              check_solver


CONVENTIONS (valables dans tout le module)
------------------------------------------
  weights   tableau numpy d'entiers > 0 : poids w_i des n produits
  profits   tableau numpy de nombres    : marges p_i des n produits
  capacity  entier >= 0                 : capacité C du camion
  x         tableau numpy de 0 et de 1  : x[i] = 1 si le produit i est chargé

Attention : les indices Python commencent à 0. Le produit « P1 » des slides
correspond à l'indice 0, le produit « P5 » à l'indice 4.

Tous les algorithmes ont la même signature et renvoient le même couple :

    x, valeur = algorithme(weights, profits, capacity)

où « valeur » est la marge totale de la solution x. Grâce à cette signature
commune, le banc d'essai peut appeler les cinq méthodes de la même façon.


EXEMPLE
-------
    >>> import knapsack as kp
    >>> w, p, C = kp.reference_instance()
    >>> x, valeur = kp.dynamic_programming(w, p, C)
    >>> x.tolist(), valeur
    ([1, 1, 0, 1, 0], 240)

Pour vérifier le module lui-même :  python knapsack.py
"""

# --- Bibliothèques utilisées ------------------------------------------------
import itertools   # énumération des combinaisons (force brute)
import math        # exponentielle (règle d'acceptation du recuit simulé)
import time        # chronomètre (banc d'essai)

import numpy as np  # calcul sur des tableaux de nombres


# =============================================================================
# 1. DONNÉES
# =============================================================================

# L'instance de référence des slides : 5 produits, un camion de capacité 50.
# On la stocke sous forme de tuples, qui ne peuvent pas être modifiés : chaque
# appel à reference_instance() fabrique des tableaux neufs, que l'on peut
# modifier sans risque d'abîmer l'original.
REFERENCE_WEIGHTS = (10, 20, 30, 15, 25)
REFERENCE_PROFITS = (60, 100, 120, 80, 90)
REFERENCE_CAPACITY = 50


def reference_instance():
    """Renvoie l'instance de référence du cours : (weights, profits, capacity).

    Son optimum vaut 240, avec x = [1, 1, 0, 1, 0] (produits P1, P2 et P4).

    Exemple
    -------
    >>> w, p, C = reference_instance()
    >>> w.tolist(), p.tolist(), C
    ([10, 20, 30, 15, 25], [60, 100, 120, 80, 90], 50)
    """
    return np.array(REFERENCE_WEIGHTS), np.array(REFERENCE_PROFITS), REFERENCE_CAPACITY


def generate_instance(n, seed=None):
    """Génère une instance aléatoire de n produits : (weights, profits, capacity).

    Règles de génération (les mêmes dans tous les notebooks) :
      - poids    : entiers tirés au hasard entre 5 et 49 ;
      - marges   : entiers tirés au hasard entre 10 et 149 ;
      - capacité : 40 % du poids total, arrondie à l'entier inférieur.
        On ne peut donc charger qu'environ 40 % des produits : il faut choisir.

    Paramètres
    ----------
    n    : nombre de produits.
    seed : graine du générateur aléatoire. La même graine donne toujours la
           même instance, sur toutes les machines. C'est indispensable pour
           que chacun compare ses résultats sur les mêmes données.
           Avec seed=None, l'instance change à chaque appel.
    """
    # default_rng crée un générateur de nombres aléatoires (API moderne de numpy).
    rng = np.random.default_rng(seed)
    # rng.integers(a, b, n) tire n entiers dans [a, b[ : la borne b est EXCLUE.
    weights = rng.integers(5, 50, n)      # poids dans {5, ..., 49}
    profits = rng.integers(10, 150, n)    # marges dans {10, ..., 149}
    capacity = int(weights.sum() * 0.4)   # int() arrondit vers le bas
    return weights, profits, capacity


# =============================================================================
# 2. ÉVALUATION D'UNE SOLUTION
# =============================================================================

def _to_python(value):
    """Convertit un nombre numpy (np.int64, np.float64...) en nombre Python.

    Purement cosmétique : 240 s'affiche « 240 » au lieu de « np.int64(240) ».
    (Le tiret bas au début du nom signale une fonction interne au module.)
    """
    return value.item() if isinstance(value, np.generic) else value


def evaluate(x, weights, profits, capacity):
    """Évalue une solution x. Renvoie (poids_total, marge_totale, faisable).

      poids_total  = somme des w_i * x_i
      marge_totale = somme des p_i * x_i
      faisable     = True si poids_total <= capacity, False sinon

    x peut être une liste, un tuple ou un tableau numpy de 0 et de 1.

    Exemple
    -------
    >>> w, p, C = reference_instance()
    >>> evaluate([1, 1, 0, 1, 0], w, p, C)
    (45, 240, True)
    >>> evaluate([1, 1, 1, 0, 0], w, p, C)     # 60 > 50 : infaisable
    (60, 280, False)
    """
    x = np.asarray(x)                     # liste ou tuple -> tableau numpy
    if x.shape != (len(weights),):
        raise ValueError(f"x doit contenir {len(weights)} valeurs (une par produit), "
                         f"il en contient {x.size}.")
    # np.dot(a, b) est le produit scalaire : a_1*b_1 + a_2*b_2 + ... + a_n*b_n.
    # Comme x_i vaut 0 ou 1, il additionne exactement les produits chargés.
    total_weight = _to_python(np.dot(x, weights))
    total_profit = _to_python(np.dot(x, profits))
    feasible = bool(total_weight <= capacity)
    return total_weight, total_profit, feasible


def gap_to_optimum(value, optimum):
    """Écart relatif à l'optimum, en % : 100 * (optimum - valeur) / optimum.

    0 % signifie que la solution est optimale ; 5 % signifie qu'elle
    rapporte 5 % de moins que la meilleure solution possible.
    """
    if optimum == 0:                      # cas dégénéré : rien ne peut être chargé
        return 0.0
    return 100.0 * (optimum - value) / optimum


# =============================================================================
# 3. RELAXATION LINÉAIRE
# =============================================================================

def lp_relaxation(weights, profits, capacity):
    """Relaxation linéaire du sac à dos (« sac à dos fractionnaire »).

    On relâche la contrainte x_i ∈ {0, 1} en 0 <= x_i <= 1 : on peut charger une
    FRACTION d'un produit. Ce problème relâché se résout exactement par un
    glouton :
      1. trier les produits par ratio p_i / w_i décroissant ;
      2. les charger entièrement tant qu'ils rentrent ;
      3. avec le premier produit qui ne rentre pas, charger la fraction qui
         remplit exactement la place restante, puis s'arrêter.

    Sa valeur est une BORNE SUPÉRIEURE de l'optimum 0/1 : en relâchant une
    contrainte, on ne peut que faire aussi bien ou mieux. C'est la borne
    utilisée par le branch-and-bound. En séquence 2, x_lp servira aussi de
    variable explicative (feature) pour le modèle d'apprentissage.

    Renvoie
    -------
    (x_lp, valeur) : x_lp est un tableau de réels compris entre 0 et 1.

    Exemple (mini-exemple des slides)
    -------
    >>> x_lp, borne = lp_relaxation([10, 20, 30], [60, 100, 120], 50)
    >>> x_lp.round(2).tolist(), borne     # P1 et P2 entiers, puis 20/30 de P3
    ([1.0, 1.0, 0.67], 240.0)
    """
    w = np.asarray(weights, dtype=float)
    p = np.asarray(profits, dtype=float)
    x_lp = np.zeros(len(w))
    room = float(capacity)                # place restante dans le camion
    # np.argsort trie par ordre CROISSANT : on trie donc « -ratio » pour obtenir
    # les indices du meilleur ratio au moins bon. kind="stable" garde l'ordre
    # d'origine en cas d'égalité (résultat reproductible).
    for i in np.argsort(-(p / w), kind="stable"):
        if p[i] <= 0:                     # une marge nulle ou négative n'apporte rien
            break                         # (et les suivantes non plus : ratios triés)
        if w[i] <= room:                  # le produit rentre entièrement
            x_lp[i] = 1.0
            room -= w[i]
        else:                             # il ne rentre pas : on en prend une fraction
            x_lp[i] = room / w[i]
            break                         # le camion est plein
    return x_lp, float(p @ x_lp)          # p @ x_lp : produit scalaire (comme np.dot)


# =============================================================================
# 4. MÉTHODES EXACTES
# =============================================================================

def brute_force(weights, profits, capacity, max_n=25):
    """Force brute : énumère les 2^n solutions et garde la meilleure faisable.

    Exacte (on regarde toutes les solutions), mais le nombre de solutions
    double à chaque produit ajouté : impraticable au-delà d'une vingtaine
    de produits.

    max_n : garde-fou. Au-delà de max_n produits, la fonction refuse de se
            lancer (2^25, soit 33 millions de solutions, prend déjà plusieurs
            minutes).
    """
    n = len(weights)
    if n > max_n:
        raise ValueError(f"Force brute refusée pour n = {n} : 2^{n} = {2 ** n:.2e} "
                         f"solutions, ce serait beaucoup trop long (limite : n <= {max_n}).")
    # Listes Python plutôt que tableaux numpy : pour des millions de petits calculs
    # sur 20 nombres, c'est plus rapide (numpy est efficace sur de GROS tableaux).
    w = np.asarray(weights).tolist()
    p = np.asarray(profits).tolist()

    best_x, best_value = (0,) * n, 0      # le camion vide : faisable, marge 0
    # itertools.product((0, 1), repeat=n) énumère les 2^n vecteurs de 0 et de 1 :
    # (0,...,0,0), (0,...,0,1), (0,...,1,0), ..., (1,...,1,1).
    for x in itertools.product((0, 1), repeat=n):
        # itertools.compress(w, x) ne garde que les w_i pour lesquels x_i = 1 :
        # leur somme est le poids total de la solution x.
        load = sum(itertools.compress(w, x))
        if load <= capacity:                          # solution faisable ?
            value = sum(itertools.compress(p, x))     # sa marge totale
            if value > best_value:                    # meilleure que la meilleure connue ?
                best_x, best_value = x, value
    return np.array(best_x, dtype=int), best_value


def dynamic_programming(weights, profits, capacity):
    """Programmation dynamique : solution exacte en (n+1) x (C+1) opérations.

    Principe (le notebook 01 construit la table complète, case par case) :
      V(i, c) = meilleure marge avec les i premiers produits et une capacité c
      V(0, c) = 0                                  (aucun produit : marge nulle)
      V(i, c) = max( V(i-1, c),                    sans le produit i
                     p_i + V(i-1, c - w_i) )       avec le produit i (si w_i <= c)
    La marge optimale est V(n, C). On retrouve ensuite la solution en
    « remontant » la table à partir de la case (n, C).

    Version optimisée : au lieu de remplir la table case par case avec deux
    boucles imbriquées, on calcule une LIGNE entière (toutes les capacités c
    à la fois) en une seule opération numpy. On garde en mémoire :
      - best[c]    : la dernière ligne calculée, V(i, c) pour c = 0..C ;
      - take[i, c] : True si, dans la case (i, c), on charge le produit i.
    Le tableau take suffit pour la remontée.

    Les poids et la capacité doivent être ENTIERS : ils servent d'indices de
    colonnes. Les marges peuvent être réelles, voire négatives (utile en
    séquence 3, où l'on optimise avec des marges prédites).

    Complexité « pseudo-polynomiale » : elle dépend de la VALEUR de C, pas
    seulement du nombre de produits.
    """
    w = np.asarray(weights)
    if not np.issubdtype(w.dtype, np.integer):            # poids réels ?
        if not np.all(w == np.round(w)):
            raise ValueError("La programmation dynamique exige des poids entiers.")
        w = w.astype(int)                                 # 10.0 -> 10
    p = np.asarray(profits)
    n, C = len(w), int(capacity)

    # Type des nombres de la table : entier si les marges sont entières, réel sinon.
    dtype = np.int64 if np.issubdtype(p.dtype, np.integer) else np.float64
    best = np.zeros(C + 1, dtype=dtype)       # ligne V(0, .) : aucun produit -> 0
    take = np.zeros((n, C + 1), dtype=bool)   # décisions, pour la remontée

    for i in range(n):                        # on ajoute les produits un par un
        wi, pi = int(w[i]), p[i]
        if wi > C:
            continue      # le produit ne rentre jamais : la ligne ne change pas
        # Pour toutes les capacités c = wi, wi+1, ..., C en même temps :
        without_i = best[wi:]                 # V(i-1, c)            sans le produit i
        with_i = best[:C + 1 - wi] + pi       # V(i-1, c - wi) + pi  avec le produit i
        better = with_i > without_i           # tableau de True/False : charger i ?
        take[i, wi:] = better
        best[wi:] = np.where(better, with_i, without_i)   # le max des deux, case par case
        # Les capacités c < wi ne changent pas : le produit n'y rentre pas.

    # Remontée : on part de la case (n, C) et on remonte vers la ligne 0.
    x = np.zeros(n, dtype=int)
    c = C
    for i in range(n - 1, -1, -1):            # i = n-1, n-2, ..., 0
        if take[i, c]:                        # le produit i est dans la solution optimale...
            x[i] = 1
            c -= int(w[i])                    # ... il reste c - w_i pour les produits précédents
    return x, _to_python(best[C])


def branch_and_bound(weights, profits, capacity, order=None, return_stats=False):
    """Branch-and-bound : exploration en profondeur d'un arbre de décisions.

    Trois mots-clés :
      BRANCHER : on fixe les produits un par un, d'abord x_i = 1, puis x_i = 0.
                 Chaque nœud de l'arbre est une solution partielle.
      BORNER   : pour chaque nœud, on calcule une borne supérieure B de ce que
                 l'on peut encore espérer : la marge déjà acquise + la
                 relaxation linéaire sur les produits non encore fixés.
      ÉLAGUER  : si B <= meilleure marge déjà trouvée, aucune solution de ce
                 sous-arbre ne peut faire mieux : on ne l'explore pas.

    La méthode est EXACTE : on n'élague que des sous-arbres dont la borne
    prouve qu'ils ne contiennent rien de meilleur.

    Paramètres
    ----------
    order        : ordre dans lequel on fixe les produits (liste d'indices).
                   Par défaut : ratio p_i / w_i décroissant. En séquence 2, un
                   modèle d'apprentissage proposera cet ordre (« le ML guide le
                   branch-and-bound ») : la solution reste optimale, seul le
                   nombre de nœuds explorés change.
    return_stats : si True, renvoie aussi un dictionnaire {"nodes": nombre de
                   nœuds explorés}.

    Renvoie
    -------
    (x, valeur), ou (x, valeur, stats) si return_stats=True.
    """
    w = np.asarray(weights).tolist()
    p = np.asarray(profits).tolist()
    n = len(w)

    # Produits triés par ratio décroissant : sert à calculer la borne.
    ratios = np.asarray(p, dtype=float) / np.asarray(w, dtype=float)
    by_ratio = [int(i) for i in np.argsort(-ratios, kind="stable")]
    # Ordre de branchement : celui fourni, ou par défaut celui des ratios.
    branch_order = by_ratio if order is None else [int(i) for i in order]
    if sorted(branch_order) != list(range(n)):
        raise ValueError("order doit contenir chaque indice de produit exactement une fois.")

    fixed = [False] * n          # fixed[i] : le produit i est-il déjà fixé (à 0 ou à 1) ?
    x = [0] * n                  # solution partielle en cours de construction
    # Meilleure solution connue et compteur de nœuds. On les range dans un
    # dictionnaire pour pouvoir les modifier depuis la fonction interne explore.
    best = {"x": [0] * n, "value": 0, "nodes": 0}

    def bound(load, value):
        """Borne supérieure du nœud : relaxation linéaire sur les produits libres."""
        room = capacity - load                # place restante
        b = value                             # marge déjà acquise
        for i in by_ratio:                    # produits du meilleur ratio au moins bon
            if fixed[i] or p[i] <= 0:         # déjà fixé, ou sans intérêt : on passe
                continue
            if w[i] <= room:                  # il rentre entièrement
                room -= w[i]
                b += p[i]
            else:                             # il ne rentre pas : une fraction, puis stop
                b += p[i] * room / w[i]
                break
        return b

    def explore(depth, load, value):
        """Explore le nœud où les `depth` premiers produits de branch_order sont fixés."""
        best["nodes"] += 1
        # Fixer à 0 les produits encore libres donne une solution faisable :
        # si elle bat la meilleure solution connue, on la retient.
        if value > best["value"]:
            best["x"], best["value"] = x.copy(), value
        if depth == n:                        # feuille : tous les produits sont fixés
            return
        if bound(load, value) <= best["value"]:
            return                            # ÉLAGUER : rien de mieux dans ce sous-arbre
        i = branch_order[depth]               # BRANCHER sur le produit suivant
        fixed[i] = True
        if load + w[i] <= capacity:           # branche x_i = 1 (seulement s'il rentre)
            x[i] = 1
            explore(depth + 1, load + w[i], value + p[i])
            x[i] = 0                          # on « défait » ce choix avant l'autre branche
        explore(depth + 1, load, value)       # branche x_i = 0
        fixed[i] = False                      # en remontant, le produit redevient libre

    explore(0, 0, 0)                          # départ à la racine : rien n'est fixé
    result = (np.array(best["x"], dtype=int), best["value"])
    if return_stats:
        return result + ({"nodes": best["nodes"]},)
    return result


# =============================================================================
# 5. HEURISTIQUES
# =============================================================================

def greedy(weights, profits, capacity):
    """Glouton : charge les produits par ratio marge/poids décroissant.

    On parcourt les produits du meilleur ratio au moins bon, et on charge
    chaque produit qui rentre encore dans la place restante.
    Très rapide (un tri, puis un seul passage), mais sans garantie :
    l'algorithme ne revient jamais sur une décision.

    Exemple où il se trompe (mini-exemple des slides) :
    >>> x, valeur = greedy([10, 20, 30], [60, 100, 120], 50)
    >>> x.tolist(), valeur            # l'optimum vaut 220 (produits P2 et P3)
    ([1, 1, 0], 160)
    """
    w = np.asarray(weights)
    p = np.asarray(profits)
    x = np.zeros(len(w), dtype=int)           # au départ, le camion est vide
    load = 0                                  # poids déjà chargé
    for i in np.argsort(-(p / w), kind="stable"):    # du meilleur ratio au moins bon
        if p[i] > 0 and load + w[i] <= capacity:     # il rapporte et il rentre : on le charge
            x[i] = 1
            load += w[i]
    return x, _to_python(np.dot(x, p))


def simulated_annealing(weights, profits, capacity, T0=100.0, alpha=0.95,
                        n_iter=20000, steps_per_temp=200, seed=0, return_history=False):
    """Recuit simulé : une recherche locale qui accepte parfois de reculer.

    Déroulement
      1. Départ : le camion vide (solution faisable), température T = T0.
      2. Voisin : on tire un produit au hasard et on inverse sa décision
         (on l'ajoute s'il n'est pas chargé, on le retire s'il l'est).
         Un voisin qui dépasse la capacité est ignoré.
      3. Acceptation : soit delta = marge(voisin) - marge(solution courante).
           - si delta >= 0 : on accepte toujours (on progresse) ;
           - si delta < 0  : on accepte avec la probabilité exp(delta / T).
         Quand T est grand, on accepte souvent de reculer (exploration) ;
         quand T est petit, presque jamais (on ne fait plus que progresser).
      4. Refroidissement : toutes les `steps_per_temp` itérations, T <- alpha * T.
    On renvoie la MEILLEURE solution rencontrée, pas la dernière.

    Paramètres
    ----------
    T0             : température initiale (de l'ordre d'une marge : 100 ici).
    alpha          : facteur de refroidissement, entre 0 et 1 (0,95 : lent).
    n_iter         : nombre total de voisins essayés.
    steps_per_temp : nombre d'itérations par palier de température.
    seed           : graine (même graine -> même résultat ; None : aléatoire).
    return_history : si True, renvoie aussi la liste des marges de la solution
                     courante, itération par itération (pour tracer la recherche).
    """
    w = np.asarray(weights).tolist()
    p = np.asarray(profits).tolist()
    n = len(w)
    rng = np.random.default_rng(seed)
    # On tire tous les nombres aléatoires d'un coup (plus rapide qu'un par un) :
    #   candidates[k] : le produit dont on inverse la décision à l'itération k ;
    #   u[k]          : un nombre uniforme dans [0, 1[ pour la règle d'acceptation.
    candidates = rng.integers(0, n, size=n_iter).tolist()
    u = rng.random(n_iter).tolist()

    x = [0] * n                               # 1. départ : camion vide
    load, value = 0, 0                        # poids et marge de la solution courante
    best_x, best_value = x.copy(), value      # meilleure solution rencontrée
    T = T0
    history = []

    for k in range(n_iter):
        i = candidates[k]
        # 2. Voisin : effet de l'inversion du produit i sur le poids et la marge.
        #    Inutile de réévaluer toute la solution : seul le produit i change.
        if x[i] == 0:
            d_load, delta = w[i], p[i]        # on ajoute le produit i
        else:
            d_load, delta = -w[i], -p[i]      # on retire le produit i
        if load + d_load <= capacity:         # on ignore les voisins infaisables
            # 3. Acceptation (le « or » n'évalue l'exponentielle que si delta < 0)
            if delta >= 0 or u[k] < math.exp(delta / T):
                x[i] = 1 - x[i]               # on se déplace vers le voisin
                load += d_load
                value += delta
                if value > best_value:        # meilleure solution vue jusqu'ici ?
                    best_x, best_value = x.copy(), value
        # 4. Refroidissement par paliers
        if (k + 1) % steps_per_temp == 0:
            T *= alpha
        if return_history:
            history.append(value)

    result = (np.array(best_x, dtype=int), best_value)
    if return_history:
        return result + (history,)
    return result


# =============================================================================
# 6. OUTILS DU NOTEBOOK : MESURE, AFFICHAGE, VÉRIFICATION
# =============================================================================

# Les cinq méthodes de la séquence 1, sous les noms utilisés dans les notebooks.
REFERENCE_SOLVERS = {
    "Force brute": brute_force,
    "Glouton": greedy,
    "Programmation dynamique": dynamic_programming,
    "Branch-and-bound": branch_and_bound,
    "Recuit simulé": simulated_annealing,
}

# Les méthodes qui garantissent l'optimum (les autres sont des heuristiques).
EXACT_METHODS = {"Force brute", "Programmation dynamique", "Branch-and-bound"}


def solve_and_time(solver, weights, profits, capacity, **options):
    """Lance solver(weights, profits, capacity, **options) et chronomètre l'appel.

    time.perf_counter() est le chronomètre le plus précis de Python : on lit
    l'heure juste avant et juste après l'appel ; la différence est la durée,
    en secondes.

    Renvoie (x, valeur, secondes).
    """
    start = time.perf_counter()
    result = solver(weights, profits, capacity, **options)
    elapsed = time.perf_counter() - start
    return result[0], result[1], elapsed      # on ignore d'éventuels résultats en plus


def format_seconds(seconds):
    """Écrit une durée de façon lisible : '12 µs', '3,4 ms', '2,1 s', '13 jours'...

    Renvoie '—' pour une valeur manquante (None ou NaN).
    """
    if seconds is None or seconds != seconds:     # NaN est le seul nombre différent de lui-même
        return "—"
    # (limite supérieure en secondes, taille de l'unité en secondes, nom de l'unité)
    units = [(1e-6, 1e-9, "ns"), (1e-3, 1e-6, "µs"), (1.0, 1e-3, "ms"), (60.0, 1.0, "s"),
             (3600.0, 60.0, "min"), (86400.0, 3600.0, "h"), (365.25 * 86400, 86400.0, "jours")]
    for limit, unit, name in units:
        if seconds < limit:
            text = f"{seconds / unit:.3g} {name}"
            break
    else:                                         # plus d'un an
        text = f"{seconds / (365.25 * 86400):.3g} ans"
    return text.replace(".", ",")                 # virgule décimale à la française


def show_solution(x, weights, profits, capacity, name="Solution"):
    """Affiche une solution de façon lisible : produits chargés, poids, marge."""
    if x is None:
        print(f"{name} : aucune solution (la fonction est-elle terminée ?)")
        return
    x = np.asarray(x).astype(int)
    total_weight, total_profit, feasible = evaluate(x, weights, profits, capacity)
    status = "faisable" if feasible else "INFAISABLE"
    if len(x) <= 20:                              # petite instance : on détaille
        loaded = ", ".join(f"P{i + 1}" for i in np.flatnonzero(x)) or "aucun"
        print(f"{name} : x = {x.tolist()}  ->  produits chargés : {loaded}")
    else:                                         # grande instance : on résume
        print(f"{name} : {int(x.sum())} produits chargés sur {len(x)}")
    print(f"    poids {total_weight} / {capacity} ({status})  ·  marge {total_profit}")


def _check_one(solver, weights, profits, capacity, exact, optimum):
    """Teste solver sur UNE instance. Renvoie (réussi, message)."""
    # 1. Appel de la fonction, sans laisser une erreur interrompre le test.
    try:
        result = solver(weights.copy(), profits.copy(), capacity)
    except NotImplementedError:
        return False, "fonction pas encore implémentée"
    except Exception as error:
        return False, f"erreur {type(error).__name__} : {error}"

    # 2. Format du résultat : un couple (x, valeur).
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        return False, "la fonction doit renvoyer le couple (x, valeur)"
    x, value = result[0], result[1]
    if x is None:
        return False, "x vaut None : la fonction est-elle terminée ?"
    x = np.asarray(x)
    if x.shape != (len(weights),):
        return False, f"x doit contenir {len(weights)} valeurs, il en contient {x.size}"
    if not np.isin(x, (0, 1)).all():
        return False, "x ne doit contenir que des 0 et des 1"

    # 3. Faisabilité et cohérence entre x et la valeur annoncée.
    total_weight, total_profit, feasible = evaluate(x.astype(int), weights, profits, capacity)
    if not feasible:
        return False, f"solution infaisable : poids {total_weight} > capacité {capacity}"
    try:
        consistent = abs(value - total_profit) <= 1e-6
    except TypeError:
        consistent = False
    if not consistent:
        return False, f"valeur annoncée {value} ≠ marge réelle de x ({total_profit})"

    # 4. Qualité : optimum exigé pour une méthode exacte, écart affiché sinon.
    gap = gap_to_optimum(total_profit, optimum)
    if exact:
        if gap > 1e-9:
            return False, f"marge {total_profit} < optimum {optimum} : solution non optimale"
        return True, f"marge {total_profit} = optimum"
    if total_profit == 0 and optimum > 0:
        return False, "solution vide (marge 0) : la fonction est-elle terminée ?"
    gap_text = f"{gap:.1f}".replace(".", ",")
    return True, f"marge {total_profit}, optimum {optimum} (écart {gap_text} %)"


def _test_instances(n_random, n):
    """L'instance de référence + n_random instances aléatoires de n produits."""
    instances = [("instance de référence", *reference_instance())]
    instances += [(f"aléatoire n={n}, seed={s}", *generate_instance(n, seed=s))
                  for s in range(1, n_random + 1)]
    return instances


def check_solver(solver, exact=True, n_random=5, n=10):
    """Teste une fonction de résolution et affiche un rapport ligne par ligne.

    Instances testées : l'instance de référence + n_random instances aléatoires
    de n produits (graines 1, 2, ...). Pour chacune, on vérifie :
      - le format   : solver renvoie (x, valeur), x ne contient que des 0 et des 1 ;
      - la faisabilité : le poids de x ne dépasse pas la capacité ;
      - la cohérence   : valeur est bien la marge de x ;
      - la qualité     : si exact=True, la marge doit être égale à l'optimum
        (calculé par dynamic_programming) ; sinon, on affiche l'écart.
    """
    name = getattr(solver, "__name__", "la fonction")
    all_ok = True
    for label, w, p, C in _test_instances(n_random, n):
        optimum = dynamic_programming(w, p, C)[1]
        ok, message = _check_one(solver, w, p, C, exact, optimum)
        all_ok = all_ok and ok
        print(f"  {'✓' if ok else '✗'} {label:<24} {message}")
    if all_ok:
        print(f"→ {name} passe tous les tests.")
    else:
        print(f"→ {name} : à corriger (voir les lignes ✗ ci-dessus).")


# =============================================================================
# AUTO-TEST : python knapsack.py
# =============================================================================

if __name__ == "__main__":
    # Chaque méthode de référence doit passer ses propres tests.
    for method_name, method in REFERENCE_SOLVERS.items():
        print(f"\n{method_name}")
        check_solver(method, exact=method_name in EXACT_METHODS)
