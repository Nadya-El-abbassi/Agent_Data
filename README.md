# Agent d'analyse de données avec outils graphiques

Agent conversationnel qui analyse un fichier **CSV ou Excel** et trace des **graphiques** à partir de questions posées en français. Il est construit avec **LangChain**, le modèle **Groq** (`openai/gpt-oss-120b` par défaut), **pandas** et **matplotlib**, et s'utilise dans un **notebook Jupyter** ou dans une **interface Streamlit**.

> Exemples de questions : « Donne-moi un histogramme de toutes les régions », « Donne-moi un graphique pour toute la colonne quantité », « Trace l'évolution du chiffre d'affaires par mois ».

---

## Sommaire

1. [Fonctionnalités](#1-fonctionnalités)
2. [Contenu du projet](#2-contenu-du-projet)
3. [Comment ça marche](#3-comment-ça-marche)
4. [Les outils de l'agent](#4-les-outils-de-lagent)
5. [Les outils graphiques en détail](#5-les-outils-graphiques-en-détail)
6. [Installation](#6-installation)
7. [Utilisation](#7-utilisation)
8. [Sécurité](#8-sécurité)
9. [Limites et pistes d'amélioration](#9-limites-et-pistes-damélioration)

---

## 1. Fonctionnalités

- Poser des questions sur un fichier de données **en langage naturel**.
- **Calculs** : moyenne, somme, minimum, maximum, médiane, nombre de lignes, agrégation par groupe, avec filtre.
- **Graphiques** : histogramme, courbe, barres, camembert, boîte à moustaches.
- L'agent **commente** chaque graphique à partir de chiffres réels renvoyés par les outils.
- Chaque graphique est **affiché** dans le notebook ou dans l'application, et **enregistré** en PNG dans le dossier `graphiques/`.
- **Gestion des erreurs** : colonne inconnue, type de graphique impossible, filtre incomplet, demande hors du champ des outils.

---

## 2. Contenu du projet

```
.
├── TP_agent_analyse_donnees_LangChain_Groq_AYAD_graphiques.ipynb   # le TP complet, commenté
├── app.py                  # interface Streamlit (mêmes outils que le notebook)
├── requirements.txt        # dépendances Python
├── ventes_exemple.csv      # données d'exemple (30 lignes, 8 colonnes)
├── ventes_exemple.xlsx     # mêmes données au format Excel
├── .env                    # clé API Groq (à créer, voir l'installation)
└── graphiques/             # images PNG générées par les outils
```

Les données d'exemple contiennent les colonnes `mois`, `region`, `produit`, `categorie`, `vendeur`, `quantite`, `prix_unitaire` et `chiffre_affaires` (avec quelques valeurs manquantes volontaires).

---

## 3. Comment ça marche

Le modèle de langage **ne calcule pas et ne dessine pas** : il choisit seulement **quel outil appeler et avec quels paramètres**. Le travail est fait par du code Python écrit à l'avance.


<p align="center">
  <img src="graphiques/workflow.jpeg" alt="Chiffre d'affaires total par région" width="600">
</p>


 MODÈLE : lit le résumé JSON → rédige un commentaire en français
```

Le modèle ne voit pas l'image : c'est le **résumé chiffré** renvoyé par l'outil qui lui permet de la commenter sans inventer de chiffres.

---

## 4. Les outils de l'agent

L'agent dispose de **6 outils** : 3 pour le calcul et 3 pour les graphiques.

| Type | Outil | Rôle |
|---|---|---|
| Calcul | `inspecter_fichier` | Décrit le fichier : colonnes, types, nombre de lignes. |
| Calcul | `calculer_statistique` | Moyenne, somme, minimum, maximum, médiane ou nombre d'une colonne. |
| Calcul | `filtrer_et_agreger` | Agrège une colonne par groupe, avec filtre facultatif. |
| Graphique | `tracer_histogramme` | Histogramme d'**une colonne** (répartition des valeurs). |
| Graphique | `tracer_graphique_colonne` | Graphique de **toute une colonne** (valeurs brutes). |
| Graphique | `tracer_graphique_groupe` | Graphique d'un **calcul par groupe** (somme, moyenne...). |

---

## 5. Les outils graphiques en détail

### `tracer_histogramme`

Montre **comment les valeurs d'une colonne se répartissent**.

- Colonne de **nombres** : on découpe les valeurs en `nb_classes` intervalles et on compte les lignes de chacun.
- Colonne de **texte** : une barre par valeur, dont la hauteur est le nombre d'apparitions.

> Question : *« Donne-moi un histogramme de toutes les régions. »*

<p align="center">
  <img src="graphiques/histogramme_region.png" alt="Histogramme de la colonne region" width="600">
</p>

> Question : *« Donne-moi un histogramme de la quantité avec 5 classes. »*

<p align="center">
  <img src="graphiques/histogramme_quantite.png" alt="Histogramme de la colonne quantite en 5 classes" width="600">
</p>

---

### `tracer_graphique_colonne`

Affiche **toute une colonne**, c'est-à-dire les données brutes. Le type de graphique doit être compatible avec le type de la colonne :

| Colonne | Types autorisés | Ce que l'on voit |
|---|---|---|
| **nombres** | `ligne` (défaut), `barres`, `boite` | une valeur par ligne, ou la dispersion globale |
| **texte** | `barres` (défaut), `camembert` | le nombre d'apparitions de chaque valeur |

Avec `"auto"`, l'outil choisit le type par défaut. Une combinaison impossible (par exemple un camembert sur des nombres) renvoie un message `ERREUR`.

> Question : *« Donne-moi un graphique pour toute la colonne quantité. »*

<p align="center">
  <img src="graphiques/colonne_quantite_ligne.png" alt="Courbe de la colonne quantite, ligne par ligne" width="600">
</p>

> Question : *« Fais une boîte à moustaches de la quantité. »*

<p align="center">
  <img src="graphiques/colonne_quantite_boite.png" alt="Boîte à moustaches de la colonne quantite" width="600">
</p>

> Question : *« Fais un camembert de la répartition des ventes par catégorie. »*

<p align="center">
  <img src="graphiques/colonne_categorie_camembert.png" alt="Camembert de la colonne categorie" width="500">
</p>

---

### `tracer_graphique_groupe`

C'est le seul outil qui **calcule avant de dessiner** : filtre facultatif, regroupement avec pandas (`groupby`), calcul d'une valeur par groupe (`agg`), puis tracé.

| Paramètre | Rôle |
|---|---|
| `colonne_valeur` | colonne sur laquelle on calcule |
| `agregation` | `somme`, `moyenne`, `minimum`, `maximum` ou `nombre` |
| `grouper_par` | colonne qui définit les groupes |
| `type_graphique` | `barres` (défaut), `ligne` ou `camembert` |
| `colonne_filtre`, `operateur`, `valeur_filtre` | filtre facultatif |

L'ordre des groupes dépend du graphique : du plus grand au plus petit pour `barres` et `camembert`, **ordre du fichier** pour `ligne` (indispensable pour une évolution mois après mois).

> Question : *« Montre-moi le chiffre d'affaires total par région sous forme de barres. »*

<p align="center">
  <img src="graphiques/groupe_somme_chiffre_affaires_par_region_barres.png" alt="Chiffre d'affaires total par région" width="600">
</p>

> Question : *« Trace l'évolution du chiffre d'affaires total par mois. »*

<p align="center">
  <img src="graphiques/groupe_somme_chiffre_affaires_par_mois_ligne.png" alt="Évolution du chiffre d'affaires par mois" width="600">
</p>

> Question : *« Fais un graphique en barres du chiffre d'affaires par produit, uniquement pour la région Nord. »*

<p align="center">
  <img src="graphiques/groupe_somme_chiffre_affaires_par_produit_barres.png" alt="Chiffre d'affaires par produit pour la région Nord" width="600">
</p>

---

## 6. Installation

**Prérequis :** Python 3.10 ou plus récent, et une clé API Groq (gratuite sur [console.groq.com](https://console.groq.com)).

1. Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

2. Créer à la racine du projet un fichier `.env` contenant la clé :

   ```
   GROQ_API_KEY=votre_cle_ici
   GROQ_MODEL=openai/gpt-oss-120b
   ```

   `GROQ_MODEL` est facultatif : le modèle `openai/gpt-oss-120b` est utilisé par défaut.

---

## 7. Utilisation

### Dans le notebook

Ouvrir `TP_agent_analyse_donnees_LangChain_Groq_AYAD_graphiques.ipynb` dans Jupyter, VS Code ou Google Colab, puis exécuter les cellules dans l'ordre. Les nouveaux outils sont présentés dans la section **4 bis**, leurs exemples dans la section **6 bis** et leurs tests d'erreurs dans la section **7.5**. Pour poser sa propre question :

```python
poser_question("Donne-moi un histogramme de toutes les régions.")
```

### Avec l'interface Streamlit

```bash
streamlit run app.py
```

L'interface propose :
- un **chat** : l'agent répond avec du texte et affiche les graphiques dans la conversation ;
- le **téléversement** d'un fichier CSV ou Excel (avec choix de la feuille) ;
- des **questions d'exemple** en un clic ;
- un volet **« 🔧 Outils utilisés »** sous chaque réponse, qui montre quel outil a été appelé et avec quels paramètres ;
- la **mémoire** des 10 derniers messages pour poser des questions de suite.

### Exemples de questions

| Question | Outil choisi |
|---|---|
| « Décris-moi ce fichier. » | `inspecter_fichier` |
| « Quelle est la moyenne de la quantité ? » | `calculer_statistique` |
| « Quel est le chiffre d'affaires total par région ? » | `filtrer_et_agreger` |
| « Donne-moi un histogramme de toutes les régions. » | `tracer_histogramme` |
| « Donne-moi un graphique pour toute la colonne quantité. » | `tracer_graphique_colonne` |
| « Trace l'évolution du chiffre d'affaires par mois. » | `tracer_graphique_groupe` |

---

## 8. Sécurité

L'agent n'a pas le droit d'exécuter du code libre. Plusieurs protections garantissent que le modèle ne fait que des opérations prévues à l'avance :

- **Pas de code écrit par le modèle** : ni Python, ni SQL, ni expression pandas, ni code matplotlib. Il remplit seulement les paramètres des outils.
- **Listes blanches** : les paramètres comme `agregation`, `operateur` ou `type_graphique` utilisent `Literal[...]`, donc seules les valeurs prévues sont acceptées.
- **Compatibilité contrôlée** : un type de graphique impossible pour une colonne (camembert sur des nombres, somme sur du texte, camembert avec valeurs négatives) est refusé avec un message `ERREUR` explicite.
- **Noms de fichiers maîtrisés** : le nom de chaque image est fabriqué par le code (`nom_fichier_sur`) et jamais choisi par le modèle, donc il ne peut pas écrire ailleurs que dans `graphiques/`.
- **Clé API** : elle est lue depuis le fichier `.env` et n'apparaît jamais dans le code.

---

## 9. Limites et pistes d'amélioration

**Limites connues**

- Le nom du fichier image ne contient pas le **filtre** utilisé : deux graphiques du même calcul avec des filtres différents s'écrasent dans `graphiques/`. Le graphique affiché reste correct, seul le fichier enregistré est remplacé.
- Le choix de l'outil dépend du modèle : une question ambiguë peut mener à un outil différent de celui attendu.
- Les outils travaillent sur **un seul tableau** à la fois.

**Pistes d'amélioration**

- Ajouter un outil `tracer_nuage_points(colonne_x, colonne_y)` pour étudier la relation entre deux colonnes de nombres (exercice 4 du notebook).
- Ajouter l'**export** d'un graphique ou d'un résumé en PDF.
- Inclure le filtre dans le nom du fichier image.
- Permettre de comparer plusieurs fichiers.

---

## Technologies

| Outil | Usage |
|---|---|
| [LangChain](https://python.langchain.com) | création de l'agent et des outils |
| [Groq](https://groq.com) | modèle de langage |
| [pandas](https://pandas.pydata.org) | lecture des fichiers et calculs |
| [matplotlib](https://matplotlib.org) | dessin des graphiques |
| [Streamlit](https://streamlit.io) | interface web |
