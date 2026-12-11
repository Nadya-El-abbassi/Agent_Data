"""
Interface Streamlit de l'agent d'analyse de données (CSV / Excel) avec LangChain + Groq.

Lancer l'application :
    pip install -r requirements.txt
    streamlit run app.py

Prérequis :
    - un fichier .env à côté de ce fichier, contenant GROQ_API_KEY=... (ou saisir la clé dans la barre latérale) ;
    - (facultatif) ventes_exemple.csv dans le même dossier : fichier chargé par défaut.

Organisation du fichier :
    PARTIE 1 : imports et configuration
    PARTIE 2 : les 6 outils de l'agent (identiques à ceux du notebook)
    PARTIE 3 : le prompt système et la fonction qui interroge l'agent
    PARTIE 4 : l'interface Streamlit (barre latérale + chat)
"""

# ============================================================================
# PARTIE 1 - IMPORTS ET CONFIGURATION
# ============================================================================

import io
import os
import re
import json
from typing import Literal, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from matplotlib.figure import Figure     # objet « figure » de matplotlib (dessin des graphiques)

# Dossier du fichier app.py : sert à retrouver .env, le CSV par défaut et le dossier des graphiques
RACINE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(RACINE, ".env"))   # lit GROQ_API_KEY et GROQ_MODEL depuis le fichier .env

# `donnees` = le tableau analysé par TOUS les outils.
# Il est vide au départ ; l'interface (partie 4) le remplit avec le fichier choisi AVANT chaque question.
donnees = None

# ============================================================================
# PARTIE 2 - LES OUTILS (identiques au notebook)
# ============================================================================



# ============================================================================
# Fonctions d'aide
# ============================================================================

def colonne_existe(nom):
    # Retourne None si la colonne existe, sinon un message d'erreur.
    if nom in donnees.columns:
        return None
    return f"ERREUR : la colonne '{nom}' n'existe pas. Colonnes disponibles : {list(donnees.columns)}"


def en_texte(resultat):
    # Transforme un dictionnaire en texte JSON (accents conservés).
    return json.dumps(resultat, ensure_ascii=False, indent=2, default=str)

# ============================================================================
# Outil 1 : inspecter_fichier
# ============================================================================

@tool
def inspecter_fichier() -> str:
    """Décrit le tableau chargé : nombre de lignes, nom et type de chaque colonne,
    nombre de valeurs manquantes par colonne.
    À utiliser en premier pour connaître les colonnes disponibles."""
    colonnes = []
    for nom in donnees.columns:
        colonnes.append({
            "nom": nom,
            "type": "nombre" if pd.api.types.is_numeric_dtype(donnees[nom]) else "texte",
            "valeurs_manquantes": int(donnees[nom].isna().sum()),
        })
    return en_texte({"nombre_lignes": len(donnees), "colonnes": colonnes})

# ============================================================================
# Outil 2 : calculer_statistique
# ============================================================================

@tool
def calculer_statistique(
    colonne: str,
    statistique: Literal["moyenne", "mediane", "minimum", "maximum", "somme", "repartition"],
) -> str:
    """Calcule une statistique sur UNE colonne du tableau.

    Args:
        colonne: nom exact de la colonne.
        statistique: "moyenne", "mediane", "minimum", "maximum", "somme" (colonne de nombres)
            ou "repartition" (nombre d'apparitions de chaque valeur, toute colonne).
    """
    erreur = colonne_existe(colonne)
    if erreur:
        return erreur

    serie = donnees[colonne]
    manquantes = int(serie.isna().sum())

    if statistique == "repartition":
        valeur = serie.value_counts().to_dict()
    elif not pd.api.types.is_numeric_dtype(serie):
        return f"ERREUR : la colonne '{colonne}' contient du texte. Seule 'repartition' est possible."
    elif statistique == "moyenne":
        valeur = round(serie.mean(), 2)
    elif statistique == "mediane":
        valeur = round(serie.median(), 2)
    elif statistique == "minimum":
        valeur = serie.min()
    elif statistique == "maximum":
        valeur = serie.max()
    else:
        valeur = round(serie.sum(), 2)

    return en_texte({
        "colonne": colonne,
        "statistique": statistique,
        "resultat": valeur,
        "valeurs_manquantes_ignorees": manquantes,
    })

# ============================================================================
# Outil 3 : filtrer_et_agreger (avec la fonction `filtrer`)
# ============================================================================

def filtrer(tableau, colonne, operateur, valeur):
    # Retourne le tableau filtré. La valeur est convertie en nombre si la colonne contient des nombres.
    if pd.api.types.is_numeric_dtype(tableau[colonne]):
        valeur = float(valeur)  # provoque une ValueError si la valeur n'est pas un nombre

    if operateur == "egal":
        return tableau[tableau[colonne] == valeur]
    if operateur == "different":
        return tableau[tableau[colonne] != valeur]
    if operateur == "superieur":
        return tableau[tableau[colonne] > valeur]
    return tableau[tableau[colonne] < valeur]  # inferieur


@tool
def filtrer_et_agreger(
    colonne_valeur: str,
    agregation: Literal["somme", "moyenne", "minimum", "maximum", "nombre"],
    grouper_par: Optional[str] = None,
    colonne_filtre: Optional[str] = None,
    operateur: Optional[Literal["egal", "different", "superieur", "inferieur"]] = None,
    valeur_filtre: Optional[str] = None,
) -> str:
    """Filtre éventuellement les lignes, regroupe éventuellement par une colonne,
    puis calcule une agrégation sur une colonne.
    Exemple : somme de chiffre_affaires par region, pour categorie égale à Accessoires.

    Args:
        colonne_valeur: colonne sur laquelle faire le calcul.
        agregation: "somme", "moyenne", "minimum", "maximum" ou "nombre" (nombre de valeurs non vides).
        grouper_par: colonne de regroupement (ex. "region"), ou rien pour un résultat global.
        colonne_filtre: colonne utilisée pour filtrer, ou rien pour garder toutes les lignes.
        operateur: "egal", "different", "superieur" ou "inferieur".
        valeur_filtre: valeur à comparer, écrite comme texte (ex. "Nord" ou "100").
    """
    # 1) Vérifier les colonnes
    for nom in [colonne_valeur, grouper_par, colonne_filtre]:
        if nom is not None and colonne_existe(nom):
            return colonne_existe(nom)

    if agregation != "nombre" and not pd.api.types.is_numeric_dtype(donnees[colonne_valeur]):
        return f"ERREUR : impossible de calculer '{agregation}' sur la colonne texte '{colonne_valeur}'."

    # 2) Filtrer (facultatif)
    tableau = donnees
    if colonne_filtre is not None:
        if operateur is None or valeur_filtre is None:
            return "ERREUR : pour filtrer, il faut colonne_filtre, operateur et valeur_filtre."
        try:
            tableau = filtrer(tableau, colonne_filtre, operateur, valeur_filtre)
        except ValueError:
            return f"ERREUR : la valeur '{valeur_filtre}' n'est pas un nombre (colonne '{colonne_filtre}')."

    if tableau.empty:
        return "Aucune ligne ne correspond au filtre."

    # 3) Agréger
    fonctions = {"somme": "sum", "moyenne": "mean", "minimum": "min", "maximum": "max", "nombre": "count"}
    if grouper_par is None:
        resultat = round(float(tableau[colonne_valeur].agg(fonctions[agregation])), 2)
    else:
        resultat = tableau.groupby(grouper_par)[colonne_valeur].agg(fonctions[agregation])
        resultat = resultat.sort_values(ascending=False).round(2).to_dict()

    return en_texte({
        "colonne_valeur": colonne_valeur,
        "agregation": agregation,
        "grouper_par": grouper_par,
        "filtre": f"{colonne_filtre} {operateur} {valeur_filtre}" if colonne_filtre else "aucun",
        "lignes_retenues": len(tableau),
        "valeurs_manquantes_ignorees": int(tableau[colonne_valeur].isna().sum()),
        "resultat": resultat,
    })

# ============================================================================
# Aides graphiques : dossier de sortie et enregistrement des images
# ============================================================================

# ---------- Dossier de sortie ----------
# Toutes les images PNG générées par les outils seront rangées ici.
DOSSIER_GRAPHIQUES = os.path.join(RACINE, "graphiques")   # chemin absolu : marche quel que soit le dossier de lancement
os.makedirs(DOSSIER_GRAPHIQUES, exist_ok=True)   # exist_ok=True : pas d'erreur si le dossier existe déjà


def nom_fichier_sur(texte):
    # Remplace tout caractère « risqué » (espace, accent, /, ...) par "_".
    # Exemple : "chiffre d'affaires" -> "chiffre_d_affaires"
    # Le nom du fichier est donc toujours construit par NOTRE code, jamais choisi librement par le modèle.
    return re.sub(r"[^A-Za-z0-9_-]", "_", texte)


def sauvegarder_et_afficher(figure, nom_fichier):
    # 1) Construire le chemin complet : graphiques/nom_fichier.png
    chemin = os.path.join(DOSSIER_GRAPHIQUES, nom_fichier)
    # 2) tight_layout : ajuste les marges pour que les titres et les étiquettes ne soient pas coupés
    figure.tight_layout()
    # 3) Enregistrer l'image sur le disque (dpi = netteté de l'image)
    figure.savefig(chemin, dpi=120)
    # 4) (Dans le notebook, on affichait l'image ici. Dans Streamlit, c'est l'interface qui l'affichera.)
    return chemin

# ============================================================================
# Outil 4 : tracer_histogramme
# ============================================================================

@tool
def tracer_histogramme(colonne: str, nb_classes: int = 10) -> str:
    """Trace l'histogramme d'UNE colonne et l'affiche à l'utilisateur.
    - Colonne de nombres : répartition des valeurs en intervalles (classes).
    - Colonne de texte (ex. region, produit) : nombre d'apparitions de chaque valeur.
    À utiliser pour « un histogramme de ... », « la distribution de ... ».

    Args:
        colonne: nom exact de la colonne.
        nb_classes: nombre d'intervalles pour une colonne de nombres (entre 2 et 50, 10 par défaut).
            Sans effet pour une colonne de texte.
    """
    # ÉTAPE 1 : vérifier que la colonne existe (sinon on renvoie un message d'erreur clair au modèle)
    erreur = colonne_existe(colonne)
    if erreur:
        return erreur

    # ÉTAPE 2 : préparer les données. dropna() enlève les cases vides ; on compte combien il y en avait.
    serie = donnees[colonne].dropna()
    manquantes = int(donnees[colonne].isna().sum())
    if serie.empty:
        return f"ERREUR : la colonne '{colonne}' ne contient aucune valeur."

    # ÉTAPE 3 : créer la figure (Figure = la « feuille » ; ax = la zone de dessin)
    figure = Figure(figsize=(8, 5))
    ax = figure.subplots()

    if pd.api.types.is_numeric_dtype(serie):
        # --- Cas A : colonne de NOMBRES -> vrai histogramme avec des classes ---
        nb_classes = max(2, min(int(nb_classes), 50))      # on borne la valeur donnée par le modèle
        ax.hist(serie, bins=nb_classes, edgecolor="black")  # ax.hist : découpe en classes et dessine les barres
        ax.set_xlabel(colonne)
        ax.set_ylabel("Nombre de lignes")
        resume = {
            "type": "histogramme de nombres",
            "nombre_classes": nb_classes,
            "minimum": round(float(serie.min()), 2),
            "maximum": round(float(serie.max()), 2),
            "moyenne": round(float(serie.mean()), 2),
            "mediane": round(float(serie.median()), 2),
        }
    else:
        # --- Cas B : colonne de TEXTE -> une barre par valeur (nombre d'apparitions) ---
        comptes = serie.value_counts()                      # ex. Nord: 9, Sud: 8, ...
        barres = ax.bar(comptes.index.astype(str), comptes.values, edgecolor="black")
        ax.bar_label(barres)                                # écrit la hauteur au-dessus de chaque barre
        ax.set_xlabel(colonne)
        ax.set_ylabel("Nombre d'apparitions")
        ax.tick_params(axis="x", rotation=30)               # incline les noms s'ils sont longs
        resume = {"type": "histogramme de catégories", "effectifs": comptes.to_dict()}

    ax.set_title(f"Histogramme de « {colonne} »")

    # ÉTAPE 4 : enregistrer + afficher l'image
    chemin = sauvegarder_et_afficher(figure, f"histogramme_{nom_fichier_sur(colonne)}.png")

    # ÉTAPE 5 : renvoyer au modèle un résumé chiffré (c'est ce qu'il utilisera pour commenter)
    return en_texte({
        "graphique_affiche": True,
        "fichier": os.path.basename(chemin),   # on ne renvoie que le NOM du fichier
        "colonne": colonne,
        "valeurs_manquantes_ignorees": manquantes,
        "resume": resume,
    })

# ============================================================================
# Outil 5 : tracer_graphique_colonne
# ============================================================================

@tool
def tracer_graphique_colonne(
    colonne: str,
    type_graphique: Literal["auto", "barres", "ligne", "camembert", "boite"] = "auto",
) -> str:
    """Trace un graphique de TOUTE UNE COLONNE et l'affiche à l'utilisateur.
    - Colonne de nombres : "ligne" (valeur de chaque ligne), "barres" ou "boite" (boîte à moustaches).
    - Colonne de texte : "barres" ou "camembert" (nombre d'apparitions de chaque valeur).
    À utiliser pour « un graphique de toute la colonne ... », « un camembert de ... ».

    Args:
        colonne: nom exact de la colonne.
        type_graphique: "auto" (choix par défaut), "barres", "ligne", "camembert" ou "boite".
    """
    # ÉTAPE 1 : vérifier la colonne et repérer son type (nombres ou texte)
    erreur = colonne_existe(colonne)
    if erreur:
        return erreur
    serie = donnees[colonne]
    manquantes = int(serie.isna().sum())
    est_nombre = pd.api.types.is_numeric_dtype(serie)

    # ÉTAPE 2 : choisir le type par défaut, puis vérifier qu'il est compatible avec la colonne
    if type_graphique == "auto":
        type_graphique = "ligne" if est_nombre else "barres"
    autorises = ["ligne", "barres", "boite"] if est_nombre else ["barres", "camembert"]
    if type_graphique not in autorises:
        genre = "nombres" if est_nombre else "texte"
        return f"ERREUR : le type '{type_graphique}' est impossible pour la colonne '{colonne}' ({genre}). Types possibles : {autorises}"

    # ÉTAPE 3 : créer la figure
    figure = Figure(figsize=(9, 5))
    ax = figure.subplots()

    if est_nombre:
        # --- Colonne de NOMBRES ---
        numeros = serie.index + 1          # numéro de ligne (1, 2, 3, ...) placé sur l'axe horizontal
        if type_graphique == "ligne":
            ax.plot(numeros, serie, marker="o")      # courbe ; une case vide laisse un « trou » dans la courbe
        elif type_graphique == "barres":
            ax.bar(numeros, serie)                   # une barre par ligne
        else:
            ax.boxplot(serie.dropna())               # boîte à moustaches : médiane, quartiles, valeurs extrêmes
            ax.set_xticks([1])
            ax.set_xticklabels([colonne])
        if type_graphique != "boite":
            ax.set_xlabel("Numéro de ligne")
        ax.set_ylabel(colonne)
        resume = {
            "type": f"{type_graphique} sur des nombres",
            "nombre_valeurs": int(serie.count()),
            "minimum": round(float(serie.min()), 2),
            "maximum": round(float(serie.max()), 2),
            "moyenne": round(float(serie.mean()), 2),
            "mediane": round(float(serie.median()), 2),
        }
    else:
        # --- Colonne de TEXTE : on compte les apparitions de chaque valeur ---
        comptes = serie.value_counts()
        if type_graphique == "camembert":
            ax.pie(comptes.values, labels=comptes.index.astype(str), autopct="%1.0f%%")  # %1.0f%% : pourcentage arrondi
        else:
            barres = ax.bar(comptes.index.astype(str), comptes.values, edgecolor="black")
            ax.bar_label(barres)
            ax.set_ylabel("Nombre d'apparitions")
            ax.tick_params(axis="x", rotation=30)
        resume = {"type": f"{type_graphique} sur du texte", "effectifs": comptes.to_dict()}

    ax.set_title(f"Graphique de la colonne « {colonne} » ({type_graphique})")

    # ÉTAPE 4 : enregistrer + afficher, puis renvoyer le résumé au modèle
    chemin = sauvegarder_et_afficher(figure, f"colonne_{nom_fichier_sur(colonne)}_{type_graphique}.png")
    return en_texte({
        "graphique_affiche": True,
        "fichier": os.path.basename(chemin),   # on ne renvoie que le NOM du fichier
        "colonne": colonne,
        "valeurs_manquantes_ignorees": manquantes,
        "resume": resume,
    })

# ============================================================================
# Outil 6 : tracer_graphique_groupe
# ============================================================================

@tool
def tracer_graphique_groupe(
    colonne_valeur: str,
    agregation: Literal["somme", "moyenne", "minimum", "maximum", "nombre"],
    grouper_par: str,
    type_graphique: Literal["barres", "ligne", "camembert"] = "barres",
    colonne_filtre: Optional[str] = None,
    operateur: Optional[Literal["egal", "different", "superieur", "inferieur"]] = None,
    valeur_filtre: Optional[str] = None,
) -> str:
    """Calcule une agrégation PAR GROUPE puis trace le résultat et l'affiche à l'utilisateur.
    Exemple : somme de chiffre_affaires par region en barres ; moyenne de quantite par mois en ligne.
    Filtre facultatif avant le calcul.

    Args:
        colonne_valeur: colonne sur laquelle faire le calcul.
        agregation: "somme", "moyenne", "minimum", "maximum" ou "nombre" (nombre de valeurs non vides).
        grouper_par: colonne de regroupement (ex. "region", "produit", "mois").
        type_graphique: "barres" (défaut), "ligne" (évolution) ou "camembert" (parts d'un total).
        colonne_filtre: colonne utilisée pour filtrer, ou rien pour garder toutes les lignes.
        operateur: "egal", "different", "superieur" ou "inferieur".
        valeur_filtre: valeur à comparer, écrite comme texte (ex. "Nord" ou "100").
    """
    # ÉTAPE 1 : vérifier toutes les colonnes citées
    for nom in [colonne_valeur, grouper_par, colonne_filtre]:
        if nom is not None:
            erreur = colonne_existe(nom)
            if erreur:
                return erreur
    if agregation != "nombre" and not pd.api.types.is_numeric_dtype(donnees[colonne_valeur]):
        return f"ERREUR : impossible de calculer '{agregation}' sur la colonne texte '{colonne_valeur}'."

    # ÉTAPE 2 : filtrer (facultatif) -> on réutilise la fonction `filtrer` écrite plus haut
    tableau = donnees
    if colonne_filtre is not None:
        if operateur is None or valeur_filtre is None:
            return "ERREUR : pour filtrer, il faut colonne_filtre, operateur et valeur_filtre."
        try:
            tableau = filtrer(tableau, colonne_filtre, operateur, valeur_filtre)
        except ValueError:
            return f"ERREUR : la valeur '{valeur_filtre}' n'est pas un nombre (colonne '{colonne_filtre}')."
    if tableau.empty:
        return "Aucune ligne ne correspond au filtre."

    # ÉTAPE 3 : calcul par groupe avec pandas
    fonctions = {"somme": "sum", "moyenne": "mean", "minimum": "min", "maximum": "max", "nombre": "count"}
    # sort=False : on garde l'ordre d'apparition des groupes dans le fichier (utile pour les mois)
    resultat = tableau.groupby(grouper_par, sort=False)[colonne_valeur].agg(fonctions[agregation]).round(2)
    if type_graphique != "ligne":
        resultat = resultat.sort_values(ascending=False)   # barres et camembert : du plus grand au plus petit
    if type_graphique == "camembert" and (resultat < 0).any():
        return "ERREUR : un camembert est impossible avec des valeurs négatives. Utilisez 'barres'."

    # ÉTAPE 4 : dessin
    figure = Figure(figsize=(9, 5))
    ax = figure.subplots()
    noms = resultat.index.astype(str)                       # noms des groupes (Nord, Sud, ...)
    if type_graphique == "barres":
        barres = ax.bar(noms, resultat.values, edgecolor="black")
        ax.bar_label(barres)
    elif type_graphique == "ligne":
        ax.plot(noms, resultat.values, marker="o")
    else:
        ax.pie(resultat.values, labels=noms, autopct="%1.0f%%")
    if type_graphique != "camembert":
        ax.set_xlabel(grouper_par)
        ax.set_ylabel(f"{agregation} de {colonne_valeur}")
        ax.tick_params(axis="x", rotation=30)
    titre = f"{agregation} de {colonne_valeur} par {grouper_par}"
    if colonne_filtre:
        titre += f" ({colonne_filtre} {operateur} {valeur_filtre})"
    ax.set_title(titre)

    # ÉTAPE 5 : enregistrer + afficher, puis renvoyer le résumé au modèle
    chemin = sauvegarder_et_afficher(
        figure, f"groupe_{nom_fichier_sur(agregation)}_{nom_fichier_sur(colonne_valeur)}_par_{nom_fichier_sur(grouper_par)}_{type_graphique}.png")
    return en_texte({
        "graphique_affiche": True,
        "fichier": os.path.basename(chemin),   # on ne renvoie que le NOM du fichier
        "colonne_valeur": colonne_valeur,
        "agregation": agregation,
        "grouper_par": grouper_par,
        "type_graphique": type_graphique,
        "filtre": f"{colonne_filtre} {operateur} {valeur_filtre}" if colonne_filtre else "aucun",
        "lignes_retenues": len(tableau),
        "valeurs_manquantes_ignorees": int(tableau[colonne_valeur].isna().sum()),
        "lignes_sans_groupe_ignorees": int(tableau[grouper_par].isna().sum()),
        "resultat": resultat.to_dict(),
    })

# ============================================================================
# Liste des outils donnée à l'agent
# ============================================================================

outils = [
    inspecter_fichier, calculer_statistique, filtrer_et_agreger,                      # calcul
    tracer_histogramme, tracer_graphique_colonne, tracer_graphique_groupe,            # graphiques
]

# ============================================================================
# PARTIE 3 - PROMPT SYSTÈME ET APPEL DE L'AGENT
# ============================================================================

PROMPT_SYSTEME = """Tu es un assistant d'analyse de données pour des étudiants débutants.
Tu réponds en français, avec des phrases simples et courtes.

Règles :
1. Pour tout chiffre, utilise TOUJOURS un outil. N'invente jamais de chiffre.
2. Si tu ne connais pas les colonnes, appelle d'abord inspecter_fichier.
3. Utilise uniquement les noms de colonnes exacts du tableau.
4. Si une colonne demandée n'existe pas, dis-le et cite les colonnes disponibles.
5. Si un outil renvoie un message commençant par "ERREUR", explique le problème simplement.
6. Si des valeurs manquantes ont été ignorées, signale-le.
7. Si la question demande autre chose que ce que permettent tes outils, explique que ce n'est pas possible.
8. Pour tout graphique (histogramme, courbe, barres, camembert, boîte), utilise TOUJOURS un outil tracer_*. N'écris jamais de code et ne décris jamais un graphique que tu n'as pas tracé.
9. Choix de l'outil graphique :
   - histogramme d'une colonne (nombres ou catégories comme region) : tracer_histogramme ;
   - graphique de toute une colonne (toutes les valeurs, ou répartition d'une colonne texte) : tracer_graphique_colonne ;
   - graphique d'un total, d'une moyenne ou d'un nombre PAR groupe (ex. chiffre d'affaires par région, évolution par mois) : tracer_graphique_groupe.
10. Le graphique est affiché automatiquement à l'utilisateur. Après l'appel, dis en une phrase quel graphique a été tracé, puis commente-le en 2 ou 3 phrases simples en utilisant UNIQUEMENT les chiffres du résumé renvoyé par l'outil.
11. N'écris jamais de chemin de fichier dans ta réponse : le graphique est déjà affiché dans l'interface.
"""


def interroger_agent(question, historique, cle_api, modele):
    """Envoie la question à l'agent et renvoie (texte_reponse, images, outils_utilises)."""
    # Le modèle (LLM) hébergé chez Groq. temperature=0 : réponses stables, pas de « créativité ».
    llm = ChatGroq(model=modele, temperature=0, api_key=cle_api)

    # On recrée l'agent à chaque question : c'est instantané (aucun appel réseau à la création)
    # et cela garantit que les outils utilisent le tableau actuellement chargé.
    agent = create_agent(model=llm, tools=outils, system_prompt=PROMPT_SYSTEME)

    # Messages envoyés = historique de la conversation (texte seulement) + nouvelle question
    messages = historique + [{"role": "user", "content": question}]
    reponse = agent.invoke({"messages": messages})

    # L'agent renvoie TOUS les messages ; ceux de ce tour sont ceux ajoutés après nos messages d'entrée.
    nouveaux = reponse["messages"][len(messages):]

    images, outils_utilises = [], []
    for message in nouveaux:
        # 1) Appels d'outils décidés par le modèle (message de type "ai")
        for appel in getattr(message, "tool_calls", []) or []:
            outils_utilises.append({"outil": appel["name"], "parametres": appel["args"]})
        # 2) Résultats des outils (message de type "tool") : les outils graphiques y indiquent le nom du fichier PNG
        if message.type == "tool":
            try:
                resultat = json.loads(message.content)
            except (ValueError, TypeError):
                continue                                    # résultat texte (ex. « ERREUR ... ») : pas d'image
            if isinstance(resultat, dict) and resultat.get("fichier"):
                chemin = os.path.join(DOSSIER_GRAPHIQUES, os.path.basename(resultat["fichier"]))  # basename : sécurité
                if os.path.exists(chemin):
                    with open(chemin, "rb") as f:
                        images.append(f.read())             # on garde les octets : l'image restera correcte dans l'historique

    # La réponse finale = le dernier message de l'agent
    return reponse["messages"][-1].text, images, outils_utilises

# ============================================================================
# PARTIE 4 - INTERFACE STREAMLIT
# ============================================================================

st.set_page_config(page_title="Agent d'analyse de données", page_icon="📊", layout="wide")
st.title("📊 Agent d'analyse de données")
st.caption("Posez vos questions en français : l'agent choisit un outil, calcule avec pandas et trace des graphiques.")

QUESTIONS_EXEMPLES = [
    "Décris-moi ce fichier.",
    "Quel est le chiffre d'affaires total par région ?",
    "Donne-moi un histogramme de toutes les régions.",
    "Donne-moi un graphique pour toute la colonne quantité.",
    "Fais un camembert de la répartition des ventes par catégorie.",
    "Trace l'évolution du chiffre d'affaires total par mois.",
]


@st.cache_data   # évite de relire le fichier à chaque interaction : on ne relit que s'il change
def lire_donnees(nom, contenu, feuille):
    # `contenu` = les octets du fichier ; io.BytesIO les fait passer pour un fichier ouvert.
    if nom.endswith(".csv"):
        return pd.read_csv(io.BytesIO(contenu), sep=None, engine="python")   # devine le séparateur , ou ;
    return pd.read_excel(io.BytesIO(contenu), sheet_name=feuille)


# ---------------------------------------------------------------- barre latérale : configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    saisie_cle = st.text_input("Clé API Groq", type="password", placeholder="vide = utiliser le fichier .env")
    cle_api = saisie_cle or os.getenv("GROQ_API_KEY", "")   # la saisie a priorité sur le .env
    modele = st.text_input("Modèle", value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))

    st.divider()
    st.subheader("📁 Données")
    fichier_televerse = st.file_uploader("Charger un fichier CSV ou Excel", type=["csv", "xlsx"])

    # Quel fichier analyser ? Celui téléversé, sinon le CSV d'exemple s'il existe.
    chemin_defaut = os.path.join(RACINE, "ventes_exemple.csv")
    if fichier_televerse is not None:
        nom_fichier, contenu = fichier_televerse.name, fichier_televerse.getvalue()
    elif os.path.exists(chemin_defaut):
        nom_fichier = "ventes_exemple.csv"
        with open(chemin_defaut, "rb") as f:
            contenu = f.read()
    else:
        st.info("Chargez un fichier CSV ou Excel pour commencer.")
        st.stop()      # arrête l'exécution de la page ici

    feuille = 0
    if nom_fichier.endswith(".xlsx"):
        feuille = st.selectbox("Feuille Excel", pd.ExcelFile(io.BytesIO(contenu)).sheet_names)

    try:
        donnees = lire_donnees(nom_fichier, contenu, feuille)   # <- remplit la variable globale utilisée par les outils
    except Exception as erreur:
        st.error(f"Impossible de lire le fichier : {erreur}")
        st.stop()
    st.success(f"{nom_fichier} : {len(donnees)} lignes, {len(donnees.columns)} colonnes")

    st.divider()
    st.subheader("💡 Questions d'exemple")
    question_exemple = None
    for q in QUESTIONS_EXEMPLES:
        if st.button(q):
            question_exemple = q

    if st.button("🗑️ Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

with st.expander("👀 Aperçu des données"):
    st.dataframe(donnees.head(10))

# ---------------------------------------------------------------- historique de la conversation
# st.session_state = mémoire de Streamlit entre deux interactions (le script est relancé à chaque clic).
if "messages" not in st.session_state:
    st.session_state.messages = []


def afficher_reponse(texte, images, outils_utilises):
    # Affiche un message de l'assistant : texte, graphiques, puis détail des outils appelés.
    st.markdown(texte)
    for image in images:
        st.image(image, width=650)
    if outils_utilises:
        with st.expander(f"🔧 Outils utilisés ({len(outils_utilises)})"):
            for appel in outils_utilises:
                st.markdown(f"**{appel['outil']}**")
                st.json(appel["parametres"])


# Réaffichage de tous les messages précédents
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            afficher_reponse(m["content"], m.get("images", []), m.get("outils", []))

# ---------------------------------------------------------------- nouvelle question
question = st.chat_input("Posez votre question sur les données...") or question_exemple

if question:
    if not cle_api:
        st.error("Aucune clé API Groq : ajoutez GROQ_API_KEY dans le fichier .env ou saisissez-la dans la barre latérale.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)

    # Historique envoyé à l'agent : texte seulement, 10 derniers messages (limite le nombre de tokens)
    historique = [{"role": m["role"], "content": m["content"]}
                  for m in st.session_state.messages if not m.get("erreur")][-10:]

    with st.chat_message("assistant"):
        with st.spinner("L'agent réfléchit..."):
            try:
                texte, images, outils_utilises = interroger_agent(question, historique, cle_api, modele)
                erreur = False
            except Exception as e:       # ex. clé invalide, modèle indisponible, limite de requêtes Groq
                texte, images, outils_utilises = f"❌ Une erreur est survenue : {e}", [], []
                erreur = True
        afficher_reponse(texte, images, outils_utilises)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": texte, "images": images,
                                      "outils": outils_utilises, "erreur": erreur})
