"""Expériences : le jeu de test commun et l'extraction des concepts par Qwen.

Le jeu de test réunit deux sources déjà traitées par la pipeline :
- les questions du questionnaire de Kardiatou (src/questions/items.json, lu sans être modifié) ;
- les variables de la base PR/BRI (variables.json produit par la partie bdd).
Chaque élément est envoyé à Qwen avec le message de sa partie (questionnaire ou bdd), comme
dans la pipeline : d'une expérience à l'autre, seuls le prompt système ou la température changent.
"""

import json
from pathlib import Path

from src.bdd.extract_concepts import build_user_prompt as build_variable_prompt
from src.questions.extraction_questions import build_user_prompt as build_item_prompt
from src.questions.extraction_questions import load_items
from src.utils import ask_qwen_with_cache, load_json_file
from src.verification.snomed_api import get_api_key, search_exact

MODEL = "qwen2.5:7b"  # le même modèle que la pipeline
NUM_PREDICT = 400     # longueur maximum d'une réponse (comme la partie questionnaires)

ITEMS_PATH = Path("src/questions/items.json")
VARIABLES_PATH = Path("outputs/The_final_data_after_screening_a4fff73a/variables.json")  # base PR/BRI

# Catégories autorisées (même liste que le prompt système commun)
CATEGORIES = ["finding", "symptom", "disorder", "behavior", "observable_entity", "assessment_scale"]


def pick_evenly(elements: list, count: int | None) -> list:
    """Garde count éléments répartis régulièrement dans la liste (tous si count vaut None).

    Ex. 6 questions sur 18 : la 1re, la 4e, la 7e... pour couvrir tous les questionnaires.
    """
    if count is None or count >= len(elements):
        return elements
    picked = []
    for index in range(count):
        picked.append(elements[index * len(elements) // count])
    return picked


def load_test_set(max_per_part: int | None = None) -> list[dict]:
    """Renvoie les éléments du jeu de test, chacun avec le message à envoyer à Qwen.

    Paramètre :
        max_per_part : nombre maximum d'éléments gardés par partie (questionnaire, bdd),
                       répartis régulièrement ; None pour tout garder. Un petit jeu de test
                       suffit pour comparer, et Qwen est lent sur le processeur.

    Renvoie :
        une liste de {"part": "questionnaire" ou "bdd", "item_id": ..., "user_prompt": ...}.
        Les identifiants de la base (ex. numéro de patient) ne sont pas gardés.
    """
    questions = []
    for item in load_items(ITEMS_PATH):
        questions.append({
            "part": "questionnaire",
            "item_id": item["item_id"],
            "user_prompt": build_item_prompt(item),
        })

    variables = []
    data = load_json_file(str(VARIABLES_PATH))
    for variable in data["variables"]:
        if variable["type"] == "identifier":
            continue
        variables.append({
            "part": "bdd",
            "item_id": variable["name"],
            "user_prompt": build_variable_prompt(variable, data.get("readme")),
        })
    return pick_evenly(questions, max_per_part) + pick_evenly(variables, max_per_part)


def extract(elements: list[dict], system_prompt: str, temperature: float) -> list[dict]:
    """Demande à Qwen un concept pour chaque élément du jeu de test.

    À température 0, les réponses sont gardées en cache (ask_qwen_with_cache) : relancer
    l'expérience redonne les mêmes résultats. À une température plus haute, Qwen est
    réinterrogé à chaque fois.

    Renvoie :
        une liste de {"part", "item_id", "concept", "category"} dans l'ordre des éléments ;
        concept et category valent None si la réponse n'est pas un JSON valide.
    """
    results = []
    number = 1
    for element in elements:
        print(f"   {number}/{len(elements)} {element['item_id']}", flush=True)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": element["user_prompt"]},
        ]
        raw = ask_qwen_with_cache(MODEL, messages, {"temperature": temperature, "num_predict": NUM_PREDICT})

        concept = None
        category = None
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError:
            answer = None
        if isinstance(answer, dict):
            concept = answer.get("concept_proposed")
            category = answer.get("category")

        results.append({
            "part": element["part"],
            "item_id": element["item_id"],
            "concept": concept,
            "category": category,
        })
        number += 1
    return results


def add_snomed_check(results: list[dict]) -> None:
    """Ajoute à chaque résultat "in_snomed" : True si le concept existe tel quel dans SNOMED CT.

    C'est la recherche exacte de la vérification (étape 1) : une mesure simple de la qualité
    du nom proposé par Qwen, car un nom standard est retrouvé tel quel dans SNOMED CT.
    """
    api_key = get_api_key()
    for result in results:
        if isinstance(result["concept"], str) and result["concept"].strip() != "":
            result["in_snomed"] = search_exact(result["concept"], api_key) is not None
        else:
            result["in_snomed"] = False


def same_concept(first: str | None, second: str | None) -> bool:
    """Deux concepts sont identiques s'ils ont le même nom, aux majuscules et espaces près."""
    if not isinstance(first, str) or not isinstance(second, str):
        return False
    return first.strip().lower() == second.strip().lower()


def result_path(name: str, max_value: int) -> Path:
    """Chemin du fichier de résultats d'une expérience, d'après la taille du jeu de test.

    Ex. ("one_shot", 6) -> outputs/experiments/one_shot_max6.json ;
        ("one_shot", 0) -> outputs/experiments/one_shot_complet.json (tout le jeu de test).
    Un petit et un grand lancement n'écrivent donc jamais dans le même fichier.
    """
    if max_value <= 0:
        return Path("outputs/experiments") / (name + "_complet.json")
    return Path("outputs/experiments") / (name + "_max" + str(max_value) + ".json")
