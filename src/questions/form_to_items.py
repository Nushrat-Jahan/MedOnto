"""Partie questionnaires : d'un formulaire (Word ou PDF) à un fichier au format items.json.

Les questions des formulaires (ex. les auto-questionnaires PROMESS) ne sont pas saisies
à la main : le script lit et nettoie le texte du formulaire, puis Qwen repère les questions
et les écrit au format items.json, que l'extraction des questionnaires sait déjà lire.

Le items.json de Kardiatou n'est jamais modifié : les fichiers produits ont un autre nom.
"""

import json
import re
from pathlib import Path

import ollama

from src.utils import load_txt_file

MIN_REPEATS = 3  # une ligne présente au moins 3 fois est un en-tête ou un choix de réponse répété

MODEL = "qwen2.5:7b"  # le même modèle que les autres parties
OPTIONS = {
    "temperature": 0,     # sortie stable et reproductible
    "num_ctx": 8192,      # place pour le prompt (avec son exemple) et le texte du formulaire
    "num_predict": 2048,  # un questionnaire entier en JSON peut être long
}
KEEP_ALIVE = "30m"  # Qwen reste chargé en mémoire 30 min entre deux appels

PROMPT_FILE = Path("configs/systems_prompt/form_to_items_prompt.txt")  # prompt one-shot


def clean_form_text(text: str) -> str:
    """Nettoie le texte d'un formulaire avant de l'envoyer à Qwen, sans toucher aux questions.

    Règles, dans l'ordre :
    1. les cases à cocher sont retirées (☐, •, et les symboles des polices Wingdings des PDF) ;
    2. les champs vides à remplir (|__|__|) deviennent ___ et les pointillés (.....) sont retirés ;
    3. les espaces en trop sont réduits à un seul ;
    4. les lignes sans aucune lettre sont retirées (chiffres d'une échelle de 0 à 10, numéros de page) ;
    5. une ligne présente au moins MIN_REPEATS fois n'est gardée qu'à sa première apparition
       (en-têtes de page, choix de réponse répétés sous chaque question).
    """
    # Règles 1 à 4 : ligne par ligne
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[\ue000-\uf8ff☐•]", " ", line)  # 1. cases à cocher
        line = re.sub(r"(\|_+)+\|", "___", line)         # 2. champs vides |__|__|
        line = re.sub(r"\.{4,}", " ", line)              # 2. pointillés
        line = re.sub(r"\s+", " ", line).strip()         # 3. espaces en trop
        if re.search(r"[^\W\d_]", line) is None:         # 4. aucune lettre (accents compris)
            continue
        lines.append(line)

    # Règle 5 : on compte chaque ligne, puis on ne garde qu'une fois celles qui sont trop répétées
    counts = {}
    for line in lines:
        if line in counts:
            counts[line] += 1
        else:
            counts[line] = 1

    kept_lines = []
    already_kept = set()
    for line in lines:
        if counts[line] >= MIN_REPEATS:
            if line in already_kept:
                continue
            already_kept.add(line)
        kept_lines.append(line)
    return "\n".join(kept_lines)


def text_to_items(text: str) -> dict | None:
    """Qwen lit le texte nettoyé d'un formulaire et renvoie ses questions au format items.json.

    Le prompt est en one-shot : il donne à Qwen un exemple de formulaire (inventé) et le
    items.json attendu pour cet exemple. Renvoie None si la réponse n'est pas un JSON valide.
    """
    system_prompt = load_txt_file(str(PROMPT_FILE))
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        options=OPTIONS,
        format="json",  # force une sortie JSON valide
        keep_alive=KEEP_ALIVE,
    )
    try:
        data = json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data
