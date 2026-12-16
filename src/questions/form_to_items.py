"""Partie questionnaires : d'un formulaire (Word ou PDF) à un fichier au format items.json.

Les questions des formulaires (ex. les auto-questionnaires PROMESS) ne sont pas saisies
à la main : le script lit et nettoie le texte du formulaire, puis Qwen repère les questions
et les écrit au format items.json, que l'extraction des questionnaires sait déjà lire.

Le items.json de Kardiatou n'est jamais modifié : les fichiers produits ont un autre nom,
et la commande refuse d'écraser un fichier qui existe déjà.

Lancement, depuis la racine du projet, avec Ollama ouvert :
    python -m src.questions.form_to_items "data/questionnaire/PHQ-9_English.pdf" "data/questionnaire/phq9_auto.json"
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import ollama

from src.utils import load_docx_file, load_pdf_file, load_txt_file, write_json_file

MIN_REPEATS = 3  # une ligne présente au moins 3 fois est un en-tête ou un choix de réponse répété
MAX_PIECE_CHARS = 3000  # taille maximum d'un morceau de texte envoyé à Qwen (environ 1000 tokens)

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


def split_text(text: str, max_chars: int = MAX_PIECE_CHARS) -> list[str]:
    """Découpe le texte d'un formulaire en morceaux d'au plus max_chars caractères.

    Un long formulaire n'est pas envoyé à Qwen en une fois : sa réponse serait trop longue,
    et un petit modèle oublie des questions dans un long texte. Le découpage se fait entre
    deux lignes : une ligne (donc une question) n'est jamais coupée en deux. Une ligne plus
    longue que max_chars forme un morceau à elle seule.
    """
    pieces = []
    current = ""
    for line in text.splitlines():
        # La ligne ne tient plus dans le morceau en cours : on le range et on en commence un autre
        if current != "" and len(current) + 1 + len(line) > max_chars:
            pieces.append(current)
            current = ""
        if current == "":
            current = line
        else:
            current += "\n" + line
    if current != "":
        pieces.append(current)
    return pieces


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


def make_prefix(block_name: str, used_prefixes: set[str]) -> str:
    """Préfixe des item_id d'un bloc : les 3 premières lettres de son nom, en minuscules, sans accents.

    Exemples : « PHQ-9 » donne « phq », « Epworth Sleepiness Scale » donne « epw ».
    Si le nom est « Questionnaire - Section », le préfixe vient de la section
    (« Alimentation - Préparation des repas » donne « pre »).
    Si le préfixe est déjà pris par un bloc précédent du même fichier, on lui ajoute une lettre
    (b, puis c…) : « phq » devient « phqb ». Les item_id restent ainsi uniques dans le fichier.
    """
    name = block_name.split(" - ")[-1]

    # On ne garde que les lettres de a à z : « é » est séparé en « e » + accent, puis l'accent est retiré
    letters = ""
    for char in unicodedata.normalize("NFD", name.lower()):
        if "a" <= char <= "z":
            letters += char
    prefix = letters[:3]
    if prefix == "":
        prefix = "q"  # nom sans aucune lettre

    candidate = prefix
    extra_letters = "bcdefghijklmnopqrstuvwxyz"
    index = 0
    while candidate in used_prefixes:
        candidate = prefix + extra_letters[index]
        index += 1
    return candidate


def set_item_ids(blocks: dict) -> dict:
    """Réécrit l'item_id de chaque question : préfixe du bloc + position dans le bloc (phq1, phq2…).

    Les item_id ne sont pas laissés à Qwen, qui ne les écrit pas toujours de la même façon
    (ex. « q1 » au lieu de « phq1 ») : le script les construit lui-même.
    """
    used_prefixes = set()
    for block_name in blocks:
        prefix = make_prefix(block_name, used_prefixes)
        used_prefixes.add(prefix)

        position = 1
        for item in blocks[block_name]["items"]:
            item["item_id"] = prefix + str(position)
            position += 1
    return blocks


def run_form_to_items(form_path: str | Path, output_path: str | Path) -> Path:
    """D'un formulaire (Word ou PDF) à un fichier de questions au format items.json.

    Étapes : lecture du texte, nettoyage (clean_form_text), découpage en morceaux (split_text),
    repérage des questions par Qwen dans chaque morceau (text_to_items), regroupement des
    morceaux, item_id construits par le script (set_item_ids), écriture du fichier.

    Paramètres :
        form_path : le formulaire, ex. "data/questionnaire/PHQ-9_English.pdf".
        output_path : le fichier à écrire, ex. "data/questionnaire/phq9_auto.json".

    Renvoie :
        le chemin du fichier écrit (c'est l'entrée de extraction_questions.py).

    Lève :
        FileNotFoundError : si le formulaire n'existe pas.
        FileExistsError : si le fichier de sortie existe déjà (aucun fichier n'est jamais écrasé).
        ValueError : si le format du formulaire n'est pas lu, ou si Qwen ne renvoie aucun JSON valide.
    """
    form_path = Path(form_path)
    output_path = Path(output_path)
    if not form_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {form_path}")
    # Vérifié avant d'appeler Qwen : on ne fait pas travailler Qwen pour rien
    if output_path.exists():
        raise FileExistsError(f"Le fichier '{output_path}' existe déjà : choisis un autre nom")

    extension = form_path.suffix.lower()
    if extension == ".docx":
        text = load_docx_file(str(form_path))
    elif extension == ".pdf":
        text = load_pdf_file(str(form_path))
    else:
        raise ValueError(f"Format non lu : '{extension}' (formats lus : .docx, .pdf)")

    text = clean_form_text(text)
    print(f"-> {len(text)} caractères de texte nettoyé dans '{form_path}'")

    pieces = split_text(text)
    print(f"-> {len(pieces)} morceau(x) de {MAX_PIECE_CHARS} caractères au plus")

    # Qwen repère les questions de chaque morceau ; un bloc déjà vu (même nom) est complété
    blocks = {}
    number = 1
    for piece in pieces:
        print(f"-> Qwen : morceau {number}/{len(pieces)}...")
        piece_blocks = text_to_items(piece)
        if piece_blocks is None:
            print("   ATTENTION : la réponse n'est pas un JSON valide, morceau ignoré")
        else:
            for block_name in piece_blocks:
                if block_name in blocks:
                    blocks[block_name]["items"].extend(piece_blocks[block_name]["items"])
                else:
                    blocks[block_name] = piece_blocks[block_name]
        number += 1

    if blocks == {}:
        raise ValueError("Qwen n'a renvoyé aucun JSON valide")
    set_item_ids(blocks)

    for block_name in blocks:
        print(f"   {block_name} : {len(blocks[block_name]['items'])} questions")

    write_json_file(str(output_path), blocks)
    print(f"-> Fichier de questions écrit : '{output_path}'")
    return output_path


def main() -> None:
    """Commande : lit le formulaire et le fichier de sortie dans le terminal, puis lance run_form_to_items."""
    parser = argparse.ArgumentParser(description="Formulaire (Word ou PDF) -> fichier de questions au format items.json")
    parser.add_argument("form", help="formulaire à lire (.docx ou .pdf)")
    parser.add_argument("output", help="fichier JSON à écrire (il ne doit pas déjà exister)")
    args = parser.parse_args()

    try:
        run_form_to_items(args.form, args.output)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
