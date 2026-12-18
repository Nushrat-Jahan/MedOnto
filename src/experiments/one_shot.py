"""Expérience : prompt système zero-shot (le prompt commun actuel) contre one-shot (le même avec un exemple).

Les deux prompts sont envoyés à Qwen sur le même jeu de test, à température 0. On compare :
- les réponses valides (JSON lisible, catégorie de la liste) ;
- les concepts trouvés tels quels dans SNOMED CT (recherche exacte) ;
- les concepts qui changent d'un prompt à l'autre.
L'exemple du prompt one-shot est inventé (une question respiratoire) : il ne vient pas du jeu de test.

Lancement, depuis la racine du projet, avec Ollama ouvert :
    python -m src.experiments.one_shot --max 6
Résultats : à l'écran et dans outputs/experiments/one_shot_max6.json (one_shot_complet.json
avec --max 0) ; jamais versionnés.
"""

import argparse
from pathlib import Path

from src.experiments.test_sets import (CATEGORIES, add_snomed_check, extract, load_test_set,
                                       result_path, same_concept)
from src.utils import load_txt_file, write_json_file

ZERO_SHOT_PROMPT = Path("configs/systems_prompt/system_prompt.txt")
ONE_SHOT_PROMPT = Path("configs/systems_prompt/system_prompt_one_shot.txt")


def summarize(results: list[dict]) -> dict:
    """Compte les réponses valides et les concepts trouvés tels quels dans SNOMED CT."""
    valid = 0
    in_snomed = 0
    for result in results:
        if result["concept"] is not None and result["category"] in CATEGORIES:
            valid += 1
        if result["in_snomed"]:
            in_snomed += 1
    return {"elements": len(results), "valid": valid, "in_snomed": in_snomed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt zero-shot contre one-shot")
    parser.add_argument("--max", type=int, default=6,
                        help="éléments gardés par partie (questionnaire, bdd) ; 0 pour tout garder")
    args = parser.parse_args()

    elements = load_test_set(args.max if args.max > 0 else None)
    print(f"-> {len(elements)} éléments dans le jeu de test")

    print("-> Qwen, prompt zero-shot :")
    zero = extract(elements, load_txt_file(str(ZERO_SHOT_PROMPT)), 0)
    print("-> Qwen, prompt one-shot :")
    one = extract(elements, load_txt_file(str(ONE_SHOT_PROMPT)), 0)

    print("-> Recherche exacte dans SNOMED CT...")
    add_snomed_check(zero)
    add_snomed_check(one)

    # Tableau élément par élément ; [S] = trouvé tel quel dans SNOMED CT
    changed = 0
    print()
    print(f"{'élément':<22} | {'zero-shot':<45} | one-shot")
    for first, second in zip(zero, one):
        mark_first = "[S]" if first["in_snomed"] else "   "
        mark_second = "[S]" if second["in_snomed"] else "   "
        text_first = f"{mark_first} {first['concept']} ({first['category']})"
        text_second = f"{mark_second} {second['concept']} ({second['category']})"
        if not same_concept(first["concept"], second["concept"]):
            changed += 1
            text_second = text_second + "   <- changé"
        print(f"{first['item_id'][:22]:<22} | {text_first[:45]:<45} | {text_second}")

    summary = {"zero_shot": summarize(zero), "one_shot": summarize(one), "changed_concepts": changed}
    print()
    for name in ["zero_shot", "one_shot"]:
        s = summary[name]
        print(f"{name:<10} : {s['valid']}/{s['elements']} réponses valides, "
              f"{s['in_snomed']}/{s['elements']} concepts trouvés tels quels dans SNOMED CT")
    print(f"concepts différents entre les deux prompts : {changed}/{len(elements)}")

    out_path = result_path("one_shot", args.max)
    write_json_file(str(out_path), {"summary": summary, "zero_shot": zero, "one_shot": one})
    print(f"-> Résultats écrits dans '{out_path}'")


if __name__ == "__main__":
    main()
