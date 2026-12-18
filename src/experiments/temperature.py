"""Expérience : variabilité des concepts proposés par Qwen à température 1.

Le jeu de test est envoyé une fois à température 0 (la référence, gardée en cache), puis
RUNS fois à température 1 (Qwen réinterrogé à chaque fois, sans cache). Pour chaque élément,
on mesure :
- le nombre de concepts différents proposés sur les lancements à température 1 ;
- le nombre de lancements qui redonnent le concept de la référence ;
- si la catégorie change d'un lancement à l'autre.

Lancement, depuis la racine du projet, avec Ollama ouvert :
    python -m src.experiments.temperature --runs 2 --max 6
Résultats : à l'écran et dans outputs/experiments/temperature_max6.json (temperature_complet.json
avec --max 0) ; jamais versionnés.
"""

import argparse
from pathlib import Path

from src.experiments.test_sets import extract, load_test_set, result_path, same_concept
from src.utils import load_txt_file, write_json_file

SYSTEM_PROMPT = Path("configs/systems_prompt/system_prompt.txt")  # le prompt commun actuel


def distinct_names(names: list) -> list[str]:
    """Les noms différents d'une liste, aux majuscules et espaces près (None compte comme un nom)."""
    distinct = []
    for name in names:
        found = False
        for other in distinct:
            if same_concept(name, other) or (name is None and other is None):
                found = True
        if not found:
            distinct.append(name)
    return distinct


def main() -> None:
    parser = argparse.ArgumentParser(description="Variabilité de Qwen à température 1")
    parser.add_argument("--runs", type=int, default=2, help="nombre de lancements à température 1")
    parser.add_argument("--max", type=int, default=6,
                        help="éléments gardés par partie (questionnaire, bdd) ; 0 pour tout garder")
    args = parser.parse_args()

    elements = load_test_set(args.max if args.max > 0 else None)
    system_prompt = load_txt_file(str(SYSTEM_PROMPT))
    print(f"-> {len(elements)} éléments, 1 lancement à température 0 et {args.runs} à température 1")

    print("-> Référence, température 0 :")
    reference = extract(elements, system_prompt, 0)
    runs = []
    for run in range(1, args.runs + 1):
        print(f"-> Lancement {run}/{args.runs}, température 1 :")
        runs.append(extract(elements, system_prompt, 1))

    # Comparaison élément par élément
    rows = []
    for index in range(len(elements)):
        concepts = []
        categories = []
        same_as_reference = 0
        for run in runs:
            concepts.append(run[index]["concept"])
            categories.append(run[index]["category"])
            if same_concept(run[index]["concept"], reference[index]["concept"]):
                same_as_reference += 1
        rows.append({
            "item_id": elements[index]["item_id"],
            "part": elements[index]["part"],
            "reference": reference[index]["concept"],
            "concepts_t1": concepts,
            "distinct_concepts": len(distinct_names(concepts)),
            "same_as_reference": same_as_reference,
            "category_changes": len(distinct_names(categories)) > 1,
        })

    # Tableau : les éléments dont le concept change, puis le résumé
    print()
    print(f"{'élément':<22} | {'référence (t=0)':<40} | concepts à t=1")
    for row in rows:
        if row["distinct_concepts"] > 1 or row["same_as_reference"] < args.runs:
            print(f"{row['item_id'][:22]:<22} | {str(row['reference'])[:40]:<40} | "
                  + " / ".join(str(c) for c in row["concepts_t1"]))

    stable = 0
    all_like_reference = 0
    category_changes = 0
    total_same = 0
    for row in rows:
        if row["distinct_concepts"] == 1:
            stable += 1
        if row["same_as_reference"] == args.runs:
            all_like_reference += 1
        if row["category_changes"]:
            category_changes += 1
        total_same += row["same_as_reference"]

    summary = {
        "elements": len(rows),
        "runs_t1": args.runs,
        "stable_elements": stable,
        "elements_always_like_reference": all_like_reference,
        "answers_like_reference": total_same,
        "answers_t1": len(rows) * args.runs,
        "elements_with_category_change": category_changes,
    }
    print()
    print(f"éléments avec le même concept à chaque lancement (t=1) : {stable}/{len(rows)}")
    print(f"éléments toujours identiques à la référence (t=0)      : {all_like_reference}/{len(rows)}")
    print(f"réponses à t=1 identiques à la référence               : {total_same}/{len(rows) * args.runs}")
    print(f"éléments dont la catégorie change                      : {category_changes}/{len(rows)}")

    out_path = result_path("temperature", args.max)
    write_json_file(str(out_path), {"summary": summary, "rows": rows})
    print(f"-> Résultats écrits dans '{out_path}'")


if __name__ == "__main__":
    main()
