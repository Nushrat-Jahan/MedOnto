"""Expérience : Qwen choisit d'abord l'ontologie la plus adaptée, SNOMED CT reste le secours.

La pipeline ne cherche que dans SNOMED CT, alors que certains concepts sont mieux représentés
ailleurs (ex. les analyses de laboratoire dans LOINC). Ici, pour chaque concept déjà vérifié
par la pipeline :
1. Qwen lit la description de plusieurs ontologies de BioPortal et choisit la plus adaptée ;
2. si Qwen choisit SNOMED CT, on garde le résultat de la pipeline (rien ne change) ;
3. sinon, on cherche le concept dans l'ontologie choisie, comme la vérification SNOMED CT :
   recherche exacte (le nom, puis les synonymes), puis recherche large et choix de Qwen parmi
   les candidats (0 = aucun ne convient) ;
4. si rien n'est trouvé dans l'ontologie choisie, on garde le résultat SNOMED CT de la pipeline.
Un concept trouvé par la pipeline ne peut donc pas être perdu : on compte les concepts gagnés.

Jeu de test : quelques concepts par fichier, répartis régulièrement, plus tous les concepts que
la pipeline n'a pas trouvés dans SNOMED CT (ce sont eux que cette méthode peut rattraper).

Lancement, depuis la racine du projet, avec Ollama ouvert :
    py -3.11 -m src.experiments.ontology_choice --max 4
    (ou en donnant d'autres fichiers *_verification.json en arguments)
Résultats : à l'écran et dans outputs/experiments/ontology_choice_v2_max4.json
(ontology_choice_v2_complet.json avec --max 0) ; jamais versionnés.
"""

import argparse
import json
import urllib.error
import urllib.parse
from pathlib import Path

from src.experiments.test_sets import pick_evenly, result_path
from src.utils import ask_qwen_with_cache, load_json_file, load_txt_file, write_json_file
from src.verification.llm_choice import ask_qwen_choice
from src.verification.snomed_api import API_URL, get_api_key, get_json

MODEL = "qwen2.5:7b"  # le même modèle que la pipeline

# Ontologies proposées à Qwen (MEDDRA est exclu : BioPortal le refuse sans licence)
ONTOLOGIES = ["SNOMEDCT", "NCIT", "LOINC", "HP", "MESH", "ICD10CM"]
DESCRIPTION_CHARS = 300  # description raccourcie : un prompt court reste fiable et rapide
MAX_CANDIDATES = 10      # candidats de la recherche large montrés à Qwen (comme pour SNOMED CT)

PROMPT_PATH = Path("configs/verification_prompts/ontology_prompt.txt")

# Résultats de vérification déjà produits : base PR/BRI, questionnaires, base BIO
DEFAULT_INPUTS = [
    "outputs/The_final_data_after_screening_a4fff73a/concepts_cc0694c8_verification.json",
    "outputs/items_faeeccee/concepts_743c7ed3_verification.json",
    "outputs/empty_SYNTHETIC_BIO_EMPILEE_a5f742cb/concepts_cc0694c8_verification.json",
]


def get_ontology_descriptions(api_key: str) -> list[dict]:
    """Demande à BioPortal le nom et la description de chaque ontologie de ONTOLOGIES.

    Une ontologie refusée par l'API (ex. licence nécessaire) est signalée et laissée de côté.

    Renvoie :
        une liste de {"acronym": "NCIT", "name": "...", "description": "..."}.
    """
    descriptions = []
    for acronym in ONTOLOGIES:
        base = "https://data.bioontology.org/ontologies/" + acronym
        try:
            ontology = get_json(base, api_key)
            submission = get_json(base + "/latest_submission?display=description", api_key)
        except urllib.error.HTTPError as error:
            print(f"   {acronym} laissée de côté (erreur {error.code} de l'API)")
            continue
        text = (submission.get("description") or "").replace("\n", " ").strip()
        descriptions.append({
            "acronym": acronym,
            "name": ontology.get("name"),
            "description": text[:DESCRIPTION_CHARS],
        })
    return descriptions


def search_exact_in(term: str, ontology: str, api_key: str) -> dict | None:
    """Recherche exacte d'un terme dans une ontologie de BioPortal.

    Renvoie :
        {"id": "<adresse du concept>", "label": "<nom officiel>"} pour le premier concept trouvé ;
        None si aucun concept n'a exactement ce nom (ou ce synonyme).
    """
    params = {"q": term, "ontologies": ontology, "require_exact_match": "true", "include": "prefLabel"}
    data = get_json(API_URL + "?" + urllib.parse.urlencode(params), api_key)
    for concept in data.get("collection", []):
        return {"id": concept["@id"], "label": concept.get("prefLabel")}
    return None


def search_broad_in(term: str, ontology: str, api_key: str) -> list[dict]:
    """Recherche large d'un terme dans une ontologie de BioPortal (comme search_broad pour SNOMED CT).

    Renvoie :
        une liste de candidats {"snomed_id": <adresse du concept>, "label": ..., "synonyms": [...]}.
        La clé s'appelle "snomed_id" parce que c'est le nom lu par ask_qwen_choice ; ici elle
        contient l'adresse du concept dans l'ontologie choisie.
    """
    params = {"q": term, "ontologies": ontology, "include": "prefLabel,synonym", "pagesize": MAX_CANDIDATES}
    data = get_json(API_URL + "?" + urllib.parse.urlencode(params), api_key)
    candidates = []
    for concept in data.get("collection", []):
        candidates.append({
            "snomed_id": concept["@id"],
            "label": concept.get("prefLabel"),
            "synonyms": concept.get("synonym", []),
        })
    return candidates


def find_in_ontology(concept: dict, ontology: dict, api_key: str) -> dict | None:
    """Cherche un concept dans une ontologie, avec les mêmes étapes que la vérification SNOMED CT.

    1. recherche exacte du nom, puis de chacun de ses synonymes ;
    2. sinon, recherche large du nom et choix de Qwen parmi les candidats (0 = aucun).

    Paramètres :
        concept  : un concept du fichier de vérification ("concept_proposed", "synonyms", "evidence").
        ontology : une ontologie de get_ontology_descriptions ({"acronym", "name", ...}).

    Renvoie :
        {"found_by": "exact" ou "llm_choice", "id": ..., "label": ..., "match": ...} ou None.
    """
    terms = [concept["concept_proposed"]]
    if isinstance(concept.get("synonyms"), list):
        for synonym in concept["synonyms"]:
            terms.append(synonym)

    for term in terms:
        if not isinstance(term, str) or term.strip() == "":
            continue
        found = search_exact_in(term, ontology["acronym"], api_key)
        if found is not None:
            return {"found_by": "exact", "id": found["id"], "label": found["label"], "match": "exact"}

    candidates = search_broad_in(concept["concept_proposed"], ontology["acronym"], api_key)
    choice = ask_qwen_choice(concept, candidates, ontology["name"])
    if choice["label"] is not None:
        return {"found_by": "llm_choice", "id": choice["snomed_id"], "label": choice["label"],
                "match": choice["match"]}
    return None


def ask_qwen_ontology(concept: dict, descriptions: list[dict]) -> dict:
    """Demande à Qwen l'ontologie la plus adaptée à un concept.

    Renvoie :
        {"ontology": "NCIT" ou None si la réponse est illisible ou hors liste, "reason": ...}.
    """
    lines = []
    for ontology in descriptions:
        lines.append(f"- {ontology['acronym']} ({ontology['name']}): {ontology['description']}")

    prompt = load_txt_file(str(PROMPT_PATH))
    prompt = prompt.replace("{concept}", concept["concept_proposed"])
    prompt = prompt.replace("{category}", str(concept.get("category", "")))
    prompt = prompt.replace("{evidence}", str(concept.get("evidence", "")))
    prompt = prompt.replace("{ontologies}", "\n".join(lines))

    raw = ask_qwen_with_cache(MODEL, [{"role": "user", "content": prompt}], {"temperature": 0})
    result = {"ontology": None, "reason": None}
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return result
    if not isinstance(answer, dict):
        return result

    result["reason"] = answer.get("reason")
    acronyms = []
    for ontology in descriptions:
        acronyms.append(ontology["acronym"])
    chosen = str(answer.get("ontology", "")).strip().upper()
    if chosen in acronyms:
        result["ontology"] = chosen
    return result


def load_concepts(paths: list[str], max_per_file: int | None = None) -> list[dict]:
    """Lit les concepts des fichiers de vérification ; un même nom de concept n'est gardé qu'une fois.

    Pour chaque fichier : max_per_file concepts répartis régulièrement (None pour tout garder),
    plus tous les concepts que la pipeline n'a pas trouvés dans SNOMED CT (found_by "not_found").
    """
    concepts = []
    seen = []
    for path in paths:
        data = load_json_file(path)
        file_concepts = []
        for source in data:
            for concept in data[source]:
                name = str(concept.get("concept_proposed", "")).strip().lower()
                if name == "" or name in seen:
                    continue
                seen.append(name)
                file_concepts.append(concept)

        picked = pick_evenly(file_concepts, max_per_file)
        for concept in file_concepts:
            if concept.get("found_by") == "not_found" and concept not in picked:
                picked.append(concept)
        concepts = concepts + picked
    return concepts


def main() -> None:
    parser = argparse.ArgumentParser(description="Choix de l'ontologie par Qwen, SNOMED CT en secours")
    parser.add_argument("inputs", nargs="*", default=DEFAULT_INPUTS,
                        help="fichiers *_verification.json de la pipeline")
    parser.add_argument("--max", type=int, default=4,
                        help="concepts gardés par fichier, en plus des non trouvés ; 0 pour tout garder")
    args = parser.parse_args()

    api_key = get_api_key()
    print("-> Descriptions des ontologies (API BioPortal)...")
    descriptions = get_ontology_descriptions(api_key)
    concepts = load_concepts(args.inputs, args.max if args.max > 0 else None)
    print(f"-> {len(concepts)} concepts, {len(descriptions)} ontologies proposées à Qwen")

    rows = []
    number = 1
    for concept in concepts:
        print(f"   {number}/{len(concepts)} {concept['concept_proposed']}", flush=True)

        # Résultat de la pipeline actuelle (SNOMED CT seul)
        pipeline = None
        if concept.get("found_by") != "not_found":
            pipeline = {"found_by": concept.get("found_by"), "label": concept.get("snomed_label")}

        # 1. Qwen choisit l'ontologie ; 2-3. on y cherche le concept (sauf si c'est SNOMED CT)
        choice = ask_qwen_ontology(concept, descriptions)
        in_chosen = None
        if choice["ontology"] is not None and choice["ontology"] != "SNOMEDCT":
            for ontology in descriptions:
                if ontology["acronym"] == choice["ontology"]:
                    in_chosen = find_in_ontology(concept, ontology, api_key)

        # 4. Résultat final : l'ontologie choisie si le concept y est trouvé, sinon SNOMED CT
        final = None
        if in_chosen is not None:
            final = {"ontology": choice["ontology"], "found_by": in_chosen["found_by"], "label": in_chosen["label"]}
        elif pipeline is not None:
            final = {"ontology": "SNOMEDCT", "found_by": pipeline["found_by"], "label": pipeline["label"]}

        rows.append({
            "concept": concept["concept_proposed"],
            "category": concept.get("category"),
            "pipeline_snomed": pipeline,
            "chosen_ontology": choice["ontology"],
            "reason": choice["reason"],
            "found_in_chosen": in_chosen,
            "final": final,
        })
        number += 1

    # Tableau puis résumé
    print()
    print(f"{'concept':<34} | {'pipeline (SNOMED CT seul)':<32} | {'choix':<8} | résultat final")
    count_pipeline = 0
    count_final = 0
    gained = []
    moved = []
    choices = {}
    for row in rows:
        pipeline_text = row["pipeline_snomed"]["label"] if row["pipeline_snomed"] else "-"
        final_text = "-"
        if row["final"] is not None:
            final_text = f"{row['final']['ontology']} : {row['final']['label']} ({row['final']['found_by']})"
        print(f"{row['concept'][:34]:<34} | {str(pipeline_text)[:32]:<32} | {str(row['chosen_ontology']):<8} | {final_text}")

        if row["pipeline_snomed"] is not None:
            count_pipeline += 1
        if row["final"] is not None:
            count_final += 1
        if row["pipeline_snomed"] is None and row["found_in_chosen"] is not None:
            gained.append(row["concept"])
        if row["pipeline_snomed"] is not None and row["found_in_chosen"] is not None:
            moved.append(row["concept"])
        choices[str(row["chosen_ontology"])] = choices.get(str(row["chosen_ontology"]), 0) + 1

    summary = {
        "concepts": len(rows),
        "found_by_pipeline_snomed_only": count_pipeline,
        "found_with_ontology_choice": count_final,
        "gained": gained,
        "found_in_snomed_and_in_chosen_ontology": moved,
        "chosen_ontologies": choices,
    }
    print()
    print(f"trouvés par la pipeline (SNOMED CT seul)              : {count_pipeline}/{len(rows)}")
    print(f"trouvés avec le choix de l'ontologie (+ SNOMED CT)    : {count_final}/{len(rows)}")
    print(f"gagnés (absents de SNOMED CT, trouvés ailleurs)       : {len(gained)} {gained}")
    print(f"trouvés dans SNOMED CT et dans l'ontologie choisie    : {len(moved)} {moved}")
    print(f"ontologies choisies : {choices}")

    out_path = result_path("ontology_choice_v2", args.max)  # la 1re version reste dans ontology_choice.json
    write_json_file(str(out_path), {"summary": summary, "ontologies": descriptions, "rows": rows})
    print(f"-> Résultats écrits dans '{out_path}'")


if __name__ == "__main__":
    main()
