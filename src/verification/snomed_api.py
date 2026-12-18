"""Questions à l'API BioPortal sur SNOMED CT.

Ce fichier ne contient que les fonctions qui interrogent l'API : chacune envoie une requête
et renvoie les concepts SNOMED CT trouvés (identifiant et nom officiel).
Les étapes de la vérification, qui utilisent ces fonctions, sont dans
src/verification/snomed_check.py.

La clé de l'API est lue dans le fichier .env à la racine du projet (BIOPORTAL_API_KEY=...).
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

load_dotenv()  # lit le fichier .env (clé de l'API)

# Réglages de l'API BioPortal
API_URL = "https://data.bioontology.org/search"  # adresse de la recherche
ONTOLOGY = "SNOMEDCT"                            # on ne cherche que dans SNOMED CT
TIMEOUT = 30                                     # secondes d'attente maximum
MAX_TRIES = 3    # nombre d'essais pour une requête avant d'abandonner
RETRY_WAIT = 2   # secondes d'attente avant le 2e essai (puis doublées : 2 s, puis 4 s)

# Réponses déjà reçues pendant ce lancement (adresse -> réponse) : une même requête
# (ex. le même concept proposé pour deux variables) n'est envoyée qu'une fois à l'API
RESPONSE_CACHE = {}

# Adresse des concepts de SNOMED CT dans l'API (pour demander les enfants d'un concept)
CLASSES_URL = "https://data.bioontology.org/ontologies/" + ONTOLOGY + "/classes/"
# Début de l'adresse (@id) de chaque concept SNOMED CT : on y ajoute l'identifiant
SNOMED_IRI = "http://purl.bioontology.org/ontology/SNOMEDCT/"


def get_api_key() -> str:
    """Lit la clé de l'API BioPortal dans le fichier .env.

    Arrête le programme avec un message clair si la clé est absente.

    Renvoie :
        la clé, sous forme de texte.
    """
    key = os.environ.get("BIOPORTAL_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "BIOPORTAL_API_KEY manquante dans le fichier .env.\n"
            "Veuillez ajouter la ligne suivante dans votre .env :\n"
            "BIOPORTAL_API_KEY=votre_cle_ici"
        )
    return key


def get_json(url: str, api_key: str) -> dict:
    """Envoie une requête à l'API BioPortal et renvoie sa réponse (JSON).

    Cache : une adresse déjà demandée pendant ce lancement n'est pas redemandée à l'API.
    Nouvel essai : si l'API ne répond pas (coupure du réseau, délai dépassé, erreur du serveur,
    trop de requêtes), on attend puis on réessaie, MAX_TRIES fois au plus. Une autre erreur
    (ex. 401 : clé refusée) arrête tout de suite, car réessayer ne servirait à rien.

    Paramètres :
        url     : l'adresse complète de la requête.
        api_key : la clé de l'API BioPortal (renvoyée par get_api_key).
    """
    if url in RESPONSE_CACHE:
        return RESPONSE_CACHE[url]

    # La clé passe dans l'en-tête (elle n'apparaît pas dans l'adresse)
    request = urllib.request.Request(url, headers={"Authorization": "apikey token=" + api_key})
    wait = RETRY_WAIT
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                data = json.load(response)
            RESPONSE_CACHE[url] = data
            return data
        except urllib.error.HTTPError as error:
            # 429 (trop de requêtes) et 5xx (erreur du serveur) peuvent passer au prochain essai
            if error.code != 429 and error.code < 500:
                raise
            if attempt == MAX_TRIES:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == MAX_TRIES:
                raise
        print(f"   API BioPortal sans réponse (essai {attempt}/{MAX_TRIES}), nouvel essai dans {wait} s...")
        time.sleep(wait)
        wait = wait * 2


def search_exact(term: str, api_key: str) -> dict | None:
    """Cherche un terme dans SNOMED CT en recherche exacte (API BioPortal).

    La recherche exacte ne renvoie un concept que si son nom, ou un de ses synonymes, est
    exactement le terme cherché (les majuscules ne comptent pas). Contrairement à la recherche
    large, elle ne renvoie jamais un concept qui ressemble seulement au terme : un concept
    trouvé ici peut être accepté tel quel.

    On garde l'identifiant SNOMED CT du concept trouvé et son nom officiel : on peut ainsi
    vérifier le résultat, et plus tard relier la variable à SNOMED CT dans l'ontologie.

    Paramètres :
        term    : le terme à chercher, ex. "white blood cell count".
        api_key : la clé de l'API BioPortal (renvoyée par get_api_key).

    Renvoie :
        {"snomed_id": "767002", "label": "White blood cell count"} si un concept est trouvé ;
        None sinon.
    """
    # Adresse de la recherche : le terme, l'ontologie SNOMED CT, et la recherche exacte
    params = {
        "q": term,
        "ontologies": ONTOLOGY,
        "require_exact_match": "true",
        "include": "prefLabel",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    data = get_json(url, api_key)

    # Premier résultat qui est un vrai concept SNOMED CT : son adresse finit par son identifiant,
    # ex. "http://purl.bioontology.org/ontology/SNOMEDCT/767002" -> "767002"
    for concept in data.get("collection", []):
        snomed_id = concept["@id"].split("/")[-1]
        if snomed_id.isdigit():
            return {"snomed_id": snomed_id, "label": concept.get("prefLabel")}

    return None


def search_broad(term: str, api_key: str, max_results: int = 10) -> list[dict]:
    """Cherche un terme dans SNOMED CT en recherche large (API BioPortal).

    La recherche large renvoie les concepts qui contiennent à peu près les mêmes mots, du plus
    au moins pertinent selon BioPortal. Ces concepts ne sont PAS forcément justes
    (ex. "date of biological test" -> "Date of positive pregnancy test") : ce sont seulement
    des candidats, que Qwen départagera ensuite.

    Paramètres :
        term        : le terme à chercher, ex. "alanine transaminase level".
        api_key     : la clé de l'API BioPortal (renvoyée par get_api_key).
        max_results : le nombre maximum de candidats renvoyés (10 par défaut).

    Renvoie :
        une liste de candidats, du plus au moins pertinent, ex. :
        [{"snomed_id": "767002", "label": "White blood cell count",
          "synonyms": ["WBC count", ...]}, ...]
        La liste est vide si rien n'est trouvé.
    """
    # Même adresse que search_exact, mais sans require_exact_match, et avec les synonymes
    params = {
        "q": term,
        "ontologies": ONTOLOGY,
        "include": "prefLabel,synonym",
        "pagesize": max_results,
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    data = get_json(url, api_key)

    # On garde tous les vrais concepts SNOMED CT renvoyés, dans l'ordre de BioPortal
    candidates = []
    for concept in data.get("collection", []):
        snomed_id = concept["@id"].split("/")[-1]
        if snomed_id.isdigit():
            candidates.append({
                "snomed_id": snomed_id,
                "label": concept.get("prefLabel"),
                "synonyms": concept.get("synonym", []),
            })

    return candidates


def get_direct_children(snomed_id: str, api_key: str, max_results: int = 50) -> list[dict]:
    """Demande à l'API BioPortal les enfants directs d'un concept SNOMED CT.

    Les enfants directs sont les concepts situés juste en dessous dans l'arbre de SNOMED CT
    (pas les petits-enfants). Ils sont plus précis que leur parent, ex. pour 55235003
    "C-reactive protein measurement" : "Plasma C-reactive protein measurement",
    "Serum C reactive protein level"...

    Paramètres :
        snomed_id   : l'identifiant SNOMED CT du concept parent, ex. "55235003".
        api_key     : la clé de l'API BioPortal (renvoyée par get_api_key).
        max_results : le nombre maximum d'enfants renvoyés (50 par défaut), pour que la liste
                      donnée ensuite à Qwen reste courte.

    Renvoie :
        une liste d'enfants, sous la même forme que search_broad :
        [{"snomed_id": "270980008", "label": "Plasma C-reactive protein measurement",
          "synonyms": [...]}, ...]
        La liste est vide si le concept n'a pas d'enfants.
    """
    # Adresse des enfants : l'adresse du concept (encodée pour tenir dans une adresse web),
    # suivie de "/children", ex. ".../classes/http%3A%2F%2F...%2FSNOMEDCT%2F55235003/children"
    concept_iri = SNOMED_IRI + snomed_id
    params = {
        "include": "prefLabel,synonym",
        "pagesize": max_results,
    }
    url = CLASSES_URL + urllib.parse.quote(concept_iri, safe="") + "/children"
    url = url + "?" + urllib.parse.urlencode(params)
    data = get_json(url, api_key)

    # On garde les enfants qui sont de vrais concepts SNOMED CT
    children = []
    for concept in data.get("collection", []):
        child_id = concept["@id"].split("/")[-1]
        if child_id.isdigit():
            children.append({
                "snomed_id": child_id,
                "label": concept.get("prefLabel"),
                "synonyms": concept.get("synonym", []),
            })

    return children
