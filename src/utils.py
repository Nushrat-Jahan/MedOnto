"""Fonctions utilitaires communes à toutes les parties : lecture et écriture de fichiers."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
import zipfile
from pathlib import Path
from typing import Any, Protocol
from xml.etree import ElementTree

import ollama
from pypdf import PdfReader

# Mots vides anglais (the, of, and…), utilisés par le nettoyage ; liste vide si NLTK n'est pas installé
try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception as e:
    STOPWORDS = set()
    print(f"Warning: NLTK stopwords not loaded: {e}")


class SupportsToDict(Protocol):
    """Tout objet qui a une méthode to_dict(), comme les concepts du postprocess."""

    def to_dict(self) -> dict[str, Any]: ...


# ----------------------------------------------------------------------
# Chargement / écriture de fichiers
# ----------------------------------------------------------------------
def load_txt_file(text_path: str) -> str:
    """Renvoie le contenu d'un fichier texte."""
    with open(text_path, encoding="utf-8") as f:
        return f.read()


def load_pdf_file(text_path: str) -> str:
    """Renvoie le texte de toutes les pages d'un PDF."""
    reader = PdfReader(text_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


# Espace de noms des balises Word dans un fichier .docx (ex. <w:p> = paragraphe, <w:t> = texte)
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def load_docx_file(docx_path: str) -> str:
    """Renvoie le texte d'un fichier Word (.docx), un paragraphe par ligne.

    Un .docx est une archive zip ; le texte est dans word/document.xml. Les paragraphes
    sont lus dans l'ordre du document, y compris ceux des tableaux. Les lignes vides sont
    retirées. Les images ne sont pas lues (une question en image est donc perdue).
    """
    with zipfile.ZipFile(docx_path) as archive:
        xml_content = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml_content)

    lines = []
    for paragraph in root.iter(WORD_NS + "p"):
        # Un paragraphe est découpé en plusieurs morceaux de texte (<w:t>) : on les recolle
        text = ""
        for piece in paragraph.iter(WORD_NS + "t"):
            if piece.text is not None:
                text += piece.text
        text = text.strip()
        if text != "":
            lines.append(text)
    return "\n".join(lines)


def load_toml_file(toml_path: str) -> dict[str, Any]:
    """Renvoie le contenu d'un fichier de configuration TOML (réglages des modèles)."""
    with open(toml_path, "rb") as f:
        return tomllib.load(f)


def load_json_file(json_path: str):
    """Renvoie le contenu d'un fichier JSON."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json_file(json_path: str, data) -> None:
    """Écrit des données dans un fichier JSON lisible (indenté, accents conservés)."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)  # crée le dossier s'il manque
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ----------------------------------------------------------------------
# Question à Qwen, avec un cache des réponses
# ----------------------------------------------------------------------
QWEN_CACHE_DIR = Path("outputs/cache_qwen")  # réponses de Qwen déjà reçues (jamais versionnées)


def ask_qwen_with_cache(model: str, messages: list[dict], options: dict,
                        keep_alive: str | None = None) -> str:
    """Pose une question à Qwen (via Ollama, réponse en JSON) et renvoie le texte de sa réponse.

    À temperature 0, une même question devrait toujours donner la même réponse, mais Qwen
    change parfois un peu d'un lancement à l'autre (ex. la catégorie de BIO_CREAT). Pour que
    les résultats soient reproductibles, la première réponse est enregistrée dans
    outputs/cache_qwen/ ; si la même question est reposée (même modèle, mêmes messages,
    mêmes options), la réponse enregistrée est reprise sans appeler Qwen.

    À une température plus haute, on veut au contraire observer la variabilité : pas de cache.
    Pour obtenir de nouvelles réponses à temperature 0, il suffit de supprimer outputs/cache_qwen/.
    """
    use_cache = options.get("temperature") == 0

    # Nom du fichier : l'empreinte de la question (modèle, messages et options)
    question = json.dumps({"model": model, "messages": messages, "options": options},
                          sort_keys=True, ensure_ascii=False)
    cache_path = QWEN_CACHE_DIR / (hashlib.sha256(question.encode("utf-8")).hexdigest() + ".json")

    if use_cache and cache_path.is_file():
        return load_json_file(str(cache_path))["answer"]

    response = ollama.chat(
        model=model,
        messages=messages,
        options=options,
        format="json",  # force une sortie JSON valide
        keep_alive=keep_alive,
    )
    answer = response["message"]["content"]

    if use_cache:
        write_json_file(str(cache_path), {"model": model, "answer": answer})
    return answer


# ----------------------------------------------------------------------
# Parsing (ancien format : liste de concepts sous forme de chaînes)
# ----------------------------------------------------------------------
def parse_concept_list(raw: str) -> list[str] | None:
    """Lit une liste de concepts ["...", "..."] dans une réponse brute du LLM, sans doublons.

    Ancien format : plus utilisé par aucune partie. Renvoie None si la liste est illisible.
    """
    text = re.sub(r"```[a-zA-Z]*", "", raw.strip())
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    concepts: list[str] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not item or item in seen:
            continue
        seen.add(item)
        concepts.append(item)
    return concepts


def make_json_from_concepts(concepts: list[SupportsToDict]) -> list[dict[str, Any]]:
    """Transforme les concepts du postprocess en dictionnaires, prêts à écrire en JSON."""
    return [concept.to_dict() for concept in concepts]