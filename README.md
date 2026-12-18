# MedOnto

**MedOnto** is a project on **LLM-assisted ontology engineering from heterogeneous health data**.

The project studies how health data can be semantically interpreted by a large language model
(Qwen2.5), aligned with a reference terminology (SNOMED CT) and transformed into ontology content
(concepts, relations, RDF/OWL fragments), and how data preparation affects the quality of the result.

## Project tracks

| Track | Source data | Goal |
|---|---|---|
| Structured cohort data | Tabular variables (CSV) | Turn variables into normalized concepts, categories and relations, then into an ontology fragment |
| Questionnaire and assessment data | Questionnaire items | Align measured clinical or psychological concepts with biomedical ontologies |
| Medical and mental-health text | Unstructured documents | Extract concepts and relation triplets, then align and build ontology fragments |

Common workflow:

**Source data → LLM-assisted semantic interpretation → post-processing → verification → ontology alignment → semantic representation**

## Repository structure

The project is organized in **two parts**: an **extraction** specific to each type of data, which
always produces the same JSON (the common format), then a **verification** shared by all tracks.
One command, `src/main.py`, runs the whole chain for every type of data.

```text
data/bdd/            → extraction (structured data)  ┐
data/questionnaire/  → extraction (questionnaires)   ├→ common JSON → shared verification (SNOMED CT) → Excel file for the experts
data/texte/          → extraction (texts)            ┘
```

All tracks use the **same model**: Qwen 2.5 7B, run locally with Ollama (`qwen2.5:7b`, temperature 0).

```text
MedOnto/
├── README.md                    ← project documentation (this file)
├── LICENSE
├── configs/
│   ├── models/                  ← text track: tokenizer (to truncate long texts) and GLiNER filter
│   ├── systems_prompt/          ← extraction prompts: shared system prompt, one user template per track,
│   │                              form_to_items_prompt.txt (form → questions file),
│   │                              system_prompt_one_shot.txt (one-shot experiment only)
│   └── verification_prompts/    ← prompts given to Qwen during the verification
│                                  (+ ontology_prompt.txt: ontology-choice experiment only)
└── src/
    ├── main.py                  ← ENTRY POINT of the whole chain (all data, or one file)
    ├── postprocess.py           ← shared cleaning of the model outputs (all tracks)
    ├── utils.py                 ← shared helper functions (file I/O, Word/PDF reading, Qwen call with cache)
    │
    ├── bdd/                     ← EXTRACTION · structured cohort data (CSV, Excel)
    │   ├── extraction_bdd.py    ← run_bdd(): dataset → common JSON
    │   ├── extract_variables.py ← step 1: variables of the dataset
    │   └── extract_concepts.py  ← step 2: concepts proposed by Qwen
    ├── questions/               ← EXTRACTION · questionnaires
    │   ├── form_to_items.py     ← run_form_to_items(): Word/PDF form → questions file (items.json format)
    │   ├── extraction_questions.py ← run_questions(): questions file → common JSON
    │   └── items.json           ← example questions file written by hand (PHQ-9, GAD-7, Epworth items)
    ├── text/                    ← EXTRACTION · medical and mental-health texts
    │   ├── extraction_text.py   ← run_text() (PDF/TXT file), run_text_hf() (Hugging Face dataset)
    │   ├── preprocess.py        ← text cleaning, GLiNER semantic filter
    │   └── spanextraction.py    ← concept generation with Qwen (Ollama)
    │
    └── verification/            ← SHARED VERIFICATION · common JSON → SNOMED CT
        ├── verification.py      ← run_verification(): common JSON → verification files
        ├── snomed_api.py        ← questions to the BioPortal API (exact search, broad search, children)
        ├── llm_choice.py        ← questions to Qwen (choose a candidate, propose another name)
        ├── snomed_check.py      ← verification steps and Excel file for the experts
        └── voir_api.py          ← small tool showing the raw answer of the API for a term
    │
    └── experiments/             ← EXPERIMENTS on the extraction and the verification (not part of the chain)
        ├── test_sets.py         ← shared test set (questions + dataset variables) and Qwen extraction
        ├── one_shot.py          ← zero-shot vs one-shot system prompt
        ├── temperature.py       ← variability of the concepts at temperature 1
        └── ontology_choice.py   ← Qwen chooses the best BioPortal ontology, SNOMED CT as fallback
```

Not versioned: `data/` (datasets), `outputs/` (results, confidential) and `.env` (API key).

Every folder of `src/` is a Python package (`__init__.py`). Code is run and imported from the
project root, for example `from src.utils import load_json_file`.

### Shared modules

- **`postprocess.py`** standardizes the raw outputs of the model, so that all tracks share the same
  format before verification: text normalization (lowercase, whitespace), removal of meaningless
  items, and removal of near-duplicate concepts.
- **`utils.py`** gathers the shared helper functions: reading text, Word, PDF, TOML and JSON files,
  writing JSON files, and `ask_qwen_with_cache()`, used by every call to Qwen. At temperature 0,
  each answer is stored in `outputs/cache_qwen/` (one file per question): running the chain again
  gives exactly the same results, instantly for the questions already asked. Nothing is cached at
  a higher temperature.

### The shared verification (`src/verification/`)

For each concept of the common JSON, the verification stops as soon as one step finds it:

1. the concept itself is searched in SNOMED CT (exact search);
2. otherwise, its synonyms (exact search);
3. otherwise, the API proposes candidates (broad search) and Qwen chooses the closest one
   (it may answer "0. None of the concepts is correct"), or proposes another name; the direct
   children of the chosen concept are then examined;
4. embedding similarity: **not used** — measured on our data, the current model (Bio_ClinicalBERT)
   does not separate correct concepts from wrong ones;
5. otherwise, the concept becomes a candidate proposed to the experts.

Qwen only chooses among real SNOMED CT concepts returned by the API: it cannot invent an identifier.
Concepts found with Qwen are marked "to confirm" in the Excel file for the experts.

Calls to the BioPortal API are tried again (3 tries, waiting 2 s then 4 s) when the API does not
answer or is overloaded, and each answer is kept in memory during a run.

The [`src/text/` README](src/text/README.md) documents the text-extraction pipeline in detail.

## How to run

### Requirements

- Python 3.11, with the libraries used by the project (`pandas`, `openpyxl`, `ollama`, `torch`,
  `transformers`, `pypdf`, `python-dotenv`, `tqdm`; for the text track: `datasets`, `gliner`).
  On Windows, if several versions of Python are installed, run the commands with `py -3.11`
  instead of `python`. The warning "NLTK stopwords not loaded" can be ignored.
- **Ollama running**, with the model `qwen2.5:7b`.
- A BioPortal API key in a `.env` file at the project root: `BIOPORTAL_API_KEY=<your key>`.

### Organize the data

Put each file in the folder of its type (the type is deduced from the folder):

```text
data/
├── bdd/              CSV or Excel datasets (an Excel file with a README sheet has its labels in row 2)
├── questionnaire/    questions files in the format of src/questions/items.json (.json),
│                     or questionnaire forms (.pdf, .docx): see below
└── texte/            clinical texts (.pdf, .txt)
                      + hf_datasets.txt: Hugging Face datasets of texts, one per line
```

`hf_datasets.txt` lists datasets read directly from Hugging Face (nothing is downloaded), one line
per dataset: its name, then the column that contains the text. Lines starting with `#` are ignored.

```text
aisc-team-a1/augmented-clinical-notes full_note
ShenLab/MentalChat16K input
```

A questionnaire **form** (Word or PDF, as given to the patients) can be put directly in
`data/questionnaire/`: Qwen first finds its questions, answer types and scales, and writes a
questions file `outputs/questionnaires_auto/<form>_items.json` (never in `data/`). If this file
already exists, it is reused. Only text forms are read: a scanned PDF (an image) gives no text.
Subfolders of `data/<type>/` are not read.

### Run the whole chain

From the project root:

```text
python -m src.main                                     # every file of data/
python -m src.main "data/bdd/<dataset>.csv"            # one file (type deduced from its folder)
python -m src.main "elsewhere/<dataset>.csv" --type bdd   # a file stored elsewhere
python -m src.main --max-documents 3                   # texts read per Hugging Face dataset (default: 5)
```

For each file (or dataset), the chain writes in `outputs/<name>_<id>/`:

```text
concepts_<id>.json                ← extraction: concepts in the common JSON format
concepts_<id>_verification.json   ← verification: full result, all concepts
concepts_<id>_experts.xlsx        ← concepts to review by the experts (CONCEPTS and README sheets)
```

An error on one file does not stop the others; a summary is printed at the end. Each text requires
a call to Qwen (from 30 seconds to 2 minutes on a computer without GPU): keep `--max-documents` small.

### Run one step only

```text
python -m src.bdd.extraction_bdd "data/bdd/<dataset>.xlsx" --label-row      # structured data → common JSON
python -m src.questions.form_to_items "data/questionnaire/<form>.pdf" "outputs/questionnaires_auto/<form>_items.json"  # form → questions file
python -m src.questions.extraction_questions "data/questionnaire/items.json"  # questionnaire → common JSON
python -m src.text.extraction_text "data/texte/<text>.pdf" --res_path "outputs/<name>/concepts.json"
python -m src.verification.verification "outputs/<name>_<id>/concepts_<id>.json"   # common JSON → SNOMED CT
python src/verification/voir_api.py "white blood cell count"                # raw answer of the BioPortal API
```

## Experiments (`src/experiments/`)

These scripts are not part of the chain: they compare settings of the extraction or of the
verification, on a small test set by default (Qwen is slow without GPU). `--max 0` uses the whole
test set. Results are written in `outputs/experiments/<name>_max<N>.json` (or `<name>_complet.json`
with `--max 0`): a small run and a full run never write in the same file.

```text
python -m src.experiments.one_shot --max 6               # shared system prompt vs the same prompt with one example
python -m src.experiments.temperature --runs 2 --max 6   # concepts at temperature 0 vs several runs at temperature 1
python -m src.experiments.ontology_choice --max 4        # Qwen chooses an ontology among SNOMED CT, NCIT, LOINC, HP,
                                                         # MeSH, ICD-10-CM; search there, SNOMED CT as fallback
```

- **Test set** (`test_sets.py`): the questions of `src/questions/items.json` and the variables of
  the PR/BRI dataset (`variables.json` written by the bdd track), sent to Qwen with the message of
  their track. Only the system prompt or the temperature changes from one run to the other.
- **`ontology_choice.py`** reads the `*_verification.json` files of the chain. In the chosen
  ontology, it runs the same steps as the SNOMED CT verification (exact search, then broad search
  and choice of Qwen); if nothing is found, the SNOMED CT result of the chain is kept, so a concept
  found by the chain cannot be lost.

## Picking up the work

State of the chain and leads for whoever continues this project:

- **Done:** one command (`src/main.py`) from raw data (datasets, questionnaire forms, texts) to
  SNOMED CT concepts and an Excel file for the experts; no column name, separator or form is
  written in the code; reproducible at temperature 0 (cache); robust to API failures.
- **Known limits:**
  - very long forms are cut into pieces of 3,000 characters (`split_text`), and a piece can lose
    the context of the previous one (answer scale, section title);
  - scanned PDF forms would need OCR;
  - the shared categories do not include `procedure` or `measurement`: concepts of these kinds
    (e.g. laboratory tests) are forced into another category (team decision to take);
  - all tests were run with Qwen 2.5 7B on CPU: a larger model on GPU should be compared.
- **Leads:** search other ontologies when SNOMED CT has no concept (`ontology_choice.py`, to be
  plugged into the verification if it proves useful); give the experts' decisions back to the
  chain (`expert_decision` column of the Excel file) to measure the quality of each step;
  build the ontology fragment (RDF/OWL) from the validated concepts.

## Common technical setup

- **LLM:** Qwen2.5-7B-Instruct
- **Reference terminology:** SNOMED CT only. When no appropriate concept exists, the concept is
  recorded as a **Candidate Project Concept**.
- **Semantic technologies:** RDF, OWL
- **Validation:** Correct / Incorrect / Uncertain

LLM-generated concepts and identifiers are never accepted automatically: they must be verified.

## Reproducibility

Experiments should preserve, when applicable: the source data reference, the exact prompt, the raw
LLM output, the ontology mappings, the validated results, and the corrections and uncertainty notes.

All calls to Qwen use temperature 0 and the answer cache (`outputs/cache_qwen/`). An answer is
reused only for the same model, messages and options: changing a prompt asks Qwen again. Delete this
folder to force new answers (for example after updating the model in Ollama under the same name).

## Data

External datasets are not redistributed through this repository. Each dataset remains subject to
its original license, access conditions and terms of use.

## License

Original code and project materials are licensed under the **Apache License 2.0**. External
datasets, models, terminologies, ontologies and questionnaires remain subject to their own licenses
and terms of use.

