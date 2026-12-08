# MemoryMesh

MemoryMesh is a local-first, conflict-aware memory system for facts that change over time. Instead of blindly appending or overwriting information, it compares each new claim with related memories, checks time, context, source trust, and semantic similarity, then chooses an explainable action:

- `ADD_NEW` — store a fact that has no related memory
- `LINK_SUPPORT` — link a duplicate or paraphrase as corroboration
- `REPLACE` — retire the current fact and make the new fact current
- `MODIFY` — refine an existing fact without creating an unrelated duplicate
- `COEXIST` — keep both facts because their time, context, or scope differs
- `REJECT` — keep the claim out of accepted memory
- `FLAG_FOR_REVIEW` — ask a person when the system cannot decide safely

The system preserves historical validity periods and records the rule, evidence, matched memory, confidence, and reason behind every decision.

## What is included

The repository contains two related applications:

1. **Private Diary** — a simple local web app in `diary/`. It accepts diary entries, uses Gemini or a local Ollama model to extract facts, applies conflict-aware memory rules, and answers questions about current and historical information.
2. **MemoryMesh research engine** — the structured prototype in `app/`, with FastAPI and Streamlit interfaces, pattern-based extraction, optional Sentence-BERT embeddings, optional DeBERTa NLI, SQLite storage, hybrid retrieval, a memory graph, learned decision support, and research experiments.

The diary is the easiest way to try the project. The research engine contains the evaluation data, trained model artifact, reports, and experimental implementations.

## Example

A sequence such as:

```text
Server A uses Python 3.10.
Server A migrated to Python 3.12.
```

allows MemoryMesh to keep Python 3.10 as historical and Python 3.12 as current. A later question can distinguish between:

```text
What does Server A use now?
What did Server A use before the migration?
```

A claim from a weak or unknown source, an uncertain statement, or an unexplained contradiction can remain pending instead of silently changing accepted memory.

## Architecture

```text
New claim or diary entry
        │
        ├── Extract structured facts
        ├── Find related memories
        ├── Compare meaning with similarity and NLI
        ├── Check dates, validity, context, and scope
        ├── Estimate source trust and corroboration
        ├── Choose an action
        └── Persist the fact, history, links, and decision reason
```

The main research pipeline is implemented in `app/pipeline.py` and uses:

- Pydantic memory cards and decision results in `app/models.py`
- SQLite persistence and decision logging in `app/db.py`
- Pattern and generic extraction in `app/extract.py` and `app/extract_generic.py`
- Candidate matching and retrieval in `app/match.py`, `app/retrieve.py`, and `app/hybrid.py`
- Time and trust logic in `app/timelogic.py` and `app/trust.py`
- Rule-based decisions in `app/decide.py`
- Optional learned advice in `app/advisor.py`
- Memory graph and Cypher export in `app/graph.py`
- HMM belief tracking and research experiments in `app/belief.py` and `research/`

## Requirements

- Python 3.10 or newer
- `pip` and `venv`
- An optional Gemini API key, or a local Ollama installation, for the diary app
- Optional model dependencies for real Sentence-BERT and DeBERTa inference

The basic research pipeline has offline fallback backends. The optional transformer models require additional downloads and may need several gigabytes of disk space.

## Quick start: private diary

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

Set one AI backend in `.env`:

```dotenv
# Cloud option
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Or use a local Ollama model instead
# OLLAMA_MODEL=llama3.2
```

Start the diary:

```bash
python run.py
```

Open <http://127.0.0.1:8000>.

Try these entries one at a time:

```text
I live in Mysuru.
I moved to Bengaluru.
I live in Bengaluru.
I like tea.
I also like coffee.
I think my exam is on 20 December.
```

The interface shows extracted facts, decisions, explanations, review items, current memories, and historical memories.

## Quick start: research engine

Install the dependencies and run the offline tests:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pytest -q
```

Run the Streamlit demo:

```bash
streamlit run ui/streamlit_app.py
```

Run the FastAPI service:

```bash
uvicorn app.api:app --reload
```

The interactive API documentation is available at <http://127.0.0.1:8000/docs>.

The main API operations are:

- `POST /memories` — ingest a claim and return the decision
- `POST /ask` — answer a time- and context-aware question
- `POST /search` — search memories with vector, BM25, hybrid, or reranked retrieval
- `GET /review` — inspect claims waiting for human review
- `POST /review/{decision_id}/resolve` — record a human resolution
- `GET /entities/{name}/timeline` — inspect historical memory for an entity
- `GET /entities/{name}/graph` — inspect linked memories
- `GET /entities/{name}/belief` — view the advisory belief tracker
- `GET /graph/stats` — inspect graph structure
- `GET /health` — check service health

## Optional real NLP models

The default fallback backends make the project runnable without downloading transformer models. To enable real Sentence-BERT and DeBERTa backends:

```bash
pip install -r requirements-models.txt
python check_models.py
python run.py
```

The learned advisor must be trained with the same backend configuration used at inference time:

```bash
python -m ml.train
```

## Evaluation and experiments

The repository includes labelled story data, test cases, evaluation scripts, trained artifacts, and reports.

```bash
python -m ml.build_dataset
python -m ml.train
python -m ml.train --final
python -m ml.explain
python -m eval.run_kid --mode hybrid
python -m eval.run_retrieval
python scripts/graph_report.py
python -m ml.score_stories new.jsonl
```

The research modules can be run separately:

```bash
python -m research.run_hmm
python -m research.run_bayesnet
python -m research.run_bandit
python -m research.run_graphprop
```

The most useful reports are in `reports/`, including retrieval metrics, holdout results, model explanations, and the Phase 3 research conclusions.

## What the current results mean

The project has a strong end-to-end prototype, but it is not presented as a production-ready autonomous memory system.

- The independent Kid Stories benchmark improved from `0.34` accuracy in the Phase 1 pipeline to `0.86` after the Phase 2 extractor and rule fixes. This number is a development result because the extractor vocabulary was written with the benchmark stories in view.
- On the locked 76-story holdout, the deployed ensemble reached `0.539` accuracy and `0.433` macro-F1 using offline fallback features.
- Hybrid retrieval with lexical reranking reached `0.560` recall@1 and `0.660` MRR on the project’s 400-claim retrieval benchmark.
- Leave-one-document-out evaluation was weaker, with pooled accuracy around `0.36–0.40`, showing that cross-author generalisation remains a central limitation.
- The HMM is exposed as an advisory feature. The Bayesian network and contextual bandit remain research modules. Graph learning was not built because the available provenance graph is too small and sparse.

These measurements are documented in the existing reports and should be rerun after installing real transformer backends. Model results will change when the fallback hash embedder, rule-based NLI, and lexical reranker are replaced.

## Privacy and security

The diary stores data in a local SQLite database by default and binds its web server to `127.0.0.1`. It supports an optional passcode lock.

If Gemini is configured, diary text and questions are sent to Google for processing. Ollama provides a local alternative. The database is not encrypted by this application.

Before publishing this repository:

1. Remove `.env` and any API keys from the Git history.
2. Rotate any credential that has been included in a working copy, archive, screenshot, or example file.
3. Replace the value in `.env.example` with a clearly fake placeholder such as `your_key_here`.
4. Keep local database files, generated model files, and virtual environments out of version control unless they are intentionally distributed.

The supplied project archive contains a credential-shaped value in `.env.example`; treat it as exposed until it has been removed and rotated.

## Repository layout

```text
.
├── app/                    # Structured MemoryMesh engine
├── diary/                  # Local diary application and web UI
├── ui/                     # Streamlit research/demo interface
├── data/                   # Seed memories, stories, and test cases
├── eval/                   # Benchmark runners
├── ml/                     # Dataset building, training, and explanations
├── research/               # HMM, Bayesian-network, bandit, and graph studies
├── reports/                # Evaluation outputs and research notes
├── models/                 # Saved advisor artifact and model card
├── scripts/                # Demos and reporting utilities
├── tests/                  # Unit, integration, and evaluation tests
├── run.py                  # Diary entry point
├── requirements.txt        # Full dependency set
└── requirements-models.txt # Optional transformer dependencies
```

## Project status

MemoryMesh is a prototype and research project. Its safest production pattern is human-in-the-loop review for uncertain, conflicting, or high-impact claims. The system’s most valuable next step is more varied, human-resolved data from real usage, followed by evaluation with real embedding and NLI models.

## License

No license file was included in the supplied project. Add a license before distributing the repository publicly.
