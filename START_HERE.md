# My Private Diary (MemoryMesh)

## Run (needs Python 3.10+; nothing to install for the basic app)
1. Get a free key: https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env` and paste the key after `GEMINI_API_KEY=`
3. In this folder: `python run.py`
4. Open http://127.0.0.1:8000

## Real Sentence-BERT + DeBERTa (optional, no key needed)
    pip install -r requirements-models.txt
    python check_models.py      # first run downloads the models; shows the error if one fails
    python run.py

## Try these in "Add facts", one per line
    I live in Mysuru.
    I moved to Bengaluru.                      -> REPLACE
    I live in Bengaluru.                       -> LINK_SUPPORT
    I like tea.
    I also like coffee.                        -> COEXIST
    I think my exam is on 20 December.         -> FLAG_FOR_REVIEW
Then add "I live in Delhi." with source "Unknown user" -> REJECT, and Ask: "Where did I live before?"
The AI interprets each sentence, so an occasional action may differ.

## Privacy
Entries stay in `diary.db` on your computer (not encrypted). With Gemini, text being analysed or asked about is sent
to Google, and free-tier content may be used to improve Google's products. Use Ollama to keep everything local.
Never share your `.env` file.

## What changed
The diary is a new app in `diary/` following the same actions as the research prototype. The old code
(`app/`, `ui/`, `ml/`, `research/`, README.md) is kept for your reports; its measured results describe the old
engine, not this diary.
