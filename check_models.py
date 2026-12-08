"""Shows exactly why Sentence-BERT / DeBERTa do or do not load:  python check_models.py"""
from app import config
from app.embed import SBertEmbedder
from app.nli import DebertaNLI

for label, cls, name in (("Sentence-BERT", SBertEmbedder, config.EMBED_MODEL), ("DeBERTa NLI", DebertaNLI, config.NLI_MODEL)):
    try:
        cls(name)
        print(f"OK      {label}: {name}")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED  {label}: {type(e).__name__}: {e}")
