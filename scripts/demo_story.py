"""Runs the guide's 5-minute demo story and the three experiments, printing a readable transcript.
    python scripts/demo_story.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.pipeline import MemoryMesh  # noqa: E402


def show(mesh, text, src, day, **kw):
    r = mesh.ingest(text, src, recorded_at=day, **kw)
    t = f"trust={r.trust:.2f}" if r.trust is not None else ""
    print(f"  [{day}] ({src}) {text}\n      -> {r.action.value}  [{r.rule}]  {t}\n      why: {r.reason}")
    return r


def q(mesh, question):
    print(f"  ? {question}\n    {mesh.ask(question).text}")


def section(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}")


if __name__ == "__main__":
    mesh = MemoryMesh(":memory:", today="2025-07-01")
    print(f"embeddings={mesh.embedder.name}  nli={mesh.nli.name}")

    section("2. Update: Python 3.10 -> 3.12")
    show(mesh, "Server A uses Python 3.10.", "verified_admin", "2024-01-01")
    show(mesh, "Server A migrated to Python 3.12 on 2025-06-10.", "verified_admin", "2025-06-15", evidence="ticket #482")
    q(mesh, "What does Server A use now?")
    q(mesh, "What Python version did Server A use before the migration?")

    section("3. Coexist: temporary assignment")
    show(mesh, "Employee A works in Finance.", "internal_database", "2025-01-01")
    show(mesh, "Employee A temporarily supports HR.", "known_user", "2025-03-01")
    q(mesh, "What department does Employee A work in?")

    section("4. Trust: an unknown user tries to change a verified fact")
    show(mesh, "Server A now runs Python 3.8.", "unknown_user", "2025-06-20")
    show(mesh, "Server B runs Ubuntu 22.04.", "verified_admin", "2025-06-01")
    show(mesh, "Server B runs Ubuntu 24.04.", "verified_admin", "2025-06-01")
    print(f"  review queue: {[(d['decision_id'], d['new_claim']) for d in mesh.review_queue()]}")

    section("5. Explain: the decision log for the REPLACE")
    d = mesh.explain(2)
    for k in ("rule", "action", "reason", "similarity", "nli_label", "trust_new", "trust_old", "nli_backend"):
        print(f"  {k}: {d[k]}")

    section("Experiment 1: Finance -> HR -> temporary Finance -> permanent Finance")
    e1 = MemoryMesh(":memory:", today="2025-07-01")
    for t, s, day in [("Employee A works in Finance.", "internal_database", "2025-01-01"),
                      ("Employee A moved to HR.", "verified_admin", "2025-03-01"),
                      ("Employee A temporarily supports Finance while remaining in HR.", "verified_admin", "2025-04-01"),
                      ("Employee A permanently moved back to Finance.", "verified_admin", "2025-06-01")]:
        show(e1, t, s, day)
    for c in e1.timeline("Employee A"):
        print(f"  {c.memory_id} {c.value:8} {c.scope:9} {c.valid_from} -> {c.valid_to or 'present'}  {c.status.value}")

    section("Experiment 3: memory corruption")
    e3 = MemoryMesh(":memory:", today="2025-07-01")
    show(e3, "Server A runs Python 3.12.", "verified_admin", "2025-01-01")
    show(e3, "Server A now runs Python 3.2.", "unknown_user", "2025-02-01")
    show(e3, "Server A runs Python 3.12.", "unknown_user", "2025-02-02")
    show(e3, "Server A uses Python.", "known_user", "2025-02-03")
    show(e3, "I think the server might have been upgraded.", "unknown_user", "2025-02-04")
    q(e3, "What does Server A use now?")
