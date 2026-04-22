"""
Word data API routes.
"""

import json
from fastapi import APIRouter, Query

from backend.database import get_db
from backend.models import WordOut, WordWithState, WordStateOut, DeckSummary, DeckListOut
from backend.engine.memory import forgetting_probability, days_since, classify_deck
from backend.engine.graph import get_neighbors

router = APIRouter(prefix="/api/words", tags=["words"])


@router.get("", response_model=list[WordWithState])
def list_words(
    cluster: str | None = None,
    deck: str | None = None,
    search: str | None = None,
    limit: int = Query(default=200, le=500),
):
    """List all words with optional filters."""
    user_id = "default"
    with get_db() as conn:
        query = "SELECT w.*, ws.stability, ws.difficulty as ws_diff, ws.efactor, ws.interval_days, ws.repetitions, ws.lapses, ws.last_reviewed, ws.next_review FROM words w LEFT JOIN word_states ws ON ws.word_id = w.id AND ws.user_id = ?"
        params: list = [user_id]
        conditions = []

        if cluster:
            conditions.append("w.cluster = ?")
            params.append(cluster)
        if search:
            conditions.append("w.word LIKE ?")
            params.append(f"%{search}%")

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY w.cluster, w.word LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, params).fetchall()

    results = []
    for r in rows:
        r = dict(r)
        s = {
            "stability": r.get("stability") or 0,
            "difficulty": r.get("ws_diff") or r.get("difficulty", 0.5),
            "efactor": r.get("efactor") or 2.5,
            "interval_days": r.get("interval_days") or 0,
            "repetitions": r.get("repetitions") or 0,
            "lapses": r.get("lapses") or 0,
            "last_reviewed": r.get("last_reviewed"),
            "next_review": r.get("next_review"),
        }
        elapsed = days_since(s["last_reviewed"])
        fp = forgetting_probability(s["stability"], elapsed) if s["stability"] > 0 else 1.0
        d = classify_deck(s)

        if deck and d != deck:
            continue

        defs = []
        try:
            defs = json.loads(r.get("definitions", "[]"))
        except (json.JSONDecodeError, TypeError):
            if r.get("definitions"):
                defs = [r["definitions"]]

        results.append(WordWithState(
            word=WordOut(
                id=r["id"], word=r["word"], phonetic=r.get("phonetic"),
                part_of_speech=r.get("part_of_speech"), definitions=defs,
                example_sentence=r.get("example_sentence"), cluster=r.get("cluster"),
                difficulty=r.get("difficulty", 0.5), frequency=r.get("frequency", 3),
            ),
            state=WordStateOut(
                word_id=r["id"], stability=s["stability"], difficulty=s["difficulty"],
                efactor=s["efactor"], interval_days=s["interval_days"],
                repetitions=s["repetitions"], lapses=s["lapses"],
                last_reviewed=s["last_reviewed"], next_review=s["next_review"],
                forgetting_probability=round(fp, 3), deck=d,
            ),
        ))

    return results


@router.get("/decks", response_model=DeckListOut)
def get_decks():
    """Get deck summaries."""
    words = list_words(limit=500)
    buckets: dict[str, list[WordWithState]] = {
        "to_learn": [], "learning": [], "mastered": [], "forgotten": [],
    }
    for w in words:
        buckets.setdefault(w.state.deck, []).append(w)

    display = {"to_learn": "To Learn", "learning": "Learning", "mastered": "Mastered", "forgotten": "Forgotten"}
    decks = []
    for name in ["to_learn", "learning", "mastered", "forgotten"]:
        ws = buckets.get(name, [])
        avg_ret = 0.0
        if ws:
            avg_ret = sum(1 - w.state.forgetting_probability for w in ws) / len(ws)
        decks.append(DeckSummary(
            name=name, display_name=display[name],
            count=len(ws), avg_retention=round(avg_ret * 100, 1),
            words=ws,
        ))
    return DeckListOut(decks=decks)


@router.get("/{word_id}", response_model=WordWithState)
def get_word(word_id: str):
    """Get single word with full details + graph neighbors."""
    user_id = "default"
    with get_db() as conn:
        w = conn.execute("SELECT * FROM words WHERE id = ?", (word_id,)).fetchone()
        if not w:
            from fastapi import HTTPException
            raise HTTPException(404, "Word not found")
        w = dict(w)

        s = conn.execute(
            "SELECT * FROM word_states WHERE user_id = ? AND word_id = ?",
            (user_id, word_id)
        ).fetchone()
        s = dict(s) if s else {}

    elapsed = days_since(s.get("last_reviewed"))
    stab = s.get("stability", 0)
    fp = forgetting_probability(stab, elapsed) if stab > 0 else 1.0

    neighbors = get_neighbors(word_id)
    synonyms = [n["neighbor_id"] for n in neighbors if n["relation"] != "antonym"]
    antonyms = [n["neighbor_id"] for n in neighbors if n["relation"] == "antonym"]

    defs = []
    try:
        defs = json.loads(w.get("definitions", "[]"))
    except (json.JSONDecodeError, TypeError):
        if w.get("definitions"):
            defs = [w["definitions"]]

    return WordWithState(
        word=WordOut(
            id=w["id"], word=w["word"], phonetic=w.get("phonetic"),
            part_of_speech=w.get("part_of_speech"), definitions=defs,
            example_sentence=w.get("example_sentence"), cluster=w.get("cluster"),
            difficulty=w.get("difficulty", 0.5), frequency=w.get("frequency", 3),
        ),
        state=WordStateOut(
            word_id=word_id, stability=stab, difficulty=s.get("difficulty", 0.5),
            efactor=s.get("efactor", 2.5), interval_days=s.get("interval_days", 0),
            repetitions=s.get("repetitions", 0), lapses=s.get("lapses", 0),
            last_reviewed=s.get("last_reviewed"), next_review=s.get("next_review"),
            forgetting_probability=round(fp, 3), deck=classify_deck(s),
        ),
        synonyms=synonyms, antonyms=antonyms,
    )
