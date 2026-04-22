'use client';
import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';

const API = 'http://localhost:8000';

interface WordData {
  word: { id: string; word: string; phonetic?: string; part_of_speech?: string; definitions: string[]; cluster?: string; difficulty: number; };
  state: { word_id: string; stability: number; repetitions: number; lapses: number; forgetting_probability: number; deck: string; };
  synonyms: string[];
}
interface Deck { name: string; display_name: string; count: number; avg_retention: number; words: WordData[]; }

const DECK_COLORS: Record<string, string> = {
  to_learn: 'var(--untouched)', learning: 'var(--ok)', mastered: 'var(--strong)', forgotten: 'var(--weak)',
};
const DECK_ICONS: Record<string, string> = {
  to_learn: '○', learning: '◐', mastered: '●', forgotten: '◌',
};

export default function DecksPage() {
  const router = useRouter();
  const [decks, setDecks] = useState<Deck[]>([]);
  const [expanded, setExpanded] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API}/api/words/decks`)
      .then(r => r.json())
      .then(d => setDecks(d.decks || []))
      .catch(() => {});
  }, []);

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">Library · Decks</div>
          <h1 className="page-title">Word <em>decks</em></h1>
        </div>
        <div className="page-meta">
          {decks.reduce((a, d) => a + d.count, 0)} TOTAL WORDS<br />
          4 DECKS
        </div>
      </header>

      <div className="gv-deck-grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 40 }}>
        {decks.map(deck => (
          <div
            key={deck.name}
            className="panel"
            style={{ cursor: 'pointer', borderColor: expanded === deck.name ? DECK_COLORS[deck.name] : undefined, transition: 'border-color 200ms' }}
            onClick={() => setExpanded(expanded === deck.name ? null : deck.name)}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 12 }}>
              <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)' }}>
                {deck.display_name}
              </div>
              <div style={{ fontSize: 20, color: DECK_COLORS[deck.name] }}>{DECK_ICONS[deck.name]}</div>
            </div>
            <div style={{ fontFamily: 'var(--f-display)', fontSize: 36, lineHeight: 1, marginBottom: 8 }}>
              {deck.count}
            </div>
            <div className="d-bar">
              <i style={{ width: `${deck.avg_retention}%`, background: DECK_COLORS[deck.name] }} />
            </div>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10, color: 'var(--ink-3)', marginTop: 6, letterSpacing: '0.08em' }}>
              {deck.avg_retention}% AVG RETENTION
            </div>
          </div>
        ))}
      </div>

      {/* Expanded word list */}
      {expanded && (() => {
        const deck = decks.find(d => d.name === expanded);
        if (!deck) return null;
        return (
          <div style={{ animation: 'revealIn 300ms ease-out' }}>
            <div style={{ borderTop: '1px solid var(--ink)', paddingTop: 20, marginBottom: 24 }}>
              <h2 style={{ fontFamily: 'var(--f-display)', fontSize: 22, fontWeight: 400, margin: '0 0 4px', letterSpacing: '-0.01em' }}>
                {deck.display_name} <em>words</em>
              </h2>
              <div className="colmeta">{deck.count} words · {deck.avg_retention}% retention</div>
            </div>
            <div className="agenda">
              {deck.words.map(w => (
                <div key={w.word.id} className="agenda-row" data-urg={w.state.deck === 'forgotten' ? 'overdue' : w.state.deck === 'mastered' ? 'soon' : 'due'}>
                  <span className="urg" />
                  <div className="aname">
                    {w.word.word}
                    <span className="cluster">{w.word.cluster} · {w.word.part_of_speech}</span>
                  </div>
                  <div className="when">
                    <div className="big">{w.word.definitions[0]?.substring(0, 40) || ''}...</div>
                    <div>Stability: {w.state.stability.toFixed(1)}d</div>
                  </div>
                  <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-3)' }}>
                    {w.state.repetitions}× seen · {w.state.lapses} lapses
                  </div>
                </div>
              ))}
              {deck.words.length === 0 && (
                <div style={{ padding: 40, textAlign: 'center', color: 'var(--ink-3)', fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.1em' }}>
                  NO WORDS IN THIS DECK
                </div>
              )}
            </div>
          </div>
        );
      })()}
    </main>
  );
}
