'use client';
import { useEffect, useState, useCallback, useRef } from 'react';
import { useRouter } from 'next/navigation';

const API = 'http://localhost:8000';

interface Word {
  id: string; word: string; phonetic?: string; part_of_speech?: string;
  definitions: string[]; example_sentence?: string; cluster?: string;
  difficulty: number; frequency: number;
}
interface WordState {
  word_id: string; stability: number; difficulty: number; efactor: number;
  interval_days: number; repetitions: number; lapses: number;
  forgetting_probability: number; deck: string;
  last_reviewed?: string; next_review?: string;
}
interface CardItem { word: Word; state: WordState; synonyms: string[]; antonyms: string[]; }
interface SessionData { session_id: string; words: CardItem[]; total_count: number; new_count: number; review_count: number; }
interface SessionResult {
  session_id: string; words_reviewed: number; words_correct: number;
  words_forgot: number; words_skipped: number; accuracy: number;
  xp_earned: number; streak: number; level: number; total_xp: number;
}

function SpeakerIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
      <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
    </svg>
  );
}

export default function StudyPage() {
  const router = useRouter();
  const [session, setSession] = useState<SessionData | null>(null);
  const [idx, setIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [result, setResult] = useState<SessionResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [responding, setResponding] = useState(false);
  const startTime = useRef(Date.now());
  const sessionXP = useRef(0);

  // Load session
  useEffect(() => {
    fetch(`${API}/api/study/session?size=20&max_new=5`)
      .then(r => r.json())
      .then(d => { setSession(d); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  // Track response time per card
  useEffect(() => { startTime.current = Date.now(); }, [idx]);

  const speak = useCallback((text: string) => {
    if ('speechSynthesis' in window) {
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 0.85; u.pitch = 1;
      speechSynthesis.speak(u);
    }
  }, []);

  const respond = useCallback(async (response: 'know' | 'forgot' | 'skip') => {
    if (!session || responding) return;
    setResponding(true);
    const card = session.words[idx];
    const elapsed = Date.now() - startTime.current;

    try {
      const res = await fetch(`${API}/api/study/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          word_id: card.word.id,
          response,
          response_time_ms: elapsed,
          session_id: session.session_id,
        }),
      });
      const data = await res.json();
      sessionXP.current += data.xp_earned || 0;
    } catch {}

    // Move to next card or end session
    if (idx + 1 < session.words.length) {
      setIdx(idx + 1);
      setFlipped(false);
    } else {
      // End session
      try {
        const res = await fetch(`${API}/api/study/session/${session.session_id}/end`, { method: 'POST' });
        const summary = await res.json();
        setResult(summary);
      } catch {
        setResult({
          session_id: session.session_id, words_reviewed: idx + 1,
          words_correct: 0, words_forgot: 0, words_skipped: 0,
          accuracy: 0, xp_earned: sessionXP.current, streak: 0, level: 1, total_xp: 0,
        });
      }
    }
    setResponding(false);
  }, [session, idx, responding]);

  // Keyboard shortcuts
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (result) return;
      if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); if (!flipped) setFlipped(true); }
      if (flipped) {
        if (e.key === 'k' || e.key === 'K') respond('know');
        if (e.key === 'f' || e.key === 'F') respond('forgot');
        if (e.key === 's' || e.key === 'S') respond('skip');
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [flipped, respond, result]);

  // Loading state
  if (loading) {
    return (
      <main className="main page-fade">
        <div style={{ padding: 120, textAlign: 'center', color: 'var(--ink-3)' }}>
          <div style={{ fontFamily: 'var(--f-display)', fontSize: 28 }}>Preparing your session...</div>
        </div>
      </main>
    );
  }

  // No words available
  if (!session || session.words.length === 0) {
    return (
      <main className="main page-fade">
        <div style={{ padding: 120, textAlign: 'center' }}>
          <div style={{ fontFamily: 'var(--f-display)', fontSize: 28, marginBottom: 12 }}>All caught up!</div>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-3)', letterSpacing: '0.1em', marginBottom: 32 }}>
            NO WORDS DUE · CHECK BACK LATER
          </div>
          <button className="q-submit" onClick={() => router.push('/gre-vocab')}>Back to Dashboard</button>
        </div>
      </main>
    );
  }

  // Session complete — show summary
  if (result) {
    return (
      <div className="qna-shell page-fade">
        <div className="qna-stage" style={{ textAlign: 'center', maxWidth: 560 }}>
          <div className="q-eyebrow"><span className="pill">Complete</span>Session finished</div>
          <h1 style={{ fontFamily: 'var(--f-display)', fontSize: 42, fontWeight: 400, marginBottom: 40 }}>
            Well done.
          </h1>
          <div className="stats" style={{ gridTemplateColumns: 'repeat(3, 1fr)', marginBottom: 40 }}>
            <div className="stat">
              <div className="lbl">Reviewed</div>
              <div className="num">{result.words_reviewed}</div>
            </div>
            <div className="stat">
              <div className="lbl">Accuracy</div>
              <div className="num">{result.accuracy}<small>%</small></div>
            </div>
            <div className="stat">
              <div className="lbl">XP Earned</div>
              <div className="num">+{result.xp_earned}</div>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 12, justifyContent: 'center' }}>
            <button className="q-submit" onClick={() => { setResult(null); setIdx(0); setFlipped(false); setSession(null); setLoading(true); fetch(`${API}/api/study/session?size=20`).then(r => r.json()).then(d => { setSession(d); setLoading(false); }); }}>
              Another session
            </button>
            <button className="q-submit" style={{ background: 'var(--panel)', color: 'var(--ink)', border: '1px solid var(--rule)' }} onClick={() => router.push('/gre-vocab')}>
              Dashboard
            </button>
          </div>
        </div>
      </div>
    );
  }

  const card = session.words[idx];
  const progress = ((idx + 1) / session.words.length) * 100;

  return (
    <div className="qna-shell page-fade">
      {/* Header */}
      <div className="qna-head">
        <div className="left">
          <button className="back" onClick={() => router.push('/gre-vocab')}>←</button>
          <div className="crumbs">GRE VOCAB · <span className="cur">STUDY</span></div>
        </div>
        <div className="qna-progress">
          {session.words.map((_, i) => (
            <div key={i} className={`seg ${i < idx ? 'done' : i === idx ? 'cur' : ''}`} />
          ))}
          <div className="label">{idx + 1}/{session.words.length}</div>
        </div>
      </div>

      {/* Progress bar */}
      <div style={{ maxWidth: 780, margin: '24px auto 0', padding: '0 40px', width: '100%' }}>
        <div className="q-timer">
          <div className="q-timer-bar" style={{ width: `${progress}%`, transition: 'width 300ms ease' }} />
        </div>
      </div>

      {/* Card */}
      <div className="qna-stage">
        <div className="gv-flashcard" onClick={() => !flipped && setFlipped(true)}>
          {!flipped ? (
            /* FRONT */
            <div className="gv-card-face">
              <div className="q-eyebrow">
                <span className="pill">{card.state.deck === 'to_learn' ? 'New' : 'Review'}</span>
                {card.word.cluster}
              </div>
              <div className="gv-word">{card.word.word}</div>
              {card.word.phonetic && (
                <div className="gv-phonetic">{card.word.phonetic}</div>
              )}
              {card.word.part_of_speech && (
                <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-3)', letterSpacing: '0.1em', textTransform: 'uppercase', marginTop: 8 }}>
                  {card.word.part_of_speech}
                </div>
              )}
              <button
                className="gv-speak-btn"
                onClick={(e) => { e.stopPropagation(); speak(card.word.word); }}
                title="Pronounce"
              >
                <SpeakerIcon />
              </button>
              <div className="gv-tap-hint">
                Tap to reveal · <kbd>Space</kbd>
              </div>
            </div>
          ) : (
            /* BACK */
            <div className="gv-card-face gv-card-back-content" style={{ animation: 'revealIn 300ms ease-out' }}>
              <div className="gv-word" style={{ fontSize: 32, marginBottom: 8 }}>{card.word.word}</div>
              {card.word.definitions.map((def, i) => (
                <div key={i} style={{ fontFamily: 'var(--f-display)', fontSize: 20, lineHeight: 1.4, color: 'var(--ink)', marginBottom: 8 }}>
                  {card.word.definitions.length > 1 ? `${i + 1}. ` : ''}{def}
                </div>
              ))}
              {card.word.example_sentence && (
                <div style={{ fontStyle: 'italic', fontSize: 14, color: 'var(--ink-2)', borderLeft: '2px solid var(--accent)', paddingLeft: 16, margin: '16px 0', lineHeight: 1.6 }}>
                  {card.word.example_sentence}
                </div>
              )}
              {card.synonyms.length > 0 && (
                <div style={{ marginTop: 16 }}>
                  <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 8 }}>Synonyms</div>
                  <div className="d-prereq">
                    {card.synonyms.map(s => (
                      <span key={s} className="chip"><span className="dot" style={{ background: 'var(--strong)' }} />{s}</span>
                    ))}
                  </div>
                </div>
              )}
              <div className="d-stats" style={{ marginTop: 20 }}>
                <div className="cell"><div className="l">Stability</div><div className="v">{card.state.stability.toFixed(1)}<small>days</small></div></div>
                <div className="cell"><div className="l">Times Seen</div><div className="v">{card.state.repetitions}</div></div>
              </div>
            </div>
          )}
        </div>

        {/* Actions */}
        {flipped && (
          <div className="gv-actions" style={{ animation: 'revealIn 200ms ease-out' }}>
            <button className="gv-btn-know" onClick={() => respond('know')} disabled={responding}>
              I Know <kbd>K</kbd>
            </button>
            <button className="gv-btn-forgot" onClick={() => respond('forgot')} disabled={responding}>
              I Forgot <kbd>F</kbd>
            </button>
            <button className="gv-btn-skip" onClick={() => respond('skip')} disabled={responding}>
              Skip <kbd>S</kbd>
            </button>
          </div>
        )}

        <div className="q-hint" style={{ textAlign: 'center', marginTop: 24 }}>
          {!flipped
            ? <>Press <kbd>Space</kbd> to reveal</>
            : <><kbd>K</kbd> Know · <kbd>F</kbd> Forgot · <kbd>S</kbd> Skip</>
          }
        </div>
      </div>
    </div>
  );
}
