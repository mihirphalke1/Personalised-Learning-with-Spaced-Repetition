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

type ExitDir = 'right' | 'left' | 'down' | null;

const SWIPE_THRESHOLD_X = 100;
const SWIPE_THRESHOLD_Y = 80;

export default function StudyPage() {
  const router = useRouter();
  const [session, setSession] = useState<SessionData | null>(null);
  const [idx, setIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [result, setResult] = useState<SessionResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [responding, setResponding] = useState(false);
  const [exitDir, setExitDir] = useState<ExitDir>(null);
  const [entering, setEntering] = useState(false);

  // Swipe state
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStart = useRef<{ x: number; y: number } | null>(null);
  const cardRef = useRef<HTMLDivElement>(null);

  const startTime = useRef(Date.now());
  const sessionXP = useRef(0);

  // Load session
  useEffect(() => {
    fetch(`${API}/api/study/session?size=20&max_new=5`)
      .then(r => r.json())
      .then(d => { setSession(d); setLoading(false); setEntering(true); setTimeout(() => setEntering(false), 300); })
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

  const advanceCard = useCallback(() => {
    if (!session) return;
    if (idx + 1 < session.words.length) {
      setIdx(prev => prev + 1);
      setFlipped(false);
      setExitDir(null);
      setEntering(true);
      setTimeout(() => setEntering(false), 300);
    } else {
      // End session
      setExitDir(null);
      fetch(`${API}/api/study/session/${session.session_id}/end`, { method: 'POST' })
        .then(r => r.json())
        .then(summary => setResult(summary))
        .catch(() => {
          setResult({
            session_id: session.session_id, words_reviewed: idx + 1,
            words_correct: 0, words_forgot: 0, words_skipped: 0,
            accuracy: 0, xp_earned: sessionXP.current, streak: 0, level: 1, total_xp: 0,
          });
        });
    }
  }, [session, idx]);

  const respond = useCallback(async (response: 'know' | 'forgot' | 'skip') => {
    if (!session || responding) return;
    setResponding(true);
    const card = session.words[idx];
    const elapsed = Date.now() - startTime.current;

    // Set exit direction for animation
    const dir: ExitDir = response === 'know' ? 'right' : response === 'forgot' ? 'left' : 'down';
    setExitDir(dir);

    // Submit review in background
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

    // Wait for exit animation to complete, then advance
    setTimeout(() => {
      advanceCard();
      setResponding(false);
    }, 340);
  }, [session, idx, responding, advanceCard]);

  // ─── Swipe / drag handlers ───
  const handlePointerDown = useCallback((e: React.PointerEvent) => {
    if (responding || exitDir) return;
    dragStart.current = { x: e.clientX, y: e.clientY };
    setIsDragging(true);
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
  }, [responding, exitDir]);

  const handlePointerMove = useCallback((e: React.PointerEvent) => {
    if (!dragStart.current || !isDragging) return;
    const dx = e.clientX - dragStart.current.x;
    const dy = e.clientY - dragStart.current.y;
    setDragOffset({ x: dx, y: dy });
  }, [isDragging]);

  const handlePointerUp = useCallback(() => {
    if (!dragStart.current || !isDragging) return;
    const { x, y } = dragOffset;

    if (x > SWIPE_THRESHOLD_X && Math.abs(x) > Math.abs(y)) {
      setDragOffset({ x: 0, y: 0 }); setIsDragging(false); dragStart.current = null; respond('know');
    } else if (x < -SWIPE_THRESHOLD_X && Math.abs(x) > Math.abs(y)) {
      setDragOffset({ x: 0, y: 0 }); setIsDragging(false); dragStart.current = null; respond('forgot');
    } else if (y > SWIPE_THRESHOLD_Y && Math.abs(y) > Math.abs(x)) {
      setDragOffset({ x: 0, y: 0 }); setIsDragging(false); dragStart.current = null; respond('skip');
    } else {
      setDragOffset({ x: 0, y: 0 }); setIsDragging(false); dragStart.current = null;
    }
  }, [isDragging, dragOffset, respond]);

  // Compute swipe visual state
  const swipeGlow = isDragging
    ? dragOffset.x > 50 ? 'gv-flashcard--know-glow'
    : dragOffset.x < -50 ? 'gv-flashcard--forgot-glow'
    : dragOffset.y > 40 ? 'gv-flashcard--skip-glow'
    : ''
    : '';

  const showKnowIndicator = isDragging && dragOffset.x > 50;
  const showForgotIndicator = isDragging && dragOffset.x < -50;
  const showSkipIndicator = isDragging && dragOffset.y > 40 && Math.abs(dragOffset.y) > Math.abs(dragOffset.x);

  // Keyboard shortcuts
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (result || responding) return;
      if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setFlipped(f => !f); }
      if (e.key === 'k' || e.key === 'K') { e.preventDefault(); respond('know'); }
      if (e.key === 'f' || e.key === 'F') { e.preventDefault(); respond('forgot'); }
      if (e.key === 's' || e.key === 'S') { e.preventDefault(); respond('skip'); }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [respond, result, responding]);

  // Loading state
  if (loading) return (
    <main className="main page-fade">
      <div style={{ padding: 120, textAlign: 'center', color: 'var(--ink-3)' }}>
        <div style={{ fontFamily: 'var(--f-display)', fontSize: 28 }}>Preparing your session...</div>
      </div>
    </main>
  );

  // No words
  if (!session || session.words.length === 0) return (
    <main className="main page-fade">
      <div style={{ padding: 120, textAlign: 'center' }}>
        <div style={{ fontFamily: 'var(--f-display)', fontSize: 28, marginBottom: 12 }}>All caught up!</div>
        <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-3)', letterSpacing: '0.1em', marginBottom: 32 }}>NO WORDS DUE · CHECK BACK LATER</div>
        <button className="q-submit" onClick={() => router.push('/gre-vocab')}>Back to Dashboard</button>
      </div>
    </main>
  );

  if (result) return (
    <div className="qna-shell page-fade">
      <div className="qna-stage" style={{ textAlign: 'center', maxWidth: 560 }}>
        <div className="q-eyebrow"><span className="pill">Complete</span>Session finished</div>
        <h1 style={{ fontFamily: 'var(--f-display)', fontSize: 42, fontWeight: 400, marginBottom: 40 }}>Well done.</h1>
        <div className="stats" style={{ gridTemplateColumns: 'repeat(3, 1fr)', marginBottom: 40 }}>
          <div className="stat"><div className="lbl">Reviewed</div><div className="num">{result.words_reviewed}</div></div>
          <div className="stat"><div className="lbl">Accuracy</div><div className="num">{result.accuracy}<small>%</small></div></div>
          <div className="stat"><div className="lbl">XP Earned</div><div className="num">+{result.xp_earned}</div></div>
        </div>
        <div style={{ display: 'flex', gap: 12, justifyContent: 'center' }}>
          <button className="q-submit" onClick={() => { setResult(null); setIdx(0); setFlipped(false); setSession(null); setLoading(true); fetch(`${API}/api/study/session?size=20`).then(r => r.json()).then(d => { setSession(d); setLoading(false); }); }}>Another session</button>
          <button className="q-submit" style={{ background: 'var(--panel)', color: 'var(--ink)', border: '1px solid var(--rule)' }} onClick={() => router.push('/gre-vocab')}>Dashboard</button>
        </div>
      </div>
    </div>
  );

  const card = session.words[idx];
  const progress = ((idx + 1) / session.words.length) * 100;

  const flashcardClasses = [
    'gv-flashcard',
    flipped ? 'gv-flashcard--flipped' : '',
    exitDir === 'right' ? 'gv-flashcard--exit-right' : '',
    exitDir === 'left' ? 'gv-flashcard--exit-left' : '',
    exitDir === 'down' ? 'gv-flashcard--exit-down' : '',
    entering ? 'gv-flashcard--enter' : '',
    isDragging ? 'gv-flashcard--dragging' : '',
    swipeGlow,
  ].filter(Boolean).join(' ');

  const dragTransform = isDragging
    ? `translate(${dragOffset.x}px, ${Math.max(0, dragOffset.y)}px) rotate(${dragOffset.x * 0.04}deg)`
    : '';

  return (
    <div className="qna-shell page-fade">
      <div className="qna-head">
        <div className="left">
          <button className="back" onClick={() => router.push('/gre-vocab')}>←</button>
          <div className="crumbs">GRE VOCAB · <span className="cur">STUDY</span></div>
        </div>
        <div className="qna-progress">
          {session.words.map((_, i) => <div key={i} className={`seg ${i < idx ? 'done' : i === idx ? 'cur' : ''}`} />)}
          <div className="label">{idx + 1}/{session.words.length}</div>
        </div>
      </div>

      <div style={{ maxWidth: 780, margin: '24px auto 0', padding: '0 40px', width: '100%' }}>
        <div className="q-timer"><div className="q-timer-bar" style={{ width: `${progress}%`, transition: 'width 300ms ease' }} /></div>
      </div>

      <div className="qna-stage">
        <div
          ref={cardRef}
          className={flashcardClasses}
          style={isDragging ? { transform: dragTransform, transition: 'box-shadow 100ms' } : undefined}
          onClick={() => !isDragging && !responding && !exitDir && setFlipped(f => !f)}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        >
          <div className="gv-card-inner">
            <div className={`gv-swipe-indicator gv-swipe-indicator--know ${showKnowIndicator ? 'gv-swipe-indicator--visible' : ''}`}>KNOW</div>
            <div className={`gv-swipe-indicator gv-swipe-indicator--forgot ${showForgotIndicator ? 'gv-swipe-indicator--visible' : ''}`}>FORGOT</div>
            <div className={`gv-swipe-indicator gv-swipe-indicator--skip ${showSkipIndicator ? 'gv-swipe-indicator--visible' : ''}`}>SKIP</div>

            <div className="gv-card-front">
              <div className="q-eyebrow"><span className="pill">{card.state.deck === 'to_learn' ? 'New' : 'Review'}</span>{card.word.cluster}</div>
              <div className="gv-word">{card.word.word}</div>
              {card.word.phonetic && <div className="gv-phonetic">{card.word.phonetic}</div>}
              {card.word.part_of_speech && <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-3)', letterSpacing: '0.1em', textTransform: 'uppercase', marginTop: 8 }}>{card.word.part_of_speech}</div>}
              <button className="gv-speak-btn" onClick={(e) => { e.stopPropagation(); speak(card.word.word); }}><SpeakerIcon /></button>
              <div className="gv-tap-hint">Tap to reveal definition · <kbd>Space</kbd></div>
            </div>

            <div className="gv-card-back">
              <div className="gv-card-back-header">
                <div className="gv-word" style={{ fontSize: 32, margin: 0, lineHeight: 1.2 }}>{card.word.word}</div>
                {card.word.phonetic && <div className="gv-phonetic" style={{ marginTop: 4, fontSize: 16 }}>{card.word.phonetic}</div>}
              </div>
              <div className="gv-card-back-scroll" onPointerDown={e => e.stopPropagation()}>
                {card.word.definitions.map((def, i) => (
                  <div key={i} style={{ fontFamily: 'var(--f-display)', fontSize: 19, lineHeight: 1.5, color: 'var(--ink)', marginBottom: 12 }}>{card.word.definitions.length > 1 ? `${i + 1}. ` : ''}{def}</div>
                ))}
                {card.word.example_sentence && <div style={{ fontStyle: 'italic', fontSize: 15, color: 'var(--ink-2)', borderLeft: '2px solid var(--accent)', paddingLeft: 16, margin: '16px 0', lineHeight: 1.6 }}>{card.word.example_sentence}</div>}
                {card.synonyms.length > 0 && (
                  <div style={{ marginTop: 20 }}>
                    <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 8 }}>Synonyms</div>
                    <div className="d-prereq">{card.synonyms.map(s => <span key={s} className="chip"><span className="dot" style={{ background: 'var(--strong)' }} />{s}</span>)}</div>
                  </div>
                )}
                <div className="d-stats" style={{ marginTop: 24 }}>
                  <div className="cell"><div className="l">Stability</div><div className="v">{card.state.stability.toFixed(1)}<small>days</small></div></div>
                  <div className="cell"><div className="l">Times Seen</div><div className="v">{card.state.repetitions}</div></div>
                </div>
                <div style={{ minHeight: 48, flexShrink: 0 }} />
              </div>
              <div className="gv-scroll-fade" />
            </div>
          </div>
        </div>

        <div className="gv-actions">
          <button className="gv-btn-know" onClick={(e) => { e.stopPropagation(); respond('know'); }} disabled={responding || !!exitDir}>I Know <kbd>K</kbd></button>
          <button className="gv-btn-forgot" onClick={(e) => { e.stopPropagation(); respond('forgot'); }} disabled={responding || !!exitDir}>I Forgot <kbd>F</kbd></button>
          <button className="gv-btn-skip" onClick={(e) => { e.stopPropagation(); respond('skip'); }} disabled={responding || !!exitDir}>Skip <kbd>S</kbd></button>
        </div>

        <div className="q-hint" style={{ textAlign: 'center', marginTop: 24 }}><kbd>Space</kbd> Flip · <kbd>K</kbd> Know · <kbd>F</kbd> Forgot · <kbd>S</kbd> Skip · Swipe to respond</div>
      </div>
    </div>
  );
}
