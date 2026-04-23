'use client';
import { useState, useEffect, useRef, useMemo } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { CONCEPTS, QUESTIONS, type Question } from '@/data/concepts';
import { conceptById } from '@/lib/graph';

function escapeRe(s: string) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }

function highlightMatches(text: string, matched: string[]) {
  if (!text || matched.length === 0) return <>{text}</>;
  const re = new RegExp(`(${matched.map(escapeRe).join('|')})`, 'gi');
  const parts = text.split(re);
  return (
    <>
      {parts.map((p, i) =>
        matched.some(m => m.toLowerCase() === p.toLowerCase())
          ? <mark key={i}>{p}</mark>
          : <span key={i}>{p}</span>
      )}
    </>
  );
}

function highlightAnswer(text: string, keywords: string[], matched: string[]) {
  if (!keywords.length) return <>{text}</>;
  const re = new RegExp(`(${keywords.map(escapeRe).join('|')})`, 'gi');
  const parts = text.split(re);
  return (
    <>
      {parts.map((p, i) => {
        const hit = matched.some(m => m.toLowerCase() === p.toLowerCase());
        const inKw = keywords.some(k => k.toLowerCase() === p.toLowerCase());
        if (inKw) return hit ? <mark key={i}>{p}</mark> : <span key={i} className="miss-mark">{p}</span>;
        return <span key={i}>{p}</span>;
      })}
    </>
  );
}

function explainFor(_id: string, _q: Question, grade: string) {
  if (grade === 'good') return 'You hit the core mechanism. The system will push this concept\'s next review further out.';
  if (grade === 'partial') return 'Close — you have the shape but missed some load-bearing terms. Worth one more pass this week.';
  return 'Worth slowing down on this one. The system will surface it again tomorrow with a different angle.';
}

const TIMER_SECONDS = 30;

export default function QnAPage() {
  const { conceptId } = useParams<{ conceptId: string }>();
  const router = useRouter();
  const c = conceptById(conceptId) ?? conceptById('rnn')!;
  const questions = useMemo(() => QUESTIONS[c.id] || QUESTIONS['rnn'], [c.id]);

  const [qi, setQi] = useState(0);
  const [answer, setAnswer] = useState('');
  const [revealed, setRevealed] = useState(false);
  const [confidence, setConfidence] = useState<string | null>(null);
  const [completed, setCompleted] = useState<{ qi: number; level: string }[]>([]);
  const [timeLeft, setTimeLeft] = useState(TIMER_SECONDS);
  const [done, setDone] = useState(false);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const timerRef = useRef<NodeJS.Timeout | null>(null);

  const q = questions[qi];

  useEffect(() => {
    setAnswer(''); setRevealed(false); setConfidence(null); setTimeLeft(TIMER_SECONDS);
    setTimeout(() => inputRef.current?.focus(), 50);
  }, [qi, c.id]);

  useEffect(() => {
    if (revealed) { if (timerRef.current) clearInterval(timerRef.current); return; }
    timerRef.current = setInterval(() => {
      setTimeLeft(t => {
        if (t <= 1) { submit(); return 0; }
        return t - 1;
      });
    }, 1000);
    return () => { if (timerRef.current) clearInterval(timerRef.current); };
  }, [revealed, qi]);

  const submit = () => { if (!revealed) setRevealed(true); };

  const handleConfidence = (level: string) => {
    setConfidence(level);
    setCompleted(prev => [...prev, { qi, level }]);
    setTimeout(() => {
      if (qi + 1 < questions.length) { setQi(qi + 1); }
      else { setDone(true); }
    }, 600);
  };

  const matched = useMemo(() => {
    const lower = answer.toLowerCase();
    return q.keywords.filter(k => lower.includes(k.toLowerCase()));
  }, [answer, q]);
  const score = revealed ? matched.length / q.keywords.length : 0;
  const grade = score >= 0.6 ? 'good' : score >= 0.3 ? 'partial' : 'miss';
  const gradeLabel = { good: 'Strong recall', partial: 'Partial', miss: 'Needs review' }[grade];

  if (done) {
    const easy = completed.filter(x => x.level === 'easy').length;
    const hard = completed.filter(x => x.level === 'hard').length;
    return (
      <div className="qna-shell page-fade" >
        <div className="qna-head">
          <div className="left">
            <button className="back" onClick={() => router.push('/app/dash')}>←</button>
            <div className="crumbs">Session complete · <span className="cur">{c.name}</span></div>
          </div>
        </div>
        <div className="qna-stage" style={{ marginTop: 60 }}>
          <div className="eyebrow" style={{ marginBottom: 12 }}>MODULE COMPLETE</div>
          <h1 style={{ fontFamily: 'var(--f-display)', fontSize: 48, fontWeight: 400, letterSpacing: '-0.02em', margin: '0 0 32px' }}>
            Session summary
          </h1>
          <div className="stats" style={{ marginBottom: 32 }}>
            <div className="stat"><div className="lbl">Questions</div><div className="num">{questions.length}</div></div>
            <div className="stat"><div className="lbl">Easy</div><div className="num" style={{ color: 'var(--strong)' }}>{easy}</div></div>
            <div className="stat"><div className="lbl">Hard</div><div className="num" style={{ color: 'var(--weak)' }}>{hard}</div></div>
            <div className="stat"><div className="lbl">Concept</div><div className="num" style={{ fontSize: 18 }}>{c.name}</div></div>
          </div>
          <button style={{ all: 'unset', cursor: 'pointer', background: 'var(--accent)', color: 'var(--accent-ink)', fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.14em', textTransform: 'uppercase', padding: '14px 24px', borderRadius: 6 }}
            onClick={() => router.push('/app/dash')}>
            Back to dashboard →
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="qna-shell page-fade" >
      <div className="qna-head">
        <div className="left">
          <button className="back" onClick={() => router.push('/app/dash')}>←</button>
          <div className="crumbs">
            Session · <span className="cur">{c.name}</span>
          </div>
        </div>
        <div className="qna-progress">
          {questions.map((_, i) => (
            <span key={i} className={`seg ${i < qi ? 'done' : i === qi ? 'cur' : ''}`} />
          ))}
          <span className="label">{qi + 1} / {questions.length}</span>
        </div>
      </div>

      <div className="qna-stage">
        <div className="q-timer">
          <div className="q-timer-bar" style={{
            width: `${(timeLeft / TIMER_SECONDS) * 100}%`,
            background: timeLeft < 10 ? 'var(--weak)' : 'var(--accent)',
            transitionDuration: '1s',
          }} />
        </div>

        <div className="q-eyebrow">
          <span className="pill">{q.type}</span>
          From your notes
        </div>
        <div className="q-prompt">{q.prompt}</div>
        <div className="q-source">{q.source}</div>

        <div className="q-input-wrap">
          <textarea ref={inputRef} className="q-input"
            placeholder={revealed ? '' : 'Answer in your own words…'}
            value={answer}
            onChange={e => setAnswer(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && !revealed) submit(); }}
            disabled={revealed}
          />
          <div className="q-foot">
            <div className="q-hint">
              {!revealed
                ? <><kbd>⌘</kbd><kbd>↵</kbd> to submit · {timeLeft}s remaining</>
                : <>Rate how this felt — it shapes your forgetting curve</>
              }
            </div>
            {!revealed && (
              <button className="q-submit" onClick={submit} disabled={!answer.trim()}>
                Submit answer
              </button>
            )}
          </div>
        </div>

        {revealed && (
          <div className="q-reveal">
            <div className="grade">
              <span>Match</span>
              <span className={`v ${grade}`}>{gradeLabel}</span>
              <span style={{ marginLeft: 'auto' }}>
                {matched.length} / {q.keywords.length} key ideas surfaced
              </span>
            </div>
            <div className="q-compare">
              <div className="col">
                <h4>Your answer</h4>
                <div className="txt">{highlightMatches(answer, matched)}</div>
              </div>
              <div className="col">
                <h4>Reference</h4>
                <div className="txt">{highlightAnswer(q.answer, q.keywords, matched)}</div>
              </div>
            </div>
            <div className="q-explain">{explainFor(c.id, q, grade)}</div>
            <div className="q-confidence">
              <div className="lbl">How did that feel?</div>
              <div className="opts">
                {[
                  { k: 'easy',   v: 'Easy',   h: 'I had it cold' },
                  { k: 'medium', v: 'Medium', h: 'Some hesitation' },
                  { k: 'hard',   v: 'Hard',   h: 'Needed prompting' },
                ].map(opt => (
                  <button key={opt.k} onClick={() => handleConfidence(opt.k)}
                    style={confidence === opt.k ? { borderColor: 'var(--accent)', background: 'var(--accent-bg)' } : undefined}>
                    <span className="v">{opt.v}</span>
                    <span className="h">{opt.h}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
