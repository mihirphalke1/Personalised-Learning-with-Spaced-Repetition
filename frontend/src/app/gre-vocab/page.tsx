'use client';
import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';

const API = 'http://localhost:8000';

interface Stats {
  total_words: number; words_due: number; words_mastered: number;
  words_learning: number; words_forgotten: number; words_new: number;
  total_xp: number; level: number; level_progress: number;
  current_streak: number; longest_streak: number;
  today_reviews: number; daily_goal: number;
  accuracy_7d: number; retention_avg: number;
}

interface DailyProgress {
  date: string; reviews: number; correct: number; forgot: number; xp: number;
}

const LEVEL_NAMES = [
  '', 'Novice', 'Apprentice', 'Scholar', 'Adept', 'Expert',
  'Sage', 'Master', 'Grandmaster', 'Virtuoso', 'Polyglot', 'Legendary',
];

export default function GREVocabDashboard() {
  const router = useRouter();
  const [stats, setStats] = useState<Stats | null>(null);
  const [weekly, setWeekly] = useState<DailyProgress[]>([]);

  useEffect(() => {
    fetch(`${API}/api/progress/dashboard`).then(r => r.json()).then(setStats).catch(() => {});
    fetch(`${API}/api/progress/weekly`).then(r => r.json()).then(setWeekly).catch(() => {});
  }, []);

  if (!stats) {
    return (
      <main className="main page-fade">
        <div style={{ padding: 80, textAlign: 'center', color: 'var(--ink-3)' }}>
          <div style={{ fontFamily: 'var(--f-display)', fontSize: 24 }}>Loading...</div>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, marginTop: 8, letterSpacing: '0.1em' }}>
            CONNECTING TO LEARNING ENGINE
          </div>
        </div>
      </main>
    );
  }

  const goalPct = Math.min(100, (stats.today_reviews / Math.max(1, stats.daily_goal)) * 100);

  // Mini retention chart
  const W = 320, H = 100, P = 8;
  const maxR = Math.max(...weekly.map(d => d.reviews), 1);
  const barW = (W - P * 2) / weekly.length - 4;

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">GRE Vocabulary · Adaptive Trainer</div>
          <h1 className="page-title">
            Your <em>vocabulary</em> today.
          </h1>
        </div>
        <div className="page-meta">
          {stats.total_words} WORDS · {stats.words_mastered} MASTERED<br />
          LEVEL {stats.level} · {LEVEL_NAMES[stats.level] || 'Scholar'}<br />
          {stats.total_xp} XP TOTAL
        </div>
      </header>

      <section className="stats">
        <div className="stat">
          <div className="lbl">Due Today</div>
          <div className="num">{stats.words_due}</div>
          <div className="sub risk">{stats.words_forgotten} forgotten</div>
        </div>
        <div className="stat">
          <div className="lbl">Mastered</div>
          <div className="num">{stats.words_mastered}<small>/{stats.total_words}</small></div>
          <div className="sub strong">{stats.retention_avg}% avg retention</div>
        </div>
        <div className="stat">
          <div className="lbl">Streak</div>
          <div className="num">{stats.current_streak}<small>days</small></div>
          <div className="sub">Longest · {stats.longest_streak}</div>
        </div>
        <div className="stat">
          <div className="lbl">Today</div>
          <div className="num">{stats.today_reviews}<small>/{stats.daily_goal}</small></div>
          <div className="sub">{Math.round(goalPct)}% of goal</div>
        </div>
      </section>

      <div className="body-grid">
        <div className="col">
          <h2>Quick <em>start</em></h2>
          <div className="colmeta">Choose your focus</div>

          <div className="rec" style={{ marginBottom: 20 }}>
            <div className="ph">Ready to learn</div>
            <div className="body">
              {stats.words_due > 0
                ? <>{stats.words_due} words are due for review. <em>Keep your memory sharp.</em></>
                : <>No words due! <em>Learn new vocabulary today.</em></>
              }
            </div>
            <div className="actions">
              <button className="primary" onClick={() => router.push('/gre-vocab/study')}>
                Start session · {Math.min(20, stats.words_due + 5)} words
              </button>
              <button className="secondary" onClick={() => router.push('/gre-vocab/decks')}>
                Browse decks
              </button>
            </div>
          </div>

          <div className="gv-deck-grid">
            {[
              { name: 'To Learn', count: stats.words_new, color: 'var(--untouched)' },
              { name: 'Learning', count: stats.words_learning, color: 'var(--ok)' },
              { name: 'Mastered', count: stats.words_mastered, color: 'var(--strong)' },
              { name: 'Forgotten', count: stats.words_forgotten, color: 'var(--weak)' },
            ].map(d => (
              <div key={d.name} className="gv-deck-card" onClick={() => router.push('/gre-vocab/decks')}>
                <div className="gv-deck-dot" style={{ background: d.color }} />
                <div className="gv-deck-name">{d.name}</div>
                <div className="gv-deck-count">{d.count}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="col">
          <h2>This <em>week</em></h2>
          <div className="colmeta">Daily review activity</div>

          <div className="panel">
            <div className="ph">
              <div className="l">Reviews · 7d</div>
              <div className="v">
                {weekly.reduce((a, d) => a + d.reviews, 0)}
                <small>{stats.accuracy_7d}% accurate</small>
              </div>
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} className="trend-svg" preserveAspectRatio="none">
              {weekly.map((d, i) => {
                const x = P + i * ((W - P * 2) / weekly.length) + 2;
                const h = (d.reviews / maxR) * (H - P * 2 - 10);
                return (
                  <g key={d.date}>
                    <rect x={x} y={H - P - h} width={barW} height={h}
                      rx={2} fill="var(--accent)" opacity={0.7} />
                    {d.correct > 0 && (
                      <rect x={x} y={H - P - (d.correct / maxR) * (H - P * 2 - 10)}
                        width={barW} height={(d.correct / maxR) * (H - P * 2 - 10)}
                        rx={2} fill="var(--strong)" opacity={0.5} />
                    )}
                  </g>
                );
              })}
            </svg>
            <div className="trend-axis">
              {weekly.map(d => {
                const day = new Date(d.date + 'T12:00:00').toLocaleDateString('en', { weekday: 'short' });
                return <span key={d.date}>{day}</span>;
              })}
            </div>
          </div>

          <div className="panel">
            <div className="ph">
              <div className="l">Level Progress</div>
              <div className="v">{stats.level}<small>{LEVEL_NAMES[stats.level]}</small></div>
            </div>
            <div className="d-bar" style={{ marginTop: 8 }}>
              <i style={{ width: `${stats.level_progress * 100}%`, background: 'var(--accent)' }} />
            </div>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-3)', marginTop: 8, letterSpacing: '0.08em' }}>
              {stats.total_xp} XP · {Math.round(stats.level_progress * 100)}% TO NEXT LEVEL
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
