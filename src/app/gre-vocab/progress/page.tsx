'use client';
import { useEffect, useState } from 'react';

const API = 'http://localhost:8000';

interface DailyProgress { date: string; reviews: number; correct: number; forgot: number; skipped: number; xp: number; }
interface ClusterMastery { cluster: string; avg_retention: number; word_count: number; mastered_count: number; }
interface Stats {
  total_words: number; words_mastered: number; total_xp: number;
  level: number; level_progress: number; current_streak: number;
  longest_streak: number; accuracy_7d: number; retention_avg: number;
}

const LEVEL_NAMES = ['', 'Novice', 'Apprentice', 'Scholar', 'Adept', 'Expert', 'Sage', 'Master', 'Grandmaster', 'Virtuoso', 'Polyglot', 'Legendary'];

export default function ProgressPage() {
  const [weekly, setWeekly] = useState<DailyProgress[]>([]);
  const [clusters, setClusters] = useState<ClusterMastery[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);

  useEffect(() => {
    fetch(`${API}/api/progress/weekly`).then(r => r.json()).then(setWeekly).catch(() => {});
    fetch(`${API}/api/progress/clusters`).then(r => r.json()).then(setClusters).catch(() => {});
    fetch(`${API}/api/progress/dashboard`).then(r => r.json()).then(setStats).catch(() => {});
  }, []);

  const totalReviews = weekly.reduce((a, d) => a + d.reviews, 0);
  const totalCorrect = weekly.reduce((a, d) => a + d.correct, 0);
  const totalXPWeek = weekly.reduce((a, d) => a + d.xp, 0);
  const maxReviews = Math.max(...weekly.map(d => d.reviews), 1);

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">Analytics · Progress</div>
          <h1 className="page-title">Your <em>progress</em></h1>
        </div>
        <div className="page-meta">
          {stats?.retention_avg || 0}% AVG RETENTION<br />
          {stats?.accuracy_7d || 0}% ACCURACY 7D
        </div>
      </header>

      <section className="stats" style={{ marginBottom: 36 }}>
        <div className="stat">
          <div className="lbl">Reviews (7d)</div>
          <div className="num">{totalReviews}</div>
          <div className="sub">{totalCorrect} correct</div>
        </div>
        <div className="stat">
          <div className="lbl">Mastered</div>
          <div className="num">{stats?.words_mastered || 0}<small>/{stats?.total_words || 0}</small></div>
        </div>
        <div className="stat">
          <div className="lbl">Streak</div>
          <div className="num">{stats?.current_streak || 0}<small>days</small></div>
          <div className="sub">Best: {stats?.longest_streak || 0}</div>
        </div>
        <div className="stat">
          <div className="lbl">XP (7d)</div>
          <div className="num">{totalXPWeek}</div>
          <div className="sub">Level {stats?.level || 1} · {LEVEL_NAMES[stats?.level || 1]}</div>
        </div>
      </section>

      <div className="body-grid">
        <div className="col">
          <h2>Weekly <em>reviews</em></h2>
          <div className="colmeta">Daily breakdown</div>
          <div className="panel">
            <svg viewBox="0 0 400 160" style={{ width: '100%', height: 160, display: 'block' }} preserveAspectRatio="none">
              {weekly.map((d, i) => {
                const x = 8 + i * (384 / weekly.length) + 4;
                const w = 384 / weekly.length - 8;
                const h = (d.reviews / maxReviews) * 130;
                const ch = (d.correct / maxReviews) * 130;
                return (
                  <g key={d.date}>
                    <rect x={x} y={150 - h} width={w} height={h} rx={3} fill="var(--rule)" />
                    <rect x={x} y={150 - ch} width={w} height={ch} rx={3} fill="var(--strong)" opacity={0.7} />
                    {d.forgot > 0 && (
                      <rect x={x} y={150 - (d.forgot / maxReviews) * 130} width={w} height={(d.forgot / maxReviews) * 130} rx={3} fill="var(--weak)" opacity={0.5} />
                    )}
                  </g>
                );
              })}
            </svg>
            <div className="trend-axis">
              {weekly.map(d => (
                <span key={d.date}>{new Date(d.date + 'T12:00:00').toLocaleDateString('en', { weekday: 'short' })}</span>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 16, marginTop: 12, fontFamily: 'var(--f-mono)', fontSize: 10, letterSpacing: '0.08em', color: 'var(--ink-3)' }}>
              <span>● CORRECT</span>
              <span style={{ color: 'var(--weak)' }}>● FORGOT</span>
              <span style={{ color: 'var(--ink-4)' }}>● TOTAL</span>
            </div>
          </div>

          <h2 style={{ marginTop: 36 }}>Accuracy <em>trend</em></h2>
          <div className="colmeta">7-day accuracy %</div>
          <div className="panel">
            <svg viewBox="0 0 400 120" style={{ width: '100%', height: 120, display: 'block' }} preserveAspectRatio="none">
              {(() => {
                const pts = weekly.map((d, i) => {
                  const x = 12 + i * (376 / Math.max(weekly.length - 1, 1));
                  const total = d.correct + d.forgot;
                  const pct = total > 0 ? (d.correct / total) * 100 : 0;
                  const y = 110 - (pct / 100) * 95;
                  return { x, y, pct };
                });
                const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${p.y}`).join(' ');
                return (
                  <>
                    <line x1={12} x2={388} y1={110 - 75 * 0.95} y2={110 - 75 * 0.95} stroke="var(--ink-4)" strokeDasharray="2 4" strokeWidth="1" />
                    <path d={path} fill="none" stroke="var(--accent)" strokeWidth="1.5" strokeLinecap="round" />
                    {pts.map((p, i) => (
                      <circle key={i} cx={p.x} cy={p.y} r={3} fill="var(--bg)" stroke="var(--accent)" strokeWidth="1.5" />
                    ))}
                  </>
                );
              })()}
            </svg>
          </div>
        </div>

        <div className="col">
          <h2>Cluster <em>mastery</em></h2>
          <div className="colmeta">{clusters.length} synonym clusters</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {clusters.map(c => (
              <div key={c.cluster} className="panel" style={{ padding: '14px 18px', marginBottom: 0 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 8 }}>
                  <div style={{ fontFamily: 'var(--f-display)', fontSize: 15, lineHeight: 1.2 }}>{c.cluster}</div>
                  <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-3)', letterSpacing: '0.06em' }}>
                    {c.mastered_count}/{c.word_count}
                  </div>
                </div>
                <div className="d-bar">
                  <i style={{
                    width: `${c.avg_retention}%`,
                    background: c.avg_retention >= 75 ? 'var(--strong)' : c.avg_retention >= 50 ? 'var(--ok)' : c.avg_retention >= 30 ? 'var(--risk)' : 'var(--weak)',
                  }} />
                </div>
                <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10, color: 'var(--ink-3)', marginTop: 4, letterSpacing: '0.08em' }}>
                  {c.avg_retention}% RETENTION
                </div>
              </div>
            ))}
            {clusters.length === 0 && (
              <div style={{ padding: 40, textAlign: 'center', color: 'var(--ink-3)', fontFamily: 'var(--f-mono)', fontSize: 11 }}>
                START LEARNING TO SEE CLUSTER DATA
              </div>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}
