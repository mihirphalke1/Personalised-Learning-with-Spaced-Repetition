'use client';
import { useEffect, useState } from 'react';

const API = 'http://localhost:8000';

export default function SettingsPage() {
  const [dailyGoal, setDailyGoal] = useState(20);
  const [saved, setSaved] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);

  useEffect(() => {
    fetch(`${API}/api/settings`)
      .then(r => r.json())
      .then(d => setDailyGoal(d.daily_goal || 20))
      .catch(() => {});
  }, []);

  const save = async () => {
    await fetch(`${API}/api/settings`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ daily_goal: dailyGoal }),
    });
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const resetProgress = async () => {
    await fetch(`${API}/api/settings/reset`, { method: 'POST' });
    setConfirmReset(false);
    window.location.reload();
  };

  const exportData = async () => {
    const res = await fetch(`${API}/api/settings/export`);
    const data = await res.json();
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'gre-vocab-export.json';
    a.click(); URL.revokeObjectURL(url);
  };

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">Tools · Settings</div>
          <h1 className="page-title"><em>Settings</em></h1>
        </div>
      </header>

      <div style={{ maxWidth: 640 }}>
        {/* Daily Goal */}
        <div className="panel" style={{ marginBottom: 20 }}>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 16 }}>
            Daily Goal
          </div>
          <div style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
            {[10, 20, 30, 50].map(n => (
              <button key={n}
                onClick={() => setDailyGoal(n)}
                style={{
                  all: 'unset', cursor: 'pointer', flex: 1, textAlign: 'center',
                  padding: '14px 8px', border: `1px solid ${dailyGoal === n ? 'var(--accent)' : 'var(--rule)'}`,
                  borderRadius: 6, fontFamily: 'var(--f-display)', fontSize: 22,
                  background: dailyGoal === n ? 'var(--accent-bg)' : 'transparent',
                  color: dailyGoal === n ? 'var(--accent-2)' : 'var(--ink-2)',
                  transition: 'all 120ms',
                }}>
                {n}
                <div style={{ fontFamily: 'var(--f-mono)', fontSize: 9, letterSpacing: '0.1em', color: 'var(--ink-3)', marginTop: 4 }}>WORDS</div>
              </button>
            ))}
          </div>
          <button className="q-submit" onClick={save} style={{ width: '100%', textAlign: 'center' }}>
            {saved ? '✓ Saved' : 'Save Goal'}
          </button>
        </div>

        {/* Reminders */}
        <div className="panel" style={{ marginBottom: 20 }}>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 12 }}>
            Reminders
          </div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 14, color: 'var(--ink-2)' }}>Daily study reminder</span>
            <span style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-4)', letterSpacing: '0.1em' }}>COMING SOON</span>
          </div>
        </div>

        {/* Export */}
        <div className="panel" style={{ marginBottom: 20 }}>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 12 }}>
            Data
          </div>
          <button onClick={exportData} style={{
            all: 'unset', cursor: 'pointer', width: '100%', textAlign: 'center',
            padding: '12px', border: '1px solid var(--rule)', borderRadius: 6,
            fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.12em',
            textTransform: 'uppercase', color: 'var(--ink-2)', transition: 'all 120ms',
          }}>
            Export All Data (JSON)
          </button>
        </div>

        {/* Reset */}
        <div className="panel" style={{ borderColor: 'var(--weak)' }}>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--weak)', marginBottom: 12 }}>
            Danger Zone
          </div>
          {!confirmReset ? (
            <button onClick={() => setConfirmReset(true)} style={{
              all: 'unset', cursor: 'pointer', width: '100%', textAlign: 'center',
              padding: '12px', border: '1px solid var(--weak)', borderRadius: 6,
              fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.12em',
              textTransform: 'uppercase', color: 'var(--weak)', transition: 'all 120ms',
            }}>
              Reset All Progress
            </button>
          ) : (
            <div>
              <div style={{ fontSize: 13, color: 'var(--ink-2)', marginBottom: 12 }}>
                This will erase all review history, XP, and streaks. Words will be preserved. This cannot be undone.
              </div>
              <div style={{ display: 'flex', gap: 10 }}>
                <button onClick={resetProgress} style={{
                  all: 'unset', cursor: 'pointer', flex: 1, textAlign: 'center',
                  padding: '12px', background: 'var(--weak)', color: 'var(--accent-ink)',
                  borderRadius: 6, fontFamily: 'var(--f-mono)', fontSize: 11,
                  letterSpacing: '0.12em', textTransform: 'uppercase',
                }}>
                  Yes, Reset
                </button>
                <button onClick={() => setConfirmReset(false)} style={{
                  all: 'unset', cursor: 'pointer', flex: 1, textAlign: 'center',
                  padding: '12px', border: '1px solid var(--rule)', borderRadius: 6,
                  fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.12em',
                  textTransform: 'uppercase', color: 'var(--ink-2)',
                }}>
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
