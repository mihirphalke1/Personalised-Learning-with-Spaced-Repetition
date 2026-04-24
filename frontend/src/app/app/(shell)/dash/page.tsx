'use client';
import { useRouter } from 'next/navigation';
import { CONCEPTS, AGENDA, RETENTION_TREND } from '@/data/concepts';
import { masteryColor } from '@/lib/memory';

function RetentionPanel() {
  const data = RETENTION_TREND;
  const W = 320, H = 120, P = 8;
  const min = 60, max = 90;
  const xs = data.map((_, i) => P + (i * (W - P * 2)) / (data.length - 1));
  const ys = data.map(d => H - P - ((d.value - min) / (max - min)) * (H - P * 2));
  const path = data.map((_, i) => (i === 0 ? `M${xs[i]} ${ys[i]}` : `L${xs[i]} ${ys[i]}`)).join(' ');
  const area = `${path} L${xs[xs.length - 1]} ${H} L${xs[0]} ${H} Z`;
  const last = data[data.length - 1];
  const first = data[0];
  const threshY = H - P - ((75 - min) / (max - min)) * (H - P * 2);

  return (
    <div className="panel">
      <div className="ph">
        <div className="l">Retention · 7d</div>
        <div className="v">
          {last.value}%
          <small>+{last.value - first.value}</small>
        </div>
      </div>
      <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        <defs>
          <linearGradient id="trend-grad" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.16" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <line x1={P} x2={W - P} y1={threshY} y2={threshY}
          stroke="var(--ink-4)" strokeDasharray="2 4" strokeWidth="1" />
        <path d={area} fill="url(#trend-grad)" />
        <path d={path} fill="none" stroke="var(--accent)" strokeWidth="1.5"
          strokeLinecap="round" strokeLinejoin="round" />
        {xs.map((x, i) => (
          <circle key={i} cx={x} cy={ys[i]}
            r={i === xs.length - 1 ? 3.5 : 2}
            fill="var(--bg)" stroke="var(--accent)" strokeWidth="1.5" />
        ))}
        <text x={W - P} y={threshY - 6} textAnchor="end"
          fontSize="9" fontFamily="var(--f-mono)" fill="var(--ink-4)" letterSpacing="0.1em">
          THRESHOLD 75%
        </text>
      </svg>
      <div className="trend-axis">
        {data.map(d => <span key={d.day}>{d.day}</span>)}
      </div>
    </div>
  );
}

export default function DashPage() {
  const router = useRouter();
  const total = CONCEPTS.length;
  const strong = CONCEPTS.filter(c => c.mastery != null && c.mastery >= 0.75).length;
  const dueCount = AGENDA.filter(a => a.urgency !== 'soon').length;
  const streak = 11;

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">Today · Sun 20 Apr</div>
          <h1 className="page-title">
            Good morning, Sam.<br />
            <em>Let&apos;s make this stick.</em>
          </h1>
        </div>
        <div className="page-meta">
          MACHINE LEARNING · WEEK 4<br />
          GOAL · MIDTERM 18 MAY<br />
          DAILY TARGET · 35 MIN
        </div>
      </header>

      <section className="stats">
        <div className="stat">
          <div className="lbl">Concepts</div>
          <div className="num">{total}<small>extracted</small></div>
          <div className="sub">Across 5 clusters</div>
        </div>
        <div className="stat">
          <div className="lbl">Strong grasp</div>
          <div className="num">{strong}<small>/{total}</small></div>
          <div className="sub strong">+3 since last week</div>
        </div>
        <div className="stat">
          <div className="lbl">Due today</div>
          <div className="num">{dueCount}</div>
          <div className="sub risk">4 already overdue</div>
        </div>
        <div className="stat">
          <div className="lbl">Streak</div>
          <div className="num">{streak}<small>days</small></div>
          <div className="sub">Longest · 14</div>
        </div>
      </section>

      <div className="body-grid">
        <div className="col">
          <h2>Today&apos;s <em>agenda</em></h2>
          <div className="colmeta">8 items · ranked by urgency</div>
          <div className="agenda">
            {AGENDA.map(a => {
              const c = CONCEPTS.find(x => x.id === a.id)!;
              const overdueText =
                a.urgency === 'overdue' ? `${a.daysOverdue}d overdue` :
                a.urgency === 'due' ? 'Due today' : `In ${-a.daysOverdue}d`;
              const lastText = c.lastReviewed == null
                ? 'Never reviewed'
                : `Last seen ${c.lastReviewed}d ago`;
              return (
                <div key={a.id} className="agenda-row" data-urg={a.urgency}
                  onClick={() => router.push(`/app/qna/${a.id}`)}>
                  <span className="urg" />
                  <div className="aname">
                    {c.name}
                    <span className="cluster">{c.cluster}</span>
                  </div>
                  <div className="when">
                    <div className="big">{overdueText}</div>
                    <div>{lastText}</div>
                  </div>
                  <button className="start"
                    onClick={e => { e.stopPropagation(); router.push(`/app/qna/${a.id}`); }}>
                    Study →
                  </button>
                </div>
              );
            })}
          </div>
        </div>

        <div className="col">
          <h2>Retention <em>this week</em></h2>
          <div className="colmeta">Rolling 7-day average</div>
          <RetentionPanel />
          <div className="rec">
            <div className="ph">Recommended · the one thing</div>
            <div className="body">
              Start with <em>Recurrent Networks</em> — it&apos;s been four days and three downstream concepts depend on it.
            </div>
            <div className="actions">
              <button className="primary" onClick={() => router.push('/app/qna/rnn')}>
                Study now · ~8 min
              </button>
              <button className="secondary" onClick={() => router.push('/app/graph')}>
                See the graph
              </button>
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
