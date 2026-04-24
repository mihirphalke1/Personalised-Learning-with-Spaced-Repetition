'use client';
import { useEffect, useRef } from 'react';
import Link from 'next/link';

const HERO_NODES = [
  { id: 'center', x: 280, y: 280, r: 7, label: null, main: true },
  { id: 'lin',    x: 140, y: 180, r: 5, label: 'linear alg' },
  { id: 'prob',   x: 420, y: 180, r: 5, label: 'probability' },
  { id: 'reg',    x: 100, y: 340, r: 5, label: 'regression' },
  { id: 'trees',  x: 460, y: 340, r: 5, label: 'trees' },
  { id: 'nn',     x: 280, y: 120, r: 6, label: 'neural nets' },
  { id: 'grad',   x: 200, y: 450, r: 5, label: 'gradient' },
  { id: 'bp',     x: 360, y: 450, r: 5, label: 'backprop' },
  { id: 'attn',   x: 280, y: 510, r: 5, label: 'attention' },
];

const HERO_EDGES = [
  ['lin','center'], ['prob','center'], ['reg','center'], ['trees','center'],
  ['nn','center'], ['grad','center'], ['bp','center'], ['attn','bp'],
  ['lin','reg'], ['prob','trees'], ['nn','bp'], ['grad','bp'],
  ['lin','nn'], ['prob','nn'],
];

const GD_NODES = [
  { id: 'a', x: 80,  y: 50,  label: 'calculus',    color: 'var(--strong)' },
  { id: 'b', x: 80,  y: 120, label: 'linear alg',  color: 'var(--strong)' },
  { id: 'c', x: 80,  y: 190, label: 'probability', color: 'var(--ok)' },
  { id: 'd', x: 240, y: 60,  label: 'regression',  color: 'var(--ok)' },
  { id: 'e', x: 240, y: 140, label: 'perceptron',  color: 'var(--risk)' },
  { id: 'f', x: 240, y: 210, label: 'loss fns',    color: 'var(--ok)' },
  { id: 'g', x: 400, y: 100, label: 'backprop',    color: 'var(--risk)' },
  { id: 'h', x: 400, y: 180, label: 'reg.',        color: 'var(--ok)' },
  { id: 'i', x: 500, y: 50,  label: 'CNN',         color: 'var(--weak)' },
  { id: 'j', x: 500, y: 140, label: 'RNN',         color: 'var(--weak)' },
];

const GD_EDGES = [
  ['a','d'],['a','g'],['b','d'],['b','e'],['c','d'],['c','f'],
  ['d','g'],['e','g'],['f','g'],['f','h'],['g','i'],['g','j'],['h','g'],
];

const byId = <T extends { id: string }>(arr: T[], id: string) => arr.find(n => n.id === id)!;

export default function LandingPage() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const navRef = useRef<HTMLElement>(null);
  const spRef = useRef<HTMLDivElement>(null);
  const rafRef = useRef<number>(0);

  useEffect(() => {
    const nav = navRef.current;
    const sp = spRef.current;
    const onScroll = () => {
      const y = window.scrollY;
      if (nav) {
        if (y > 20) nav.classList.add('stuck'); else nav.classList.remove('stuck');
      }
      if (sp) {
        const max = document.documentElement.scrollHeight - window.innerHeight;
        sp.style.width = Math.min(100, (y / Math.max(1, max)) * 100) + '%';
      }
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    const io = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          e.target.classList.add('in');
          io.unobserve(e.target);
        }
      });
    }, { rootMargin: '-40px 0px -80px 0px', threshold: 0.08 });
    document.querySelectorAll('.reveal, .reveal-stagger').forEach(el => io.observe(el));
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d')!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let W = 0, H = 0;
    let mx = -9999, my = -9999;
    let mouseActive = false;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      W = rect.width; H = rect.height;
      canvas.width = W * dpr; canvas.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const onResize = () => { ctx.setTransform(1, 0, 0, 1, 0, 0); resize(); };
    window.addEventListener('resize', onResize);

    const N = 180;
    const CLUSTERS = 6;
    const particles = Array.from({ length: N }, (_, i) => ({
      x: Math.random() * (W || 800),
      y: Math.random() * (H || 600),
      vx: (Math.random() - 0.5) * 0.2,
      vy: (Math.random() - 0.5) * 0.2,
      cluster: i % CLUSTERS,
      r: 0.8 + Math.random() * 1.1,
      alpha: 0.3 + Math.random() * 0.5,
    }));

    const onMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      mx = e.clientX - rect.left;
      my = e.clientY - rect.top;
      mouseActive = true;
    };
    const onLeave = () => { mouseActive = false; mx = -9999; my = -9999; };
    canvas.addEventListener('pointermove', onMove);
    canvas.addEventListener('pointerleave', onLeave);

    const PALETTE = [
      'oklch(62% 0.13 38)', 'oklch(70% 0.10 80)', 'oklch(62% 0.09 145)',
      'oklch(72% 0.13 65)', 'oklch(58% 0.13 28)', '#4a443c',
    ];

    const frame = () => {
      ctx.clearRect(0, 0, W, H);
      const organize = mouseActive ? 1 : 0;

      for (let i = 0; i < N; i++) {
        const p = particles[i];
        if (organize) {
          const t = performance.now() * 0.00025;
          const angle = (p.cluster / CLUSTERS) * Math.PI * 2 + t;
          const r = 140 + 30 * Math.sin(t * 2 + p.cluster);
          const ccx = mx + Math.cos(angle) * r;
          const ccy = my + Math.sin(angle) * r;
          const dx = ccx - p.x, dy = ccy - p.y;
          const d = Math.hypot(dx, dy) + 0.001;
          p.vx += (dx / d) * 0.012;
          p.vy += (dy / d) * 0.012;
        } else {
          p.vx += (Math.random() - 0.5) * 0.008;
          p.vy += (Math.random() - 0.5) * 0.008;
        }
        p.vx *= 0.96; p.vy *= 0.96;
        p.x += p.vx; p.y += p.vy;
        if (p.x < -10) p.x = W + 10; else if (p.x > W + 10) p.x = -10;
        if (p.y < -10) p.y = H + 10; else if (p.y > H + 10) p.y = -10;
      }

      if (organize) {
        ctx.strokeStyle = 'rgba(40, 36, 30, 0.08)';
        ctx.lineWidth = 0.6;
        for (let i = 0; i < N; i++) {
          for (let j = i + 1; j < N; j++) {
            if (particles[i].cluster !== particles[j].cluster) continue;
            const dx = particles[i].x - particles[j].x;
            const dy = particles[i].y - particles[j].y;
            const d = Math.hypot(dx, dy);
            if (d < 70) {
              ctx.globalAlpha = (1 - d / 70) * 0.5;
              ctx.beginPath();
              ctx.moveTo(particles[i].x, particles[i].y);
              ctx.lineTo(particles[j].x, particles[j].y);
              ctx.stroke();
            }
          }
        }
        ctx.globalAlpha = 1;
      }

      for (let i = 0; i < N; i++) {
        const p = particles[i];
        ctx.globalAlpha = p.alpha * (organize ? 1 : 0.6);
        ctx.fillStyle = organize ? PALETTE[p.cluster % PALETTE.length] : 'rgba(30, 26, 22, 0.7)';
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      rafRef.current = requestAnimationFrame(frame);
    };
    rafRef.current = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(rafRef.current);
      window.removeEventListener('resize', onResize);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerleave', onLeave);
    };
  }, []);

  const nodeMap = Object.fromEntries(HERO_NODES.map(n => [n.id, n]));
  const gdMap = Object.fromEntries(GD_NODES.map(n => [n.id, n]));

  return (
    <>
      <div className="scroll-progress" ref={spRef} />

      <nav className="top" ref={navRef}>
        <a href="#top" className="nbrand"><span className="mark" /><span>AdaptLearn</span></a>
        <div className="links">
          <a href="#how">How it works</a>
          <a href="#features">Features</a>
          <a href="#subjects">Subjects</a>
          <a href="#pricing">Pricing</a>
          <a href="#faq">FAQ</a>
        </div>
        <div className="nright">
          <Link href="/app/dash" className="btn btn-ghost">Sign in</Link>
          <Link href="/app/dash" className="btn btn-primary">Open app <span className="arr">→</span></Link>
        </div>
      </nav>

      {/* Hero */}
      <section className="hero" id="top">
        <canvas className="particles" ref={canvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'auto', zIndex: 0 }} />

        <div className="inner">
          <div className="eyebrow">A spaced-repetition learning system</div>
          <h1>
            <span className="word" style={{ animationDelay: '300ms' }}>Learn</span>{' '}
            <span className="word" style={{ animationDelay: '380ms' }}>at</span>{' '}
            <span className="word" style={{ animationDelay: '460ms' }}>the</span>
            <br />
            <span className="word" style={{ animationDelay: '540ms' }}>edge</span>{' '}
            <span className="word" style={{ animationDelay: '620ms' }}>of</span>{' '}
            <span className="word accent" style={{ animationDelay: '700ms' }}>forgetting.</span>
          </h1>
          <p className="lede">
            AdaptLearn maps what you know as a living graph of concepts, then schedules
            review precisely when each one is about to slip. Less time studying. More
            retained — for years, not weeks.
          </p>
          <div className="cta-row">
            <Link href="/app/dash" className="btn btn-primary">Open the demo <span className="arr">→</span></Link>
            <a href="#how" className="btn btn-ghost">How it works</a>
          </div>
        </div>

        <div className="diagram">
          <svg viewBox="0 0 560 560">
            <g>
              {HERO_EDGES.map(([a, b], i) => {
                const na = nodeMap[a], nb = nodeMap[b];
                const len = Math.hypot(nb.x - na.x, nb.y - na.y);
                return (
                  <line key={i} className="edge"
                    x1={na.x} y1={na.y} x2={nb.x} y2={nb.y}
                    style={{ ['--len' as string]: len, animationDelay: `${200 + i * 70}ms` }}
                  />
                );
              })}
            </g>
            <g>
              {HERO_NODES.map((n, i) => (
                <g key={n.id}>
                  <circle className="node" cx={n.x} cy={n.y} r={n.r}
                    fill={n.main ? 'var(--accent)' : 'var(--ink)'}
                    style={{ animationDelay: `${1000 + i * 50}ms` }}
                  />
                  {n.main && (
                    <circle className="pulse-ring" cx={n.x} cy={n.y} r={8} />
                  )}
                  {n.label && (
                    <text className="node-label"
                      x={n.x + n.r + 8} y={n.y + 3}
                      style={{ animationDelay: `${1500 + i * 40}ms` }}>
                      {n.label}
                    </text>
                  )}
                </g>
              ))}
            </g>
          </svg>
        </div>

        <div className="hint"><span className="dot" />Move your cursor — the field finds order</div>
      </section>

      {/* How it works */}
      <section className="slab" id="how">
        <div className="section-head reveal">
          <div className="num">01 / How it works</div>
          <h2>Three quiet loops, repeating. <em>That&apos;s the whole system.</em></h2>
        </div>

        <div className="how-row reveal">
          <div>
            <div className="step-label"><span className="step-num">01</span>Model</div>
            <h3>Every concept has a half-life.</h3>
            <p>
              We track each concept&apos;s <em>stability</em> — how long until your memory
              of it decays below a threshold. Harder concepts have shorter half-lives.
              Stronger recall extends them.
            </p>
            <p style={{ color: 'var(--ink-3)', fontSize: 13 }}>
              Based on the Ebbinghaus forgetting curve and the FSRS-v4 memory model.
            </p>
          </div>
          <div className="diagram">
            <svg className="fc-svg" viewBox="0 0 520 180" preserveAspectRatio="none">
              <line className="fc-axis" x1="40" y1="20" x2="40" y2="160" />
              <line className="fc-axis" x1="40" y1="160" x2="500" y2="160" />
              <text className="fc-axis-label" x="40" y="14">retention</text>
              <text className="fc-axis-label" x="460" y="176">time →</text>
              <path className="fc-curve" d="M 40 30 Q 110 30, 170 90 T 310 150" />
              <path className="fc-curve" d="M 170 60 Q 250 60, 330 110 T 460 155" />
              <path className="fc-curve fc-curve-main" d="M 40 30 Q 110 30, 170 90 L 170 60 Q 250 60, 330 110 L 330 75 Q 410 75, 490 130" />
              <line className="fc-review-line" x1="170" y1="160" x2="170" y2="60" />
              <circle className="fc-review-dot" cx="170" cy="60" r="3.5" />
              <text className="fc-axis-label" x="155" y="176" style={{ fill: 'var(--accent)' }}>review</text>
              <line className="fc-review-line" x1="330" y1="160" x2="330" y2="75" />
              <circle className="fc-review-dot" cx="330" cy="75" r="3.5" />
              <text className="fc-axis-label" x="315" y="176" style={{ fill: 'var(--accent)' }}>review</text>
            </svg>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-3)', marginTop: 12 }}>
              Each review lifts the curve — and flattens the next descent.
            </div>
          </div>
        </div>

        <div className="how-row reveal">
          <div>
            <div className="step-label"><span className="step-num">02</span>Connect</div>
            <h3>Concepts aren&apos;t a list. They&apos;re a graph.</h3>
            <p>
              A shaky prerequisite weakens everything downstream. When you struggle
              with one concept, the system asks whether a foundation needs work — and
              reviews that too, in the right order.
            </p>
            <p style={{ color: 'var(--ink-3)', fontSize: 13 }}>
              Prerequisite links let the model diagnose, not just drill.
            </p>
          </div>
          <div className="diagram">
            <svg className="gd-svg" viewBox="0 0 520 220">
              {GD_EDGES.map(([a, b], i) => {
                const na = gdMap[a], nb = gdMap[b];
                return <line key={i} className="gd-edge" x1={na.x} y1={na.y} x2={nb.x} y2={nb.y} />;
              })}
              {GD_NODES.map(n => (
                <g key={n.id}>
                  <circle className="gd-node" cx={n.x} cy={n.y} r={7} fill={n.color} />
                  <text className="gd-label" x={n.x + 12} y={n.y + 3}>{n.label}</text>
                </g>
              ))}
            </svg>
          </div>
        </div>

        <div className="how-row reveal">
          <div>
            <div className="step-label"><span className="step-num">03</span>Recall</div>
            <h3>You type what you know. We grade meaning, not spelling.</h3>
            <p>
              Short free-response prompts force active retrieval — the move that
              actually builds stability. The system looks for the concepts in your
              answer, not your exact wording, and tells you which ideas you reached
              and which you missed.
            </p>
          </div>
          <div className="diagram">
            <div className="qna-mini">
              <div className="q">Explain why backpropagation is just the chain rule.</div>
              <div className="a-box">
                Each layer is a composition of functions, so the gradient of the loss
                with respect to earlier weights decomposes into a product of local
                Jacobians passed backward through the network.
              </div>
              <div className="chips">
                <span className="chip hit">chain rule</span>
                <span className="chip hit">gradient</span>
                <span className="chip hit">layer composition</span>
                <span className="chip miss">error signal</span>
                <span className="chip miss">dynamic programming</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="slab" id="features">
        <div className="section-head reveal">
          <div className="num">02 / Features</div>
          <h2>Built for people who want to <em>still know it</em> in a year.</h2>
        </div>

        <div className="feat-grid reveal-stagger">
          {[
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>,
              title: 'Just-in-time review',
              desc: 'Every morning, a short queue of concepts that are due today — nothing sooner, nothing later. Open the app, finish, close.',
              tag: 'Daily · 10–20 min',
            },
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M7.5 7.5 L11 16 M16.5 7.5 L13 16 M8 6 L16 6"/></svg>,
              title: 'Live knowledge graph',
              desc: 'Your subject as a constellation. Mastery shows as colour; prerequisites as lines. See what\'s shaky and what it\'s holding up.',
              tag: 'Interactive',
            },
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M4 20 L4 4 L20 4"/><path d="M4 16 L10 12 L14 14 L20 8"/></svg>,
              title: 'Stability over streaks',
              desc: 'No confetti for logging in. Your metric is how long your memory can go without a review and still survive. Slow numbers. Real ones.',
              tag: 'Honest metrics',
            },
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M5 4h10l4 4v12H5z"/><path d="M15 4v4h4"/><path d="M8 12h8M8 16h6"/></svg>,
              title: 'Open, structured content',
              desc: 'Every prompt and answer is a plain document. Bring your own subject, import from Anki, or fork a public deck — the data is always yours.',
              tag: 'Markdown · Export',
            },
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 9h18"/><path d="M8 13h3"/></svg>,
              title: 'Semantic grading',
              desc: 'We look for the ideas you reached, not the words you used. See exactly which concepts you hit and which you glossed past.',
              tag: 'Free-response',
            },
            {
              icon: <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M12 2v20M2 12h20"/><circle cx="12" cy="12" r="9"/></svg>,
              title: 'Cross-subject linking',
              desc: 'Information theory shows up in ML, physics, linguistics. Link a concept once and it strengthens every subject that touches it.',
              tag: 'Shared graph',
            },
          ].map((f, i) => (
            <div key={f.title} className="feat" style={{ ['--i' as string]: i }}>
              <div className="ic">{f.icon}</div>
              <h4>{f.title}</h4>
              <p>{f.desc}</p>
              <div className="tag">{f.tag}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Subjects */}
      <section className="slab" id="subjects">
        <div className="section-head reveal">
          <div className="num">03 / Subjects</div>
          <h2>Start with a curated subject — or bring your own.</h2>
        </div>

        <div className="subj-grid reveal-stagger">
          {[
            { featured: true, color: 'oklch(56% 0.14 250)', cluster: 'Featured · 22 concepts', title: 'Machine Learning', prereqs: ['Linear algebra','Probability','Calculus'], meta: 'Foundations → Transformers' },
            { color: 'oklch(58% 0.13 28)',  cluster: 'Science · 34 concepts',    title: 'Classical Mechanics',      prereqs: ['Algebra','Calculus I'],          meta: 'Kinematics → Lagrangian' },
            { color: 'oklch(48% 0.08 145)', cluster: 'Language · 1,200 words',   title: 'Spanish A2 → B1',          prereqs: ['Regular verbs','Gender'],        meta: 'CEFR A2 → B1' },
            { color: 'oklch(62% 0.13 38)',  cluster: 'CS · 48 concepts',         title: 'Data Structures',          prereqs: ['Recursion','Big-O'],             meta: 'Arrays → Graphs' },
            { color: 'oklch(45% 0.12 340)', cluster: 'Medicine · 620 concepts',  title: 'Clinical Pharmacology',    prereqs: ['Physiology','Biochem'],          meta: 'USMLE Step 1' },
            { color: 'oklch(70% 0.10 80)',  cluster: 'Humanities · 40 concepts', title: 'Western Philosophy',       prereqs: ['None'],                         meta: 'Pre-Socratics → Kant' },
            { color: 'oklch(56% 0.14 200)', cluster: 'Math · 28 concepts',       title: 'Linear Algebra',           prereqs: ['Algebra II'],                   meta: 'Vectors → Spectral' },
            { color: 'oklch(38% 0.06 250)', cluster: 'Your subject',             title: 'Bring your own',           prereqs: ['Markdown','CSV','Anki'],         meta: 'Import or build', arrow: '+' },
            { color: 'oklch(62% 0.13 38)',  cluster: 'Test Prep · 200 words',    title: 'GRE Vocabulary',           prereqs: ['Synonyms','Context'],            meta: 'Adaptive · SM-2', href: '/gre-vocab' },
          ].map((s, i) => {
            const content = (
              <div key={s.title} className={`subj${s.featured ? ' featured' : ''}`}
                style={{ ['--subj-color' as string]: s.color, ['--i' as string]: i }}>
                <div className="cluster">{s.cluster}</div>
                <h5>{s.title}</h5>
                <div className="prereq">{s.prereqs.map(p => <span key={p}>{p}</span>)}</div>
                <div className="meta"><span>{s.meta}</span><span>{s.arrow || '→'}</span></div>
              </div>
            );
            return s.href ? (
              <Link key={s.title} href={s.href} style={{ textDecoration: 'none', display: 'contents' }}>
                {content}
              </Link>
            ) : content;
          })}
        </div>
      </section>

      {/* Pricing */}
      <section className="slab" id="pricing">
        <div className="section-head reveal">
          <div className="num">04 / Pricing</div>
          <h2>Simple. <em>No streaks-based manipulation.</em></h2>
        </div>

        <div className="price-grid reveal-stagger">
          <div className="plan" style={{ ['--i' as string]: 0 }}>
            <div className="plan-name">Free</div>
            <div className="price">$0<span className="per"> / forever</span></div>
            <div className="desc">Enough to learn one serious subject well.</div>
            <ul>
              <li>One active subject</li>
              <li>Core review engine</li>
              <li>Knowledge graph view</li>
              <li>Community decks</li>
            </ul>
            <Link href="/app/dash" className="btn btn-ghost">Get started</Link>
          </div>

          <div className="plan featured" style={{ ['--i' as string]: 1 }}>
            <div className="plan-name">Scholar</div>
            <div className="price">$8<span className="per"> / month</span></div>
            <div className="desc">For people who learn across subjects, every day.</div>
            <ul>
              <li>Unlimited subjects</li>
              <li>Cross-subject graph linking</li>
              <li>Semantic grading on free-response</li>
              <li>Import from Anki, Obsidian, Notion</li>
              <li>Offline mode</li>
            </ul>
            <Link href="/app/dash" className="btn btn-primary">Start 14-day trial</Link>
          </div>

          <div className="plan" style={{ ['--i' as string]: 2 }}>
            <div className="plan-name">Institution</div>
            <div className="price">Custom</div>
            <div className="desc">Shared curricula for schools, bootcamps, residencies.</div>
            <ul>
              <li>Everything in Scholar</li>
              <li>Curriculum authoring tools</li>
              <li>Cohort analytics (private)</li>
              <li>SSO &amp; data residency</li>
              <li>Dedicated support</li>
            </ul>
            <a href="#faq" className="btn btn-ghost">Talk to us</a>
          </div>
        </div>
      </section>

      {/* FAQ */}
      <section className="slab" id="faq">
        <div className="section-head reveal">
          <div className="num">05 / Questions</div>
          <h2>What people ask before <em>starting.</em></h2>
        </div>

        <div className="faq-list reveal">
          {[
            {
              q: 'Is this just Anki with a prettier interface?',
              a: 'No. Anki treats every card as independent. AdaptLearn treats your subject as a connected graph — so when you miss backpropagation, we can ask whether calculus or loss functions is actually the weak spot, and schedule the diagnosis. Prompts are free-response and graded for meaning, not recognition. The model is FSRS-v4, not SM-2.',
            },
            {
              q: 'How long until I see it working?',
              a: "You'll feel it after two weeks. The system needs a handful of reviews per concept to estimate your personal forgetting rates. After that, review intervals stretch from days to weeks to months — the same material, much less time.",
            },
            {
              q: 'What subjects work best?',
              a: "Anything where understanding compounds: medicine, languages, math, programming, law, music theory, chess openings. Anything with a graph-shaped structure, really. We don't recommend it for motor skills or procedural knowledge that only lives in practice.",
            },
            {
              q: 'Can I bring my own material?',
              a: 'Yes. Import from Anki (.apkg), Obsidian, Notion, or a plain CSV. The system extracts the prompt/answer pairs and infers a concept graph from your tags. You can edit the graph by hand afterward.',
            },
            {
              q: 'What if I stop for a while?',
              a: 'Nothing punishing happens. When you come back, the overdue queue is triaged by how much mastery you stand to lose, and the first week back is lighter than usual while the model re-estimates your stability.',
            },
            {
              q: 'Is my data private?',
              a: "Your review history is yours — exportable any time as JSON, never sold, never used to train third-party models. We use aggregate, anonymised retention stats to improve the scheduling algorithm itself.",
            },
          ].map(item => (
            <details key={item.q} className="faq-item">
              <summary>
                <span className="faq-q">{item.q}</span>
                <span className="faq-toggle">+</span>
              </summary>
              <div className="faq-a">{item.a}</div>
            </details>
          ))}
        </div>
      </section>

      {/* Footer */}
      <footer className="site">
        <div className="foot-cta reveal">
          <div>
            <h3>Ten minutes a day. <em>A decade of recall.</em></h3>
            <p>
              Open the demo. It&apos;s a real working copy of the app, seeded with a
              Machine Learning subject and a week of review history.
            </p>
          </div>
          <Link href="/app/dash" className="btn btn-primary">Open the demo <span className="arr">→</span></Link>
        </div>

        <div className="foot-grid">
          <div className="foot-col">
            <div className="foot-brand">AdaptLearn<em>.</em></div>
            <div className="foot-tag">
              A spaced-repetition learning system for people who want knowledge to
              compound, not evaporate.
            </div>
          </div>
          <div className="foot-col">
            <div className="col-head">Product</div>
            <ul>
              <li><a href="#how">How it works</a></li>
              <li><a href="#features">Features</a></li>
              <li><a href="#subjects">Subjects</a></li>
              <li><a href="#pricing">Pricing</a></li>
              <li><Link href="/app/dash">Open app</Link></li>
            </ul>
          </div>
          <div className="foot-col">
            <div className="col-head">Research</div>
            <ul>
              <li><a href="#">Forgetting curve</a></li>
              <li><a href="#">FSRS-v4 model</a></li>
              <li><a href="#">Retention study</a></li>
              <li><a href="#">Changelog</a></li>
            </ul>
          </div>
          <div className="foot-col">
            <div className="col-head">Company</div>
            <ul>
              <li><a href="#">About</a></li>
              <li><a href="#">Careers</a></li>
              <li><a href="#">Contact</a></li>
              <li><a href="#">Privacy</a></li>
            </ul>
          </div>
        </div>

        <div className="foot-bottom">
          <div>© 2026 ADAPTLEARN LABS</div>
          <div>MADE WITH INTENTION</div>
        </div>
      </footer>
    </>
  );
}
