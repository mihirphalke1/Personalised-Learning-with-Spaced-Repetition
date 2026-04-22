'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';

const API = 'http://localhost:8000';

const NAV_GROUPS = [
  {
    label: 'Study',
    items: [
      { key: 'dash', href: '/gre-vocab', label: 'Dashboard' },
      { key: 'study', href: '/gre-vocab/study', label: 'Flashcards' },
    ],
  },
  {
    label: 'Library',
    items: [
      { key: 'decks', href: '/gre-vocab/decks', label: 'Decks' },
    ],
  },
  {
    label: 'Analytics',
    items: [
      { key: 'progress', href: '/gre-vocab/progress', label: 'Progress' },
      { key: 'graph', href: '/gre-vocab/graph', label: 'Knowledge Graph' },
    ],
  },
  {
    label: 'Tools',
    items: [
      { key: 'settings', href: '/gre-vocab/settings', label: 'Settings' },
    ],
  },
];

export default function GREVocabSidebar() {
  const pathname = usePathname();
  const [streak, setStreak] = useState(0);
  const [isOpen, setIsOpen] = useState(false);

  useEffect(() => {
    fetch(`${API}/api/progress/dashboard`)
      .then(r => r.json())
      .then(d => setStreak(d.current_streak || 0))
      .catch(() => {});
  }, []);

  const isActive = (href: string, key: string) => {
    if (key === 'dash') return pathname === '/gre-vocab';
    return pathname === href || pathname.startsWith(href + '/');
  };

  // Close sidebar on route change
  useEffect(() => {
    setIsOpen(false);
  }, [pathname]);

  return (
    <>
      <div className="mobile-header">
        <button className="hamburger" onClick={() => setIsOpen(!isOpen)}>☰</button>
        <div className="brand" style={{marginLeft: 8, fontSize: 18}}>
          <div className="mark" style={{width: 14, height: 14}} />
          AdaptLearn
        </div>
      </div>
      
      {isOpen && <div className="sidebar-overlay" onClick={() => setIsOpen(false)} />}
      
      <aside className={`side ${isOpen ? 'open' : ''}`}>
        <div>
          <div className="brand">
            <div className="mark" />
            <div className="name">AdaptLearn</div>
          </div>
          <div className="subject-meta">GRE Vocabulary</div>
        </div>

      <nav className="nav">
        {NAV_GROUPS.map((group, gi) => (
          <div key={group.label}>
            {gi > 0 && <div style={{ height: 18 }} />}
            <div className="label">{group.label}</div>
            {group.items.map(item => (
              <Link key={item.key} href={item.href} style={{ display: 'contents' }}>
                <button
                  aria-current={isActive(item.href, item.key) ? 'true' : undefined}
                >
                  <span className="dot" />
                  {item.label}
                </button>
              </Link>
            ))}
          </div>
        ))}
      </nav>

      <div className="side-foot">
        GRE VOCAB · ADAPTIVE<br />
        STREAK {streak}
      </div>

      <div style={{ marginTop: 8 }}>
        <Link href="/app/dash" style={{ display: 'contents' }}>
          <button className="gv-back-link">
            <span className="dot" />
            ← Back to ML
          </button>
        </Link>
      </div>
    </aside>
    </>
  );
}
