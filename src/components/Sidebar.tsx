'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';

const NAV_GROUPS = [
  {
    label: 'Study',
    items: [
      { key: 'dash',     href: '/app/dash',     label: 'Dashboard' },
      { key: 'graph',    href: '/app/graph',    label: 'Knowledge Graph' },
      { key: 'qna',      href: '/app/qna/rnn',  label: 'Study Session' },
    ],
  },
  {
    label: 'Library',
    items: [
      { key: 'upload',   href: '/app/upload',   label: 'Upload Sources' },
      { key: 'concepts', href: '/app/concepts', label: 'Extracted Concepts' },
    ],
  },
  {
    label: 'Tools',
    items: [
      { key: 'memory',   href: '/app/memory',   label: 'Memory Model' },
      { key: 'agent',    href: '/app/agent',    label: 'RL Agent' },
      { key: 'profile',  href: '/app/profile',  label: 'Profile' },
    ],
  },
  {
    label: 'Modules',
    items: [
      { key: 'gre-vocab', href: '/gre-vocab', label: 'GRE Vocab' },
    ],
  },
];

export default function Sidebar() {
  const pathname = usePathname();

  const isActive = (href: string, key: string) => {
    if (key === 'qna') return pathname.startsWith('/app/qna');
    return pathname === href || pathname.startsWith(href + '/');
  };

  return (
    <aside className="side">
      <div>
        <div className="brand">
          <div className="mark" />
          <div className="name">AdaptLearn</div>
        </div>
        <div className="subject-meta">Machine Learning</div>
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
        SESSION 24 · DAY 18<br />
        STREAK 11
      </div>
    </aside>
  );
}
