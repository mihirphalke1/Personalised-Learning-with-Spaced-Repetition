'use client';
import { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { SOURCES, type Source } from '@/data/sources';

const FAKE_FILES = [
  { name: 'Goodfellow — Deep Learning ch4.pdf', kind: 'PDF', pages: 44 },
  { name: 'lecture-attention-mechanisms.pdf', kind: 'PDF', pages: 28 },
  { name: 'study-notes-ensembles.md', kind: 'Markdown', pages: 9 },
  { name: 'boyd-cvx-slides.pdf', kind: 'PDF', pages: 62 },
];

export default function UploadPage() {
  const router = useRouter();
  const [sources, setSources] = useState<Source[]>(SOURCES);
  const [drag, setDrag] = useState(false);

  useEffect(() => {
    const t = setInterval(() => {
      setSources(prev => prev.map(s => {
        if (s.phase !== 'extracting') return s;
        const next = Math.min(1, s.progress + 0.04);
        if (next >= 1) return { ...s, phase: 'done', progress: 1, concepts: 6 };
        return { ...s, progress: next };
      }));
    }, 650);
    return () => clearInterval(t);
  }, []);

  const addFake = () => {
    const pick = FAKE_FILES[Math.floor(Math.random() * FAKE_FILES.length)];
    setSources(prev => [...prev, { id: 'src-' + Date.now(), ...pick, phase: 'extracting', progress: 0.05, concepts: 0 }]);
  };

  const remove = (id: string) => setSources(prev => prev.filter(s => s.id !== id));

  const total = sources.length;
  const done = sources.filter(s => s.phase === 'done').length;
  const concepts = sources.reduce((a, s) => a + s.concepts, 0);
  const anyExtracting = sources.some(s => s.phase === 'extracting');

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">MODULE 04 — UPLOAD SOURCES</div>
          <h1 className="page-title">Feed AdaptLearn <em>your materials.</em></h1>
        </div>
      </header>

      <div className="up-wrap">
        <div className="up-dropzone" data-drag={drag ? 'true' : 'false'}
          onDragOver={e => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={e => { e.preventDefault(); setDrag(false); addFake(); }}
          onClick={addFake}>
          <div className="glyph">+</div>
          <h3>Drop files here <em>or click to browse</em></h3>
          <div className="sub">WE&apos;LL HANDLE THE PARSING</div>
          <div className="types">
            <span>PDF</span><span>DOCX</span><span>MD</span>
            <span>TXT</span><span>PPTX</span><span>EPUB</span>
          </div>
          <button className="up-browse" onClick={e => { e.stopPropagation(); addFake(); }}>
            Browse files
          </button>
        </div>

        {sources.length > 0 && (
          <div className="up-files">
            <h3>Your library <em>— {total} source{total !== 1 ? 's' : ''}</em></h3>
            <div className="meta">{done} READY · {total - done} PROCESSING · {concepts} CONCEPTS EXTRACTED</div>
            {sources.map(s => (
              <div key={s.id} className="up-file">
                <div className="ico">{s.kind === 'Markdown' ? 'MD' : 'PDF'}</div>
                <div>
                  <div className="fname">{s.name}</div>
                  <div className="sub">{s.kind} · {s.pages} pages</div>
                </div>
                <div className="progress">
                  <i style={{ width: `${(s.progress * 100).toFixed(0)}%` }} />
                </div>
                <div className={`phase${s.phase === 'done' ? ' done' : ''}`}>
                  {s.phase === 'done' ? '✓ Extracted' : 'Extracting…'}
                </div>
                <div className="fcount">
                  {s.phase === 'done' ? s.concepts : '—'}
                  <small>concepts</small>
                </div>
                <button className="rm" onClick={() => remove(s.id)} title="Remove">×</button>
              </div>
            ))}
          </div>
        )}

        {done > 0 && (
          <div className="up-summary">
            <div>
              <div className="body">
                <em>{concepts} concepts</em> extracted across <em>{done} sources</em>.
                {anyExtracting ? ' More on the way…' : ' Ready to review.'}
              </div>
              <div className="nums">NEXT · REVIEW & COMMIT TO YOUR GRAPH</div>
            </div>
            <button className="go" onClick={() => router.push('/app/concepts')}>
              Review concepts →
            </button>
          </div>
        )}
      </div>
    </main>
  );
}
