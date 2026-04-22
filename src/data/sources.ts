export interface Source {
  id: string;
  name: string;
  kind: string;
  pages: number;
  phase: "done" | "extracting";
  progress: number;
  concepts: number;
}

export const SOURCES: Source[] = [
  { id: "src-1", name: "Hinton — Neural Networks for ML.pdf",  kind: "PDF",      pages: 312, phase: "done",       progress: 1.0,  concepts: 9 },
  { id: "src-2", name: "cs229-lecture-notes.pdf",              kind: "PDF",      pages: 186, phase: "done",       progress: 1.0,  concepts: 8 },
  { id: "src-3", name: "Week-4-sequence-models.md",            kind: "Markdown", pages: 24,  phase: "done",       progress: 1.0,  concepts: 5 },
  { id: "src-4", name: "ISLR-chapter-9-svm.pdf",               kind: "PDF",      pages: 32,  phase: "extracting", progress: 0.62, concepts: 0 },
];
