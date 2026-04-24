import GREVocabSidebar from '@/components/GREVocabSidebar';

export const metadata = {
  title: 'AdaptLearn — GRE Vocabulary',
  description: 'Adaptive GRE vocabulary training with spaced repetition and knowledge graphs.',
};

export default function GREVocabLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="app">
      <GREVocabSidebar />
      {children}
    </div>
  );
}
