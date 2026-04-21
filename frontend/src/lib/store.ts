import { create } from "zustand";
import { persist } from "zustand/middleware";

interface LearnerState {
  learnerId: string;
  setLearnerId: (id: string) => void;
}

export const useLearnerStore = create<LearnerState>()(
  persist(
    (set) => ({
      learnerId: "demo",
      setLearnerId: (id: string) => set({ learnerId: id }),
    }),
    {
      name: "prism-learner",
    },
  ),
);
