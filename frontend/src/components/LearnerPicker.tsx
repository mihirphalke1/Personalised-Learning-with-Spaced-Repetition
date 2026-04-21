import { useState } from "react";

import { Button } from "@/components/ui/Button";
import { Input } from "@/components/ui/Input";
import { useLearnerStore } from "@/lib/store";

export function LearnerPicker() {
  const { learnerId, setLearnerId } = useLearnerStore();
  const [draft, setDraft] = useState(learnerId);

  return (
    <form
      className="flex items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        const trimmed = draft.trim();
        if (trimmed) setLearnerId(trimmed);
      }}
    >
      <Input
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="learner_id"
        className="h-9 w-40"
      />
      <Button type="submit" size="sm" variant="secondary">
        Switch
      </Button>
    </form>
  );
}
