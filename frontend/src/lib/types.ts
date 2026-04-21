export interface LearnerProfile {
  learner_id: string;
  base_ability: number;
  learning_rate: number;
  fatigue_rate: number;
  goal_concepts?: number[] | null;
  session_count: number;
  total_reviews: number;
}

export interface SessionAction {
  action_type: string;
  concept_id: number;
  concept_label?: string | null;
  recommended_review_time?: number | null;
}

export interface SessionResult {
  session_id: string;
  learner_id: string;
  step: number;
  max_steps: number;
  done: boolean;
  last_action?: SessionAction | null;
  next_action?: SessionAction | null;
  reward: number;
  info: Record<string, number>;
}

export interface SessionStatus {
  session_id: string;
  learner_id: string;
  step: number;
  max_steps: number;
  done: boolean;
  total_reward: number;
  recent_concepts: number[];
}

export interface GraphNode {
  id: number;
  label: string;
  difficulty: number;
  initial_stability: number;
  n_attempts: number;
  p_recall?: number | null;
}

export interface GraphEdge {
  source: number;
  target: number;
  weight: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface GraphStats {
  n_nodes: number;
  n_edges: number;
  avg_difficulty: number;
  avg_stability: number;
}

export interface ConceptStateOut {
  concept_id: number;
  label?: string | null;
  stability: number;
  p_recall: number;
  n_reviews: number;
  n_correct: number;
}

export interface AnalyticsSummary {
  learner_id: string;
  total_reviews: number;
  mastered: number;
  at_risk: number;
  overall_recall: number;
  by_concept: ConceptStateOut[];
}

export interface HealthResponse {
  status: string;
  version: string;
  policy_loaded: boolean;
  graph_loaded: boolean;
  n_concepts: number;
}
