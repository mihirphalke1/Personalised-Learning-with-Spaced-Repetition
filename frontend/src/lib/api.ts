import type {
  AnalyticsSummary,
  GraphData,
  GraphStats,
  HealthResponse,
  LearnerProfile,
  SessionResult,
  SessionStatus,
} from "./types";

const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listLearners: () => request<LearnerProfile[]>("/learner"),
  getLearner: (id: string) => request<LearnerProfile>(`/learner/${encodeURIComponent(id)}`),
  createLearner: (payload: {
    learner_id: string;
    base_ability?: number;
    learning_rate?: number;
    fatigue_rate?: number;
    goal_concepts?: number[];
  }) =>
    request<LearnerProfile>("/learner", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  startSession: (payload: { learner_id: string; max_steps?: number; goal_concepts?: number[] }) =>
    request<SessionResult>("/session/start", {
      method: "POST",
      body: JSON.stringify({ max_steps: 20, ...payload }),
    }),
  stepSession: (payload: {
    session_id: string;
    correct: boolean;
    response_time_s?: number;
  }) =>
    request<SessionResult>("/session/step", {
      method: "POST",
      body: JSON.stringify({ response_time_s: 5.0, ...payload }),
    }),
  sessionStatus: (sessionId: string) =>
    request<SessionStatus>(`/session/${encodeURIComponent(sessionId)}/status`),

  getGraph: (learnerId?: string) =>
    request<GraphData>(`/graph${learnerId ? `?learner_id=${encodeURIComponent(learnerId)}` : ""}`),
  getGraphStats: () => request<GraphStats>("/graph/stats"),

  getAnalytics: (learnerId: string) =>
    request<AnalyticsSummary>(`/analytics/${encodeURIComponent(learnerId)}`),
};

export { API_BASE_URL };
