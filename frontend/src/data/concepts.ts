export interface Concept {
  id: string;
  name: string;
  cluster: string;
  mastery: number | null;
  stability: number;
  difficulty: number;
  lastReviewed: number | null;
  nextReview: number;
  prereqs: string[];
}

export const CONCEPTS: Concept[] = [
  // Foundations
  { id: "lin-alg",     name: "Linear Algebra Review",        cluster: "Foundations",     mastery: 0.92, stability: 18, difficulty: 0.21, lastReviewed: 3,   nextReview: 12, prereqs: [] },
  { id: "calculus",    name: "Multivariate Calculus",        cluster: "Foundations",     mastery: 0.81, stability: 12, difficulty: 0.34, lastReviewed: 5,   nextReview: 6,  prereqs: [] },
  { id: "prob",        name: "Probability & Statistics",     cluster: "Foundations",     mastery: 0.74, stability: 9,  difficulty: 0.40, lastReviewed: 4,   nextReview: 4,  prereqs: [] },
  { id: "info-theory", name: "Information Theory",           cluster: "Foundations",     mastery: 0.43, stability: 3,  difficulty: 0.62, lastReviewed: 7,   nextReview: 0,  prereqs: ["prob"] },

  // Supervised
  { id: "lin-reg",     name: "Linear Regression",            cluster: "Supervised",      mastery: 0.88, stability: 16, difficulty: 0.25, lastReviewed: 2,   nextReview: 11, prereqs: ["lin-alg", "calculus"] },
  { id: "log-reg",     name: "Logistic Regression",          cluster: "Supervised",      mastery: 0.79, stability: 11, difficulty: 0.32, lastReviewed: 4,   nextReview: 5,  prereqs: ["lin-reg", "prob", "calculus"] },
  { id: "svm",         name: "Support Vector Machines",      cluster: "Supervised",      mastery: 0.36, stability: 2,  difficulty: 0.71, lastReviewed: 6,   nextReview: 0,  prereqs: ["lin-alg", "log-reg"] },
  { id: "trees",       name: "Decision Trees",               cluster: "Supervised",      mastery: 0.67, stability: 8,  difficulty: 0.45, lastReviewed: 5,   nextReview: 2,  prereqs: ["prob"] },
  { id: "ensembles",   name: "Ensemble Methods",             cluster: "Supervised",      mastery: 0.52, stability: 5,  difficulty: 0.55, lastReviewed: 6,   nextReview: 1,  prereqs: ["trees"] },
  { id: "knn",         name: "k-Nearest Neighbors",          cluster: "Supervised",      mastery: null, stability: 0,  difficulty: 0.50, lastReviewed: null, nextReview: 0,  prereqs: ["lin-alg"] },

  // Unsupervised
  { id: "kmeans",      name: "k-Means Clustering",           cluster: "Unsupervised",    mastery: 0.71, stability: 9,  difficulty: 0.38, lastReviewed: 6,   nextReview: 3,  prereqs: ["lin-alg", "prob"] },
  { id: "pca",         name: "Principal Component Analysis", cluster: "Unsupervised",    mastery: 0.58, stability: 6,  difficulty: 0.48, lastReviewed: 8,   nextReview: 0,  prereqs: ["lin-alg", "prob"] },
  { id: "gmm",         name: "Gaussian Mixture Models",      cluster: "Unsupervised",    mastery: 0.31, stability: 2,  difficulty: 0.68, lastReviewed: 9,   nextReview: 0,  prereqs: ["prob", "kmeans"] },

  // Neural Networks
  { id: "perceptron",  name: "Perceptron",                   cluster: "Neural Networks", mastery: 0.84, stability: 14, difficulty: 0.28, lastReviewed: 4,   nextReview: 9,  prereqs: ["lin-alg", "calculus"] },
  { id: "backprop",    name: "Backpropagation",              cluster: "Neural Networks", mastery: 0.61, stability: 7,  difficulty: 0.52, lastReviewed: 5,   nextReview: 2,  prereqs: ["calculus", "lin-alg", "perceptron"] },
  { id: "cnn",         name: "Convolutional Networks",       cluster: "Neural Networks", mastery: 0.47, stability: 4,  difficulty: 0.60, lastReviewed: 7,   nextReview: 0,  prereqs: ["backprop"] },
  { id: "rnn",         name: "Recurrent Networks",           cluster: "Neural Networks", mastery: 0.29, stability: 2,  difficulty: 0.72, lastReviewed: 10,  nextReview: 0,  prereqs: ["backprop"] },
  { id: "transformer", name: "Transformers & Attention",     cluster: "Neural Networks", mastery: null, stability: 0,  difficulty: 0.50, lastReviewed: null, nextReview: 0,  prereqs: ["rnn", "cnn"] },

  // Evaluation
  { id: "loss",        name: "Loss Functions",               cluster: "Evaluation",      mastery: 0.77, stability: 10, difficulty: 0.36, lastReviewed: 3,   nextReview: 6,  prereqs: ["calculus", "prob", "info-theory"] },
  { id: "regular",     name: "Regularization",               cluster: "Evaluation",      mastery: 0.55, stability: 5,  difficulty: 0.54, lastReviewed: 6,   nextReview: 1,  prereqs: ["lin-reg", "loss"] },
  { id: "cv",          name: "Cross-Validation",             cluster: "Evaluation",      mastery: 0.69, stability: 8,  difficulty: 0.41, lastReviewed: 4,   nextReview: 3,  prereqs: ["prob"] },
  { id: "bias-var",    name: "Bias-Variance Tradeoff",       cluster: "Evaluation",      mastery: 0.62, stability: 7,  difficulty: 0.46, lastReviewed: 5,   nextReview: 2,  prereqs: ["prob", "cv"] },
];

export const AGENDA = [
  { id: "rnn",         daysOverdue: 4,  urgency: "overdue" as const },
  { id: "gmm",         daysOverdue: 3,  urgency: "overdue" as const },
  { id: "svm",         daysOverdue: 2,  urgency: "overdue" as const },
  { id: "info-theory", daysOverdue: 1,  urgency: "overdue" as const },
  { id: "cnn",         daysOverdue: 0,  urgency: "due"     as const },
  { id: "pca",         daysOverdue: 0,  urgency: "due"     as const },
  { id: "ensembles",   daysOverdue: -1, urgency: "soon"    as const },
  { id: "regular",     daysOverdue: -1, urgency: "soon"    as const },
];

export const RETENTION_TREND = [
  { day: "Mon", value: 71 },
  { day: "Tue", value: 73 },
  { day: "Wed", value: 70 },
  { day: "Thu", value: 74 },
  { day: "Fri", value: 78 },
  { day: "Sat", value: 76 },
  { day: "Sun", value: 81 },
];

export type Question = {
  type: string;
  prompt: string;
  answer: string;
  keywords: string[];
  source: string;
};

export const QUESTIONS: Record<string, Question[]> = {
  rnn: [
    {
      type: "Short explanation",
      prompt: "In one or two sentences, explain why a vanilla RNN struggles to learn long-range dependencies.",
      answer: "During backpropagation through time, gradients are multiplied repeatedly across timesteps. If the recurrent weights are small, gradients shrink exponentially (vanish); if large, they explode. Either way the network cannot reliably propagate error signal across long sequences.",
      keywords: ["vanish", "gradient", "exploding", "backprop", "timestep", "long"],
      source: "Notes — Sequence Models, p. 14",
    },
    {
      type: "Definition recall",
      prompt: "What is a hidden state in a recurrent network, and what role does it play between timesteps?",
      answer: "The hidden state is a vector that summarizes everything the network has seen up to the current timestep. It is passed forward as input alongside the next observation, giving the network a form of memory across the sequence.",
      keywords: ["summary", "memory", "vector", "previous", "input", "passed"],
      source: "Notes — Sequence Models, p. 9",
    },
    {
      type: "Fill in the blank",
      prompt: "An LSTM addresses the vanishing gradient problem by introducing a ___________ that allows gradients to flow largely unchanged across many timesteps.",
      answer: "cell state (or constant error carousel / gated additive pathway)",
      keywords: ["cell state", "carousel", "gate", "additive"],
      source: "Notes — Sequence Models, p. 22",
    },
  ],
  gmm: [
    {
      type: "Application",
      prompt: "You fit a GMM with k=3 components to a dataset and find one component has near-zero mixing weight. What does this suggest, and what is one reasonable response?",
      answer: "The model has effectively decided two components are sufficient — the third is redundant. You could lower k, or use a model selection criterion like BIC to choose k more principled-ly, or initialize from k-means centers to avoid degenerate fits.",
      keywords: ["redundant", "lower k", "BIC", "model selection", "two", "sufficient"],
      source: "Notes — Mixture Models, p. 7",
    },
  ],
  svm: [
    {
      type: "Definition recall",
      prompt: "What does the 'margin' refer to in a support vector machine, and why does maximizing it tend to help generalization?",
      answer: "The margin is the perpendicular distance from the decision boundary to the nearest training points (the support vectors). Maximizing it produces the boundary furthest from any class, which is more robust to noise and tends to generalize better to unseen data.",
      keywords: ["distance", "boundary", "support vector", "nearest", "robust", "generaliz"],
      source: "Notes — Margin Classifiers, p. 4",
    },
  ],
  backprop: [
    {
      type: "Short explanation",
      prompt: "Explain why backpropagation is just the chain rule applied to a computational graph.",
      answer: "Each layer is a composition of functions, so the gradient of the loss with respect to earlier weights decomposes into a product of local Jacobians passed backward through the network. This is precisely the chain rule applied layer by layer.",
      keywords: ["chain rule", "gradient", "Jacobian", "composition", "layer"],
      source: "Hinton — Neural Networks, lect. 3",
    },
  ],
  transformer: [
    {
      type: "Short explanation",
      prompt: "What problem does self-attention solve that recurrent networks struggled with?",
      answer: "Self-attention allows every position in a sequence to directly attend to every other position in a single step, eliminating the vanishing gradient bottleneck of sequential recurrence. Long-range dependencies cost no more than short-range ones.",
      keywords: ["attention", "position", "parallel", "vanishing", "long-range", "recurrence"],
      source: "Notes — Week 4, p. 22",
    },
  ],
};
