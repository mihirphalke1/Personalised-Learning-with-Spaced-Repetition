export interface Edge {
  source: string;
  target: string;
  weight: number;
}

export const EDGES: Edge[] = [
  // Foundations → others
  { source: "lin-alg",    target: "lin-reg",    weight: 0.9 },
  { source: "lin-alg",    target: "pca",        weight: 0.95 },
  { source: "lin-alg",    target: "perceptron", weight: 0.8 },
  { source: "lin-alg",    target: "svm",        weight: 0.85 },
  { source: "lin-alg",    target: "knn",        weight: 0.6 },
  { source: "lin-alg",    target: "kmeans",     weight: 0.7 },
  { source: "lin-alg",    target: "backprop",   weight: 0.75 },
  { source: "calculus",   target: "backprop",   weight: 0.95 },
  { source: "calculus",   target: "lin-reg",    weight: 0.85 },
  { source: "calculus",   target: "log-reg",    weight: 0.8 },
  { source: "calculus",   target: "perceptron", weight: 0.7 },
  { source: "prob",       target: "log-reg",    weight: 0.85 },
  { source: "prob",       target: "gmm",        weight: 0.9 },
  { source: "prob",       target: "info-theory",weight: 0.9 },
  { source: "prob",       target: "bias-var",   weight: 0.75 },
  { source: "prob",       target: "kmeans",     weight: 0.6 },
  { source: "prob",       target: "pca",        weight: 0.7 },
  { source: "prob",       target: "cv",         weight: 0.7 },
  { source: "prob",       target: "trees",      weight: 0.6 },
  { source: "info-theory",target: "loss",       weight: 0.85 },

  // Supervised
  { source: "lin-reg",    target: "log-reg",    weight: 0.8 },
  { source: "lin-reg",    target: "regular",    weight: 0.7 },
  { source: "log-reg",    target: "svm",        weight: 0.75 },
  { source: "log-reg",    target: "perceptron", weight: 0.6 },
  { source: "trees",      target: "ensembles",  weight: 0.95 },
  { source: "knn",        target: "kmeans",     weight: 0.6 },

  // Unsupervised
  { source: "kmeans",     target: "gmm",        weight: 0.85 },

  // Neural Networks
  { source: "perceptron", target: "backprop",   weight: 0.9 },
  { source: "backprop",   target: "cnn",        weight: 0.9 },
  { source: "backprop",   target: "rnn",        weight: 0.9 },
  { source: "rnn",        target: "transformer",weight: 0.85 },
  { source: "cnn",        target: "transformer",weight: 0.7 },

  // Evaluation
  { source: "loss",       target: "regular",    weight: 0.85 },
  { source: "loss",       target: "backprop",   weight: 0.8 },
  { source: "cv",         target: "bias-var",   weight: 0.8 },
  { source: "bias-var",   target: "regular",    weight: 0.75 },
  { source: "bias-var",   target: "ensembles",  weight: 0.7 },
];

export const EDGES_TUPLE: [string, string][] = EDGES.map(e => [e.source, e.target]);
