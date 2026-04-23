export interface ExtractedConcept {
  id: string;
  name: string;
  cluster: string;
  source: string;
  snip: string;
  state: "accepted" | "rejected" | "merged" | "pending";
  duplicateOf?: string;
}

export const EXTRACTED: ExtractedConcept[] = [
  // Foundations
  { id: "lin-alg",     name: "Linear Algebra Review",        cluster: "Foundations",     source: "Hinton — NN for ML · pp. 12-28",  snip: "Matrices as linear maps; eigenvectors reveal invariant directions under transformation.", state: "accepted" },
  { id: "calculus",    name: "Multivariate Calculus",        cluster: "Foundations",     source: "cs229 notes · §2.1",               snip: "Gradient as direction of steepest ascent; Jacobian generalizes to vector-valued functions.", state: "accepted" },
  { id: "prob",        name: "Probability & Statistics",     cluster: "Foundations",     source: "cs229 notes · §3.1-3.4",           snip: "Likelihood measures how well a model explains observed data; priors encode beliefs beforehand.", state: "accepted" },
  { id: "info-theory", name: "Information Theory",           cluster: "Foundations",     source: "Hinton — NN for ML · lect. 4",     snip: "Entropy measures average surprise; cross-entropy penalizes wrong confidence the most.", state: "accepted" },
  { id: "ext-opt",     name: "Convex Optimization",         cluster: "Foundations",     source: "cs229 notes · appendix A",         snip: "A convex region has one global minimum — which is why convex losses are so friendly.", state: "pending" },

  // Supervised
  { id: "lin-reg",     name: "Linear Regression",           cluster: "Supervised",      source: "cs229 notes · lect. 1",            snip: "Fits a hyperplane minimizing squared residuals — closed-form via the normal equations.", state: "accepted" },
  { id: "log-reg",     name: "Logistic Regression",         cluster: "Supervised",      source: "cs229 notes · lect. 2",            snip: "Linear model passed through a sigmoid — outputs class probabilities, trained by MLE.", state: "accepted" },
  { id: "svm",         name: "Support Vector Machines",     cluster: "Supervised",      source: "ISLR ch. 9",                       snip: "Finds the maximum-margin separating hyperplane; kernels let it carve non-linear boundaries.", state: "accepted" },
  { id: "trees",       name: "Decision Trees",              cluster: "Supervised",      source: "cs229 notes · lect. 10",           snip: "Recursive binary splits on features; interpretable but high variance without ensembling.", state: "accepted" },
  { id: "ensembles",   name: "Ensemble Methods",            cluster: "Supervised",      source: "cs229 notes · lect. 10",           snip: "Bagging reduces variance; boosting reduces bias — ensembles often beat any single model.", state: "accepted" },
  { id: "knn",         name: "k-Nearest Neighbors",         cluster: "Supervised",      source: "ISLR ch. 2",                       snip: "Non-parametric — predict by looking at the k closest training points. Curse of dimensionality bites.", state: "pending" },
  { id: "ext-dup-reg", name: "OLS Regression",              cluster: "Supervised",      source: "ISLR ch. 3",                       snip: "Ordinary least squares — essentially what you already have as Linear Regression.", state: "pending", duplicateOf: "lin-reg" },

  // Unsupervised
  { id: "kmeans",      name: "k-Means Clustering",          cluster: "Unsupervised",    source: "cs229 notes · lect. 13",           snip: "Alternates assigning points to nearest centroid and recomputing centroids — Lloyd's algorithm.", state: "accepted" },
  { id: "pca",         name: "Principal Component Analysis",cluster: "Unsupervised",    source: "cs229 notes · lect. 14",           snip: "Projects onto the axes of maximum variance — eigenvectors of the covariance matrix.", state: "accepted" },
  { id: "gmm",         name: "Gaussian Mixture Models",     cluster: "Unsupervised",    source: "cs229 notes · lect. 15",           snip: "Soft k-means — each point belongs probabilistically to every cluster; fitted via EM.", state: "accepted" },

  // Neural Networks
  { id: "perceptron",  name: "Perceptron",                  cluster: "Neural Networks", source: "Hinton — NN for ML · lect. 2",     snip: "Single linear threshold unit — the original neuron. Can't learn XOR alone.", state: "accepted" },
  { id: "backprop",    name: "Backpropagation",             cluster: "Neural Networks", source: "Hinton — NN for ML · lect. 3",     snip: "Chain rule applied backwards through the graph — gives every weight its gradient efficiently.", state: "accepted" },
  { id: "cnn",         name: "Convolutional Networks",      cluster: "Neural Networks", source: "Hinton — NN for ML · lect. 5",     snip: "Weight-sharing via convolution — translation-equivariant features with far fewer parameters.", state: "accepted" },
  { id: "rnn",         name: "Recurrent Networks",          cluster: "Neural Networks", source: "Week 4 notes · p. 9",              snip: "Hidden state threads through time; vanishing gradients make long sequences hard.", state: "accepted" },
  { id: "transformer", name: "Transformers & Attention",    cluster: "Neural Networks", source: "Week 4 notes · p. 22",             snip: "Self-attention replaces recurrence — every position attends to every other in parallel.", state: "accepted" },
  { id: "ext-dropout", name: "Dropout",                     cluster: "Neural Networks", source: "Hinton — NN for ML · lect. 9",     snip: "Stochastic regularizer: randomly zero units during training — like averaging many networks.", state: "pending" },

  // Evaluation
  { id: "loss",        name: "Loss Functions",              cluster: "Evaluation",      source: "cs229 notes · lect. 2",            snip: "MSE for regression, cross-entropy for classification — the training signal itself.", state: "accepted" },
  { id: "regular",     name: "Regularization",              cluster: "Evaluation",      source: "ISLR ch. 6",                       snip: "L1 encourages sparsity, L2 shrinks weights — both trade a little bias for much less variance.", state: "accepted" },
  { id: "cv",          name: "Cross-Validation",            cluster: "Evaluation",      source: "ISLR ch. 5",                       snip: "Rotate which fold serves as the validation set — gives a less noisy estimate of test error.", state: "accepted" },
  { id: "bias-var",    name: "Bias-Variance Tradeoff",      cluster: "Evaluation",      source: "ISLR ch. 2",                       snip: "Total error decomposes into bias², variance, and irreducible noise. Flexible models trade one for the other.", state: "accepted" },
];
