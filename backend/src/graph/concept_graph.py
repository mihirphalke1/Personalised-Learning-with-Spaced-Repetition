"""
Concept prerequisite graph for the ASSISTments 2009-2010 SkillBuilder dataset.

Nodes   : unique knowledge components (merged by concept_label, 101 nodes)
Edges   : directed prerequisite relationships A → B  (A must come before B)
Sources : curated K-12 math curriculum taxonomy  +  data-driven temporal ordering

Node attributes
    frequency         total interaction count across all students
    avg_accuracy      mean correctness (0-1) across all interactions
    avg_rt_ms         mean response time in milliseconds
    n_students        distinct students who practised this concept

Edge attributes
    source   'curated' | 'data_driven' | 'both'
    score    prerequisite confidence (1.0 for curated, temporal fraction otherwise)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Domain-knowledge prerequisite edges (exact concept_label strings)
# Each tuple is (prerequisite, concept) — i.e. learn A before B.
# ─────────────────────────────────────────────────────────────────────────────
_CURATED_EDGES: list[tuple[str, str]] = [
    # ── Foundational number sense ─────────────────────────────────────────
    ("Addition Whole Numbers",                  "Rounding"),
    ("Addition Whole Numbers",                  "Estimation"),
    ("Addition Whole Numbers",                  "Mean"),
    ("Subtraction Whole Numbers",               "Range"),
    ("Number Line",                             "Ordering Integers"),
    ("Number Line",                             "Absolute Value"),
    ("Number Line",                             "Midpoint"),

    # ── Number theory ─────────────────────────────────────────────────────
    ("Addition Whole Numbers",                  "Divisibility Rules"),
    ("Divisibility Rules",                      "Greatest Common Factor"),
    ("Divisibility Rules",                      "Least Common Multiple"),
    ("Divisibility Rules",                      "Prime Number"),

    # ── Fractions ─────────────────────────────────────────────────────────
    ("Addition Whole Numbers",                  "Equivalent Fractions"),
    ("Greatest Common Factor",                  "Equivalent Fractions"),
    ("Equivalent Fractions",                    "Ordering Fractions"),
    ("Equivalent Fractions",                    "Addition and Subtraction Fractions"),
    ("Least Common Multiple",                   "Addition and Subtraction Fractions"),
    ("Equivalent Fractions",                    "Multiplication Fractions"),
    ("Multiplication Fractions",                "Division Fractions"),
    ("Equivalent Fractions",                    "Conversion of Fraction Decimals Percents"),

    # ── Decimals ──────────────────────────────────────────────────────────
    ("Ordering Fractions",                      "Ordering Positive Decimals"),
    ("Addition and Subtraction Fractions",      "Addition and Subtraction Positive Decimals"),
    ("Multiplication Fractions",                "Multiplication and Division Positive Decimals"),

    # ── Integers ──────────────────────────────────────────────────────────
    ("Number Line",                             "Addition and Subtraction Integers"),
    ("Addition Whole Numbers",                  "Addition and Subtraction Integers"),
    ("Subtraction Whole Numbers",               "Addition and Subtraction Integers"),
    ("Multiplication Fractions",                "Multiplication and Division Integers"),

    # ── Percents ──────────────────────────────────────────────────────────
    ("Conversion of Fraction Decimals Percents", "Percents"),
    ("Percents",                                "Finding Percents"),
    ("Finding Percents",                        "Percent Discount"),
    ("Percents",                                "Percent Of"),
    ("Percents",                                "Circle Graph"),

    # ── Proportional reasoning ────────────────────────────────────────────
    ("Division Fractions",                      "Proportion"),
    ("Proportion",                              "Rate"),
    ("Rate",                                    "Unit Rate"),
    ("Proportion",                              "Scale Factor"),
    ("Scale Factor",                            "Calculations with Similar Figures"),
    ("Calculations with Similar Figures",       "Effect of Changing Dimensions of a Shape Prportionally"),
    ("Proportion",                              "Unit Conversion Within a System"),

    # ── Powers and roots ──────────────────────────────────────────────────
    ("Multiplication and Division Integers",    "Exponents"),
    ("Exponents",                               "Square Root"),
    ("Exponents",                               "Scientific Notation"),
    ("Exponents",                               "Simplifying Expressions positive exponents"),

    # ── Order of operations ───────────────────────────────────────────────
    ("Addition and Subtraction Integers",       "Order of Operations +,-,/,* () positive reals"),
    ("Multiplication and Division Integers",    "Order of Operations +,-,/,* () positive reals"),
    ("Order of Operations +,-,/,* () positive reals", "Order of Operations All"),

    # ── Algebra ───────────────────────────────────────────────────────────
    ("Order of Operations All",                 "Algebraic Simplification"),
    ("Algebraic Simplification",                "Distributive Property"),
    ("Algebraic Simplification",                "Algebraic Solving"),
    ("Algebraic Solving",                       "Equation Solving Two or Fewer Steps"),
    ("Equation Solving Two or Fewer Steps",     "Equation Solving More Than Two Steps"),
    ("Equation Solving Two or Fewer Steps",     "Solving for a variable"),
    ("Equation Solving Two or Fewer Steps",     "Choose an Equation from Given Information"),
    ("Algebraic Simplification",                "Parts of a Polyomial, Terms, Coefficient, Monomial, Exponent, Variable"),
    ("Simplifying Expressions positive exponents", "Parts of a Polyomial, Terms, Coefficient, Monomial, Exponent, Variable"),
    ("Parts of a Polyomial, Terms, Coefficient, Monomial, Exponent, Variable", "Polynomial Factors"),
    ("Polynomial Factors",                      "Quadratic Formula to Solve Quadratic Equation"),

    # ── Linear equations ──────────────────────────────────────────────────
    ("Equation Solving Two or Fewer Steps",     "Write Linear Equation from Graph"),
    ("Write Linear Equation from Graph",        "Write Linear Equation from Ordered Pairs"),
    ("Write Linear Equation from Graph",        "Write Linear Equation from Situation"),
    ("Write Linear Equation from Ordered Pairs", "Finding Slope from Ordered Pairs"),
    ("Finding Slope from Ordered Pairs",        "Finding Slope From Equation"),
    ("Finding Slope From Equation",             "Finding Slope From Situation"),
    ("Finding Slope From Equation",             "Recognize Linear Pattern"),
    ("Recognize Linear Pattern",                "Recognize Quadratic Pattern"),
    ("Equation Solving Two or Fewer Steps",     "Solving Systems of Linear Equations"),
    ("Write Linear Equation from Graph",        "Solving Systems of Linear Equations by Graphing"),

    # ── Geometry: angles ──────────────────────────────────────────────────
    ("Angles - Obtuse, Acute, and Right",       "Complementary and Supplementary Angles"),
    ("Complementary and Supplementary Angles",  "Interior Angles Triangle"),
    ("Interior Angles Triangle",                "Interior Angles Figures with More than 3 Sides"),
    ("Complementary and Supplementary Angles",  "Angles on Parallel Lines Cut by a Transversal"),
    ("Interior Angles Triangle",                "Congruence"),

    # ── Geometry: measurement and area ────────────────────────────────────
    ("Reading a Ruler or Scale",                "Perimeter of a Polygon"),
    ("Perimeter of a Polygon",                  "Area Rectangle"),
    ("Area Rectangle",                          "Area Triangle"),
    ("Area Rectangle",                          "Area Parallelogram"),
    ("Area Triangle",                           "Area Trapezoid"),
    ("Area Parallelogram",                      "Area Trapezoid"),
    ("Area Rectangle",                          "Area Circle"),
    ("Area Circle",                             "Circumference"),
    ("Area Triangle",                           "Area Irregular Figure"),
    ("Area Rectangle",                          "Surface Area Rectangular Prism"),
    ("Area Circle",                             "Surface Area Cylinder"),
    ("Area Rectangle",                          "Volume Rectangular Prism"),
    ("Area Circle",                             "Volume Cylinder"),
    ("Volume Cylinder",                         "Volume Sphere"),
    ("Area Rectangle",                          "Pythagorean Theorem"),
    ("Area Rectangle",                          "Nets of 3D Figures"),

    # ── Statistics ────────────────────────────────────────────────────────
    ("Table",                                   "Stem and Leaf Plot"),
    ("Table",                                   "Histogram as Table or Graph"),
    ("Table",                                   "Scatter Plot"),
    ("Table",                                   "Interpreting Coordinate Graphs"),
    ("Ordering Integers",                       "Median"),
    ("Median",                                  "Box and Whisker"),

    # ── Probability ───────────────────────────────────────────────────────
    ("Equivalent Fractions",                    "Probability of a Single Event"),
    ("Probability of a Single Event",           "Probability of Two Distinct Events"),
    ("Probability of a Single Event",           "Venn Diagram"),
    ("Multiplication and Division Integers",    "Counting Methods"),
    ("Probability of a Single Event",           "D.4.8-understanding-concept-of-probabilities"),

    # ── Patterns ──────────────────────────────────────────────────────────
    ("Table",                                   "Pattern Finding"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Data-driven edge mining
# ─────────────────────────────────────────────────────────────────────────────

def _mine_edges(
    df: pd.DataFrame,
    min_students: int = 30,
    score_threshold: float = 0.75,
) -> list[tuple[str, str, float, int]]:
    """Return (A, B, score, n_students) where A precedes B for ≥ score_threshold
    fraction of students who encountered both concepts."""
    df_s = df.sort_values("timestamp")
    first_enc = (
        df_s.groupby(["student_id", "concept_label"])["timestamp"]
        .min()
        .unstack()
    )
    labels = first_enc.columns.tolist()
    edges: list[tuple[str, str, float, int]] = []
    for i, A in enumerate(labels):
        col_a = first_enc[A]
        for j, B in enumerate(labels):
            if i == j:
                continue
            col_b = first_enc[B]
            mask = col_a.notna() & col_b.notna()
            n = int(mask.sum())
            if n < min_students:
                continue
            score = float((col_a[mask] < col_b[mask]).mean())
            if score >= score_threshold:
                edges.append((A, B, score, n))
    logger.info("Data-driven mining: %d candidate edges (threshold=%.2f, min_students=%d)",
                len(edges), score_threshold, min_students)
    return edges


# ─────────────────────────────────────────────────────────────────────────────
# Greedy DAG assembly + transitive reduction
# ─────────────────────────────────────────────────────────────────────────────

def _build_dag(
    nodes: list[str],
    curated: list[tuple[str, str]],
    data_driven: list[tuple[str, str, float, int]],
) -> nx.DiGraph:
    """Build a prerequisite DAG in two phases.

    Phase 1  Build the curated-only DAG and apply transitive reduction.
             Identify its root nodes (no incoming curated edges) — these
             represent foundational concepts that should not acquire
             data-driven predecessors.

    Phase 2  Augment with data-driven edges, but only for concept pairs
             that are *not* already connected by any curated path (avoids
             spuriously extending existing chains due to fixed curriculum
             sequencing in the dataset).  Roots are protected.
    """
    label_set = set(nodes)

    # ── Phase 1: curated DAG ──────────────────────────────────────────────
    g_cur = nx.DiGraph()
    g_cur.add_nodes_from(nodes)
    for u, v in curated:
        if u in label_set and v in label_set:
            g_cur.add_edge(u, v)
            if not nx.is_directed_acyclic_graph(g_cur):
                g_cur.remove_edge(u, v)
                logger.debug("Curated cycle skipped: %s → %s", u, v)

    tr_cur = nx.transitive_reduction(g_cur)
    nx.set_edge_attributes(tr_cur, "curated", "source")
    nx.set_edge_attributes(tr_cur, 1.0, "score")

    # Root nodes: no incoming curated edge (foundational concepts).
    curated_roots: set[str] = {n for n in nodes if tr_cur.in_degree(n) == 0}
    logger.info("Curated DAG: %d edges, %d root nodes", tr_cur.number_of_edges(), len(curated_roots))

    # ── Phase 2: data-driven augmentation ────────────────────────────────
    # Add data-driven edges only where the SOURCE is a curated leaf node
    # (no outgoing curated edges), allowing the topology to extend the "tips"
    # of the curated taxonomy with empirically observed transitions.
    # Bridging two fully-connected curated branches would encode curriculum
    # sequence order, not prerequisite necessity.
    combined = tr_cur.copy()
    curated_leaves: set[str] = {n for n in nodes if tr_cur.out_degree(n) == 0}
    curated_tc = nx.transitive_closure(tr_cur, reflexive=False)

    for u, v, score, _ in sorted(data_driven, key=lambda x: -x[2]):
        if u not in label_set or v not in label_set:
            continue
        # Source must be a curated leaf (unknown dependents).
        if u not in curated_leaves:
            continue
        # Never give a curated root a data-driven predecessor.
        if v in curated_roots:
            continue
        # Skip if curated already implies any path between the pair.
        if curated_tc.has_edge(u, v) or curated_tc.has_edge(v, u):
            continue
        combined.add_edge(u, v)
        if not nx.is_directed_acyclic_graph(combined):
            combined.remove_edge(u, v)
        else:
            combined[u][v]["source"] = "data_driven"
            combined[u][v]["score"]  = score
            # Once u has a data-driven outgoing edge, it's no longer a leaf;
            # remove from the set so further edges from u don't chain spuriously.
            curated_leaves.discard(u)

    # ── Phase 3: final transitive reduction ───────────────────────────────
    tr_final = nx.transitive_reduction(combined)
    for u, v in tr_final.edges():
        src   = combined[u][v].get("source", "data_driven") if combined.has_edge(u, v) else "data_driven"
        score = combined[u][v].get("score", 0.0)            if combined.has_edge(u, v) else 0.0
        tr_final[u][v]["source"] = src
        tr_final[u][v]["score"]  = score

    logger.info(
        "DAG: curated=%d  +data_driven=%d  → after transitive reduction: %d edges",
        sum(1 for _, _, d in tr_final.edges(data=True) if d.get("source") == "curated"),
        sum(1 for _, _, d in tr_final.edges(data=True) if d.get("source") != "curated"),
        tr_final.number_of_edges(),
    )
    return tr_final


# ─────────────────────────────────────────────────────────────────────────────
# Node features
# ─────────────────────────────────────────────────────────────────────────────

def _compute_node_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame indexed by concept_label with per-concept statistics."""
    return df.groupby("concept_label").agg(
        frequency=("correct", "count"),
        avg_accuracy=("correct", "mean"),
        avg_rt_ms=("response_time_ms", "mean"),
        n_students=("student_id", "nunique"),
    ).round(4)


# ─────────────────────────────────────────────────────────────────────────────
# Depth computation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_depth(g: nx.DiGraph) -> dict[str, int]:
    """Return prerequisite depth for each node (root = 0, longest-path depth)."""
    depth: dict[str, int] = {}
    for node in nx.topological_sort(g):
        preds = list(g.predecessors(node))
        depth[node] = 0 if not preds else max(depth[p] for p in preds) + 1
    return depth


# ─────────────────────────────────────────────────────────────────────────────
# ConceptGraph class
# ─────────────────────────────────────────────────────────────────────────────

class ConceptGraph:
    """Directed prerequisite graph over ASSISTments knowledge components."""

    def __init__(
        self,
        graph: nx.DiGraph,
        node_features: pd.DataFrame,
    ) -> None:
        self.graph = graph
        self.node_features = node_features
        self._depth: dict[str, int] = _compute_depth(graph)

    # ── Construction ─────────────────────────────────────────────────────

    @classmethod
    def from_interactions(
        cls,
        df: pd.DataFrame,
        min_edge_students: int = 30,
        edge_score_threshold: float = 0.75,
    ) -> "ConceptGraph":
        """Build the concept graph from a normalised interactions DataFrame."""
        labels = sorted(df["concept_label"].unique().tolist())
        logger.info("Building concept graph over %d nodes …", len(labels))

        # Validate curated edge labels.
        label_set = set(labels)
        bad = [(u, v) for u, v in _CURATED_EDGES
               if u not in label_set or v not in label_set]
        if bad:
            logger.warning("Curated edges with unknown labels (skipped): %s", bad)
        valid_curated = [(u, v) for u, v in _CURATED_EDGES
                         if u in label_set and v in label_set]

        # Mine data-driven edges.
        dd_edges = _mine_edges(df, min_edge_students, edge_score_threshold)

        # Build DAG.
        graph = _build_dag(labels, valid_curated, dd_edges)

        # Compute node features.
        features = _compute_node_features(df)

        # Attach features to graph nodes.
        for label in labels:
            if label in features.index:
                row = features.loc[label]
                graph.nodes[label].update(row.to_dict())

        logger.info(
            "ConceptGraph ready: %d nodes, %d edges, max depth %d",
            graph.number_of_nodes(),
            graph.number_of_edges(),
            max(_compute_depth(graph).values(), default=0),
        )
        return cls(graph, features)

    # ── Serialisation ─────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Pickle the ConceptGraph to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("ConceptGraph saved → %s", path)

    @classmethod
    def load(cls, path: Path | str) -> "ConceptGraph":
        """Load a pickled ConceptGraph."""
        with open(Path(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is {type(obj)}, expected ConceptGraph")
        logger.info("ConceptGraph loaded ← %s", path)
        return obj

    # ── Statistics ────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return a dictionary of graph statistics."""
        g = self.graph
        depths = list(self._depth.values())
        in_deg  = [d for _, d in g.in_degree()]
        out_deg = [d for _, d in g.out_degree()]

        curated_count  = sum(1 for u, v, d in g.edges(data=True)
                             if d.get("source") in ("curated", "both"))
        dd_count       = sum(1 for u, v, d in g.edges(data=True)
                             if d.get("source") in ("data_driven", "both"))

        root_nodes = [n for n, d in g.in_degree() if d == 0]
        leaf_nodes = [n for n, d in g.out_degree() if d == 0]

        return {
            "n_nodes":            g.number_of_nodes(),
            "n_edges":            g.number_of_edges(),
            "density":            round(nx.density(g), 5),
            "n_roots":            len(root_nodes),
            "n_leaves":           len(leaf_nodes),
            "max_depth":          max(depths, default=0),
            "mean_depth":         round(float(np.mean(depths)), 2),
            "edges_curated":      curated_count,
            "edges_data_driven":  dd_count,
            "avg_in_degree":      round(float(np.mean(in_deg)), 2),
            "avg_out_degree":     round(float(np.mean(out_deg)), 2),
            "max_in_degree":      max(in_deg, default=0),
            "max_out_degree":     max(out_deg, default=0),
            "root_nodes":         root_nodes,
            "leaf_nodes":         leaf_nodes,
        }

    def print_stats(self) -> None:
        """Print a human-readable summary of the graph."""
        s = self.stats()
        print("═" * 56)
        print("  ConceptGraph — ASSISTments 2009-2010 SkillBuilder")
        print("═" * 56)
        print(f"  Nodes (knowledge components) : {s['n_nodes']}")
        print(f"  Edges (prerequisite links)   : {s['n_edges']}")
        print(f"    └─ from curated taxonomy   : {s['edges_curated']}")
        print(f"    └─ from interaction data   : {s['edges_data_driven']}")
        print(f"  Graph density                : {s['density']:.5f}")
        print(f"  Root concepts (no prereqs)   : {s['n_roots']}")
        print(f"  Leaf concepts (no dependents): {s['n_leaves']}")
        print(f"  Max prerequisite depth       : {s['max_depth']}")
        print(f"  Mean prerequisite depth      : {s['mean_depth']}")
        print(f"  In-degree  avg / max         : {s['avg_in_degree']} / {s['max_in_degree']}")
        print(f"  Out-degree avg / max         : {s['avg_out_degree']} / {s['max_out_degree']}")
        print()
        print("  Root concepts:")
        for n in sorted(s["root_nodes"]):
            print(f"    • {n}")
        print()

        print("  Top 10 concepts by frequency:")
        top = self.node_features.sort_values("frequency", ascending=False).head(10)
        for label, row in top.iterrows():
            depth = self._depth.get(label, -1)
            print(f"    [{depth:2d}] {label:<50s} "
                  f"n={int(row['frequency']):6,d}  acc={row['avg_accuracy']:.2f}")
        print("═" * 56)

    # ── Visualisation ─────────────────────────────────────────────────────

    def plot_stats(self, save_path: Path | str | None = None) -> None:
        """Four-panel figure: degree distribution, depth, accuracy, frequency."""
        g = self.graph
        in_deg  = [d for _, d in g.in_degree()]
        out_deg = [d for _, d in g.out_degree()]
        depths  = list(self._depth.values())

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle("ConceptGraph — ASSISTments 2009-2010 SkillBuilder", fontsize=13)

        # ── Panel 1: degree distribution ─────────────────────────────────
        ax = axes[0, 0]
        max_deg = max(max(in_deg, default=0), max(out_deg, default=0))
        bins = range(0, max_deg + 2)
        ax.hist(in_deg,  bins=bins, alpha=0.7, label="In-degree (# prerequisites)", color="#4C72B0")
        ax.hist(out_deg, bins=bins, alpha=0.7, label="Out-degree (# dependents)",   color="#DD8452")
        ax.set_xlabel("Degree")
        ax.set_ylabel("Number of concepts")
        ax.set_title("Degree Distribution")
        ax.legend(fontsize=8)

        # ── Panel 2: prerequisite depth ───────────────────────────────────
        ax = axes[0, 1]
        ax.hist(depths, bins=range(0, max(depths, default=1) + 2),
                color="#55A868", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Prerequisite depth (longest chain from a root)")
        ax.set_ylabel("Number of concepts")
        ax.set_title("Prerequisite Depth Distribution")

        # ── Panel 3: average accuracy per concept ─────────────────────────
        ax = axes[1, 0]
        acc = self.node_features["avg_accuracy"].dropna()
        ax.hist(acc, bins=20, color="#C44E52", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Average accuracy (across all students)")
        ax.set_ylabel("Number of concepts")
        ax.set_title("Per-Concept Average Accuracy")
        ax.axvline(acc.mean(), color="black", linestyle="--", linewidth=1,
                   label=f"Mean: {acc.mean():.2f}")
        ax.legend(fontsize=8)

        # ── Panel 4: interaction frequency (log) ─────────────────────────
        ax = axes[1, 1]
        freq = self.node_features["frequency"].dropna()
        ax.hist(np.log10(freq + 1), bins=20, color="#8172B2", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("log₁₀(interaction count)")
        ax.set_ylabel("Number of concepts")
        ax.set_title("Per-Concept Interaction Frequency (log scale)")

        plt.tight_layout()

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Stats figure saved → %s", save_path)

        plt.show()

    # ── PyG export ────────────────────────────────────────────────────────

    def to_pyg(self) -> "torch_geometric.data.Data":  # type: ignore[name-defined]
        """Convert to a PyTorch Geometric Data object.

        Node features (x): [frequency_norm, avg_accuracy, avg_rt_norm]
        Edge index        : prerequisite edges as (2, E) LongTensor
        """
        import torch
        from torch_geometric.data import Data

        g = self.graph
        nodes = sorted(g.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}

        feat = self.node_features.reindex(nodes)
        freq_norm = (feat["frequency"] / feat["frequency"].max()).fillna(0).values
        acc       = feat["avg_accuracy"].fillna(feat["avg_accuracy"].median()).values
        rt_norm   = (feat["avg_rt_ms"] / feat["avg_rt_ms"].max()).fillna(0).values

        x = torch.tensor(
            np.stack([freq_norm, acc, rt_norm], axis=1), dtype=torch.float
        )

        src = [node_idx[u] for u, v in g.edges()]
        dst = [node_idx[v] for u, v in g.edges()]
        edge_index = torch.tensor([src, dst], dtype=torch.long)

        data = Data(x=x, edge_index=edge_index)
        data.node_labels  = nodes
        data.label_to_idx = node_idx
        return data
