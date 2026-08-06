#!/usr/bin/env python
"""
Phase 3 (v6) — fit the DSR/FSRS memory model on real Anki review logs.

Anki is the one dataset where forgetting is a strong signal (its scheduler creates
near-threshold reviews), and it has exactly what FSRS needs: real elapsed
intervals (`delta_t`, days) and real grades (`review_rating`, 1–4).  This is the
decisive test of the whole real-timestamp premise: does a memory model that tracks
per-card *stability* beat a plain difficulty prior on held-out recall — the thing
that FAILED on Duolingo (where a difficulty prior won, AUC 0.61 vs 0.53)?

Data: open-spaced-repetition/fsrs-dataset (float-delta-t), 71 collections.  Schema:
  review_time (epoch ms) · card_id · i (review #) · delta_t (days) · review_rating
  (1–4) · y (1=recalled, 0=lapse).

Method — differentiable FSRS-5 replay over per-(collection, card) trajectories,
predicting y from R=(1+F·delta_t/S)^DECAY with S,D updated per rating.  Split each
collection chronologically 80/20 (fit loss on train reviews, AUC on held-out
reviews).  Compared: fitted FSRS · default FSRS · per-card difficulty prior.

Output: results/anki_fit_eval_v6.csv, results/anki_dsr_weights_v6.json
Usage:  python scripts/fit_anki.py [--data-dir data/raw/anki_full] [--epochs 300]
"""

from __future__ import annotations

import argparse, glob, json, logging, math, sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

from src.baselines.fsrs import FSRS5_DEFAULT_W, _DECAY, _FACTOR

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()
MAX_REVIEWS = 30
_SMIN, _SMAX = 0.01, 36500.0


def load_anki(data_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(data_dir / "**/*.tsv"), recursive=True))
    frames = []
    for uid, f in enumerate(files):
        d = pd.read_csv(f, sep="\t")
        d["user_id"] = uid
        frames.append(d[["user_id", "card_id", "review_time", "i", "delta_t", "review_rating", "y"]])
    df = pd.concat(frames, ignore_index=True)
    return df


def build_traj(df):
    """Per (user, card) trajectory: rating, delta_t, y, is_test, and card_id per row."""
    df = df.sort_values(["user_id", "card_id", "review_time"])
    G, DT, Y, TE, V, CARD = [], [], [], [], [], []
    for (_, cid), grp in df.groupby(["user_id", "card_id"], sort=False):
        if len(grp) < 2:
            continue
        g = grp["review_rating"].clip(1, 4).to_numpy()
        dt = grp["delta_t"].clip(lower=0).to_numpy().astype(np.float32)
        y = grp["y"].to_numpy().astype(np.float32)
        te = grp["is_test"].to_numpy().astype(np.float32)
        g, dt, y, te = g[-MAX_REVIEWS:], dt[-MAX_REVIEWS:], y[-MAX_REVIEWS:], te[-MAX_REVIEWS:]
        n = len(g); pad = MAX_REVIEWS - n
        G.append(list(g) + [0]*pad); DT.append(list(dt) + [0.0]*pad)
        Y.append(list(y) + [0.0]*pad); TE.append(list(te) + [0.0]*pad)
        V.append([1]*n + [0]*pad); CARD.append(cid)
    return (np.array(G), np.array(DT, np.float32), np.array(Y, np.float32),
            np.array(TE, np.float32), np.array(V, np.float32), np.array(CARD))


def fsrs_replay(w, G, DT, V):
    """Differentiable FSRS-5 replay → predicted recall R at each review position."""
    N, T = G.shape
    S = torch.ones(N); D = torch.ones(N) * 5.0
    D0_easy = torch.clamp(w[4] - torch.exp(w[5]*3.0) + 1.0, 1.0, 10.0)
    probs = torch.zeros(N, T); pmask = torch.zeros(N, T)
    for t in range(T):
        g = G[:, t]; v = V[:, t] > 0; gi = torch.clamp(g-1, 0, 3)
        if t == 0:
            S = torch.where(v, torch.clamp(w[gi], _SMIN, _SMAX), S)
            D = torch.where(v, torch.clamp(w[4]-torch.exp(w[5]*(g.float()-1))+1, 1, 10), D)
            continue
        R = torch.clamp(torch.pow(1.0 + _FACTOR*DT[:, t]/torch.clamp(S, _SMIN, _SMAX), _DECAY), 1e-6, 1-1e-6)
        probs[:, t] = R; pmask[:, t] = v.float()
        dd = -w[6]*(g.float()-3.0)
        D_new = torch.clamp(w[7]*D0_easy + (1-w[7])*(D + dd*(10-D)/9), 1, 10)
        hard = torch.where(g == 2, w[15], torch.ones_like(S)); easy = torch.where(g == 4, w[16], torch.ones_like(S))
        S_succ = S*(1 + torch.exp(w[8])*(11-D)*torch.pow(torch.clamp(S,_SMIN,_SMAX),-w[9])*(torch.exp(w[10]*(1-R))-1)*hard*easy)
        S_lapse = torch.minimum(w[11]*torch.pow(torch.clamp(D,1,10),-w[12])*(torch.pow(S+1,w[13])-1)*torch.exp(w[14]*(1-R)), S)
        S_new = torch.clamp(torch.where(g == 1, S_lapse, S_succ), _SMIN, _SMAX)
        S = torch.where(v, S_new, S); D = torch.where(v, D_new, D)
    return probs, pmask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=_BACKEND / "data/raw/anki_sample/dl")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    results_dir = _BACKEND / "results"

    log.info("Loading Anki collections from %s …", args.data_dir)
    df = load_anki(args.data_dir)
    log.info("  %d reviews, %d collections, %d cards, recall %.3f",
             len(df), df.user_id.nunique(), df.card_id.nunique(), df.y.mean())

    # per-collection chronological 80/20 split
    df = df.sort_values(["user_id", "review_time"])
    df["rank"] = df.groupby("user_id").cumcount()
    df["n_u"] = df.groupby("user_id")["review_time"].transform("size")
    df["is_test"] = (df["rank"] >= 0.8 * df["n_u"]).astype(int)

    # difficulty prior from train reviews
    card_prior = df[df.is_test == 0].groupby("card_id")["y"].mean().to_dict()
    global_prior = float(df[df.is_test == 0]["y"].mean())

    G, DT, Y, TE, V, CARD = build_traj(df)
    log.info("  %d (collection,card) trajectories", len(G))
    Gt, DTt, Yt, TEt, Vt = (torch.tensor(G), torch.tensor(DT), torch.tensor(Y), torch.tensor(TE), torch.tensor(V))
    train_mask = Vt.bool() & (TEt < 0.5)   # fit loss on train-review positions only

    w = torch.tensor(FSRS5_DEFAULT_W, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w], lr=args.lr); bce = torch.nn.BCELoss(reduction="none")
    log.info("Fitting FSRS weights on Anki (%d epochs) …", args.epochs)
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        probs, pmask = fsrs_replay(w, Gt, DTt, Vt)
        m = (pmask.bool() & train_mask).float()
        loss = (bce(probs.clamp(1e-6, 1-1e-6), Yt) * m).sum() / m.sum()
        loss.backward(); opt.step()
        if ep % 50 == 0 or ep == 1:
            log.info("  epoch %3d/%d  train BCE=%.4f", ep, args.epochs, loss.item())
    fitted_w = [float(x) for x in w.detach().numpy()]
    (results_dir / "anki_dsr_weights_v6.json").write_text(json.dumps({"w": fitted_w}, indent=2))

    # ── Held-out eval on test-review positions (single shared mask) ─────────
    _, pmask = fsrs_replay(torch.tensor(FSRS5_DEFAULT_W, dtype=torch.float32), Gt, DTt, Vt)
    sel = (pmask.bool() & Vt.bool() & (TEt > 0.5))     # pmask is weight-independent
    y_te = Yt[sel].numpy()

    def auc_for(weights):
        probs, _ = fsrs_replay(torch.tensor(weights, dtype=torch.float32), Gt, DTt, Vt)
        return float(roc_auc_score(y_te, probs[sel].detach().numpy()))

    # difficulty prior broadcast per trajectory (constant per card), same mask
    prior_col = np.array([card_prior.get(c, global_prior) for c in CARD], dtype=np.float32)
    Rprior_2d = torch.tensor(np.repeat(prior_col[:, None], G.shape[1], axis=1))
    Rprior = Rprior_2d[sel].numpy()

    auc_fit = auc_for(fitted_w); auc_def = auc_for(FSRS5_DEFAULT_W)
    auc_prior = float(roc_auc_score(y_te, Rprior)) if len(np.unique(y_te)) > 1 else float("nan")

    rows = [{"model": "FSRS-fitted", "heldout_auc": round(auc_fit, 4)},
            {"model": "FSRS-default", "heldout_auc": round(auc_def, 4)},
            {"model": "difficulty-prior", "heldout_auc": round(auc_prior, 4)}]
    pd.DataFrame(rows).to_csv(results_dir / "anki_fit_eval_v6.csv", index=False)
    print("\n" + "=" * 58)
    print("PHASE 3 — Anki DSR fit (held-out recall AUC)")
    print("=" * 58)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"  base recall {global_prior:.3f}  ·  (Duolingo: prior 0.61 BEAT forgetting 0.53)")
    print("=" * 58)


if __name__ == "__main__":
    main()
