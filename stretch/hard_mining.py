"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm 50% ngân sách dữ liệu tổng hợp."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def sweep_alpha_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alphas: tuple[float, ...],
) -> list[dict]:
    rows = []
    for alpha in alphas:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": float(alpha),
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
        })
    return rows


def main() -> None:
    pack = load_pack(ROOT / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # Chuẩn bị kho tổng hợp đã làm sạch (gen + sim_dr)
    keep_trust, _ = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    keep_gen, _ = curation.dedup_and_decontaminate(G["emb"], keep_trust, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], csy])
    n_total = len(cur_y)
    k_half = n_total // 2

    # Chấm điểm độ bất định của det-v1: |p - 0.5| nhỏ nhất
    v1_head = train_detector_head(X_tr, y_tr)
    v1_probs = v1_head.predict_proba(cur_X)
    margin = np.abs(v1_probs - 0.5)

    hard_idx = np.argsort(margin, kind="mergesort")[:k_half]
    rng = np.random.default_rng(42)
    rand_idx = rng.choice(n_total, size=k_half, replace=False)

    alphas = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
    hard_curve = sweep_alpha_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hard_idx], cur_y[hard_idx], alphas)
    rand_curve = sweep_alpha_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[rand_idx], cur_y[rand_idx], alphas)

    print(f"Total curated synth: {n_total} -> keeping 50% ({k_half} samples)")
    print("alpha | rand_NR_rec | hard_NR_rec | rand_DC_F1 | hard_DC_F1")
    for r, h in zip(rand_curve, hard_curve):
        print(
            f"{r['alpha']:5.2f} | {r['night_rain_recall']:11.4f} | {h['night_rain_recall']:11.4f} | "
            f"{r['day_clear_f1']:10.4f} | {h['day_clear_f1']:10.4f}"
        )


if __name__ == "__main__":
    main()
