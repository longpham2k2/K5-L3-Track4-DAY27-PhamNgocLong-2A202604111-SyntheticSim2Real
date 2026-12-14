"""ST1 · Hiệu chỉnh ngưỡng lọc Label Trust (min_iou, min_score) từ tập kiểm tay."""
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


def eval_cp5_with_trust(
    pack,
    min_iou: float,
    min_score: float,
) -> dict:
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_trust, rep = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    aq = label_trust.audit_filter_quality(keep_trust, G["audit_mask"], G["audit_is_clean"])
    keep_gen, _ = curation.dedup_and_decontaminate(G["emb"], keep_trust, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], csy])

    rows = []
    for alpha in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": alpha,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })

    sel = mixing.select_mix_ratio(rows, max_day_drop=0.04)
    return {
        "min_iou": min_iou,
        "min_score": min_score,
        "kept_trust": rep["kept"],
        "kept_after_dedup": int(np.sum(keep_gen)),
        "clean_precision_kept": aq["clean_precision_kept"],
        "dirty_rejection_recall": aq["dirty_rejection_recall"],
        "selected_alpha": sel["selected_alpha"],
        "night_rain_recall": sel["selected_night_rain_recall"],
        "day_clear_f1": sel["selected_day_clear_f1"],
    }


def main() -> None:
    pack = load_pack(ROOT / "data" / "my_data")
    G = pack.gen

    iou_grid = np.round(np.arange(0.40, 0.76, 0.05), 2)
    score_grid = np.round(np.arange(0.35, 0.71, 0.05), 2)

    candidates: list[dict] = []
    for iou in iou_grid:
        for sc in score_grid:
            keep, rep = label_trust.filter_label_trust(
                G, min_iou=float(iou), min_score=float(sc), max_ghosts=0
            )
            aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            if aq["clean_precision_kept"] >= 0.98:
                candidates.append({
                    "min_iou": float(iou),
                    "min_score": float(sc),
                    "kept": rep["kept"],
                    "clean_precision_kept": aq["clean_precision_kept"],
                    "dirty_rejection_recall": aq["dirty_rejection_recall"],
                })

    best = max(
        candidates,
        key=lambda c: (c["kept"], c["clean_precision_kept"], c["min_iou"] + c["min_score"]),
    )
    default_res = eval_cp5_with_trust(pack, min_iou=0.60, min_score=0.55)
    tuned_res = eval_cp5_with_trust(pack, min_iou=best["min_iou"], min_score=best["min_score"])

    print(f"Grid combinations meeting clean_precision_kept >= 0.98: {len(candidates)}")
    print("Default (0.60, 0.55):", default_res)
    print("Tuned   (best):", tuned_res)
    delta_nr = tuned_res["night_rain_recall"] - default_res["night_rain_recall"]
    print(f"Delta night_rain_recall: {delta_nr:+.6f}")


if __name__ == "__main__":
    main()
