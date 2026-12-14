"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y, dtype=int)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y, dtype=int)
    B = len(ry)

    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(B, dtype=float)

    X_mix = np.vstack([rX, sX])
    y_mix = np.concatenate([ry, sy])
    w_real = np.full(B, 1.0 - alpha, dtype=float)
    w_synth = np.full(len(sy), (alpha * B) / len(sy), dtype=float)
    w_mix = np.concatenate([w_real, w_synth])
    return X_mix, y_mix, w_mix


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")

    def _guard(row: dict) -> float:
        return float(row.get("day_clear_f1", row["day_clear_recall"]))

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_recall = float(base["day_clear_recall"])
    min_allowed_guard = base_guard - max_day_drop

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for r in sweep_rows:
        g = _guard(r)
        rec = float(r["day_clear_recall"])
        if (g + 1e-12 >= min_allowed_guard) and (rec + 1e-12 >= base_recall - max_day_drop):
            eligible.append(r)
        else:
            rejected_alphas.append(float(r["alpha"]))

    if not eligible:
        eligible = [base]

    best_nr = max(float(r["night_rain_recall"]) for r in eligible)
    top = [r for r in eligible if float(r["night_rain_recall"]) >= best_nr - 1e-9]
    best = min(top, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": float(min_allowed_guard),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    sl = np.asarray(slice_ids, dtype=int)
    nr_mask = sl == 3
    dc_mask = sl == 0

    candidates: list[dict] = []
    for th in np.round(np.linspace(0.15, 0.85, 15), 2):
        y_pred = (p >= th).astype(int)

        if np.any(nr_mask):
            y_nr = y[nr_mask]
            p_nr = y_pred[nr_mask]
            tp = int(np.sum((y_nr == 1) & (p_nr == 1)))
            fp = int(np.sum((y_nr == 0) & (p_nr == 1)))
            fn = int(np.sum((y_nr == 1) & (p_nr == 0)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            rec, f1 = 0.0, 0.0

        if np.any(dc_mask):
            y_dc = y[dc_mask]
            p_dc = y_pred[dc_mask]
            dc_fp = int(np.sum((y_dc == 0) & (p_dc == 1)))
            dc_tn = int(np.sum((y_dc == 0) & (p_dc == 0)))
            day_fpr = dc_fp / (dc_fp + dc_tn) if (dc_fp + dc_tn) > 0 else 0.0
        else:
            day_fpr = 0.0

        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(day_fpr),
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best_f1 = max(c["night_rain_f1"] for c in feasible)
        top = [c for c in feasible if c["night_rain_f1"] >= best_f1 - 1e-9]
        return min(top, key=lambda c: abs(c["threshold"] - 0.50))

    min_fpr = min(c["day_clear_fpr"] for c in candidates)
    low_fpr = [c for c in candidates if c["day_clear_fpr"] <= min_fpr + 1e-12]
    best_f1 = max(c["night_rain_f1"] for c in low_fpr)
    top = [c for c in low_fpr if c["night_rain_f1"] >= best_f1 - 1e-9]
    return min(top, key=lambda c: abs(c["threshold"] - 0.50))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    rX_tr = np.asarray(real_train_X, dtype=float)
    ry_tr = np.asarray(real_train_y, dtype=int)
    rX_va = np.asarray(real_val_X, dtype=float)
    ry_va = np.asarray(real_val_y, dtype=int)
    sl_va = np.asarray(real_val_slices, dtype=int)
    unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)
    d_dim = rX_tr.shape[1]

    # 1. Lọc dữ liệu AI sinh (Label Trust + Decontamination + Near-Dedup)
    keep_trust, _ = label_trust.filter_label_trust(
        gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0
    )
    keep_gen, _ = curation.dedup_and_decontaminate(
        gen_pack["emb"], keep_trust, rX_va, dup_thresh=0.95, leak_thresh=0.95
    )
    if int(np.sum(keep_gen)) > 0:
        gen_X = np.asarray(gen_pack["emb"][keep_gen], dtype=float)
        gen_y = np.asarray(gen_pack["label"][keep_gen], dtype=int)
    else:
        gen_X = np.empty((0, d_dim), dtype=float)
        gen_y = np.empty(0, dtype=int)

    # 2. Làm sạch Sim + Targeted Domain Randomization
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(csX) > 0 and len(unlabeled_nr) > 0:
        gap_stats = sim_adapt.estimate_real_gap(csX, unlabeled_nr)
        sim_dr = sim_adapt.apply_targeted_dr(csX, gap_stats, seed=12, jitter_range=0.15)
    else:
        sim_dr = csX

    if len(gen_X) > 0 and len(sim_dr) > 0:
        synth_X = np.vstack([gen_X, sim_dr])
        synth_y = np.concatenate([gen_y, csy])
    elif len(gen_X) > 0:
        synth_X, synth_y = gen_X, gen_y
    else:
        synth_X, synth_y = sim_dr, csy

    # 3. Baseline để đặt ngưỡng bảo vệ day_clear_f1 (chừa biên an toàn 0.020 < 0.025)
    m_base = train_detector_head(rX_tr, ry_tr)
    sm_base = audit.slice_metrics(ry_va, m_base.predict_proba(rX_va), sl_va, threshold=0.5)
    base_dc_f1 = sm_base["per_slice"]["day_clear"]["f1"]
    min_dc_f1 = base_dc_f1 - 0.020

    def _best_temp_calibration(w_vec: np.ndarray, b_val: float, th_val: float) -> tuple[np.ndarray, float, float, float]:
        logits_va = rX_va @ w_vec + b_val
        th_clipped = float(np.clip(th_val, 1e-4, 1.0 - 1e-4))
        logit_th = float(np.log(th_clipped / (1.0 - th_clipped)))
        best_ece = float("inf")
        best_res = (w_vec, b_val, th_val, 1.0)
        for temp in (0.7, 0.85, 1.0, 1.2, 1.5, 1.9, 2.4):
            probs_t = 1.0 / (1.0 + np.exp(-np.clip(logits_va / temp, -35.0, 35.0)))
            ece_t = expected_calibration_error(ry_va, probs_t)
            if ece_t < best_ece:
                best_ece = ece_t
                th_t = float(1.0 / (1.0 + np.exp(-np.clip(logit_th / temp, -35.0, 35.0))))
                best_res = (w_vec / temp, b_val / temp, th_t, ece_t)
        return best_res

    # 4. Quét lưới (alpha, threshold) tối ưu night_rain_f1 với ràng buộc DC_F1 và ECE
    best_score: tuple[float, float, float] | None = None
    best_out: dict | None = None

    for alpha in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        Xm, ym, wm = make_same_budget_mix(rX_tr, ry_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        probs = head.predict_proba(rX_va)

        for th in np.round(np.linspace(0.20, 0.80, 13), 2):
            sm = audit.slice_metrics(ry_va, probs, sl_va, threshold=float(th))
            dc_f1 = sm["per_slice"]["day_clear"]["f1"]
            nr_f1 = sm["per_slice"]["night_rain"]["f1"]

            w_t, b_t, th_t, ece_t = _best_temp_calibration(head.w, head.b, float(th))
            nr_part = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
            dc_pen = max(0.0, min_dc_f1 - dc_f1) * 12.0
            ece_pen = max(0.0, ece_t - 0.055) * 5.0
            obj = nr_part - dc_pen - ece_pen

            cand_key = (obj, nr_f1, -abs(float(th) - 0.50))
            if best_score is None or cand_key > best_score:
                best_score = cand_key
                best_out = {
                    "w": np.asarray(w_t, dtype=float),
                    "b": float(b_t),
                    "threshold": float(th_t),
                }

    assert best_out is not None
    return best_out
