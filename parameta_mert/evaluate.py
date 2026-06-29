"""task별 멀티라벨 평가: ROC-AUC, PR-AUC (MTG-Jamendo 표준) + macro-F1 + acc/EMR.

threshold-free 지표(ROC-AUC, PR-AUC)가 주지표. macro-F1/acc/EMR 은 참고용(threshold 의존).
평가 셋에 양성이 하나도 없는 태그는 AUC 계산에서 자동 제외한다.
표본이 작을 때(예: 100개 샘플) 일부 태그 컬럼이 단일 클래스가 되어 ROC-AUC 가
정의되지 않을 수 있는데, 그런 컬럼만 건너뛰고 macro 평균을 낸다(전체 셋에선 동작 동일).

`tagwise_metrics(y, p)` / `add_mean(results)` 는 numpy 배열로 직접 평가할 때 재사용
(run_ablation.py, mu_llama/eval_probe.py 등에서 import).
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _macro(yk, pk, fn, need_two_class):
    """컬럼(태그)별 점수의 macro 평균. need_two_class 면 단일클래스 컬럼 제외."""
    vals = []
    for c in range(yk.shape[1]):
        col = yk[:, c]
        if need_two_class and col.min() == col.max():
            continue                       # 양성/음성 한쪽뿐 → ROC-AUC 정의 안됨
        vals.append(fn(col, pk[:, c]))
    return float(np.mean(vals)) if vals else float("nan")


def tagwise_metrics(y, p, threshold=0.5):
    """y, p: [N, C] numpy (정답 멀티핫 / 예측 확률). 양성 있는 태그만으로 task 지표 dict."""
    y = np.asarray(y)
    p = np.asarray(p)
    has_pos = y.sum(axis=0) > 0
    if has_pos.sum() == 0:
        return dict(roc_auc=float("nan"), pr_auc=float("nan"), macro_f1=float("nan"),
                    acc=float("nan"), emr=float("nan"), n_tags=0)
    yk, pk = y[:, has_pos], p[:, has_pos]
    pred = (pk >= threshold).astype(int)
    return dict(
        roc_auc=_macro(yk, pk, roc_auc_score, need_two_class=True),
        pr_auc=_macro(yk, pk, average_precision_score, need_two_class=False),
        macro_f1=float(f1_score(yk, pred, average="macro", zero_division=0)),
        acc=float((pred == yk).mean()),                  # 라벨단위 정확도 (threshold)
        emr=float((pred == yk).all(axis=1).mean()),      # 샘플단위 완전일치(subset acc)
        n_tags=int(has_pos.sum()),
    )


def add_mean(results, keys=("roc_auc", "pr_auc", "macro_f1", "acc", "emr")):
    """results: {task: metric_dict}. n_tags>0 task 들의 평균을 results['mean'] 으로 추가."""
    valid = [r for r in results.values() if r.get("n_tags", 0) > 0]
    if valid:
        results["mean"] = {k: float(np.nanmean([r[k] for r in valid])) for k in keys}
    return results


def f1_at(y, p, thr):
    """단일 threshold thr 적용 시 (macro-F1, micro-F1). 양성 있는 태그만 사용."""
    y = np.asarray(y)
    p = np.asarray(p)
    has_pos = y.sum(axis=0) > 0
    if has_pos.sum() == 0:
        return float("nan"), float("nan")
    yk, pred = y[:, has_pos], (p[:, has_pos] >= thr).astype(int)
    return (float(f1_score(yk, pred, average="macro", zero_division=0)),
            float(f1_score(yk, pred, average="micro", zero_division=0)))


def tune_threshold(y, p, grid=None):
    """val 에서 macro-F1 을 최대화하는 단일 threshold (task별 1개)."""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    best_thr, best_f1 = 0.5, -1.0
    for thr in grid:
        f1m, _ = f1_at(y, p, float(thr))
        if f1m > best_f1:
            best_thr, best_f1 = float(thr), f1m
    return best_thr


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    tasks = model.tasks
    scores = {t: [] for t in tasks}
    labels = {t: [] for t in tasks}
    for x, targets in loader:
        _, _, logits = model(x.to(device))
        for t in tasks:
            scores[t].append(torch.sigmoid(logits[t]).cpu().numpy())
            labels[t].append(targets[t].numpy())
    results = {t: tagwise_metrics(np.concatenate(labels[t]), np.concatenate(scores[t]), threshold)
               for t in tasks}
    return add_mean(results)


def format_results(results):
    head = (f"{'task':<12}{'ROC-AUC':>9}{'PR-AUC':>9}{'macroF1':>9}"
            f"{'acc':>9}{'EMR':>9}{'#tags':>7}")
    lines = [head]
    for t, r in results.items():
        if t == "mean":
            continue
        lines.append(f"{t:<12}{r['roc_auc']:>9.4f}{r['pr_auc']:>9.4f}{r['macro_f1']:>9.4f}"
                     f"{r['acc']:>9.4f}{r['emr']:>9.4f}{r['n_tags']:>7}")
    if "mean" in results:
        m = results["mean"]
        lines.append(f"{'MEAN':<12}{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}{m['macro_f1']:>9.4f}"
                     f"{m['acc']:>9.4f}{m['emr']:>9.4f}")
    return "\n".join(lines)
