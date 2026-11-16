"""CIPI 難度分級 B 部分：在 CIPI 652 首上評估難度分數、學權重。

先跑 `cipi_difficulty.py` 產生 `cipi_cache/cipi_features.csv`。

比較的方法
----
- baseline：四個特徵 z-score 後等權重平均（＝現在 `piece_difficulty.py` 的做法），不用訓練。
- linreg：線性迴歸預測 Henle 級數（四捨五入、限制在 1～9）。
- ordinal：順序邏輯迴歸（cumulative logit / proportional odds），用 scipy 自己實作。

每種方法都試「多樂章取平均」和「取最大值」兩種作品層級特徵。
學權重的方法用 CIPI 官方 `splits.json` 的 5 組切分：train 上訓練，報 test 的
Spearman ρ、完全猜對級數比例（Acc-9）、誤差 ±1 級內比例（Acc±1）、MSE。
注意 `splits.json` 的級數是 henle − 1，這裡一律用 `index.json` 的 henle（1～9），
並檢查兩者一致；`splits.json` 有 8 個 key 不在 `index.json` 裡，略過。

輸出
----
- `cipi_difficulty_eval_results.csv`：每個方法 × 切分的指標（不含 CIPI 標籤，可進 git）。
- `cipi_cache/cipi_learned_weights.json`：在全部 652 首上重新訓練的最終權重，
  給 `piece_difficulty.py` 套回 PIG 用。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from cipi_difficulty import CACHE_DIR, FEATURES_CSV, cipi_dir
from piece_difficulty import SIGNAL_COLUMNS

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "cipi_difficulty_eval_results.csv")
WEIGHTS_JSON = os.path.join(CACHE_DIR, "cipi_learned_weights.json")
N_LEVELS = 9


def load_splits(index_keys: set[str]) -> list[dict[str, dict[str, int]]]:
    with open(os.path.join(cipi_dir(), "splits.json"), encoding="utf-8") as f:
        raw = json.load(f)
    splits = []
    for sid in sorted(raw, key=int):
        splits.append({part: {k: v for k, v in raw[sid][part].items() if k in index_keys}
                       for part in ("train", "val", "test")})
    return splits


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

class Standardizer:
    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_


class LinReg:
    def fit(self, Z: np.ndarray, y: np.ndarray) -> "LinReg":
        A = np.hstack([Z, np.ones((len(Z), 1))])
        coef, *_ = np.linalg.lstsq(A, y.astype(float), rcond=None)
        self.w_, self.b_ = coef[:-1], coef[-1]
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.w_ + self.b_

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(self.score(Z)), 1, N_LEVELS).astype(int)


class OrdinalLogit:
    """P(y <= k) = sigmoid(theta_k - Z·w)，k = 1..8；theta 用累加 exp 保證遞增。"""

    def __init__(self, l2: float = 1e-2):
        self.l2 = l2

    @staticmethod
    def _thetas(params: np.ndarray, n_feat: int) -> np.ndarray:
        raw = params[n_feat:]
        return np.concatenate([[raw[0]], raw[0] + np.cumsum(np.exp(raw[1:]))])

    def _nll(self, params: np.ndarray, Z: np.ndarray, y: np.ndarray) -> float:
        n_feat = Z.shape[1]
        w = params[:n_feat]
        th = self._thetas(params, n_feat)
        eta = Z @ w
        cdf = 1 / (1 + np.exp(-(th[None, :] - eta[:, None])))          # (n, 8)
        cdf = np.hstack([np.zeros((len(Z), 1)), cdf, np.ones((len(Z), 1))])
        p = cdf[np.arange(len(Z)), y] - cdf[np.arange(len(Z)), y - 1]
        return -np.log(np.clip(p, 1e-12, None)).sum() + self.l2 * (w ** 2).sum()

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "OrdinalLogit":
        n_feat = Z.shape[1]
        x0 = np.concatenate([np.zeros(n_feat), [-3.0], np.zeros(N_LEVELS - 2)])
        res = minimize(self._nll, x0, args=(Z, y.astype(int)), method="L-BFGS-B")
        self.w_ = res.x[:n_feat]
        self.thetas_ = self._thetas(res.x, n_feat)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.w_

    def predict(self, Z: np.ndarray) -> np.ndarray:
        eta = self.score(Z)
        cdf = 1 / (1 + np.exp(-(self.thetas_[None, :] - eta[:, None])))
        cdf = np.hstack([np.zeros((len(Z), 1)), cdf, np.ones((len(Z), 1))])
        probs = np.diff(cdf, axis=1)
        return probs.argmax(axis=1) + 1


def metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray | None) -> dict:
    rho, p = spearmanr(y, score)
    out = {"n": len(y), "spearman": rho, "p": p}
    if pred is not None:
        out.update(error_metrics(y, pred))
    return out


def error_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """一般平均（acc9／acc_pm1／mse）＋ CIPI 論文用的「每個級數各算再平均」版本
    （bal_acc9／bal_acc3／bal_acc_pm1／bal_mse，Ramoneda et al. 2024 式 6～10）。
    acc3 把 1-3／4-6／7-9 併成三組。"""
    err = pred - y
    out = {"acc9": float((err == 0).mean()), "acc_pm1": float((np.abs(err) <= 1).mean()),
           "mse": float((err ** 2).mean())}
    levels = np.unique(y)
    out["bal_acc9"] = float(np.mean([(pred[y == c] == c).mean() for c in levels]))
    out["bal_acc_pm1"] = float(np.mean([(np.abs(pred[y == c] - c) <= 1).mean() for c in levels]))
    out["bal_mse"] = float(np.mean([((pred[y == c] - c) ** 2).mean() for c in levels]))
    g, gp = (y - 1) // 3, (pred - 1) // 3
    out["bal_acc3"] = float(np.mean([(gp[g == c] == c).mean() for c in np.unique(g)]))
    return out


# ---------------------------------------------------------------------------

def feature_columns(agg: str) -> list[str]:
    return [f"{c}_{agg}" for c in SIGNAL_COLUMNS]


def main() -> None:
    work = pd.read_csv(FEATURES_CSV).set_index("cipi_key")
    with open(os.path.join(cipi_dir(), "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    splits = load_splits(set(index))

    # splits.json 的級數 = henle − 1，檢查一致
    for s in splits:
        for part in s.values():
            bad = [k for k, v in part.items() if int(index[k]["henle"]) - 1 != v]
            assert not bad, f"splits.json 級數跟 index.json 不一致：{bad[:5]}"

    rows = []

    # baseline：全部 652 首（不用訓練，z-score 用全部資料）
    for agg in ("mean", "max"):
        Z = Standardizer().fit(work[feature_columns(agg)].values).transform(work[feature_columns(agg)].values)
        rows.append({"method": "baseline", "agg": agg, "split": "all",
                     **metrics(work["henle"].values, Z.mean(axis=1), None)})
        for c, col in zip(SIGNAL_COLUMNS, Z.T):
            rows.append({"method": f"single:{c}", "agg": agg, "split": "all",
                         **metrics(work["henle"].values, col, None)})
        no_tempo = work["tempo_missing"].values > 0
        rows.append({"method": "baseline", "agg": agg, "split": "all_with_tempo",
                     **metrics(work["henle"].values[~no_tempo], Z.mean(axis=1)[~no_tempo], None)})

    # 5 組切分：train 訓練、test 評估
    for agg in ("mean", "max"):
        cols = feature_columns(agg)
        for sid, s in enumerate(splits):
            tr = work.loc[[k for k in s["train"] if k in work.index]]
            te = work.loc[[k for k in s["test"] if k in work.index]]
            st = Standardizer().fit(tr[cols].values)
            Ztr, Zte = st.transform(tr[cols].values), st.transform(te[cols].values)
            ytr, yte = tr["henle"].values, te["henle"].values

            rows.append({"method": "baseline", "agg": agg, "split": sid, **metrics(yte, Zte.mean(axis=1), None)})
            lr = LinReg().fit(Ztr, ytr)
            rows.append({"method": "linreg", "agg": agg, "split": sid, **metrics(yte, lr.score(Zte), lr.predict(Zte))})
            ol = OrdinalLogit().fit(Ztr, ytr)
            rows.append({"method": "ordinal", "agg": agg, "split": sid, **metrics(yte, ol.score(Zte), ol.predict(Zte))})
            # 參考：永遠猜 train 的眾數／中位數
            rows.append({"method": "always_median", "agg": agg, "split": sid, "n": len(yte),
                         "spearman": np.nan,
                         **error_metrics(yte, np.full(len(yte), int(np.median(ytr))))})

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print("=== 全部 652 首（不用訓練）===")
    print(res[res["split"].isin(["all", "all_with_tempo"])][["method", "agg", "split", "n", "spearman"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    cv = res[~res["split"].isin(["all", "all_with_tempo"])]
    metric_names = ["spearman", "acc9", "acc_pm1", "mse", "bal_acc9", "bal_acc3", "bal_acc_pm1", "bal_mse"]
    summary = cv.groupby(["method", "agg"])[metric_names].agg(["mean", "std"])
    print("\n=== 5 組切分 test set（平均 ± 標準差）===")
    print("（bal_* ＝ 每個級數各算再平均，跟 CIPI 論文 Table 2 同定義；"
          "論文最佳 ensemble：bal_acc9 0.395、bal_acc3 0.713、bal_acc_pm1 0.873、bal_mse 1.1）")
    for (m, a), r in summary.iterrows():
        parts = [f"{name}={r[(name, 'mean')]:.3f}±{r[(name, 'std')]:.3f}"
                 for name in metric_names if not np.isnan(r[(name, "mean")])]
        print(f"  {m:14s} {a:4s}  " + "  ".join(parts))

    # 最終權重：全部 652 首重新訓練（用平均聚合，跟 PIG「一段樂譜」的情境最接近）
    final = {}
    for agg in ("mean", "max"):
        cols = feature_columns(agg)
        st = Standardizer().fit(work[cols].values)
        Z = st.transform(work[cols].values)
        lr = LinReg().fit(Z, work["henle"].values)
        ol = OrdinalLogit().fit(Z, work["henle"].values)
        final[agg] = {
            "features": SIGNAL_COLUMNS,
            "cipi_mean": st.mean_.tolist(), "cipi_std": st.std_.tolist(),
            "linreg_w": lr.w_.tolist(), "linreg_b": float(lr.b_),
            "ordinal_w": ol.w_.tolist(), "ordinal_thetas": ol.thetas_.tolist(),
        }
    with open(WEIGHTS_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    print("\n全部資料訓練的權重（z-score 後）：")
    for agg in ("mean", "max"):
        print(f"  {agg}: linreg " + ", ".join(f"{c}={w:+.2f}" for c, w in zip(SIGNAL_COLUMNS, final[agg]["linreg_w"]))
              + "；ordinal " + ", ".join(f"{c}={w:+.2f}" for c, w in zip(SIGNAL_COLUMNS, final[agg]["ordinal_w"])))
    print(f"\n逐項結果 → {RESULTS_CSV}\n權重 → {WEIGHTS_JSON}")


if __name__ == "__main__":
    main()
