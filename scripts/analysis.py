"""모델 튜닝·조건부 로지스틱·연도 단위 순열 (노트북 4·5절에서 사용).

casecross.py와 따로 둔 이유: casecross.py의 내용은 결과 파일 지문에 들어가므로, 분석 코드를 고칠 때마다
사례·대조 결과와 그에 묶인 캐시를 다시 만들지 않게 하려는 것.
"""
import numpy as np
import pandas as pd

import casecross as cc


# ───────────────────────── 중첩 교차검증 튜닝 ─────────────────────────
def nested_tune(X, y, outer_splits, inner_splits, make_model, param_list, log=print):
    """바깥 구간은 채점에만 쓰고, 설정 고르기는 바깥 구간마다 미리 정한 안쪽 분할로 한다(cc.eval_plan, 2026-12-09):
    앞으로만, 시험 시작 6개월 전까지 학습, 안쪽 학습 정답·자격은 안쪽 시험 시작 전 목록, 안쪽 시험 정답은 바깥 시험 시작 전 목록.

    outer_splits[k] = (학습 위치, 시험 위치), inner_splits[k] = [(학습 위치, 시험 위치), ...] — 모두 X의 행 위치.
    안쪽 시험 행은 바깥 학습 행 안에 있어야 하고(바깥 시험 구간은 설정 고르기에 쓰지 않음), 안쪽 AUC는 그 행을 모두 모아 계산한다.
    make_model(params, final): final=False면 안쪽 고르기용, True면 바깥 학습용 모델(랜덤 포레스트는 나무 수만 다름).
    반환: 바깥 예측 확률(행 순서 = X, 시험하지 않은 행은 NaN), 안쪽 점수 표(바깥 구간 × 조합 → 안쪽 AUC), 구간별로 고른 조합 번호.
    """
    y = np.asarray(y)
    oof = np.full(len(y), np.nan)
    inner_rows, chosen = [], []
    for k, (tr, te) in enumerate(outer_splits):
        ite_all = np.concatenate([ite for _, ite in inner_splits[k]])
        assert len(np.unique(ite_all)) == len(ite_all) and np.isin(ite_all, tr).all() and not np.isin(ite_all, te).any(), \
            "안쪽 시험 행은 바깥 학습 행 안에서 한 번씩"
        for j, params in enumerate(param_list):
            p = np.full(len(y), np.nan)
            for itr, ite in inner_splits[k]:
                p[ite] = make_model(params, False).fit(X.iloc[itr], y[itr]).predict_proba(X.iloc[ite])[:, 1]
            auc = cc.weighted_metrics(y[ite_all], p[ite_all])[0]
            inner_rows.append({"바깥 구간": k, "조합": j, "안쪽 AUC": auc})
            log(f"바깥 {k} 조합 {j}: 안쪽 AUC {auc:.4f}")
        scores = [r["안쪽 AUC"] for r in inner_rows if r["바깥 구간"] == k]
        best = int(np.argmax(scores))
        chosen.append(best)
        oof[te] = make_model(param_list[best], True).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        log(f"바깥 {k}: 고른 조합 {best}")
    return oof, pd.DataFrame(inner_rows), chosen


# ───────────────────────── 조건부 로지스틱 (벡터화 뉴턴법) ─────────────────────────
def clogit_design(df, feats, log1p=(), scale=None):
    """판정 모델 자료: 지진 수는 log(1+x), scale(특성 → 나눌 값)이 있으면 나눔. 특성에 NaN이 있는 행을 빼고,
    사례 행이 빠진 묶음도 뺌. 반환: (자료 DataFrame, 특성 배열)."""
    X = df[feats].astype(float).copy()
    for c in feats:
        if c in log1p:
            X[c] = np.log1p(X[c])
        if scale is not None and c in scale:
            X[c] = X[c] / scale[c]
    ok = X.notna().all(axis=1).to_numpy()
    d = df[ok]
    keep = d.set_id.isin(d.set_id[d.is_case == 1]).to_numpy()
    return d[keep].reset_index(drop=True), X[ok][keep].to_numpy()


class CLogitData:
    """묶음별로 정렬한 자료. 묶음마다 사례가 정확히 하나여야 함."""

    def __init__(self, X, set_id, is_case, year=None, row_year=None):
        order = np.lexsort((-np.asarray(is_case), np.asarray(set_id)))      # 묶음 순, 묶음 안에서 사례가 맨 앞
        self.order = order
        self.X = np.asarray(X, float)[order]
        sid = np.asarray(set_id)[order]
        self.starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
        self.g = np.repeat(np.arange(len(self.starts)), np.diff(np.r_[self.starts, len(sid)]))
        case = np.asarray(is_case)[order]
        assert (case[self.starts] == 1).all() and case.sum() == len(self.starts), "묶음마다 사례 하나"
        self.year = None if year is None else np.asarray(year)[order][self.starts]   # 묶음의 사례 연도
        self.n_sets = len(self.starts)
        self.is_case_sorted = case.astype(float)
        self.case_pos = self.starts.copy()                                             # 묶음마다 사례 행 위치
        if row_year is not None:                                                        # 행 날짜의 달력 연도 (p값·신뢰구간용)
            self.ry_values, self.ry_index = np.unique(np.asarray(row_year)[order], return_inverse=True)

    def _softmax(self, beta):
        eta = self.X @ beta
        m = np.maximum.reduceat(eta, self.starts)
        e = np.exp(eta - m[self.g])
        den = np.add.reduceat(e, self.starts)
        return eta, m, den, e / den[self.g]

    def loglik(self, beta, ws=None):
        eta, m, den, _ = self._softmax(beta)
        ll = eta[self.case_pos] - m - np.log(den)
        return ll.sum() if ws is None else (ws * ll).sum()

    def grad_hess(self, beta, ws=None):
        _, _, _, w = self._softmax(beta)
        ws = np.ones(self.n_sets) if ws is None else ws
        xbar = np.add.reduceat(w[:, None] * self.X, self.starts)
        grad = (ws[:, None] * (self.X[self.case_pos] - xbar)).sum(axis=0)
        H = (self.X * (w * ws[self.g])[:, None]).T @ self.X - (xbar * ws[:, None]).T @ xbar
        return grad, H, w, xbar


def clogit_fit(data, ws=None, beta0=None, tol=1e-9, max_iter=50):
    """뉴턴법 + 걸음 반으로 줄이기. 반환: 계수, 표준오차(관측 정보량), 반복 수."""
    beta = np.zeros(data.X.shape[1]) if beta0 is None else np.asarray(beta0, float).copy()
    ll = data.loglik(beta, ws)
    for it in range(1, max_iter + 1):
        grad, H, _, _ = data.grad_hess(beta, ws)
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            new = beta + t * step
            ll_new = data.loglik(new, ws)
            if ll_new >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        beta, ll_old, ll = new, ll, ll_new
        if np.max(np.abs(t * step)) < tol or abs(ll - ll_old) < tol:
            break
    _, H, _, _ = data.grad_hess(beta, ws)
    return beta, np.sqrt(np.diag(np.linalg.inv(H))), it


# ───────────────────────── p값·신뢰구간: 행 날짜의 달력 연도별 점수 (2026-12-07 결정) ─────────────────────────
def row_year_of(t_days):
    """1970-01-01부터의 일수 → 달력 연도."""
    return (pd.Timestamp("1970-01-01") + pd.to_timedelta(np.floor(np.asarray(t_days, float)), unit="D")).year.to_numpy()


def year_scores(data, beta, z_idx, center="overall"):
    """시험할 열 z_idx(data.X의 열 번호)의 효율 점수를 행 단위로 나눠 행 날짜의 달력 연도별로 합함.

    묶음 s의 점수 = Σ_j (사례 표시_j − w_j) · e_j, e = z − x_F·A(다른 특성 F의 영향을 뺀 값, A = I_FF⁻¹ I_FZ),
    w = beta로 구한 묶음 안 확률. 사례 행 몫(+)과 대조 행 몫(−)을 각 행 날짜가 속한 해에 더한다.
    묶음 합은 e에 상수를 더해도 같지만 연도별로 나누면 달라지므로 기준점을 고정한다:
    center="overall" — e의 전체 평균을 0으로(주 방법), "set" — 묶음마다 평균을 0으로(확인용).
    반환: V(연도 수 × K), 효율 정보량 I_eff(K × K)."""
    z_idx = np.atleast_1d(z_idx)
    f_idx = np.setdiff1d(np.arange(data.X.shape[1]), z_idx)
    _, H, w, _ = data.grad_hess(beta)
    A = np.linalg.solve(H[np.ix_(f_idx, f_idx)], H[np.ix_(f_idx, z_idx)]) if len(f_idx) else np.zeros((0, len(z_idx)))
    e = data.X[:, z_idx] - data.X[:, f_idx] @ A
    if center == "overall":
        e = e - e.mean(axis=0)
    elif center == "set":
        e = e - (np.add.reduceat(e, data.starts) / np.diff(np.r_[data.starts, len(e)])[:, None])[data.g]
    r = (data.is_case_sorted - w)[:, None] * e
    V = np.zeros((len(data.ry_values), len(z_idx)))
    np.add.at(V, data.ry_index, r)
    I_eff = H[np.ix_(z_idx, z_idx)] - H[np.ix_(z_idx, f_idx)] @ A
    return V, I_eff


def signflip_p(V, n_flip=9999, seed=cc.SEED):
    """연도별 점수 V(연도 × K)의 부호를 연도마다 무작위로 뒤집어 만든 분포로 p값.
    통계량 T = (ΣV)ᵀ(Σ V Vᵀ)⁻¹(ΣV) (부호를 뒤집어도 분모가 같음). p = (1 + T 이상인 횟수) / (1 + n_flip)."""
    V = np.asarray(V, float)
    Vinv = np.linalg.pinv(V.T @ V)
    stat = lambda S: np.einsum("bk,kl,bl->b", S, Vinv, S)
    T = stat(V.sum(axis=0)[None, :])[0]
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_flip, len(V)))
    return (1 + (stat(signs @ V) >= T - 1e-12).sum()) / (1 + n_flip), T


def test_p(data, z_idx, n_flip=9999, seed=cc.SEED, center="overall"):
    """z_idx 열의 효과가 0인지: z를 뺀 모델(귀무 모델)을 적합하고, 그 점수의 부호 뒤집기 p값."""
    z_idx = np.atleast_1d(z_idx)
    f_idx = np.setdiff1d(np.arange(data.X.shape[1]), z_idx)
    sub = _subset(data, f_idx)
    b_f = clogit_fit(sub)[0]
    beta = np.zeros(data.X.shape[1]); beta[f_idx] = b_f
    V, _ = year_scores(data, beta, z_idx, center)
    return signflip_p(V, n_flip, seed)[0]


def score_bootstrap(data, beta_hat, z_idx, n_boot=1000, seed=cc.SEED):
    """신뢰구간용 부호 부트스트랩: 적합값에서 구한 연도별 점수에 연도마다 ±1을 곱해
    β* = β̂_Z + I_eff⁻¹ Σ ε_연도 V_연도 (1단계 점수 부트스트랩). 반환: (n_boot × K) 계수 표본."""
    z_idx = np.atleast_1d(z_idx)
    V, I_eff = year_scores(data, beta_hat, z_idx)
    eps = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_boot, len(V)))
    return beta_hat[z_idx][None, :] + (eps @ V) @ np.linalg.inv(I_eff).T


def with_columns(data, Z):
    """같은 묶음 구조에 열을 덧붙인 CLogitData (Z는 원래 행 순서)."""
    sub = _subset(data, np.arange(data.X.shape[1]))
    sub.X = np.hstack([data.X, np.asarray(Z, float).reshape(len(Z), -1)[data.order]])
    return sub


def with_cases(data, case_pos):
    """같은 묶음 구조에서 사례 행 위치만 바꾼 CLogitData (모의 자료용, case_pos는 정렬된 행 위치)."""
    sub = _subset(data, np.arange(data.X.shape[1]))
    sub.case_pos = np.asarray(case_pos)
    sub.is_case_sorted = np.zeros(len(data.X)); sub.is_case_sorted[sub.case_pos] = 1.0
    return sub


def simulate_cases(data, eta, rng):
    """묶음마다 확률 ∝ exp(eta)로 사례 행 하나를 뽑음 (Gumbel 최댓값 방법). eta는 정렬된 행 순서."""
    g = eta + rng.gumbel(size=len(eta))
    m = np.maximum.reduceat(g, data.starts)
    hit = np.flatnonzero(g == m[data.g])
    first = np.r_[True, data.g[hit][1:] != data.g[hit][:-1]]
    return hit[first]


def _subset(data, cols):
    """같은 묶음 구조에서 열만 고른 CLogitData (정렬을 다시 하지 않음)."""
    sub = object.__new__(CLogitData)
    sub.__dict__.update(data.__dict__)
    sub.X = data.X[:, cols]
    return sub


def effect_tests(data, names, tests, n_flip=9999, n_boot=1000, seed=cc.SEED, with_p=True):
    """판정용 효과 크기·95% 신뢰구간·p값 (04 §5-2 "신뢰구간·p값 계산 방법").

    data: CLogitData, names: data.X의 열 이름, tests: [(검정 이름, [열 이름들])].
    열 하나: 효과 크기 = exp(β) (표준화한 연속 특성이면 표준편차 1당 오즈비, 이진 특성이면 있음/없음 오즈비).
    sin·cos 두 열: 최고/평균 비율 exp(√(β_sin² + β_cos²)).
    신뢰구간: 부호 부트스트랩(score_bootstrap)의 2.5·97.5 백분위. p: 귀무 모델 점수의 부호 뒤집기(test_p).
    반환: (DataFrame[검정, 효과 크기, 하한, 상한, p, 계수], 전체 모델 계수 β)."""
    beta = clogit_fit(data)[0]
    rows = []
    for name, cols in tests:
        z = np.array([names.index(c) for c in cols])
        bs = score_bootstrap(data, beta, z, n_boot, seed)
        if len(z) == 1:
            est, dist = np.exp(beta[z[0]]), np.exp(bs[:, 0])
        else:
            est, dist = np.exp(np.hypot(*beta[z])), np.exp(np.hypot(bs[:, 0], bs[:, 1]))
        lo, hi = np.quantile(dist, [0.025, 0.975])
        rows.append({"검정": name, "효과 크기": float(est), "하한": float(lo), "상한": float(hi),
                     "p": test_p(data, z, n_flip, seed) if with_p else np.nan, "계수": beta[z].tolist()})
    return pd.DataFrame(rows), beta
