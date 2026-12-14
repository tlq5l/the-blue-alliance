"""BPR: Bayesian Power Rating — Standalone Online FRC Match Predictor (v4.5).

A two-layer online architecture with zero cross-model imports and exact Red/Blue
swap and within-alliance station-permutation invariance on both `predict_match()`
and `update()`:

- **Layer 1 — Core Rating Engine** (`SeasonScale`, `MarkovFactorGraph`, governed
  by `BPRPrior`): scale-invariant variance decomposition and an online-linearized
  continuous-time OU Gaussian factor graph producing team `(s, u)` ratings and
  uncertainties from streaming match outcomes (zero stored match history).
- **Layer 2 — Online Match & RP Calibration Stack** (`RobotHealth`,
  `BradleyTerryGraph`, 14D physical match offsets + 2D saturation, 6D
  `PhysicalDispersion`, `SymMarginCDF`, 11D `OnlineBayesLink`, `CleanCondGmm`,
  `BonusModel` + `CoherentRPJoint`): online calibration/fusion heads turning core
  ratings into calibrated win, score, and ranking-point distributions.
"""

from __future__ import annotations

import datetime
import math
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtri

from backend.common.consts.alliance_color import AllianceColor
from backend.common.game_specific.base import SeasonGameConfig
from backend.common.game_specific.registry import get_game
from backend.common.models.event import Event
from backend.common.models.event_predictions import MatchPrediction, ScoreGMM
from backend.common.models.match import Match
from backend.common.predictions.bpr.bonus import (
    _bivar_orthant,
    BonusModel,
    CoherentRPJoint,
    FallbackBonusModel,
)
from backend.common.predictions.bpr.distribution import (
    _logit,
    CleanCondGmm,
    OnlineBayesLink,
    PhysicalDispersion,
    SymMarginCDF,
)
from backend.common.predictions.bpr.graph import (
    BradleyTerryGraph,
    MarkovFactorGraph,
    smooth_rank_weights,
)
from backend.common.predictions.bpr.priors import BPRPrior
from backend.common.predictions.bpr.rulebook import (
    bonus_keys_for_season,
    foul_points,
    nested_pairs_for_season,
    playoff_bonus_points,
    robot_points,
    rp_values,
    SUPPORTED_BONUS_SEASONS,
    SUPPORTED_SEASONS,
    tier_of,
)
from backend.common.predictions.bpr.scale import RobotHealth, SeasonScale

_PO_BONUS_SHIFTS = {2016: (20, 25), 2017: (20, 100)}
_SAT_DECAY = 0.9975 * 0.9975
_SAT_RIDGE = np.diag(np.array((80.0, 400.0), dtype=float))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _dt_to_epoch(dt: Optional[datetime.datetime]) -> Optional[int]:
    """Convert naive-UTC (Datastore) or timezone-aware datetime to integer Unix seconds."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return int(dt.timestamp())


def _game_for_season(season: Optional[int]) -> SeasonGameConfig:
    """Return TBA GameSpecifics for `season`, falling back to 2020 for 2021 Infinite Recharge."""
    if season is None:
        return get_game(0)
    return get_game(2020 if season == 2021 else season)


def _to_binary_int(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if (math.isfinite(val) and val > 0) else 0
    if isinstance(val, str):
        return 1 if val.strip().lower() in ("true", "1", "yes", "y") else 0
    return 0


def _extract_bonus_rps(
    season: Optional[int], bd_color: Optional[Mapping[str, Any]]
) -> Dict[str, int]:
    """Extract canonical {'rp_1': 0|1, ...} bonus RP flags via TBA GameSpecifics.

    Keys whose breakdown field is None or absent are omitted.
    """
    if season is None or season < 2016 or not bd_color:
        return {}
    fields = _game_for_season(season).ranking_bonus_rp_breakdown_fields()
    out: Dict[str, int] = {}
    if fields:
        for i, field in enumerate(fields):
            val = bd_color.get(field)
            if val is not None:
                out[f"rp_{i + 1}"] = _to_binary_int(val)
        return out
    # Fallback for unconfigured 2027+ seasons: direct canonical keys if present.
    for idx in (1, 2, 3):
        for cand in (f"rp_{idx}", f"rp{idx}", f"bonus_{idx}"):
            if cand in bd_color and bd_color[cand] is not None:
                out[f"rp_{idx}"] = _to_binary_int(bd_color[cand])
                break
    return out


def _extract_qual_rp(
    season: Optional[int],
    is_qm: bool,
    bd_color: Optional[Mapping[str, Any]],
    won: bool,
    is_tie: bool,
    bonus_rps: Mapping[str, int],
) -> Optional[int]:
    if not is_qm or not bd_color:
        return None
    raw_rp = bd_color.get("rp")
    if raw_rp is not None:
        return int(raw_rp)
    tba_rp = bd_color.get("tba_rpEarned")
    if tba_rp is not None:
        return int(tba_rp)
    if bonus_rps:
        win_v, tie_v = rp_values(season)
        return win_v * int(won) + tie_v * int(is_tie) + sum(bonus_rps.values())
    return None


def _bonus_pred_field_name(key: str, pred_fields: Sequence[str]) -> str:
    if key.startswith("rp_"):
        suffix = key[3:]
        if suffix.isdigit():
            idx = int(suffix) - 1
            if 0 <= idx < len(pred_fields):
                return pred_fields[idx]
    return f"prob_{key}"


def _side_prediction(
    side: SimpleNamespace,
    score_gmm: ScoreGMM,
    is_qm: bool,
    win_prob: float,
    pt_tie: float,
    season: Optional[int],
    rp_joint: CoherentRPJoint,
    bonus_pred_fields: Sequence[str],
    emit_po_bonus: bool,
) -> Dict[str, Any]:
    pmf: np.ndarray = side.pmf
    support = np.arange(len(pmf), dtype=float)
    score = float(pmf @ support)
    diff = support - score
    score_var = float(pmf @ (diff * diff))
    out: Dict[str, Any] = {
        "score": score,
        "score_var": score_var,
        "score_gmm": score_gmm,
    }
    if is_qm and side.rp_pmf is not None:
        win_v, tie_v = rp_values(season)
        win_rp_p = float(max(win_prob - 0.5 * pt_tie, 0.0))
        out["expected_rp"] = float(
            win_v * win_rp_p
            + tie_v * pt_tie
            + sum(float(v) for v in side.bonus.values())
        )
        out["median_rp"] = float(rp_joint.median(side.rp_pmf))
        out["win_rp_prob"] = win_rp_p
    if is_qm or emit_po_bonus:
        for key, prob_val in side.bonus.items():
            out[_bonus_pred_field_name(key, bonus_pred_fields)] = float(prob_val)
    return out


def _alliance_comp(mu_slice: np.ndarray, rank_tau: float) -> Tuple[float, ...]:
    """Tie-symmetric carry/weak-partner alliance composition features from interleaved (s, u) means."""
    s_vals, u_vals = mu_slice[0::2], mu_slice[1::2]
    s_sum, u_sum = float(s_vals.sum()), float(u_vals.sum())
    if len(s_vals) != 3:
        return (s_sum, u_sum, 0.0, 0.0, 0.0, 0.0, 0.0)
    tot = s_vals + u_vals
    w_top, w_bot = smooth_rank_weights(tot, rank_tau)
    s1, s3 = float(w_top @ s_vals), float(w_bot @ s_vals)
    s2 = s_sum - s1 - s3
    s_bar, t_bar = s_sum / 3.0, float(tot.mean())
    return (
        s_sum,
        u_sum,
        s1 - s_bar,
        s3 - s_bar,
        max(s1, 0.0) * max(s2, 0.0),
        float(w_top @ tot) - t_bar,
        float(w_bot @ tot) - t_bar,
    )


def _huber_ridge_pair(
    mat_a: np.ndarray,
    vec_b: np.ndarray,
    items: Sequence[Tuple[np.ndarray, float, float]],
    seen: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply simultaneous symmetric Huber-weighted ridge updates and solve for weights."""
    delta_a = np.zeros_like(mat_a)
    delta_b = np.zeros_like(vec_b)
    for feat, pred, target in items:
        if float(feat @ feat) <= 1e-8:
            continue
        err = abs(target - pred)
        weight = 1.0 if err <= 1.5 else (1.5 / err)
        delta_a += weight * np.outer(feat, feat)
        delta_b += weight * feat * target
        if seen is not None:
            seen |= np.abs(feat) > 1e-12
    mat_a += delta_a
    vec_b += delta_b
    return np.linalg.solve(mat_a, vec_b)


def _bonus_feat(side: SimpleNamespace, s_opp_sum: float) -> np.ndarray:
    """Build 9D bonus-model context vector for one alliance."""
    return np.array(
        (
            1.0,
            _clamp(side.x_fg - side.u_raw, -4.0, 5.0),
            _clamp(side.u_raw, -3.0, 3.0),
            _clamp(s_opp_sum, -4.0, 5.0),
            _clamp(10.0 * side.warm, -6.0, 6.0),
            _clamp(side.s_top, -2.5, 2.5),
            _clamp(side.s_bot, -2.5, 2.5),
            float(side.pf[11]),
            float(side.pf[10]),
        ),
        dtype=float,
    )


class BPRPredictor:
    """Pure-online, standalone Bayesian Power Rating FRC match predictor."""

    def __init__(
        self,
        prior: Optional[BPRPrior] = None,
        global_step: int = 40,
        cg_iters: int = 35,
    ) -> None:
        self.pr = prior if prior is not None else BPRPrior()
        self.global_step = int(global_step)
        self.cg_iters = int(cg_iters)
        self.reset()

    def _reset_season_stats(self) -> None:
        self._wf_mean = np.array([0.20, 0.10, 0.40, 0.20], dtype=float)
        self._wf_n = 20.0
        self._z_pop_mean = 0.0
        self._zu_pop_mean = 0.0
        self._z_pop_n = 12.0
        # Within-season 2D asymmetric-ridge physical level/slope saturation curve (decaying, reset each season).
        self._sat_A = _SAT_RIDGE.copy()
        self._sat_b = np.zeros(2, dtype=float)
        self._sat_w = np.zeros(2, dtype=float)
        self._seen_bkeys: list[str] = []

    def reset(self) -> None:
        pr = self.pr
        self.scale = SeasonScale(pr)
        self.health = RobotHealth(pr)
        self.graph = MarkovFactorGraph(
            pr, global_step=self.global_step, cg_iters=self.cg_iters
        )
        self.bt = BradleyTerryGraph(pr)
        self.disp = PhysicalDispersion(prior_k=pr.effect_prior_k, dim=6)
        self.margin_cdf = SymMarginCDF()
        # 11D zero-intercept antisymmetric exact-ADF logistic link: 8 base slots + QM dq_diff + 2D PO bracket.
        self.win_link = OnlineBayesLink(
            11,
            [0.10, 0.10, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.02, 0.08, 0.08],
            q=3e-6,
            prior_mean=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            exact_adf=True,
        )
        self.gmm = CleanCondGmm(kg=600.0, guard=400.0, sdscale=1.01, pool_decay=0.75)
        self.bonus = BonusModel(pr, use_synergy=True)
        self.fb_bonus = FallbackBonusModel()
        self.rp_joint = CoherentRPJoint(rho_prior=pr.copula_rho_prior)

        # 14D physical match-level offset (simultaneous Huber ridge; decoupled is_finals + QM dq_own):
        # [wf_fast_ev0, wf_fast_ev1, wf_slow_ev0, wf_slow_ev1, is_po, is_finals,
        #  po_opp, po_fat, ev0_frac, s12, dead_h, rel_def, prev_z, dq_own].
        self._phys_A = pr.effect_prior_k * np.eye(14, dtype=float)
        self._phys_b = np.zeros(14, dtype=float)
        self._phys_w = np.zeros(14, dtype=float)
        self._phys_seen = np.zeros(14, dtype=bool)
        self._phys_season_seen = np.zeros(14, dtype=bool)
        self._reset_season_stats()
        self.season: Optional[int] = None
        self._season_closed = False

    def start_season(self, season: int) -> None:
        if self.season is not None and not self._season_closed:
            self.end_season(self.season)
        self.season = int(season)
        self._season_closed = False
        self.scale.reset_season(
            self.season, has_components=(self.season in SUPPORTED_SEASONS)
        )
        self.health.reset_season()
        self.graph.reset_season(self.season)
        self.bt.reset_season(self.season)
        self.win_link.shrink_season(0.25, indices=(2, 3, 6, 7))
        self.disp.reset_season()
        self.bonus.reset_season(self.season)
        self.fb_bonus.reset_season()
        self.rp_joint.reset_season()
        self._reset_season_stats()
        # Cap cross-season precision via congruent scaling across coordinates active in the finished
        # season so dormant features never erode geometrically across inactive seasons, while
        # enforcing a minimum SPD ridge floor on every coordinate.
        if np.any(self._phys_season_seen):
            idx = np.flatnonzero(self._phys_season_seen)
            tr_seen = float(np.trace(self._phys_A[np.ix_(idx, idx)]))
            if tr_seen > 1500.0:
                sc = 1500.0 / tr_seen
                w_old = self._phys_w.copy()
                s_vec = np.ones(len(w_old), dtype=float)
                s_vec[idx] = math.sqrt(sc)
                self._phys_A = (s_vec[:, None] * self._phys_A) * s_vec[None, :]
                self._phys_A = 0.5 * (self._phys_A + self._phys_A.T)
                self._phys_b = self._phys_A @ w_old
                diag_min = 0.1 * self.pr.effect_prior_k
                pad = np.maximum(diag_min - np.diag(self._phys_A), 0.0)
                if np.any(pad > 0.0):
                    self._phys_A[np.diag_indices_from(self._phys_A)] += pad
                self._phys_w = np.linalg.solve(self._phys_A, self._phys_b)
        self._phys_season_seen[:] = False

    def end_season(self, season: int) -> None:
        if self._season_closed:
            return
        self._season_closed = True
        sig = self.scale.sigma()
        h = self.scale.hyper(self.graph.gamma())
        self.graph.end_season(
            int(season), self.scale.Ls, self.scale.Lu, self.scale.foul.mean, sig, h
        )
        self.bt.end_season(int(season))
        self.margin_cdf.roll_season()
        self.gmm.roll()

    # ---- read-only physical feature helpers
    def _warmup_feat(
        self, teams: Sequence[str], ek: str, ev_type: Optional[int]
    ) -> np.ndarray:
        if not teams:
            return np.zeros(4, dtype=float)
        tau = max(self.pr.warm_tau, 0.5)
        tau_slow = 4.0 * tau
        if ev_type == 4:
            # Continuous end-of-division warmup (m=12, returning slot 1); avoids +14.5 pt tau_slow cliff vs CMP_PO.
            return (
                np.array(
                    (0.0, math.exp(-12.0 / tau), 0.0, math.exp(-12.0 / tau_slow)),
                    dtype=float,
                )
                - self._wf_mean
            )
        acc = np.zeros(4, dtype=float)
        for team in sorted(teams):
            matches = self.health.within_event_count(team, ek)
            slot = 0 if self.health.n_prev_events(team, ek) == 0 else 1
            acc[slot] += math.exp(-matches / tau)
            acc[slot + 2] += math.exp(-matches / tau_slow)
        return acc * (1.0 / len(teams)) - self._wf_mean

    @staticmethod
    def _phys_feat(
        wf: np.ndarray,
        is_po: bool,
        is_finals: bool,
        x_opp_fg: float,
        po_n: float,
        ev0_frac: float,
        s12: float,
        dead_h: float,
        rel_def: float,
        prev_z: float,
        dq_own: float,
    ) -> np.ndarray:
        return np.array(
            (
                float(wf[0]),
                float(wf[1]),
                float(wf[2]),
                float(wf[3]),
                1.0 if is_po else 0.0,
                1.0 if is_finals else 0.0,
                _clamp(x_opp_fg, 0.0, 4.0) if is_po else 0.0,
                (min(po_n, 6.0) / 6.0) if is_po else 0.0,
                ev0_frac,
                _clamp(s12, 0.0, 3.0),
                _clamp(dead_h, 0.0, 3.0),
                _clamp(rel_def, -1.5, 1.5),
                _clamp(prev_z, -2.5, 2.5),
                _clamp(dq_own, -1.5, 4.0),
            ),
            dtype=float,
        )

    @staticmethod
    def _po_bonus_mix(
        season: Optional[int], bp: Mapping[str, float], psi: float = 0.0
    ) -> Tuple[Tuple[int, float], ...]:
        shifts = _PO_BONUS_SHIFTS.get(season) if season is not None else None
        if shifts is None:
            return ((0, 1.0),)
        s1, s2 = shifts
        p1 = _clamp(float(bp.get("rp_1", 0.0)), 0.0, 1.0)
        p2 = _clamp(float(bp.get("rp_2", 0.0)), 0.0, 1.0)
        if abs(psi) > 1e-9 and 0.0 < p1 < 1.0 and 0.0 < p2 < 1.0:
            a1 = float(ndtri(_clamp(p1, 1e-6, 1.0 - 1e-6)))
            a2 = float(ndtri(_clamp(p2, 1e-6, 1.0 - 1e-6)))
            p11 = _clamp(
                float(_bivar_orthant(a1, a2, float(psi))),
                max(p1 + p2 - 1.0, 0.0),
                min(p1, p2),
            )
        else:
            p11 = p1 * p2
        p10, p01 = max(p1 - p11, 0.0), max(p2 - p11, 0.0)
        return (
            (0, max(1.0 - p11 - p10 - p01, 0.0)),
            (s1, p10),
            (s2, p01),
            (s1 + s2, p11),
        )

    @staticmethod
    def _shift_mix(
        arr: Optional[np.ndarray], mix: Tuple[Tuple[int, float], ...]
    ) -> Optional[np.ndarray]:
        if arr is None:
            return None
        out = np.zeros(len(arr) + max(sh for sh, _ in mix), dtype=float)
        for sh, wt in mix:
            if wt > 0.0:
                out[sh : sh + len(arr)] += wt * arr
        return out

    def _active_bkeys(self, season: Optional[int]) -> Tuple[str, ...]:
        """Known bonus keys for supported seasons, or dynamically discovered keys on 2027+ seasons."""
        if season is None or season < 2016:
            return ()
        if season in SUPPORTED_BONUS_SEASONS:
            return bonus_keys_for_season(season)
        return tuple(self._seen_bkeys)

    def _build_score_pmf(
        self, m_sc: float, sd_sc: float, x_sc: float, is_qm_gmm: bool
    ) -> np.ndarray:
        m_raw, sd_c = float(m_sc), max(float(sd_sc), 1.0)
        top = int(_clamp(math.ceil(max(m_raw, 0.0) + 6.5 * sd_c) + 16, 64, 4000))
        z = (np.arange(top + 2, dtype=float) - 0.5 - m_raw) / sd_c
        raw_cdf = self.gmm.cdf(z, x_sc, is_qm_gmm, self.scale.n)
        cdf = np.asarray(raw_cdf, dtype=float)
        cdf[0], cdf[-1] = 0.0, 1.0
        pe = np.maximum(cdf[1:] - cdf[:-1], 0.0)
        s_pe = float(pe.sum())
        if s_pe <= 0.0:
            pe = np.zeros(top + 1, dtype=float)
            pe[int(_clamp(round(max(m_raw, 0.0)), 0, top))] = 1.0
            return pe
        return pe / s_pe

    def _build_score_gmm(
        self,
        m_sc: float,
        sd_sc: float,
        x_sc: float,
        is_qm_gmm: bool,
        mix: Tuple[Tuple[int, float], ...] = ((0, 1.0),),
    ) -> ScoreGMM:
        m_raw, sd_c = float(m_sc), max(float(sd_sc), 1.0)
        w_z, mu_z, sd_z = self.gmm.components(x_sc, is_qm_gmm, self.scale.n)
        base_means = m_raw + sd_c * mu_z
        base_stds = sd_c * sd_z

        weights_parts: list[np.ndarray] = []
        means_parts: list[np.ndarray] = []
        stds_parts: list[np.ndarray] = []
        for shift, wt in mix:
            if wt <= 1e-6:
                continue
            weights_parts.append(wt * w_z)
            means_parts.append(base_means + float(shift))
            stds_parts.append(base_stds)

        if weights_parts:
            weights_arr = np.concatenate(weights_parts)
            means_arr = np.concatenate(means_parts)
            stds_arr = np.concatenate(stds_parts)
        else:
            weights_arr, means_arr, stds_arr = w_z, base_means, base_stds

        keep = weights_arr > 1e-6
        if np.any(keep):
            weights_arr = weights_arr[keep]
            means_arr = means_arr[keep]
            stds_arr = stds_arr[keep]
        w_sum = float(weights_arr.sum())
        if w_sum > 0.0:
            weights_arr = weights_arr / w_sum

        order = np.argsort(means_arr, kind="stable")
        weights_arr = weights_arr[order]
        means_arr = means_arr[order]
        stds_arr = stds_arr[order]

        w_list = [round(float(v), 6) for v in weights_arr]
        if w_list:
            max_i = max(range(len(w_list)), key=lambda i: w_list[i])
            w_list[max_i] = round(w_list[max_i] + (1.0 - sum(w_list)), 6)
        return ScoreGMM(
            weights=w_list,
            means=[round(float(v), 2) for v in means_arr],
            stds=[round(float(v), 2) for v in stds_arr],
        )

    def _side_prematch(
        self,
        ctx: SimpleNamespace,
        teams: Sequence[str],
        opp: Sequence[str],
        r_al_base: float,
        r_al_raw: float,
        w_j: np.ndarray,
        mu_slice: np.ndarray,
        x_fg: float,
        x_opp_fg: float,
        syn: float,
        po_n: float,
    ) -> SimpleNamespace:
        n_teams = len(teams)
        wf = self._warmup_feat(teams, ctx.ek, ctx.ev_type)
        ev0 = (
            sum(self.health.n_prev_events(t, ctx.ek) == 0 for t in teams)
            / max(n_teams, 1)
        ) - 0.5
        s_sum, u_raw, s_top, s_bot, s12, t_top, t_bot = _alliance_comp(
            mu_slice, self.pr.rank_tau
        )
        rel, dead, vol = self.health.alliance_health(
            teams, ctx.ek, ctx.cur_time, ctx.is_qm
        )
        prev_z = self.health.alliance_prev_z(teams, ctx.ek)
        dq_own = self.health.alliance_dq(teams, ctx.is_qm)
        pf = self._phys_feat(
            wf,
            not ctx.is_qm,
            ctx.is_finals,
            x_opp_fg,
            po_n,
            ev0,
            s12,
            dead,
            rel,
            prev_z,
            dq_own,
        )
        pw = self._phys_w
        phys, warm = float(pw @ pf), float(pw[:4] @ wf)
        # Margin excludes saturation, playoff damping, foul transfer, and dq (carried directly in win_link).
        pm = float(
            warm + pw[8] * ev0 + pw[10] * pf[10] + pw[11] * pf[11] + pw[12] * pf[12]
        )
        x_base = x_fg + phys + syn
        satf = np.array((1.0, _clamp(x_base, -3.5, 4.5)), dtype=float)
        sat = float(self._sat_w @ satf)
        x_clean = x_base + sat
        lvl = self.scale.level_parts(n_teams)
        foul_pts = self.health.foul_adj(opp, self.scale.comp)
        mu_clean = lvl + ctx.sig * x_clean + foul_pts
        v_ep = max(float(w_j @ ctx.cov_j @ w_j), 0.0)
        ed = max(r_al_base - r_al_raw, 0.0)
        v_ep_pmf = v_ep + ed
        vf = np.array(
            (
                1.0,
                _clamp(x_clean, -3.0, 4.0),
                0.0 if ctx.is_qm else 1.0,
                _clamp(vol, -1.5, 2.0),
                float(pf[10]),
                _clamp(float(wf[0] + wf[1]), -1.0, 1.5),
            ),
            dtype=float,
        )
        mult = self.disp.mult(vf)
        va = r_al_raw * mult
        sd = ctx.sig * math.sqrt(max(v_ep_pmf + va, 1e-6))
        sd_raw = ctx.sig * math.sqrt(max(v_ep_pmf + r_al_raw, 1e-4))
        po_seed, po_ub = (
            (0.0, 0.0) if ctx.is_qm else self.health.alliance_po_bracket(teams, ctx.ek)
        )
        return SimpleNamespace(
            x_fg=x_fg,
            s_sum=s_sum,
            u_raw=u_raw,
            s_top=s_top,
            s_bot=s_bot,
            t_top=t_top,
            t_bot=t_bot,
            vol=vol,
            syn=syn,
            wf=wf,
            pf=pf,
            phys=phys,
            warm=warm,
            pm=pm,
            satf=satf,
            sat=sat,
            x_clean=x_clean,
            lvl=lvl,
            foul_pts=foul_pts,
            mu_clean=mu_clean,
            mu_tot=mu_clean,
            dq_own=dq_own,
            po_seed=po_seed,
            po_ub=po_ub,
            v_ep=v_ep,
            ed=ed,
            v_ep_pmf=v_ep_pmf,
            r_al_raw=r_al_raw,
            vf=vf,
            mult=mult,
            va=va,
            sd=sd,
            sd_raw=sd_raw,
            bonus={},
            fb_x=None,
            bf=None,
            pmf=None,
            rp_pmf=None,
        )

    def _populate_bonuses(
        self,
        ctx: SimpleNamespace,
        bkeys: Tuple[str, ...],
        nested_pairs: Tuple[Tuple[str, str], ...],
        red: Sequence[str],
        blue: Sequence[str],
        red_s: SimpleNamespace,
        blue_s: SimpleNamespace,
        mu_t: np.ndarray,
        h: Mapping[str, float],
    ) -> Tuple[
        Optional[Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]],
        Dict[str, float],
        Dict[str, float],
    ]:
        teams_all = (*red, *blue)
        sd_s, sd_u = math.sqrt(max(h["ts2"], 1e-4)), math.sqrt(max(h["tu2"], 1e-4))
        z_map = {
            t: float(mu_t[2 * i]) / sd_s - self._z_pop_mean
            for i, t in enumerate(teams_all)
        }
        zu_map = {
            t: float(mu_t[2 * i + 1]) / sd_u - self._zu_pop_mean
            for i, t in enumerate(teams_all)
        }
        hi_tier = 1.0 if ctx.tier != "reg" else 0.0
        for side in (red_s, blue_s):
            side.fb_x = np.array(
                (1.0, _clamp(side.x_clean, -3.5, 4.5), hi_tier), dtype=float
            )
        pre_rule = None
        raw_maps: Tuple[
            Mapping[str, Optional[float]], Mapping[str, Optional[float]]
        ] = (
            {},
            {},
        )
        if self.bonus.supported():
            red_s.bf = _bonus_feat(red_s, blue_s.s_sum)
            blue_s.bf = _bonus_feat(blue_s, red_s.s_sum)
            res = [
                self.bonus.probs_with_rule(
                    bkeys,
                    ctx.tier,
                    tms,
                    opp,
                    own.bf,
                    other.bf,
                    own.v_ep,
                    other.v_ep,
                    z_map,
                    zu_map,
                    ctx.ek,
                    is_qm=ctx.is_qm,
                    days_map=ctx.days_map,
                )
                for tms, opp, own, other in (
                    (red, blue, red_s, blue_s),
                    (blue, red, blue_s, red_s),
                )
            ]
            raw_maps = (res[0][0], res[1][0])
            pre_rule = (res[0][1], res[1][1])
        for side, raw_map in zip((red_s, blue_s), raw_maps):
            for key in bkeys:
                val = raw_map.get(key)
                side.bonus[key] = (
                    float(val)
                    if val is not None
                    else self.fb_bonus.prob(key, side.fb_x)
                )
            # Enforce nested bonus monotonicity (e.g. 2026 P(rp_2) <= P(rp_1)) after fallback merge.
            for outer, inner in nested_pairs:
                if (
                    outer in side.bonus
                    and inner in side.bonus
                    and side.bonus[inner] > side.bonus[outer]
                ):
                    side.bonus[inner] = side.bonus[outer]
        return pre_rule, z_map, zu_map

    def _prematch(
        self,
        ek: str,
        red: Sequence[str],
        blue: Sequence[str],
        comp_level: str,
        cur_time: Optional[int],
        ev_type: Optional[int],
        season: Optional[int],
        need_pmf: bool = True,
        need_bonus: bool = True,
        need_rp_pmf: bool = True,
    ) -> SimpleNamespace:
        is_qm, is_finals, is_offseason = (
            comp_level == "qm",
            comp_level == "f",
            ev_type == 99,
        )
        nr, nb = len(red), len(blue)
        teams_all = (*red, *blue)
        sig = self.scale.sigma()
        sig_c = max(sig, 1e-6)
        gam = self.graph.gamma()
        gam_row = gam if is_qm else self.graph.gamma(is_qm=False)
        h = self.scale.hyper(gam)
        rho_opp = self.scale.noise_corr()
        days_map = {
            t: self.health.days_since_last(t, ek, cur_time, ev_type) for t in teams_all
        }
        mu_j, cov_j = self.graph.view_joint(
            ek, teams_all, days_map, h, is_offseason=is_offseason
        )
        mu_t = mu_j[1:]
        wr_t, wb_t, c_r, c_b = self.graph.alliance_rows(
            mu_t, nr, nb, gam_row, has_u=(h["tu2"] > 0.0)
        )
        wr_j, wb_j = np.concatenate(([1.0], wr_t)), np.concatenate(([1.0], wb_t))
        xr_fg, xb_fg = float(wr_j @ mu_j) - c_r, float(wb_j @ mu_j) - c_b

        def _r_al(count: int, rs_key: str, ru_key: str) -> float:
            return max(
                (
                    (h[rs_key] + count * h[ru_key] + h["rf"])
                    if self.scale.comp
                    else h[rs_key]
                ),
                1e-4,
            )

        r_base_r, r_base_b = _r_al(nr, "rs", "ru"), _r_al(nb, "rs", "ru")
        r_raw_r, r_raw_b = _r_al(nr, "rs_raw", "ru_raw"), _r_al(nb, "rs_raw", "ru_raw")
        syn_r, syn_b, po_nr, po_nb = self.graph.po_synergy(
            red, blue, is_qm, 0.5 * (r_base_r + r_base_b)
        )
        tier = tier_of(ek, ev_type)
        ctx = SimpleNamespace(
            ek=ek,
            cur_time=cur_time,
            ev_type=ev_type,
            is_qm=is_qm,
            is_finals=is_finals,
            sig=sig,
            cov_j=cov_j,
            days_map=days_map,
            tier=tier,
        )
        red_s, blue_s = (
            self._side_prematch(ctx, *args)
            for args in (
                (
                    red,
                    blue,
                    r_base_r,
                    r_raw_r,
                    wr_j,
                    mu_t[: 2 * nr],
                    xr_fg,
                    xb_fg,
                    syn_r,
                    po_nr,
                ),
                (
                    blue,
                    red,
                    r_base_b,
                    r_raw_b,
                    wb_j,
                    mu_t[2 * nr :],
                    xb_fg,
                    xr_fg,
                    syn_b,
                    po_nb,
                ),
            )
        )

        d_row = wr_j - wb_j
        v_ep_d = max(float(d_row @ cov_j @ d_row), 0.0)
        rho_mc = _clamp(float(rho_opp), -0.95, 0.95)
        va_r_m, va_b_m = red_s.va, blue_s.va
        if not is_qm:
            vf_r_m, vf_b_m = red_s.vf.copy(), blue_s.vf.copy()
            vf_r_m[2] = vf_b_m[2] = 0.0
            va_r_m = red_s.r_al_raw * self.disp.mult(vf_r_m)
            va_b_m = blue_s.r_al_raw * self.disp.mult(vf_b_m)
        v_al_d = max(va_r_m + va_b_m - 2.0 * rho_mc * math.sqrt(va_r_m * va_b_m), 1e-6)
        v_d = max(v_ep_d + v_al_d + (1.0 - rho_mc) * (red_s.ed + blue_s.ed), 1e-4)

        need_po_bon = (not is_qm) and (season in _PO_BONUS_SHIFTS)
        bkeys = (
            self._active_bkeys(season)
            if ((is_qm and need_bonus) or need_po_bon)
            else ()
        )
        nested_pairs = nested_pairs_for_season(season)
        pre_rule = z_map = zu_map = None
        if bkeys:
            pre_rule, z_map, zu_map = self._populate_bonuses(
                ctx, bkeys, nested_pairs, red, blue, red_s, blue_s, mu_t, h
            )

        dm_lvl = (red_s.lvl - blue_s.lvl) / sig_c
        dm_clean = (
            (red_s.x_fg - blue_s.x_fg)
            + (red_s.syn - blue_s.syn)
            + (red_s.pm - blue_s.pm)
            + dm_lvl
        )
        inv_sd_d = 1.0 / math.sqrt(v_d)
        mix_r: Tuple[Tuple[int, float], ...] = ((0, 1.0),)
        mix_b: Tuple[Tuple[int, float], ...] = ((0, 1.0),)
        if need_po_bon:
            po_corr = self.rp_joint.marginal_pair_corr("rp_1", "rp_2")
            mix_r = self._po_bonus_mix(season, red_s.bonus, psi=po_corr)
            mix_b = self._po_bonus_mix(season, blue_s.bonus, psi=po_corr)
            red_s.mu_tot = red_s.mu_clean + sum(sh * wt for sh, wt in mix_r)
            blue_s.mu_tot = blue_s.mu_clean + sum(sh * wt for sh, wt in mix_b)
            p_raw = sum(
                (wr_m * wb_m)
                * self.margin_cdf.prob((dm_clean + (dr - db) / sig_c) * inv_sd_d)
                for dr, wr_m in mix_r
                if wr_m > 0.0
                for db, wb_m in mix_b
                if wb_m > 0.0
            )
            p_score = _clamp(p_raw, 1e-6, 1.0 - 1e-6)
        else:
            p_score = self.margin_cdf.prob(dm_clean * inv_sd_d)

        po_f = 0.0 if is_qm else 1.0
        w_bt_r, w_bt_b = self.bt.side_sums(
            ek, red, blue, days_map, is_offseason=is_offseason
        )
        tb_diff = red_s.t_bot - blue_s.t_bot
        x_win = np.array(
            (
                _logit(p_score),
                w_bt_r - w_bt_b,
                red_s.t_top - blue_s.t_top,
                tb_diff,
                red_s.vol - blue_s.vol,
                5.0 * (red_s.v_ep - blue_s.v_ep),
                po_f * tb_diff,
                po_f * (red_s.u_raw - blue_s.u_raw),
                _clamp(red_s.dq_own - blue_s.dq_own, -4.0, 4.0),
                po_f * (red_s.po_seed - blue_s.po_seed),
                po_f * (0.5 * (red_s.po_ub - blue_s.po_ub)),
            ),
            dtype=float,
        )
        p_win = _clamp(self.win_link.prob(x_win), 1e-6, 1.0 - 1e-6)

        if need_pmf:
            for side, mix in ((red_s, mix_r), (blue_s, mix_b)):
                if need_po_bon:
                    side.pmf = self._shift_mix(
                        self._build_score_pmf(
                            side.mu_clean, side.sd, side.x_clean, False
                        ),
                        mix,
                    )
                else:
                    side.pmf = self._build_score_pmf(
                        side.mu_tot, side.sd, side.x_clean, is_qm
                    )

        pt_tie = 0.0
        if is_qm and (need_rp_pmf or (need_pmf and bkeys)):
            pt_tie = self.rp_joint.tie_prob(p_win, red_s.pmf, blue_s.pmf, rho_opp)
            if need_rp_pmf:
                win_v, tie_v = rp_values(season)
                for wp, own, other in (
                    (p_win, red_s, blue_s),
                    (1.0 - p_win, blue_s, red_s),
                ):
                    own.rp_pmf = self.rp_joint.pmf(
                        wp,
                        own.bonus,
                        win_v,
                        tie_v,
                        nested_pairs,
                        own.pmf,
                        other.pmf,
                        rho_opp,
                        pt_override=pt_tie,
                    )

        return SimpleNamespace(
            p_win=p_win,
            x_win=x_win,
            dm_clean=dm_clean,
            v_d=v_d,
            sig=sig,
            h=h,
            rho_opp=rho_opp,
            days_map=days_map,
            v_ep_d=v_ep_d,
            tier=tier,
            bkeys=bkeys,
            pre_rule=pre_rule,
            z_map=z_map,
            zu_map=zu_map,
            pt_tie=pt_tie,
            nested_pairs=nested_pairs,
            need_po_bon=need_po_bon,
            mix_r=mix_r,
            mix_b=mix_b,
            red=red_s,
            blue=blue_s,
        )

    def predict_match(self, event: Event, match: Match) -> MatchPrediction:
        """Strictly read-only pre-match prediction directly from TBA Event & Match."""
        ek = event.key_name
        season = event.year
        ev_type = int(event.event_type_enum)
        comp_level = str(match.comp_level).lower()
        alliances = match.alliances
        red = tuple(alliances[AllianceColor.RED]["teams"])
        blue = tuple(alliances[AllianceColor.BLUE]["teams"])
        if not red or not blue:
            raise ValueError(
                f"Match {match.key_name} is missing red or blue alliance teams"
            )
        cur_time = _dt_to_epoch(match.actual_time or match.time)
        pre = self._prematch(ek, red, blue, comp_level, cur_time, ev_type, season)

        p_win = float(pre.p_win)
        if p_win >= 0.5:
            winning_alliance = AllianceColor.RED
            prob = p_win
        else:
            winning_alliance = AllianceColor.BLUE
            prob = 1.0 - p_win

        is_qm = comp_level == "qm"
        bonus_pred_fields = _game_for_season(
            season
        ).ranking_bonus_rp_prediction_fields()
        red_gmm = (
            self._build_score_gmm(
                pre.red.mu_clean, pre.red.sd, pre.red.x_clean, False, pre.mix_r
            )
            if pre.need_po_bon
            else self._build_score_gmm(
                pre.red.mu_tot, pre.red.sd, pre.red.x_clean, is_qm
            )
        )
        blue_gmm = (
            self._build_score_gmm(
                pre.blue.mu_clean, pre.blue.sd, pre.blue.x_clean, False, pre.mix_b
            )
            if pre.need_po_bon
            else self._build_score_gmm(
                pre.blue.mu_tot, pre.blue.sd, pre.blue.x_clean, is_qm
            )
        )
        return MatchPrediction(
            winning_alliance=winning_alliance,
            prob=float(prob),
            tie_prob=float(pre.pt_tie),
            red=_side_prediction(
                pre.red,
                red_gmm,
                is_qm,
                p_win,
                float(pre.pt_tie),
                season,
                self.rp_joint,
                bonus_pred_fields,
                bool(pre.need_po_bon),
            ),
            blue=_side_prediction(
                pre.blue,
                blue_gmm,
                is_qm,
                1.0 - p_win,
                float(pre.pt_tie),
                season,
                self.rp_joint,
                bonus_pred_fields,
                bool(pre.need_po_bon),
            ),
        )

    def _update_offseason(
        self,
        ek: str,
        red: Sequence[str],
        blue: Sequence[str],
        is_qm: bool,
        actual_time: Optional[int],
        y_win: float,
        rsc_clean: float,
        bsc_clean: float,
        rp_r: Any,
        rp_b: Any,
        fp_r: Optional[float],
        fp_b: Optional[float],
    ) -> None:
        if not self.scale._snapped and self.scale.n == 0:
            self.scale.snap_initial(
                rsc_clean, bsc_clean, rp_r, rp_b, fp_r, fp_b, is_offseason=True
            )
        sig = self.scale.sigma()
        h = self.scale.hyper(self.graph.gamma())
        days_map = {
            t: self.health.days_since_last(t, ek, actual_time, 99)
            for t in (*red, *blue)
        }
        self.graph.update_match(
            ek,
            red,
            blue,
            rsc_clean,
            bsc_clean,
            rp_r,
            rp_b,
            fp_r,
            fp_b,
            days_map,
            h,
            sig,
            self.scale.Ls,
            self.scale.Lu,
            self.scale.foul.mean,
            self.scale.comp,
            is_qm,
            is_offseason=True,
            rho_opp=(self.scale.noise_corr() if is_qm else 0.0),
        )
        self.bt.update(ek, red, blue, y_win, days_map, is_offseason=True)
        self.health.update(
            ek,
            red,
            blue,
            rp_r,
            rp_b,
            fp_r,
            fp_b,
            self.scale.foul.mean,
            0.0,
            0.0,
            actual_time,
            is_offseason=True,
        )

    def _update_offsets(
        self,
        pre: SimpleNamespace,
        red: Sequence[str],
        blue: Sequence[str],
        rsc_clean: float,
        bsc_clean: float,
        sig_c: float,
        is_qm: bool,
    ) -> None:
        red_s, blue_s = pre.red, pre.blue
        y_res_r = (rsc_clean - red_s.lvl - red_s.foul_pts) / sig_c - red_s.x_fg
        y_res_b = (bsc_clean - blue_s.lvl - blue_s.foul_pts) / sig_c - blue_s.x_fg
        if is_qm:
            self._wf_n += 1.0
            self._wf_mean += (1.0 / self._wf_n) * (0.5 * (red_s.wf + blue_s.wf))
        self._sat_A = _SAT_DECAY * self._sat_A + (1.0 - _SAT_DECAY) * _SAT_RIDGE
        self._sat_b = _SAT_DECAY * self._sat_b
        self._phys_w = _huber_ridge_pair(
            self._phys_A,
            self._phys_b,
            (
                (red_s.pf, red_s.phys, y_res_r - red_s.syn - red_s.sat),
                (blue_s.pf, blue_s.phys, y_res_b - blue_s.syn - blue_s.sat),
            ),
            seen=self._phys_season_seen,
        )
        self._phys_seen |= self._phys_season_seen
        self._sat_w = _huber_ridge_pair(
            self._sat_A,
            self._sat_b,
            (
                (red_s.satf, red_s.sat, y_res_r - red_s.phys - red_s.syn),
                (blue_s.satf, blue_s.sat, y_res_b - blue_s.phys - blue_s.syn),
            ),
        )
        if not is_qm:
            self.graph.update_po_synergy(
                red,
                blue,
                y_res_r - red_s.phys - red_s.sat,
                y_res_b - blue_s.phys - blue_s.sat,
            )

    def _update_bonuses(
        self,
        pre: SimpleNamespace,
        red: Sequence[str],
        blue: Sequence[str],
        flags_r: Mapping[str, int],
        flags_b: Mapping[str, int],
        ek: str,
        is_qm: bool,
        bd_r: Any,
        bd_b: Any,
        y_win: float,
    ) -> None:
        red_s, blue_s = pre.red, pre.blue
        if is_qm:
            r_out = 2 if y_win > 0.75 else (0 if y_win < 0.25 else 1)
            if flags_r or flags_b:
                self.rp_joint.update_bonus_pair(
                    pre.p_win,
                    r_out,
                    red_s.bonus,
                    flags_r,
                    blue_s.bonus,
                    flags_b,
                    red_s.pmf,
                    blue_s.pmf,
                    pre.rho_opp,
                    nested_pairs=pre.nested_pairs,
                    pt_override=pre.pt_tie,
                )
            self.rp_joint.update_tie(
                pre.p_win,
                is_tie=(r_out == 1),
                p_red=red_s.pmf,
                p_blue=blue_s.pmf,
                rho_opp=pre.rho_opp,
            )
        if self.bonus.supported() and bd_r is not None and bd_b is not None:
            self.bonus.update(
                pre.tier,
                red,
                blue,
                bd_r,
                bd_b,
                flags_r,
                flags_b,
                red_s.bf,
                blue_s.bf,
                red_s.v_ep,
                blue_s.v_ep,
                pre.z_map,
                pre.zu_map,
                pre.pre_rule,
                ek,
                is_qm=is_qm,
                days_map=pre.days_map,
            )
        if is_qm:
            for key in pre.bkeys:
                obs = [
                    (s.fb_x, float(bool(fl[key])))
                    for s, fl in ((red_s, flags_r), (blue_s, flags_b))
                    if key in fl
                ]
                if len(obs) == 2:
                    self.fb_bonus.update_pair(key, *obs[0], *obs[1])
                elif obs:
                    self.fb_bonus.update(key, *obs[0])

    def update(self, event: Event, match: Match) -> None:
        """Strictly causal post-match update directly from TBA Event & Match."""
        if not match.has_been_played:
            raise ValueError(
                f"Cannot update BPRPredictor with unplayed match {match.key_name}"
            )
        ek = event.key_name
        season = event.year
        ev_type = int(event.event_type_enum)
        comp_level = str(match.comp_level).lower()
        is_qm = comp_level == "qm"

        alliances = match.alliances
        red = tuple(alliances[AllianceColor.RED]["teams"])
        blue = tuple(alliances[AllianceColor.BLUE]["teams"])
        if not red or not blue:
            raise ValueError(
                f"Match {match.key_name} is missing red or blue alliance teams"
            )
        red_score = alliances[AllianceColor.RED]["score"]
        blue_score = alliances[AllianceColor.BLUE]["score"]
        red_dqs = tuple(alliances[AllianceColor.RED].get("dqs", ()))
        blue_dqs = tuple(alliances[AllianceColor.BLUE].get("dqs", ()))

        winning_alliance = match.winning_alliance or None
        if winning_alliance == AllianceColor.RED:
            y_win = 1.0
        elif winning_alliance == AllianceColor.BLUE:
            y_win = 0.0
        elif red_score > blue_score:
            y_win = 1.0
        elif blue_score > red_score:
            y_win = 0.0
        else:
            y_win = 0.5

        if season != self.season:
            self.start_season(season)

        actual_time = _dt_to_epoch(match.actual_time)
        bd = match.score_breakdown
        bd_r = bd.get(AllianceColor.RED) if isinstance(bd, Mapping) else None
        bd_b = bd.get(AllianceColor.BLUE) if isinstance(bd, Mapping) else None
        rp_r = robot_points(self.season, bd_r, len(red))
        rp_b = robot_points(self.season, bd_b, len(blue))
        fp_r, fp_b = foul_points(bd_r), foul_points(bd_b)
        rsc_clean = max(
            float(red_score) - playoff_bonus_points(self.season, bd_r, is_qm=is_qm), 0.0
        )
        bsc_clean = max(
            float(blue_score) - playoff_bonus_points(self.season, bd_b, is_qm=is_qm),
            0.0,
        )

        # Week-0 updates scale only; Match-1 skips 0-0 stubs; offseason stays isolated.
        if ev_type == 100:
            self.scale.update_totals(
                rsc_clean, bsc_clean, rp_r, rp_b, fp_r, fp_b, is_w0=True
            )
            return
        if self.scale.n == 0 and 0.5 * (rsc_clean + bsc_clean) < 1.0:
            return
        if ev_type == 99:
            self._update_offseason(
                ek,
                red,
                blue,
                is_qm,
                actual_time,
                y_win,
                rsc_clean,
                bsc_clean,
                rp_r,
                rp_b,
                fp_r,
                fp_b,
            )
            return
        if self.scale.n == 0:
            self.scale.check_initial_snap(rsc_clean, bsc_clean, rp_r, rp_b, fp_r, fp_b)

        flags_r = _extract_bonus_rps(self.season, bd_r)
        flags_b = _extract_bonus_rps(self.season, bd_b)
        red_rp = _extract_qual_rp(
            self.season, is_qm, bd_r, y_win > 0.75, y_win == 0.5, flags_r
        )
        blue_rp = _extract_qual_rp(
            self.season, is_qm, bd_b, y_win < 0.25, y_win == 0.5, flags_b
        )

        if (
            is_qm
            and self.season is not None
            and self.season >= 2016
            and self.season not in SUPPORTED_BONUS_SEASONS
        ):
            seen_obs = flags_r.keys() | flags_b.keys()
            if seen_obs:
                merged = sorted(set(self._seen_bkeys) | seen_obs)
                if merged != self._seen_bkeys:
                    self._seen_bkeys = merged

        n_ge_4 = self.scale.n >= 4
        need_pmf = is_qm and bool(self._active_bkeys(self.season))
        pre = self._prematch(
            ek,
            red,
            blue,
            comp_level,
            actual_time,
            ev_type,
            self.season,
            need_pmf=need_pmf,
            need_bonus=True,
            need_rp_pmf=False,
        )
        red_s, blue_s = pre.red, pre.blue
        sig_c = max(pre.sig, 1e-6)
        err_r_pts, err_b_pts = rsc_clean - red_s.mu_clean, bsc_clean - blue_s.mu_clean
        sd_r_c, sd_b_c = max(red_s.sd, 1.0), max(blue_s.sd, 1.0)

        if n_ge_4:
            self.win_link.update(pre.x_win, y_win)
            if not pre.need_po_bon:
                self.margin_cdf.add(
                    ((rsc_clean - bsc_clean) / sig_c - pre.dm_clean)
                    / math.sqrt(pre.v_d)
                )
            self.disp.update_pair(
                red_s.v_ep_pmf,
                red_s.r_al_raw,
                err_r_pts / sig_c,
                red_s.vf,
                blue_s.v_ep_pmf,
                blue_s.r_al_raw,
                err_b_pts / sig_c,
                blue_s.vf,
            )
            self.gmm.add_pair(
                err_r_pts / sd_r_c,
                red_s.x_clean,
                err_b_pts / sd_b_c,
                blue_s.x_clean,
                is_qm,
            )
            self._update_offsets(pre, red, blue, rsc_clean, bsc_clean, sig_c, is_qm)

        self.bt.update(ek, red, blue, y_win, pre.days_map, is_offseason=False)
        if pre.bkeys:
            self._update_bonuses(
                pre, red, blue, flags_r, flags_b, ek, is_qm, bd_r, bd_b, y_win
            )

        (
            es_pts,
            v_ep_s_pts2,
            s_diag_s_pts2,
            eu_pts,
            v_ep_u_pts2,
            s_diag_u_pts2,
        ) = self.graph.update_match(
            ek,
            red,
            blue,
            rsc_clean,
            bsc_clean,
            rp_r,
            rp_b,
            fp_r,
            fp_b,
            pre.days_map,
            pre.h,
            pre.sig,
            self.scale.Ls,
            self.scale.Lu,
            self.scale.foul.mean,
            self.scale.comp,
            is_qm,
            obs_offset_r=(red_s.warm if is_qm else 0.0),
            obs_offset_b=(blue_s.warm if is_qm else 0.0),
            is_offseason=False,
            rho_opp=(pre.rho_opp if is_qm else 0.0),
        )
        self.scale.record_noise(
            es_pts, v_ep_s_pts2, s_diag_s_pts2, eu_pts, v_ep_u_pts2, s_diag_u_pts2
        )
        self.scale.update_totals(
            rsc_clean,
            bsc_clean,
            rp_r,
            rp_b,
            fp_r,
            fp_b,
            es_pts=es_pts,
            eu_pts=eu_pts,
            is_w0=False,
        )
        if pre.z_map and pre.zu_map:
            keys_z = sorted(pre.z_map)
            self._z_pop_n += 1.0
            w_z = max(1.0 / self._z_pop_n, 0.005)
            self._z_pop_mean += w_z * float(np.mean([pre.z_map[t] for t in keys_z]))
            self._zu_pop_mean += w_z * float(np.mean([pre.zu_map[t] for t in keys_z]))

        v_al_r, v_al_b = max(red_s.va, 1e-4), max(blue_s.va, 1e-4)
        denom = math.sqrt(
            max(red_s.v_ep_pmf + v_al_r, 1e-4) * max(blue_s.v_ep_pmf + v_al_b, 1e-4)
        )
        c_ep_rb = 0.5 * (red_s.v_ep + blue_s.v_ep - pre.v_ep_d)
        self.scale.record_corr(
            err_r_pts / sd_r_c,
            err_b_pts / sd_b_c,
            r_ep=c_ep_rb / denom,
            s_m=math.sqrt(v_al_r * v_al_b) / denom,
        )
        self.health.update(
            ek,
            red,
            blue,
            rp_r,
            rp_b,
            fp_r,
            fp_b,
            self.scale.foul.mean,
            err_r_pts / max(red_s.sd_raw, 1.0),
            err_b_pts / max(blue_s.sd_raw, 1.0),
            actual_time,
            is_offseason=False,
            red_dqs=red_dqs,
            blue_dqs=blue_dqs,
            is_qm=is_qm,
            y_win=y_win,
            red_rp=red_rp,
            blue_rp=blue_rp,
        )
