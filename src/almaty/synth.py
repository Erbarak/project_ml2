"""Synthetic Almaty: a fictional city whose ground truth is known.

Why synthetic?  Real zone-level mobility data for Almaty is not public.  A
generator lets us (a) obey the "public / anonymised / synthetic data only" rule,
(b) know the true mobility type of every zone, and (c) switch the *direct*
effect of income on behaviour on and off, so the thesis test can be calibrated.

Design choices that matter for the thesis ("clusters reflect infrastructure,
not people"):

* A zone's mobility type is driven by infrastructure scores (business core,
  nightlife, transport hubs, mountain leisure, residential belt).
* Income is correlated with geography (the south is richer), hence with
  infrastructure.  This creates a *confounded* marginal association between
  clusters and income, which a careful analysis must separate from a direct one.
* ``income_effect`` adds a direct shape effect of income.  Default 0.
* ``penetration_gap`` models the data-coverage bias of an app-based data source:
  poorer zones are observed less (like Boston Street Bump).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HOURS = np.arange(24)
TYPE_NAMES = ["dormitory", "business", "nightlife", "transit_hub", "leisure"]
DAYTYPE_NAMES = ["weekday", "weekend", "holiday", "snow"]
N_TYPES = len(TYPE_NAMES)

INFRA_FEATURES = [
    "dist_center_km", "metro_dist_km", "bus_routes", "road_density",
    "hub_score", "business_score", "nightlife_score", "elevation_m",
]

# multipliers by mobility type: [dormitory, business, nightlife, hub, leisure]
_VOLUME_MULT = np.array([1.0, 1.8, 1.4, 2.8, 0.8])
_WEEKEND_MULT = np.array([0.80, 0.45, 1.30, 0.95, 1.80])
_HOLIDAY_MULT = np.array([0.85, 0.40, 1.40, 1.10, 1.80])
_SNOW_MULT = np.array([1.25, 1.10, 0.60, 1.00, 0.30])


@dataclass
class CityConfig:
    seed: int = 42
    nx: int = 14
    ny: int = 11
    n_days: int = 126            # 18 weeks, starting on a Monday
    n_snow_days: int = 6
    n_holidays: int = 7
    income_effect: float = 0.0   # direct effect of income on the daily shape
    penetration_gap: float = 0.5  # poorest zones are observed (1-gap) times less
    blur: float = 2.0            # softmax sharpness of type mixture (lower = fuzzier)
    base_daily: float = 420.0
    extra: dict = field(default_factory=dict)


@dataclass
class City:
    cfg: CityConfig
    zones: pd.DataFrame          # one row per zone, incl. hidden ground truth
    days: pd.DataFrame           # one row per day
    counts: np.ndarray           # (Z, D, 24) int32 observed demand
    lam: np.ndarray              # (Z, D, 24) float32 true expected demand
    weights: np.ndarray          # (Z, 5) type mixture weights

    @property
    def n_zones(self) -> int:
        return self.counts.shape[0]

    @property
    def n_days(self) -> int:
        return self.counts.shape[1]


def _bump(center: float, width: float, amp: float = 1.0) -> np.ndarray:
    d = np.abs(HOURS - center)
    d = np.minimum(d, 24 - d)
    return amp * np.exp(-0.5 * (d / width) ** 2)


def base_shapes() -> dict[tuple[int, int], np.ndarray]:
    """Raw 24 h shapes per (type, is_weekend), each normalised to sum 1."""
    p = {
        (0, 0): 0.15 + _bump(7.5, 1.3, 1.0) + _bump(18.5, 1.5, 0.8) + _bump(13, 2, 0.25),
        (0, 1): 0.15 + _bump(11, 2.5, 0.45) + _bump(19, 2, 0.45),
        (1, 0): 0.10 + _bump(9, 1.2, 0.9) + _bump(13, 1.3, 0.6) + _bump(18, 1.5, 1.0),
        (1, 1): 0.08 + _bump(13, 3, 0.25) + _bump(19, 2, 0.20),
        (2, 0): 0.12 + _bump(21.5, 2.2, 0.8) + _bump(0.5, 2, 0.9) + _bump(13, 2.5, 0.25),
        (2, 1): 0.15 + _bump(22.5, 2.5, 1.1) + _bump(1.5, 2.2, 1.2) + _bump(14, 3, 0.3),
        (3, 0): 0.45 + _bump(5.5, 1.5, 0.5) + _bump(12, 5, 0.25) + _bump(20, 2.5, 0.35),
        (3, 1): 0.42 + _bump(6, 1.7, 0.4) + _bump(13, 5, 0.3) + _bump(21, 2.5, 0.3),
        (4, 0): 0.05 + _bump(13, 2.5, 0.3) + _bump(17, 2, 0.25),
        (4, 1): 0.05 + _bump(11.5, 2.5, 0.9) + _bump(16, 2.5, 1.0),
    }
    return {k: v / v.sum() for k, v in p.items()}


def _wealth_shapes() -> dict[int, np.ndarray]:
    """Shape a rich zone drifts towards when ``income_effect`` > 0."""
    wk = 0.10 + _bump(10, 3, 0.5) + _bump(20, 3, 0.6)
    we = 0.10 + _bump(12, 3, 0.6) + _bump(21, 3, 0.7)
    return {0: wk / wk.sum(), 1: we / we.sum()}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_zones(cfg: CityConfig, rng: np.random.Generator):
    """Zones on a jittered grid of a 20 x 15 km city; south = mountains."""
    gx, gy = np.meshgrid(np.arange(cfg.nx), np.arange(cfg.ny))
    x = (gx.ravel() + 0.5) / cfg.nx * 20.0 + rng.normal(0, 0.25, cfg.nx * cfg.ny)
    y = (gy.ravel() + 0.5) / cfg.ny * 15.0 + rng.normal(0, 0.25, cfg.nx * cfg.ny)
    x, y = np.clip(x, 0, 20), np.clip(y, 0, 15)
    n = len(x)

    def dist(px, py):
        return np.hypot(x - px, y - py)

    centre = (9.0, 6.0)
    dc = dist(*centre)
    stations = np.array([(2, 7.5), (5, 7), (8, 6.5), (10, 6), (12, 5.5), (14, 5.2), (16, 5.5)])
    metro = np.min([dist(sx, sy) for sx, sy in stations], axis=0)
    d_air, d_rail = dist(18.0, 2.5), dist(11.0, 4.0)
    d_n1, d_n2 = dist(7.5, 7.5), dist(12.0, 5.0)

    business = np.exp(-dc / 3.5) * (0.6 + 0.4 * np.exp(-metro / 1.5))
    nightlife = np.maximum(np.exp(-d_n1 / 1.8), np.exp(-d_n2 / 1.8))
    hub = np.maximum(np.exp(-d_air / 1.5), np.exp(-d_rail / 1.2))
    elev01 = y / 15.0
    leisure = _sigmoid((elev01 - 0.88) / 0.04)
    resid = _sigmoid((dc - 4.5) / 1.5) * (1 - leisure)

    scores = np.stack([1.2 * resid + 0.1, 3.0 * business, 2.4 * nightlife,
                       3.0 * hub, 2.6 * leisure], axis=1)
    scores = scores + rng.normal(0, 0.25, scores.shape)
    e = np.exp(cfg.blur * scores - (cfg.blur * scores).max(1, keepdims=True))
    w = e / e.sum(1, keepdims=True)

    log_inc = (np.log(280.0) + 0.9 * (elev01 - 0.5) + 0.35 * business
               + 0.25 * leisure - 0.3 * hub + rng.normal(0, 0.25, n))
    income = np.exp(log_inc)
    rank = pd.Series(income).rank(pct=True).to_numpy()
    tercile = np.digitize(rank, [1 / 3, 2 / 3])  # 0 low, 1 mid, 2 high

    bus = rng.poisson(2 + 10 * business + 4 * resid + 2 * np.exp(-metro / 2.0))
    road = 5 + 10 * business + 2 * resid + rng.normal(0, 0.8, n)

    zones = pd.DataFrame({
        "zone_id": np.arange(n), "x_km": x, "y_km": y,
        "dist_center_km": dc, "metro_dist_km": metro, "bus_routes": bus,
        "road_density": road, "hub_score": hub, "business_score": business,
        "nightlife_score": nightlife, "elevation_m": 600 + 1100 * elev01,
        "income_kkzt": income, "income_rank": rank, "income_tercile": tercile,
        "true_type": w.argmax(1),
    })
    zones["peripheral"] = (zones["dist_center_km"] > zones["dist_center_km"].median()).astype(int)
    return zones, w


def make_days(cfg: CityConfig, rng: np.random.Generator) -> pd.DataFrame:
    d = np.arange(cfg.n_days)
    dow = d % 7
    is_weekend = (dow >= 5).astype(int)
    weekdays = np.where(dow < 5)[0]
    holiday_days = rng.choice(weekdays[weekdays > min(14, cfg.n_days // 5)],
                              min(cfg.n_holidays, max(1, cfg.n_days // 18)), replace=False)
    rest = np.setdiff1d(weekdays[weekdays > min(40, cfg.n_days // 3)], holiday_days)
    snow_days = rng.choice(rest, min(cfg.n_snow_days, max(1, cfg.n_days // 21)), replace=False)
    daytype = np.where(is_weekend == 1, 1, 0)
    daytype[holiday_days] = 2
    daytype[snow_days] = 3
    return pd.DataFrame({
        "day": d, "dow": dow, "is_weekend": is_weekend,
        "is_holiday": np.isin(d, holiday_days).astype(int),
        "is_snow": np.isin(d, snow_days).astype(int), "daytype": daytype,
    })


def generate_city(cfg: CityConfig | None = None) -> City:
    cfg = cfg or CityConfig()
    rng = np.random.default_rng(cfg.seed)
    zones, w = make_zones(cfg, rng)
    days = make_days(cfg, rng)
    n, n_days = len(zones), len(days)
    shapes, wealth = base_shapes(), _wealth_shapes()

    z_inc = (np.log(zones["income_kkzt"]) - np.log(zones["income_kkzt"]).mean())
    z_inc = z_inc / np.log(zones["income_kkzt"]).std()
    w_inc = cfg.income_effect * _sigmoid(2.0 * z_inc.to_numpy())

    prof = np.zeros((n, 2, 24))
    for we in (0, 1):
        mix = sum(w[:, [k]] * shapes[(k, we)][None, :] for k in range(N_TYPES))
        prof[:, we, :] = (1 - w_inc[:, None]) * mix + w_inc[:, None] * wealth[we][None, :]

    pen = 1.0 - cfg.penetration_gap * (1.0 - zones["income_rank"].to_numpy())
    daily = (cfg.base_daily * np.exp(0.35 * rng.normal(size=n)) * (w @ _VOLUME_MULT) * pen)

    dt = days["daytype"].to_numpy()
    type_mod = np.ones((n, n_days))
    for dtype_id, mult in ((1, _WEEKEND_MULT), (2, _HOLIDAY_MULT), (3, _SNOW_MULT)):
        cols = np.where(dt == dtype_id)[0]
        type_mod[:, cols] = (w @ mult)[:, None]
    day_noise = np.exp(rng.normal(0, 0.07, n_days))[None, :]
    zd_noise = np.exp(rng.normal(0, 0.08, (n, n_days)))
    level = daily[:, None] * type_mod * day_noise * zd_noise

    use_weekend = np.isin(dt, [1, 2]).astype(int)
    lam = level[:, :, None] * prof[:, use_weekend, :]
    counts = rng.poisson(lam).astype(np.int32)

    return City(cfg, zones, days, counts, lam.astype(np.float32), w)


def apply_bus_lane(city: City, zone_ids, start_day: int, effect: float,
                   seed: int = 0) -> np.ndarray:
    """Counterfactual counts after a dedicated bus lane opens on ``start_day``.

    Buses become faster in the corridor, so taxi/ride-hail demand in the peak
    hours (7-9 and 17-19) of the affected zones is thinned by ``effect``.
    Returns a *new* counts array; the city is not modified.
    """
    rng = np.random.default_rng(seed)
    out = city.counts.copy()
    peak = np.r_[7:10, 17:20]
    zone_ids = np.asarray(list(zone_ids), dtype=int)
    if len(zone_ids) == 0:
        return out
    block = out[np.ix_(zone_ids, np.arange(start_day, city.n_days), peak)]
    out[np.ix_(zone_ids, np.arange(start_day, city.n_days), peak)] = rng.binomial(
        block, 1.0 - effect).astype(np.int32)
    return out
