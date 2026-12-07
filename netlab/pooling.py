"""Risk pooling: how safety stock changes with the number of sites (part c).

Analytic: SS_j = z * sqrt(LT * phi * L_j) per SKU-class aggregate => total across a network of K equal sites
scales like sqrt(K) when demand is independent across zones (the square-root law). A systematic
(national) demand component is perfectly correlated across zones, so it is NOT pooled away.

Monte Carlo check (with SKU classes of Zipf-shaped sales and Poisson-gamma weekly demand) measures the
empirical 95th-percentile lead-time-demand excess per site and SKU, summed over sites and SKUs.
"""
import numpy as np


def zipf_shares(n, s=1.0):
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()


def mc_safety_stock(I, flows, weeks=800, n_sku=60, lt_weeks=2, theta=0.0, phi=1.0, z_q=0.95, seed=7):
    """Empirical total safety stock (units) for a design whose normal-week allocation is `flows`
    (sparse zones x candidates). Weekly demand for zone i, SKU k ~ Poisson(mean) with mean = d_i s_k * g_kw,
    g = Gamma(mean 1, cv theta) shared by all zones (national swing in that SKU's demand)."""
    rng = np.random.default_rng(seed)
    f = np.asarray(flows.todense())
    d = np.maximum(f.sum(1), 1e-9)
    frac = f / d[:, None]                      # share of each zone's orders sent to each site
    open_j = np.where(f.sum(0) > 0)[0]
    frac = frac[:, open_j]
    s = zipf_shares(n_sku)
    mu = I.d[:, None] * s[None, :] / phi       # per-zone mean, scaled so that var >= mean via gamma mixing
    W = weeks + lt_weeks
    g = np.ones((W, 1, n_sku)) if theta <= 0 else rng.gamma(1 / theta**2, theta**2, (W, 1, n_sku))
    wk = rng.poisson(mu[None, :, :] * g)       # (W, zones, SKU)
    site = np.einsum('wzk,zj->wjk', wk.astype(np.float32), frac.astype(np.float32))
    lt = sum(site[t:t + weeks] for t in range(lt_weeks))          # lead-time demand
    mean = lt.mean(0)
    q = np.quantile(lt, z_q, axis=0)
    return float(np.maximum(q - mean, 0).sum()), int(len(open_j))
