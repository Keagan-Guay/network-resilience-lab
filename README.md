# Network Resilience Lab

**Which sites should a distribution network open, and does a network built for the normal week survive a bad one?**

Built by Keagan Guay. This is a simulation: real US city locations, synthetic order demand, assumed costs. It is not a production planning tool and it makes no claim about savings in any real network.

## The question

Choose which of 40 candidate metro sites to open and how to allocate demand to them, minimising fixed site cost, safety-stock carrying cost, transport and lateness, subject to a lead-time promise. Then break the network (site outages, regional outages, capacity cuts, demand surges, slow lanes, supplier delays) and ask three things:

1. How much worse is a cost-optimal design than baselines, in a normal week?
2. What does buying resilience cost, and what service does it keep, **on disruptions the design never saw**?
3. Where does resilience *not* help?

## Data

| | |
|---|---|
| Real | GeoNames `cities15000`: place names, coordinates, populations. CC BY 4.0, [source](https://download.geonames.org/export/dump/cities15000.zip). Fetched by `download_data.py`, SHA-256 recorded in `results/manifest.json`. Raw file is not committed. |
| Synthetic | Order demand = population x a fixed rate x seeded lognormal noise. 200 demand zones (cities within 50 km merged), about 1.98 million orders a week in total. |
| Not used | Any real order data. Olist (Brazil) needs a Kaggle login, so I did not use it. |

## Model in one paragraph

A capacitated facility-location MILP (SciPy, HiGHS) decides which sites open. Given open sites and a scenario, an allocation LP re-routes orders at least cost, so a design is judged on its best response after a disruption. Safety stock follows the square-root law, linearised for the MILP and evaluated exactly afterwards. Two resilient designs are compared with the cost-optimal one: **A** adds capacity headroom and dual-coverage rules to the MILP; **B** minimises expected cost over a set of design scenarios (local search, a heuristic). Details and every modelling choice with its weakness: [METHODS.md](METHODS.md). The experiment plan, written before the runs, with deviations disclosed: [PROTOCOL.md](PROTOCOL.md).

## Results

How to read: weekly cost = fixed + safety stock + (expected) transport, lateness and unserved-order penalties. "Fill" is the share of orders served at all; "on time" is the share delivered within 2 days. "Cost-optimal + 2 sites" is the simple alternative to a clever resilient design: take the cost-optimal network and open two more sites. Every number is a simulation under assumed rates.

All costs are weekly, in assumed dollars. Held-out means 108 scenarios drawn with a different seed (new hazard centres and severities, plus 12 compound events) that were not used to pick any design.

### 1. Normal week: cost-optimal design against baselines

| Design | Sites | Normal-week cost | vs cost-optimal |
|---|---|---|---|
| **Cost-optimal MILP** | 10 | $8.96M | - |
| Greedy add heuristic | 10 | $9.00M | +0.4% |
| Cost-optimal sites, static nearest-site rule | 10 | $9.54M | +6.5% |
| Ten most populous metros, nearest-site rule | 10 | $13.05M | +45.7% |

The greedy heuristic is close to the MILP here. The big losses come from choosing sites by population and from allocating by a fixed rule.

### 2. Cost of resilience and what it keeps (held-out)

| Design | Sites | Extra normal-week cost | Expected weekly cost incl. events | Mean fill, event scenarios | Worst fill |
|---|---|---|---|---|---|
| Cost-optimal | 10 | - | $10.21M | 98.6% | 73.4% |
| Cost-optimal + 2 sites | 12 | +$0.19M (+2.1%) | $9.94M | 99.8% | 89.2% |
| Resilient A (headroom + dual cover) | 11 | +$0.05M (+0.5%) | $9.91M | 99.5% | 82.3% |
| Resilient B (scenario-based) | 11 | +$0.09M (+1.0%) | $9.73M | 99.5% | 77.0% |

Expected cost uses *assumed* event frequencies (roughly 35% to 40% of weeks see some event) and a $40 penalty per unserved order. Change either and the ranking can move; see sensitivity below.

Paired comparison over the 108 held-out event scenarios (mean difference in variable cost, 95% bootstrap interval; extra fixed cost not included):

| Design vs cost-optimal | Fill | Variable cost |
|---|---|---|
| Resilient A | +0.95 pp (0.53 to 1.44) | -$1.47M (-1.82 to -1.15) |
| Resilient B | +0.92 pp (0.50 to 1.38) | -$2.03M (-2.48 to -1.61) |
| Cost-optimal + 2 sites | +1.20 pp (0.61 to 1.89) | -$2.19M (-2.66 to -1.77) |

**The resilient designs do not clearly beat simply opening two more sites.** Against +2 sites: A has higher variable cost (+$0.72M, interval 0.58 to 0.89) and lower fill; B is not distinguishable on variable cost (+$0.15M, interval -0.07 to 0.39) and has slightly lower fill (-0.28 pp, interval -0.63 to -0.02). B wins on *expected total* cost because +2 sites carries more fixed cost, not because it protects better. On worst-case fill, +2 sites is clearly best (89% against 77%).

### 3. Named disruptions (fill rate / total weekly cost)

| Disruption | Cost-optimal | +2 sites | Resilient A | Resilient B |
|---|---|---|---|---|
| Normal week | 100% / $8.96M | 100% / $9.15M | 100% / $9.01M | 100% / $9.05M |
| Largest site down | 100% / $12.39M | 100% / $12.30M | 100% / $12.16M | 100% / $11.02M |
| Gulf Coast regional outage | 100% / $10.95M | 100% / $10.72M | 100% / $10.59M | 100% / $10.94M |
| California regional outage | 100% / $10.93M | 100% / $10.04M | 100% / $10.98M | 100% / $11.02M |
| Northeast regional outage | 98.1% / $20.02M | 100% / $17.46M | 100% / $17.32M | 100% / $14.71M |
| Capacity cut 30% | 97.5% / $14.94M | 100% / $11.66M | 100% / $11.76M | 100% / $10.41M |
| Demand surge +40% | 98.1% / $17.63M | 100% / $13.48M | 100% / $13.77M | 100% / $11.97M |
| Lane delay, Chicago region | 100% / $10.32M | 100% / $10.38M | 100% / $10.24M | 100% / $10.65M |
| Supplier delay, LA hub 50% | 100% / $10.49M | 100% / $9.66M | 100% / $10.52M | 100% / $10.56M |

### 4. Where resilience did not help

- **Single-site outages:** the cost-optimal network already keeps 100% of orders served after losing any one site (it runs at about 71% utilisation). The cost is lateness, not lost orders.
- **Lane delay, supplier delay and most regional outages:** fill is already 99.7% to 100% for every design, so extra sites mostly add cost. In the named table B and A cost *more* than cost-optimal for the Gulf Coast, California, Chicago-lane and LA-hub cases.
- **Compound events** are the hard case for everyone: mean fill 92.6% (cost-optimal), 95.6% (B), 96.0% (A), 98.0% (+2 sites).
- **Stress tests:** the cost-optimal design starts losing orders at 70% capacity or 1.4x demand; A and B hold to about 60% capacity and 1.5x demand; +2 sites holds longest (about 1.6x). See `charts/stress_tests.png`.

### 5. Risk pooling

Network safety stock grows with the number of sites roughly as the square-root law predicts when demand is independent (cost 1.82x from 8 to 30 sites; Monte Carlo 1.89x, square-root law 1.94x). With a 10% demand swing shared by every zone, it barely moves (+2%) because a shared swing is not pooled away; at those settings, safety stock alone would not penalise a bigger network. See `charts/risk_pooling.png`.

### 6. Sensitivity (re-solving the nominal design)

The optimal count stays between 9 and 13 sites under halving or doubling fixed cost or transport cost, but the chosen *sites* change a lot (sites in common with the base design: 4 to 8 of 10). Keeping the base design costs 2.6% to 4.5% more than re-optimising. The unmet penalty and the 85% to 95% on-time requirement do not change the nominal design at all (not binding). Site capacity matters most: at 10% of demand per site the base design costs 46% more than a re-optimised one. Raising event frequency 4x moves B from 11 to 13 sites. Table: `results/sensitivity.csv`.

### 7. Extra checks (added after I had seen the main results, so not pre-registered; see PROTOCOL.md)

**Seven hand-written compound events** (invented for this project, not historical data; `results/scripted_events.csv`). Mean fill across them: cost-optimal 89.7%, A 93.3%, B 93.3%, +2 sites 95.4%; mean total weekly cost $24.3M, $21.1M, $20.5M and $18.9M. Two events dominate: a pandemic-style surge (demand 1.6x, capacity 0.8x) and a peak season with labour action (1.4x, 0.7x) leave cost-optimal at 70% fill, A and B at 77%, and +2 sites at 84%. A Northeast grid failure leaves cost-optimal at 87.7%, A and B at 98.8%. No design survives a capacity-limited surge, and this network was never sized for one.

**Other demand shapes** (rebuilt designs and fresh held-out scenarios; `results/robustness_demand_shapes.csv`). Expected weekly cost in $M:

| Demand | Cost-optimal | +2 sites | A | B |
|---|---|---|---|---|
| Noisier (sigma 0.6, other seed) | 8.75 | 8.72 | 8.75 | 8.65 |
| Concentrated in big metros (pop^1.3) | 10.42 | 9.62 | 9.56 | 9.46 |
| Spread out (pop^0.7) | 10.27 | 9.93 | 9.93 | 9.93 |

The pattern holds: cost-optimal is never best and B is best or tied. But the size of the gain depends on the demand shape (about 1% to 9% below cost-optimal), A is no better than cost-optimal under the noisier demand, and with spread-out demand A and B end up as the same design.

**Restarting design B** from six random site sets (`results/resilient_B_multistart.csv`): five ended at 11 sites and one at 12, with expected design-scenario cost 9.61M to 9.94M against B's 9.52M. None beat B, but they land 0.9% to 4.5% above it, so the search has local optima and B is not shown to be optimal.

## What did not work

- **Olist data:** needs a Kaggle account. Synthetic demand on real geography instead.
- **Monolithic stochastic MILP for design B:** 75 scenario blocks, no gap closed in about 17 minutes of HiGHS.
- **Benders decomposition for B:** lower bound about $5.0M against an upper bound about $9.7M after 12 iterations of about 50 s each; abandoned. B is a local search over all 40 sites; it is certified optimal only within a 26-site pool (section 7).
- **Single-site outages** barely separate the designs here, which I did not expect: the "resilience" benefit comes from capacity cuts, surges and compound events.
- **Design B is not proven optimal over all 40 sites:** random restarts of the local search end up 0.9% to 4.5% worse than B, and the exact check covers only a 26-site pool (section 7).

**But B is optimal inside a 26-site pool.** Restricting the candidate pool to the 26 sites that appear in any design (or in any cost-optimal design for 8 to 14 sites) lets the full scenario MILP solve to a 0.2% gap in about 14 minutes, and it returns exactly B's 11 sites (`python project.py bcheck`, `results/resilient_B_pool_check.json`). That does not prove B is optimal among all 40 sites, only among those 26.
- **The B-over-A ordering is fragile:** B's advantage is about 2% of expected cost, from assumed frequencies.

## Limits

Simulation only. Demand, costs and event probabilities are assumed; distances are great-circle times 1.25; one site size; no inbound network, SKU-level policy or demand correlation in the optimisation; held-out scenarios come from the same generator as design scenarios, so held-out tests over-fitting to a sample, not a different world. Do not read any number as an estimate of a real network or a real saving.

## Power BI dashboard

A three-page Power BI report over the same simulation (synthetic demand on real US city locations, assumed costs; no real network or savings). Pick a design and a disruption and the map shows which demand zones are served on time, late or not at all. To open it, download the repository, open `powerbi/NetworkResilience.pbip` in Power BI Desktop and choose **Refresh now**; the data is stored inside the project, so no connection or account is needed. The map needs map visuals enabled (File, Options and settings, Options, Security).

![Disruption map: Northeast regional outage, cost-optimal design](docs/powerbi/disruption-map.jpg)

![Cost against resilience for each design](docs/powerbi/cost-vs-resilience.jpg)

![On-time and served rates for every design under every named disruption](docs/powerbi/where-it-breaks.jpg)

## Run it

```bash
python -m pip install -r requirements.txt
python project.py test        # 23 unit tests (2 more run only once the data is downloaded)
python project.py data        # download GeoNames (no account, no key)
python project.py verify      # check saved results against the manifest and recompute headline numbers
python project.py demo        # re-evaluate the saved designs on the named disruptions (about a minute)
```

To reproduce everything (about 25 minutes on 8 cores): `python project.py freeze` (once), `python project.py run`, `python project.py charts`, `python project.py dashboard`.

**Dashboard:** open `docs/index.html` in a browser. It is self-contained (no server, no keys, no external libraries). Choose the number of sites, the design and a disruption; the map, service and cost update. A link such as `docs/index.html#k=10&fam=cost_optimal&sc=Northeast%20regional%20outage` opens a chosen view.

![Dashboard, Northeast regional outage, cost-optimal design](docs/img/dashboard_northeast_outage.png)

![Dashboard default view](docs/img/dashboard_default.png)
 It can be hosted free from the `docs/` folder with GitHub Pages.

## Files

`project.py` entry point | `download_data.py` | `protocol.json`, `protocol.lock`, `PROTOCOL.md` | `METHODS.md` | `netlab/` code (`data`, `model`, `scenarios`, `local`, `pooling`, `experiments`, `charts`, `dashboard`, `verify`) | `tests/` | `results/` CSVs and `manifest.json` (including `scripted_events`, `resilient_B_multistart`, `robustness_demand_shapes`) | `charts/` PNGs | `docs/index.html` dashboard.

Data attribution: GeoNames, https://www.geonames.org, CC BY 4.0. Code: MIT licence.
