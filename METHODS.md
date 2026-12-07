# Methods: what was modelled, why, and what each choice costs you

This file is the interview crib sheet. Every modelling choice is here with its reason and its weakness.

## 1. Data (real geography, synthetic demand)

- **Real:** the GeoNames `cities15000` file (all places with population over 15,000): names, coordinates, population.
  Licence CC BY 4.0. Downloaded by `download_data.py`, SHA-256 recorded in `data/raw/SOURCE.json` and `results/manifest.json`.
  Raw data is not committed.
- **Why not a real order dataset:** the best-known one (Olist, Brazil) needs a Kaggle login, which the brief ruled out.
  Mirrors exist but I could not confirm their provenance or licence, so I did not use them.
- **Zones:** US cities (excluding Alaska and Hawaii) are merged greedily, largest first, into any existing zone within
  50 km. That stops the five New York boroughs counting as five demand points. The 200 biggest zones are kept
  (about 199 million people in the file's city populations; the merge chain makes the largest zones metro-sized).
- **Demand is synthetic:** `orders/week = population/1000 x 10 x propensity`, propensity a seeded lognormal (sigma 0.25, mean 1).
  The 10 per thousand people is arbitrary. Nothing about the pattern is real except that people live where cities are.
- **Candidate sites:** the 40 most populous zones. Real sites need not be in big cities. A rich-region bias is built in.
- **Distance:** great-circle distance times 1.25 (road circuity). Lead time = 1 day handling + km / 800. On time = within 2 days (800 km road).
  Lanes longer than 2,400 km do not exist, so a zone with no open site in reach goes unserved.

## 2. Cost model (all rates are assumptions)

| Item | Value | Note |
|---|---|---|
| Fixed cost per open site per week | $550k x index 0.8 to 1.2 | index rises with the metro's log population (land/labour proxy) |
| Site capacity | 14% of total weekly demand | one size only; fewer than 8 sites cannot cover demand |
| Transport | $0.006 per order-km | |
| Late delivery | $4 per order | when lead time (including any delay) exceeds 2 days |
| Unmet demand | $40 per order | lost margin plus goodwill; the biggest lever on resilience conclusions |
| Safety-stock carrying | see section 3 | |

The scale (fixed cost and capacity) was calibrated on the normal-week problem only so that the nominal optimum is
about ten sites at about 70% utilisation. It was not tuned using disruptions.

## 3. Holding-type cost: safety stock and the square-root law

For a site with weekly load L and independent, Poisson-like demand across N SKUs, safety stock is
`z x sqrt(LT x phi x N x L)` units. Valued at $60 a unit and 25% a year, that is `kappa x sqrt(L)` dollars a week.
Concave in L, so a fixed-charge-style linearisation is needed in the MILP: I use the secant through L = 0.25C and L = C
(`a + b L`). `design_milp` therefore minimises with the secant; every reported cost uses the true square-root
formula. `results/design_sweep_cost_optimal.csv` shows both (`safety_stock_true` against `safety_stock_linearised`).

Weakness: the linearisation is exact only at two loads, and I assume demand is independent across zones. Section 6
shows what correlation does.

## 4. Models

**(a) Design MILP (`design_milp`).** Binary open variable per candidate; continuous flow per (zone, site) lane plus an
unmet variable per zone. Minimise fixed + secant safety stock + transport + late + unmet, subject to demand balance,
capacity, strong linking (`flow <= demand x open`, which tightens the relaxation) and an on-time share of at least 90%
in the normal week. SciPy `milp` with HiGHS. K is fixed per run to draw the cost-against-sites curve, and free for the headline design.

**Recourse LP (`recourse`).** Given open sites and a scenario, the cheapest allocation. A design is judged by what it can
do after the disruption is known. Two baselines use a static nearest-site rule instead, to measure what optimised
allocation is worth.

**(b) Resilient designs.**
- *A: rules.* The nominal MILP plus capacity headroom (total capacity at least 1.45 x demand) and dual coverage
  (at least 80% of demand has two open sites within 1,200 km). Needs a binary per zone for "covered twice".
- *B: scenario-based.* Minimise fixed + safety stock + expected variable cost over a set of design scenarios, each with
  its own recourse allocation. Expected cost uses the scenario probabilities, with the leftover probability on a normal week.
  Solved by local search (add, drop, then swap one site, every candidate scored exactly). **It is a heuristic with no optimality
  certificate.** See README, "What did not work".

**Scenarios.** Single-site outage (every candidate, N-1), regional outage (a hazard circle of 250 to 450 km around a random
large city), capacity cut at all sites (60 to 85% left), demand surge (national or regional), lane delay (outbound lanes from
a region +2 days and 1.5 x cost) and supplier delay (the sites fed by one of three illustrative inbound hubs lose 30 to 60% of capacity).
Held-out scenarios add compound events.

**(c) Risk pooling (`pooling.py`).** Analytic safety-stock cost against K from the saved designs, plus a Monte Carlo
(Poisson-gamma weekly demand by SKU with Zipf-shaped sales, empirical 95th-percentile excess over lead-time demand),
with and without a 10% national swing shared by all zones.

**(d) Stress and sensitivity.** Capacity and demand swept along a line; one to three random sites down; re-solves under changed
costs, capacity, service and (for B) event frequency.

## 5. Evaluation rules

Designs are chosen on design scenarios (seed 101) and judged on held-out scenarios (seed 7919), three times as many plus
compound events. Paired differences against the cost-optimal design come with 95% bootstrap intervals over scenarios.
Scenarios are not independent draws of a real process, so the intervals describe this simulation only.

## 6. Where the model is weakest

- Event probabilities and the $40 unmet cost drive the conclusion about whether resilience "pays". They are assumptions.
- Held-out scenarios come from the same generator as the design scenarios, only with new seeds and the compound family,
  so held-out is a test of overfitting to a sample, not of a different world.
- One site size, no multi-echelon structure, no inbound transport network, no SKU-level inventory policy, no demand correlation
  in the optimisation (only in the pooling check), deterministic lead times.
- Local search for B can miss better designs. If it is beaten by simply adding sites, the README says so.

## 7. Added checks

`scripted_events` (seven stacked, invented events), a six-restart diagnostic of the local search, and a rerun of the whole comparison on three other demand shapes (`pop_exponent`, noisier propensity). They were added after the main results were seen and change no earlier number.
