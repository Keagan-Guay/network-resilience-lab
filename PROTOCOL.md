# Experiment protocol (written before the experiments were run)

`protocol.json` holds every parameter. `python project.py freeze` writes `protocol.lock` (its SHA-256);
`python project.py run` refuses to start if `protocol.json` has changed since. This is a self-imposed check,
not an external timestamp; the git history is the real record once the project is committed.

## Question

Does a network designed only for the normal week hold up under disruptions, and what does extra
resilience cost, in cost and in service, when judged on disruptions the designer never saw?

## What was set before any experiment, and how

- **Calibration of the cost scale (done on the normal week only, no disruptions involved).** Fixed site cost,
  site capacity and the transport and penalty rates were chosen so the *nominal* cost-optimal network has
  roughly ten sites at about 70% utilisation. Two or three trial values were tried on the normal-week problem.
  The disruption set-ups played no part.
- **Smoke tests.** Before freezing, one smoke run of the stochastic design used held-out seed 202. It was a
  timing check; its numbers were discarded and the held-out seed was changed to 7919 afterwards, so the held-out
  scenarios used in the results were never looked at during design.
- **Design scenarios** (seed 101) are used to pick designs. **Held-out scenarios** (seed 7919) are used only to judge them.
  Held-out has three times as many sampled events per type, new hazard centres and severities, and 12 compound
  events (two disruptions at once) that the design never saw.
- Event probabilities are **assumptions**, not estimates (listed in `protocol.json`). The sensitivity study varies them.

## Designs compared (all choose open sites from the same 40 candidate metros)

| Name | What it is |
|---|---|
| `top_population_nearest` | Open the K\* most populous candidates, each zone ships to its nearest open site (static rule). The "intuitive current network" baseline |
| `greedy` | Greedy-add heuristic on the normal-week cost, LP allocation |
| `cost_optimal_nearest` | Cost-optimal sites, but orders follow the static nearest-site rule (isolates the value of optimised allocation) |
| `cost_optimal` | MILP on the normal week, best K over a sweep K=3..30 |
| `cost_optimal_plus2` | Nominal-optimal with K\*+2 sites ("just open more sites") |
| `resilient_A` | MILP on the normal week plus a capacity-headroom rule and a dual-coverage (dual-sourcing) rule |
| `resilient_B` | Scenario-based: one set of open sites, a separate recourse allocation for every design scenario, minimising expected cost. Solved by local search (see Deviations) |

Every design is scored with its *best allocation after the disruption is known* (an LP), except the two `*_nearest`
designs, which use the static rule. A design is the set of open sites; allocation is operational and adapts.

## Metrics

Weekly expected cost = fixed site cost + safety-stock carrying + expected (transport + late penalty + unmet penalty).
Service: fill rate (share of orders served), on-time share (share served within the lead-time promise).
Resilience premium = nominal-week cost of the resilient design minus the cost-optimal design.

## Pre-stated decision rules (what counts as "the resilient design helps")

1. On held-out **event scenarios**, mean fill and mean variable cost are compared with paired differences and a
   95% bootstrap interval over scenarios. "Helps" requires the whole interval to favour the resilient design.
2. A design that is better on the design scenarios but not on held-out is reported as **not generalising**.
3. Results are reported per event type; a type where resilience does not help is stated as such, not averaged away.
4. If `resilient_A` or `resilient_B` does not beat `cost_optimal_plus2` (simply more sites), that is reported.

## Other analyses

- Risk pooling: safety stock against number of sites, analytic and Monte Carlo, independent and correlated demand.
- Stress tests: capacity cut, demand surge, one to three simultaneous site outages.
- Sensitivity: re-solve under changed cost, capacity, service and event-frequency parameters.

## Honest limits stated up front

Simulation only. Demand is synthetic (population times a rate times seeded noise). Costs and event probabilities
are assumed. Distances are great-circle times a circuity factor, not routed. No real order, supplier or carrier
data. Nothing here estimates savings in any real network.

## Deviations and disclosures (added before the final run was recorded)

- **B was planned as a monolithic two-stage MILP.** In the pre-freeze smoke test it ran 17 minutes without closing any gap, and a Benders
  decomposition tried afterwards reached a lower bound of about $5.0M against an upper bound of about $9.7M after 12 iterations at roughly
  50 s each. Both were abandoned. B is a local search on the exact expected cost (no optimality certificate). This was decided before the freeze and before any held-out scenario was looked at.
- **The smoke run saw held-out seed 202**, which was then replaced by 7919. A later quick smoke run of the whole pipeline used seed 999 (`--quick`).
- **The full pipeline was run twice with identical outputs** (same seeds). After the first full run I looked at the held-out results and added one
  comparison that rule 4 above already required (the resilient designs against `cost_optimal_plus2`, file `heldout_paired_vs_cost_optimal.csv`). Nothing else changed
  between the runs except that. No parameter, design rule or scenario was altered after any held-out look.
- The 90% on-time constraint, and the unmet penalty, turned out not to bind in the nominal problem (sensitivity table), so they do not drive the nominal design.
- **Three checks added after the first full runs, after I had seen the main results** (so they are not pre-registered, and are labelled that way in the README): (1) seven hand-written compound events (`scripted_events.csv`),
  (2) six restarts of the design-B local search from random site sets (`resilient_B_multistart.csv`), (3) the main comparison repeated on three other synthetic demand shapes (`robustness_demand_shapes.csv`).
  None of them changes any design, parameter or earlier number; the main results were regenerated and checked to be byte-identical.
