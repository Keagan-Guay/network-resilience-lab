# Interview notes (for me, and fine to publish)

## 30-second version
I built a simulation of a distribution network: pick which of 40 US metro sites to open and how to allocate demand, then break the network with outages, capacity cuts, surges and slow lanes and see what a cost-optimal design loses. Real city geography, synthetic demand, assumed costs. Result: designing only for the normal week leaves real exposure to capacity cuts and surges, but the cheap fix (two more sites) does about as well as the clever resilient designs.

## Numbers I can defend (all simulation, assumed rates)
- Cost-optimal network: 10 sites, $8.96M/week normal. Population-based site choice with a nearest-site rule: +45.7%.
- Held-out expected cost: cost-optimal $10.21M; +2 sites $9.94M; resilient A $9.91M; resilient B $9.73M.
- Worst-case fill on held-out scenarios: 73% cost-optimal, 89% +2 sites, 82% A, 77% B.
- Single-site outages barely hurt (network runs at about 71% utilisation); capacity cuts, surges and compound events are what hurt.

## Questions I should expect
- **Why synthetic demand?** The usual real dataset (Olist) needs a login. Geography and populations are real (GeoNames); order volume is population times a rate times seeded noise. I make no savings claim.
- **How do you know the resilient design isn't overfit?** Designs were chosen on one scenario set and judged on a held-out set with a different seed, three times as many scenarios and compound events. Same generator though, so it tests over-fitting to a sample, not a different world.
- **Did the resilient design win?** Against cost-optimal, yes, with paired bootstrap intervals. Against simply opening two more sites, no: A is worse on variable cost, B is indistinguishable, and B only wins on expected total cost because +2 sites carries more fixed cost.
- **Is design B optimal?** It is a local search. Exactly optimal within a 26-site pool (0.2% gap); not proven over all 40 sites. Random restarts end 0.9% to 4.5% worse.
- **What drives the conclusion?** The $40 unserved-order penalty and the assumed event frequencies. Sensitivity tables are in results/sensitivity.csv.
- **Why a linearised safety-stock cost in the MILP?** Safety stock is concave (square-root law). I use a secant between 25% and 100% of site capacity for the MILP and report the true formula afterwards.
- **What would you do with real data?** Replace synthetic demand with order history by region, estimate event frequencies and outage durations from incident logs, and add inbound flows and more than one site size.

## What not to say
- No savings claims, no "this would improve a real network".
- Do not call B optimal without the 26-site qualifier.
- The seven scripted events are invented, not historical.
