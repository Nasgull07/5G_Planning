# Traffic-load balancing: updated results

*Manuscript continuation from page 12. This section uses the updated K=35
weekday-peak experiment; it does not revise the preceding report pages.*

## Peak-hour comparison

The four assignment methods were compared using the same 500 RRHs, 35 BBU
pools, and estimated weekday traffic at the network peak, 21:20. The total
traffic is 26.701 TB per 10-minute interval, or an average of 4.577 million
MB/h per pool. Pool placement and RRH assignment vary by method, but total
network demand is conserved.

The relocated configuration retains 18 pools in Area 1 and 17 in Area 2.
Candidate BBU locations are existing RRH sites, and each RRH is checked
against its area-specific distance limit (2 km or 5 km). All 500 RRHs are
assigned exactly once, with no distance-limit violations.

**Table 1. Comparison at the weekday peak (K=35).** CV is the population
coefficient of variation of traffic across BBU pools. Maximum-load values are
in million MB/h.

| Assignment method | Maximum pool load (million MB/h) | Traffic CV | Mean distance (km) | RRH-count SD (RRHs/pool) | Maximum / mean load |
|---|---:|---:|---:|---:|---:|
| Nearest-pool | 12.099 | 48.77% | 1.399 | 5.01 | 2.64x |
| RRH-count balanced | 10.808 | 37.25% | 1.600 | **2.57** | 2.36x |
| Traffic balanced, fixed positions | 10.808 | 33.47% | 1.933 | 3.86 | 2.36x |
| Traffic balanced, relocated positions | **5.087** | **16.23%** | 2.067 | 2.81 | **1.11x** |

Traffic-aware relocation gives the most even traffic distribution in this
comparison. Relative to traffic balancing with fixed positions, it reduces
the traffic CV by 51.5% and the maximum pool load by 52.9%; the maximum-to-mean
ratio falls from 2.36x to 1.11x. The average RRH-to-BBU distance increases by
0.134 km (about 134 m), from 1.933 km to 2.067 km.

The distance cost depends on the baseline: the relocated solution is 0.668 km
farther on average than nearest-pool assignment (1.399 km versus 2.067 km),
but only 0.134 km farther than traffic balancing with fixed positions. State
the comparison baseline when describing this trade-off. The RRH-count method
has the lowest RRH-count standard deviation (2.57), while relocated traffic
balancing has the lowest traffic CV. Balancing the number of RRHs and
balancing their traffic are therefore distinct objectives.

Figure 15 shows the distance-versus-balance trade-off. Figure 16 compares
load and RRH count for every pool, making the reduction in the former visible
without implying that all pools carry identical traffic. Figure 17 shows the
assigned-distance distributions; the maximum distance is 4.994 km and every
link meets the applicable area limit. Figure 18 shows the original and
relocated BBU locations; 29 of the 35 pools moved, while the area split and
unique-site requirement were preserved.

### Algorithm flow

Figure 14 summarizes the traffic-aware relocation procedure used for the
reported result. RRHs with only one feasible pool are assigned first. The
remaining RRHs are considered in order of fewest feasible pools, highest
traffic, shortest minimum feasible distance, and RRH identifier; each is
assigned to the currently least-loaded feasible pool. Candidate locations
are accepted when they improve traffic CV, with mean distance used to break
ties.

**Figure 14. Traffic-aware relocation and assignment flowchart.**

```mermaid
flowchart TD
    A([Start: 500 RRHs, 35 pools, weekday traffic]) --> B[Calculate 10-minute weekday traffic and select 21:20 peak]
    B --> C[Initialize 18/17 pool layout using existing RRH sites]
    C --> D[Select a pool and test unused candidate sites in its area]
    D --> E[Calculate distances and feasible links using the 2 km / 5 km area limits]
    E --> F{Does every RRH have at least one feasible pool?}
    F -- No --> G[Reject candidate location]
    G --> D
    F -- Yes --> H[Assign single-option RRHs first]
    H --> I[Order flexible RRHs by fewest options, highest traffic, then distance]
    I --> J[Assign each RRH to the least-loaded feasible pool]
    J --> K[Score traffic CV; use mean distance as tie-breaker]
    K --> L{Does this improve the current layout?}
    L -- Yes --> M[Accept best candidate position]
    L -- No --> N[Keep current position]
    M --> O{Any pool/candidate improvements left?}
    N --> O
    O -- Yes --> D
    O -- No --> P[Refine assignments with strictly load-improving feasible moves]
    P --> Q{Every RRH assigned once and all limits satisfied?}
    Q -- No --> R([Reject result and report validation failure])
    Q -- Yes --> S[Report traffic, distance, and RRH-count metrics]
    S --> T([End])
```

The location search is a local, iterative search over existing RRH sites,
not a guarantee of a global optimum. It keeps the number of pools in each
area fixed and converged after eight sweeps in this run. Final assignment
refinement uses feasible RRH moves that strictly reduce the sum of squared
pool loads. The RRH-count method is included in Table 1 only as a comparison
baseline; this section does not describe how that separate method works.

## Figures

**Figure 15. Mean distance versus traffic and RRH-count balance, K=35, 21:20.**

![Distance and balancing trade-offs](../experiments/bbu_relocation/outputs/algorithm_tradeoffs_k35.png)

**Figure 16. Traffic load and assigned RRH count by BBU pool, K=35, 21:20.**

![Per-pool traffic and RRH-count comparison](../experiments/bbu_relocation/outputs/per_pool_algorithm_comparison_k35.png)

**Figure 17. Cumulative distribution of assigned RRH-to-BBU distances.**

![Assigned-distance distributions](../experiments/bbu_relocation/outputs/distance_distribution_by_algorithm_k35.png)

**Figure 18. BBU locations before and after traffic-aware relocation.**

![Fixed and relocated BBU locations](../experiments/bbu_relocation/outputs/fixed_vs_relocated_pool_locations_k35.png)

## Conclusions

For the evaluated K=35 deployment, traffic-aware balancing with relocated
BBU pools substantially reduces peak-hour load imbalance while preserving
the 2 km and 5 km area-specific connection limits. The traffic CV falls to
16.23%, and the busiest pool carries 1.11 times the mean pool load, compared
with a 33.47% CV and 2.36 times the mean when balancing traffic with fixed
positions.

This improvement comes with a moderate distance increase relative to the
fixed-position traffic-balanced solution: 134 m in mean RRH-to-BBU distance.
The nearest-pool method remains the shortest-distance option, and the
RRH-count method remains the most even by number of assigned RRHs. The
preferred method therefore depends on whether traffic balance, connection
distance, or RRH-count balance is the primary objective.

These are estimated traffic results for one weekday peak and one
35-pool deployment. The relocation search is local and tests existing RRH
sites; the results do not establish a global optimum or a deployable BBU
processing capacity. Further validation would require measured fronthaul
routes, latency and link-capacity constraints, and processing-capacity data.

### Reproducibility sources

- [Comparison metrics](../experiments/bbu_relocation/results/algorithm_comparison_metrics_k35.csv)
- [Relocation summary](../experiments/bbu_relocation/results/relocation_summary_k35.csv)
- [Relocation and assignment implementation](../experiments/bbu_relocation/scripts/optimize_existing_rrh_sites.py)
- [Figure-generation implementation](../experiments/bbu_relocation/scripts/compare_relocation_with_baselines.py)
