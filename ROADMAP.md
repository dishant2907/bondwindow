# BondWindow roadmap

**Goal:** a bonding model credible enough to discuss with someone who runs a bonder.

| Phase | Question | Work | Done when |
|---|---|---|---|
| 1 (done) | Can a DOE find a capable recipe? | Physics model, 30-run design, capability study | Worst Cpk 0.79 to 1.38 |
| 2 (done) | Does it hold with published materials and real ramps? | TC-NCF model, throughput, stacking | Paper's values reproduced; limits on throughput identified |
| 3 (next) | How do you cure every layer of a 16-high stack? | Let the recipe change by layer, or add a final cure. Trade added time against bottom-layer cure. Replace the simple heat model with a one-dimensional transient one | Every layer above 0.80 cure, with the throughput cost stated |
| 4 | What do tilt and film overflow do? | Add bond-head tilt and film squeeze-out at the die edge. Compare trends with the fillet shapes in the paper | Tilt limit for a 16-high stack |
| 5 | Does the statistics hold in the industry's tool? | Repeat both studies in JMP from the exported tables | JMP report saved in the repo |

**Why phase 3 comes first:** under-cured bottom layers are the biggest problem phase 2 found, and also its least certain result.
