# Analysis and Conclusion

## 1. Contributions Overview

The preliminary report committed to four lines of work. All four are complete, and the final evaluation extended beyond them with four additional node classification tasks unique to synthetic agent data.

| Contribution | Status |
|---|---|
| OASIS logs → TGM-compatible temporal graph pipeline | Complete |
| Structural/temporal alignment comparison to a real TGB benchmark | Complete (tgbl-subreddit, a Reddit-style graph directly comparable to our Reddit simulation) |
| Temporal link prediction evaluation — EdgeBank, TGAT, GCN | Complete |
| Cross-benchmark model performance comparison | Complete (TGAT run on both OASIS and tgbl-subreddit under identical conditions) |
| Node classification from agent ground-truth labels (bonus) | Complete — four tasks: activity level, behavior archetype, MBTI, primary topic |

---

## 2. Temporal Link Prediction on the OASIS Graph

**Table 1. Link prediction results on the OASIS-generated temporal graph (70/15/15 chronological split, 20 random negatives per positive).**

| Model | Val MRR | Val H@1 | Val H@10 | Test MRR | Test H@1 | Test H@3 | Test H@10 |
|---|---|---|---|---|---|---|---|
| EdgeBank | 0.0619 | 0.0009 | 0.2704 | 0.0609 | 0.0000 | 0.0038 | 0.2483 |
| TGAT | 0.0907 | 0.0218 | 0.2106 | 0.0916 | 0.0218 | 0.0664 | 0.1829 |
| GCN | **0.1729** | **0.0588** | **0.4288** | **0.1831** | **0.0531** | **0.1697** | **0.4815** |

The most consequential finding is the ordering: an atemporal GCN outperforms TGAT across every metric, and TGAT only marginally beats the heuristic EdgeBank baseline on MRR while losing to it on Hits@10. This inversion — where a model that ignores time altogether dominates — directly confirms the hypothesis stated in the preliminary report: **predictive signal in the OASIS graph is driven by static structural connectivity rather than temporal dynamics.**

The explanation is structural. With 150 agents interacting across 150 simulation steps, the same pairs of agents repeatedly interact in ways determined largely by their fixed behavioral archetypes and follow graph, producing a stable connectivity skeleton. Once a GCN learns which node neighborhoods are likely to co-activate, it achieves high precision. TGAT's attention over temporal neighborhoods provides no additional signal because the temporal sequence of interactions is too regular to contain information beyond what the graph topology already encodes.

EdgeBank's non-zero Hits@10 (0.248) confirms that a meaningful fraction of test edges are exact repetitions of past edges — but without fine-grained temporal memory, EdgeBank cannot distinguish *which* past pairs will repeat in a given window, so its MRR remains low.

---

## 3. Cross-Benchmark Comparison: OASIS vs. tgbl-subreddit

**Table 2. TGAT performance on the OASIS synthetic graph vs. the tgbl-subreddit real benchmark (identical model hyperparameters).**

| Dataset | Val MRR | Val H@10 | Test MRR | Test H@10 | Train time (s) |
|---|---|---|---|---|---|
| OASIS (synthetic, 150 nodes) | 0.0907 | 0.2106 | 0.0916 | 0.1829 | 32.6 |
| tgbl-subreddit (real, 13,289 nodes) | 0.6772 | 0.8293 | 0.5325 | 0.6667 | 412.0 |

TGAT achieves 5.8× higher test MRR on tgbl-subreddit than on OASIS. This gap cannot be attributed to scale alone. The real subreddit graph provides TGAT with the rich temporal context it is designed to exploit — users posting to subreddits at irregular but meaningful intervals, with bursty community activity around events. OASIS interactions, by contrast, are driven by a uniform step-clock and a bounded 150-agent action space, producing a temporal dimension that is too regular for time-aware attention to leverage.

The gap is therefore not a failure of the model but a diagnostic of the dataset: **the OASIS synthetic graph does not yet produce the temporal depth that separates temporal graph models from their atemporal counterparts.**

---

## 4. Structural and Temporal Graph Comparison

**Table 3. Graph-level metrics for the OASIS synthetic graph and tgbl-subreddit.**

| Metric | OASIS | tgbl-subreddit |
|---|---|---|
| Nodes | 150 | 13,289 |
| Edges | 7,028 | 27,174,118 |
| Unique node pairs | 4,425 | 516,669 |
| Avg. events per pair | 1.59 | 52.59 |
| Time span (s) | 1,897,174 | 94,694,393 |
| Reciprocity | **0.202** | 0.000 |
| Edge repetition rate | 0.375 | 0.801 |
| Degree Gini | 0.320 | 0.664 |
| Power-law exponent | 2.82 | 2.49 |
| Mean inter-event time (s) | 270.0 | 3.48 |
| Burstiness | **0.908** | 0.583 |
| Temporal locality (k=10) | 0.00171 | 0.000342 |

Four structural gaps are interpretable and directly actionable:

**Reciprocity (0.202 vs. 0.000).** OASIS agents follow each other back at a rate of roughly one in five edges. In real Reddit-style communities, the subreddit-to-user relationship is directed and never reciprocal at the graph level. High reciprocity in OASIS is an LLM artifact: agents that are prompted to decide whether to follow someone tend to mirror the social norms of cooperation in their training data rather than the asymmetric audience-building behavior of real users. This inflates the density of bidirectional connections and creates a more clustered, less hierarchical graph than real data.

**Degree inequality (Gini 0.32 vs. 0.66).** OASIS produces a near-uniform degree distribution: every agent has between 33 and 333 connections (mean 93.7). Real social networks exhibit heavy-tailed degree distributions dominated by a small number of hub nodes. The absence of viral influencer dynamics in the simulation — partly a consequence of the small agent count and capped activation fraction — means the graph lacks the structural asymmetry that temporal models must learn to navigate.

**Power-law exponent (2.82 vs. 2.49).** The exponents are in the same range (both consistent with scale-free behavior), suggesting the *shape* of the degree distribution is qualitatively plausible even if its *spread* is not. This is an encouraging result: with a larger agent population, OASIS may naturally produce heavier tails.

**Burstiness (0.908 vs. 0.583).** OASIS is paradoxically *more* bursty than the real dataset. This is a simulation artifact: many agents activate in the same step (the activation fraction mechanism), producing clusters of simultaneous edges at discrete simulation ticks rather than the smooth, organic inter-event distributions of real users. High burstiness makes temporal locality meaningless as a signal because edges within a step are not causally ordered.

**Edge repetition (0.375 vs. 0.801).** Real users repeatedly interact with the same communities over months; OASIS agents cover a wider relative range of partners across only 150 steps. Low repetition limits how much temporal models can learn from recurring patterns, which partly explains EdgeBank's weak MRR despite non-trivial Hits@10.

---

## 5. Node Classification from Agent Ground-Truth Labels

The node prediction tasks exploit a property unique to synthetic data: every agent was assigned ground-truth labels at profile generation time (activity level, behavioral archetype, MBTI personality type, primary topic interest). We test whether graph neural networks can recover these labels from the interaction graph structure alone, using GCN, GraphSAGE, and a non-graph MLP baseline (mean ± std over 5 runs).

**Table 4. Node classification results on the OASIS graph.**

| Task | Classes | Random baseline | GCN acc. | SAGE acc. | MLP acc. | Assessment |
|---|---|---|---|---|---|---|
| Activity level | 3 | 0.333 | 0.333 ± 0.004 | 0.367 ± 0.052 | 0.348 ± 0.028 | Near-chance |
| Behavior archetype | 6 | 0.167 | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | Data leakage |
| MBTI type | 16 | 0.063 | 0.007 ± 0.000 | 0.025 ± 0.021 | 0.159 ± 0.304 | Below chance |
| Primary topic | 6 | 0.167 | 0.007 ± 0.000 | 0.041 ± 0.032 | 0.212 ± 0.326 | Near-chance |

**Behavior archetype (data leakage).** All three models achieve perfect accuracy (1.000 F1-macro, zero variance) on the behavior-type task. This is not a learning achievement — it is a data leakage artifact. The behavior archetype (lurker, engager, active poster, curator, socializer, provocateur) was used directly to shape each agent's action distribution during simulation, and the resulting node features (e.g., aggregate action counts per type) trivially encode the label. This finding must be disclosed rather than reported as a positive result: **the behavior-type classification task as currently constructed does not measure meaningful generalization.**

**Activity level (near-chance).** Despite activity level (low/mid/high) being an observable aggregate property, no model exceeds 36.7% on a 3-class task with a 33.3% random baseline. The likely cause is that the activity label was derived from a profile-level parameter, while the graph captures *who* interacts with *whom*, not *how often* in a way that is structurally distinguishable from neighborhood structure alone at 150 nodes. The graph is too small and dense for degree-based activity signals to separate the three bins.

**MBTI type (below chance for GCN/SAGE).** GCN and SAGE achieve 0.7% and 2.5% respectively on 16 classes (random = 6.25%). Personality type, as assigned during profile generation, does not manifest in observable interaction structure: an INTJ agent does not form a structurally distinguishable neighborhood from an ENFP agent within the 150-step simulation. The MLP achieves 15.9% with very high variance (±30.4%), suggesting it occasionally collapses to majority-class prediction. Overall, MBTI is not recoverable from this graph.

**Primary topic (near-chance for GCN/SAGE).** Topic specialization (6 categories) similarly does not emerge in graph structure: GCN achieves 0.7%, SAGE 4.1%. The MLP again shows high variance (21.2% ± 32.6%). Content-level topic affinity requires either richer node features (e.g., post embeddings) or a longer simulation in which agents preferentially engage with topically aligned partners, neither of which is present in the current setup.

The node prediction suite, despite the leakage caveat, provides a useful diagnostic: **the OASIS graph in its current form encodes behavioral structure (follow patterns, action counts) but not latent semantic or personality properties.** This is a finding in itself — it characterizes the information content of the synthetic graph and sets a concrete target for future simulation improvements.

---

## 6. Summary of Findings

The experiments collectively answer the three research questions posed in the preliminary report:

**RQ1 — Dataset construction validity.** The OASIS-to-TGM pipeline correctly produces a non-degenerate temporal graph. Link prediction with GCN achieves Hits@10 = 0.482, confirming meaningful predictive structure. However, the graph's temporal dimension — driven by a discrete simulation step-clock and a bounded agent pool — does not preserve the inter-event time distributions or edge repetition rates of real temporal graphs. The degree distribution shape (power-law exponent ~2.82) is plausible, but degree inequality (Gini 0.32 vs. 0.66 in tgbl-subreddit) and reciprocity (0.202 vs. 0.000) reveal systematic simulation artifacts.

**RQ2 — Model evaluation on synthetic vs. real data.** On the OASIS graph, static GCN outperforms temporal TGAT (MRR 0.183 vs. 0.092), indicating that temporal dynamics in the simulation are not rich enough to provide an advantage for time-aware models. On tgbl-subreddit, TGAT achieves MRR 0.533, demonstrating that the model is capable when temporal structure is present. The synthetic graph therefore presents a qualitatively different learning problem: one where structural connectivity dominates over temporal ordering.

**RQ3 — Benchmark validity.** The OASIS graph is not yet a valid substitute for real TGB benchmarks. The 5.8× TGAT MRR gap, combined with the structural metric divergences, indicates that current synthetic data underestimates the temporal richness of real interaction data. This does not invalidate the pipeline — it identifies which simulation properties need improvement to close the gap.

---

## 7. Conclusion

We demonstrated an end-to-end pipeline from LLM-driven multi-agent simulation (OASIS) to TGM-compatible temporal graphs, and evaluated the resulting synthetic graphs on temporal link prediction and node classification. The pipeline is technically sound and produces graphs with non-trivial learning signal. The central finding is that the simulation's temporal dimension is impoverished relative to real social interaction data: a static GCN outperforms a temporal TGAT on OASIS, while the same TGAT achieves near-strong performance on tgbl-subreddit. Structural analysis identifies three specific simulation artifacts responsible — symmetric reciprocity, near-uniform degree distribution, and step-clock-driven burstiness — each of which points to a concrete design change.

The node prediction suite, run as an OASIS-unique contribution not available on real datasets, confirms that the graph encodes action-level behavioral patterns but not latent semantic or personality attributes. The behavior-type task achieves perfect accuracy due to label leakage from node features, which must be corrected in future iterations.

Taken together, the results position synthetic agent-generated graphs as a *promising but not yet mature* source of temporal graph benchmarks. The pipeline is validated; the simulation fidelity is the open problem.

---

## 8. Limitations and Future Work

**Scale.** All experiments use 150 agents and 150 steps. Degree inequality and hub formation are emergent phenomena that require larger populations. Scaling to 1,000+ agents is the most direct way to test whether OASIS can naturally produce power-law degree distributions.

**Simulation dynamics.** The step-clock activation mechanism should be replaced or supplemented with continuous-time inter-arrival sampling (e.g., Hawkes process) to produce realistic bursty-but-smooth inter-event distributions rather than discrete bursts aligned to simulation ticks.

**Reciprocity suppression.** Explicit asymmetric follow dynamics — where agents are rewarded for growing an audience rather than mutually following — would reduce reciprocity to levels observed in real directed social graphs.

**Content-aware edges.** Adding topic-similarity-weighted edge probabilities during simulation would allow primary-topic and MBTI signals to manifest in graph neighborhoods, making the node classification tasks more informative as benchmarks.

**Behavior-type leakage fix.** The behavior-type classification task should be redesigned so that the label is not derivable from the input node features. One option is to exclude action-count features and use only structural graph features as input; another is to derive the label from a post-hoc clustering of interaction patterns rather than from the simulation input parameter.

**Additional TGB baselines.** Running EdgeBank and GCN on tgbl-subreddit (and TGAT on additional OASIS configurations) would give a fuller picture of the performance landscape and allow us to isolate scale effects from temporal structure effects.
