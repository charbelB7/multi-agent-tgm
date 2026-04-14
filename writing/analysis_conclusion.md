# Analysis and Conclusion

## 1. Contributions Overview

The preliminary report committed to four lines of work. All four are complete, and the final evaluation extended beyond them with four additional node classification tasks unique to synthetic agent data, and expanded the cross-benchmark comparison to all three models across both datasets.

| Contribution | Status |
|---|---|
| OASIS logs → TGM-compatible temporal graph pipeline | Complete |
| Structural/temporal alignment comparison to a real TGB benchmark | Complete (tgbl-subreddit, a Reddit-style graph directly comparable to our Reddit simulation) |
| Temporal link prediction evaluation — EdgeBank, TGAT, GCN | Complete (5 seeds, mean ± std) |
| Cross-benchmark model performance comparison | Complete (all 3 models on both OASIS and tgbl-subreddit) |
| Node classification from agent ground-truth labels (bonus) | Complete — four tasks: activity level, behavior archetype, MBTI, primary topic |

---

## 2. Temporal Link Prediction on the OASIS Graph

**Table 1. Link prediction results on the OASIS-generated temporal graph (5 runs, mean ± std; 70/15/15 chronological split by edge count, 50 random negatives per positive edge).**

| Model | Val MRR | Val H@10 | Test MRR | Test H@1 | Test H@3 | Test H@10 |
|---|---|---|---|---|---|---|
| EdgeBank | 0.0604 ± 0.0012 | 0.2677 ± 0.0078 | 0.0602 ± 0.0007 | 0.0002 ± 0.0004 | 0.0025 ± 0.0008 | 0.2419 ± 0.0060 |
| TGAT | 0.0949 ± 0.0018 | 0.2019 ± 0.0075 | 0.0866 ± 0.0032 | 0.0184 ± 0.0043 | 0.0567 ± 0.0038 | 0.1888 ± 0.0022 |
| GCN | **0.1706 ± 0.0021** | **0.4577 ± 0.0129** | **0.1917 ± 0.0036** | **0.0571 ± 0.0066** | **0.1782 ± 0.0050** | **0.5257 ± 0.0070** |

The most consequential finding is the ordering: an atemporal GCN outperforms TGAT across every metric. GCN achieves Hits@10 = 0.526, compared to TGAT's 0.189 — a 2.8× gap. TGAT only marginally surpasses the heuristic EdgeBank on MRR (0.087 vs. 0.060), and falls behind EdgeBank on Hits@10 (0.189 vs. 0.242). This inversion — where a model that ignores time altogether dominates — is consistent with the preliminary report's hypothesis: **predictive signal in the OASIS graph is driven by static structural connectivity rather than temporal dynamics.**

With 150 agents interacting across 150 simulation steps, the same pairs of agents repeatedly interact in ways determined largely by their fixed behavioral archetypes and follow graph. This produces a stable connectivity skeleton that GCN can exploit directly. TGAT's temporal attention mechanism provides no additional signal because interaction timing within the simulation is too regular — driven by a discrete step-clock with a fixed activation fraction — rather than by organic, event-triggered patterns.

EdgeBank's non-zero Hits@10 (0.242) confirms that a meaningful fraction of test edges repeat previously seen pairs, but its near-zero Hits@1 indicates that temporal recency alone cannot rank the correct edge at the top position.

---

## 3. Cross-Benchmark Comparison: OASIS vs. tgbl-subreddit

**Table 2. Link prediction on tgbl-subreddit (real, 5 runs, mean ± std; TGB default split, official negative edge sampler).**

| Model | Val MRR | Val H@10 | Test MRR | Test H@1 | Test H@3 | Test H@10 |
|---|---|---|---|---|---|---|
| EdgeBank | 0.4518 ± 0.0002 | 0.4353 ± 0.0000 | 0.4885 ± 0.0004 | 0.4549 ± 0.0012 | 0.4753 ± 0.0000 | 0.4753 ± 0.0000 |
| TGAT | 0.6909 ± 0.0107 | 0.8167 ± 0.0071 | 0.5792 ± 0.0251 | 0.4721 ± 0.0277 | 0.6801 ± 0.0225 | 0.6994 ± 0.0221 |
| GCN | **0.7177 ± 0.0036** | **0.8116 ± 0.0087** | **0.6496 ± 0.0009** | **0.5247 ± 0.0012** | **0.7118 ± 0.0026** | **0.7623 ± 0.0051** |

**Table 3. TGAT test performance across datasets.**

| Dataset | Test MRR | Test H@10 | Negative sampling |
|---|---|---|---|
| OASIS (synthetic, 150 nodes) | 0.0866 ± 0.0032 | 0.1888 ± 0.0022 | 50 random |
| tgbl-subreddit (real, 13,289 nodes) | 0.5792 ± 0.0251 | 0.6994 ± 0.0221 | Official TGB |

TGAT achieves 6.7× higher test MRR on tgbl-subreddit than on OASIS (0.579 vs. 0.087). Two effects contribute to this gap and should be distinguished. First, real user interaction data contains richer temporal patterns — irregular posting activity, community-event-driven bursts, and long-range repetition — that temporal attention mechanisms are designed to capture. Second, the negative sampling protocol differs: OASIS uses 50 uniformly random negatives per edge, while tgbl-subreddit uses the official TGB hard negatives drawn from structurally plausible candidates. Harder negatives make TGAT's advantage over random baselines more visible. Both effects widen the raw performance numbers on the real dataset.

**The GCN-dominance finding extends to real data.** Critically, GCN also outperforms TGAT on tgbl-subreddit (MRR 0.650 vs. 0.579). This is unexpected and substantially changes the interpretation of the OASIS results. The pattern — atemporal GCN > temporal TGAT — is not specific to the synthetic graph but holds under the official TGB evaluation protocol as well. Two non-exclusive explanations are plausible: (1) the snapshot GCN captures a sufficiently rich static view of the training edge distribution that temporal ordering provides marginal lift; (2) the evaluation protocol (ranking against a fixed set of negatives, many of which may be structurally dissimilar to positives) may favor models that learn the global connectivity structure rather than fine-grained temporal dynamics. Resolving this requires ablations using time-window-aware negative sampling and model-specific hyperparameter search beyond the shared configuration used here.

---

## 4. Structural and Temporal Graph Comparison

**Table 4. Graph-level metrics: OASIS synthetic graph vs. tgbl-subreddit.**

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

**Reciprocity (0.202 vs. 0.000).** OASIS agents follow each other back at a rate of roughly one in five edges. In real Reddit-style communities, subreddit-to-user relationships are directed and produce zero reciprocal edges at the graph level. High reciprocity is an LLM artifact: agents prompted to decide whether to follow someone tend to mirror the social norms of cooperation in their training data rather than the asymmetric audience-building behavior of real users. This produces a denser, more clustered graph than real data.

**Degree inequality (Gini 0.32 vs. 0.66).** Every agent in the OASIS graph has between 33 and 333 connections (mean 93.7). Real social networks exhibit heavy-tailed degree distributions dominated by a small number of hub nodes (max degree 4,144,511 in tgbl-subreddit). The absence of viral influencer dynamics — partly a consequence of the small agent count and capped activation fraction — means the graph lacks the structural asymmetry that temporal models must learn to navigate.

**Power-law exponent (2.82 vs. 2.49).** The exponents are in a comparable range, suggesting the shape of the degree distribution is qualitatively plausible. With a larger agent population, OASIS may naturally produce heavier tails without requiring architectural changes to the simulation.

**Burstiness (0.908 vs. 0.583).** OASIS is paradoxically more bursty than the real dataset. This is a simulation artifact: many agents activate in the same step under the activation fraction mechanism, producing clusters of simultaneous edges at discrete ticks rather than the smooth organic inter-event distributions of real users.

**Edge repetition (0.375 vs. 0.801).** Real users repeatedly interact with the same communities over months. OASIS agents cover a wider relative range of partners across only 150 steps. Low repetition limits the amount temporal models can learn from recurring interaction patterns.

---

## 5. Node Classification from Agent Ground-Truth Labels

The node prediction tasks exploit a property unique to synthetic data: every agent was assigned ground-truth labels at profile generation time. We test whether GNNs can recover these labels from interaction graph structure alone, using GCN, GraphSAGE, and a non-graph MLP baseline (5 seeds, mean ± std).

**Table 5. Node classification results on the OASIS graph.**

| Task | Classes | Random baseline | GCN acc. | SAGE acc. | MLP acc. | Assessment |
|---|---|---|---|---|---|---|
| Activity level | 3 | 0.333 | 0.333 ± 0.006 | 0.353 ± 0.013 | 0.353 ± 0.017 | Near-chance |
| Behavior archetype | 6 | 0.167 | 0.221 ± 0.046 | 0.196 ± 0.036 | 0.185 ± 0.045 | Near-chance |
| MBTI type | 16 | 0.063 | **0.127 ± 0.052** | 0.041 ± 0.027 | 0.068 ± 0.030 | Weak positive (GCN only) |
| Primary topic | 15 | 0.067 | 0.092 ± 0.078 | 0.073 ± 0.037 | 0.080 ± 0.076 | Near-chance |

**Activity level (near-chance).** No model exceeds 35.3% on a 3-class task with random baseline 33.3%. Activity labels are derived from tertile splits of total node degree — an observable graph property. However, with near-uniform degree distribution (Gini 0.32, min degree 33, max 333), degree variation does not produce structurally distinguishable GNN neighborhoods.

**Behavior archetype (near-chance, leakage corrected).** All models perform near-chance: GCN 22.1%, random baseline 16.7%. In an earlier version of the experiment, behavior archetype achieved perfect accuracy (1.000) due to data leakage — the archetype parameter directly shaped each agent's action distribution, and aggregate action counts in the node feature vector trivially encoded the label. After correcting the feature construction to exclude action-count statistics, results drop to near-chance. This is now an honest result: **behavioral archetypes as assigned in OASIS are not recoverable from graph interaction structure alone.** Agents of different archetypes interact with similar distributions of partners in the dense 150-node graph.

**MBTI personality type (weak positive for GCN).** GCN achieves 12.7% accuracy on 16 classes, which is approximately 2× the random baseline of 6.3%. SAGE (4.1%) and MLP (6.8%) do not reliably exceed chance. This is the only node classification result with a non-trivial signal: GCN neighborhoods appear to weakly capture MBTI-driven interaction tendencies — for example, extroverted types (E prefix) may show higher degree or broader neighbor diversity, patterns that GCN's local aggregation can detect. However, the signal is fragile (std ±0.052) and F1-macro remains low (0.014 ± 0.006), indicating it is insufficient for practical prediction.

**Primary topic (near-chance, expanded taxonomy).** The profile corpus now assigns agents from 15 distinct topic categories (Politics, IT, Economics, Fitness & Health, Music & Film, Gaming, Food & Cooking, General News, Business, Culture & Society, Environment & Climate, Science, Fun & Memes, Travel, Sports), raising the random baseline to 6.7%. GCN achieves 9.2% ± 7.8% — near-chance with high variance. Topic specialization requires content-aware signals (post embeddings, topic-filtered interaction rates) that are not present in the current structure-only graph.

---

## 6. Summary of Findings

**RQ1 — Dataset construction validity.** The OASIS-to-TGM pipeline produces a non-degenerate temporal graph with meaningful predictive structure: GCN Hits@10 = 0.526, confirming the dataset is not degenerate. However, the graph's temporal dimension — driven by a discrete simulation step-clock and bounded 150-agent pool — does not preserve the inter-event time distributions, edge repetition rates, or degree inequality of real temporal graphs. The degree distribution shape (power-law exponent ≈ 2.82) is plausible, but reciprocity (0.202 vs. 0.000) and degree Gini (0.32 vs. 0.66) reveal systematic simulation artifacts.

**RQ2 — Model evaluation on synthetic vs. real data.** On OASIS, GCN outperforms TGAT by a large margin (MRR 0.192 vs. 0.087). On tgbl-subreddit, GCN also outperforms TGAT (MRR 0.650 vs. 0.579), though the margin is smaller and TGAT provides substantial improvement over EdgeBank (MRR 0.579 vs. 0.489) — confirming that real data does contain exploitable temporal signal. The persistence of GCN > TGAT on the real dataset raises questions about whether the evaluation protocol (fixed negative sets, shared hyperparameters) allows temporal models to demonstrate their full advantage.

**RQ3 — Benchmark validity.** The 6.7× TGAT MRR gap between OASIS and tgbl-subreddit, combined with structural metric divergences, indicates that current synthetic data does not replicate the temporal richness of real interaction data. However, the gap is not purely a dataset quality issue — negative sampling protocols differ between the two evaluations. OASIS uses random negatives; tgbl-subreddit uses official hard negatives. Isolating the contribution of each factor requires a controlled experiment with matched negative sampling, which is a clear direction for follow-up work.

---

## 7. Conclusion

We demonstrated an end-to-end pipeline from LLM-driven multi-agent simulation (OASIS) to TGM-compatible temporal graphs, and evaluated the resulting synthetic graphs on temporal link prediction and node classification across two datasets and three models. The pipeline is technically sound and produces graphs with non-trivial learning signal.

The headline finding — atemporal GCN outperforming temporal TGAT — holds on both the synthetic OASIS graph (MRR 0.192 vs. 0.087) and the real tgbl-subreddit benchmark (MRR 0.650 vs. 0.579). On OASIS, this is primarily explained by the simulation's impoverished temporal dimension: step-clock-driven edge timing, high reciprocity, and near-uniform degree distribution produce a graph where static connectivity dominates temporal ordering as a predictive signal. On tgbl-subreddit, the persistence of GCN dominance despite richer temporal structure in the data suggests additional factors — including the shared evaluation protocol and the snapshot-based training of GCN on the full training edge set — that warrant further investigation.

Node classification results show that the 150-agent simulation produces insufficiently differentiated graph neighborhoods for most agent-level properties. The sole exception is a weak MBTI signal captured by GCN (12.7% vs. 6.3% random). Behavior archetype results now correctly reflect near-chance performance after correcting a data leakage issue in the earlier experiment. Activity level and primary topic (15 categories) remain at or near the random baseline.

Taken together, the results position LLM-driven multi-agent simulation as a *promising but not yet sufficient* source of temporal graph benchmarks. The pipeline itself is validated. The key open problems are simulation fidelity (scale, temporal realism, degree inequality) and evaluation protocol alignment (matched negative sampling across synthetic and real datasets).

---

## 8. Limitations and Future Work

**Scale.** All experiments use 150 agents and 150 steps. Degree inequality and hub formation are emergent properties that require larger populations. Scaling to 1,000+ agents is the most direct test of whether OASIS naturally produces heavier-tailed degree distributions.

**Simulation dynamics.** The step-clock activation mechanism should be replaced or supplemented with continuous-time inter-arrival sampling (e.g., a Hawkes process) to produce realistic irregular inter-event distributions rather than discrete bursts at simulation ticks.

**Reciprocity suppression.** Explicit asymmetric follow dynamics — where agents build audiences rather than mutually following — would reduce reciprocity toward the zero baseline observed in real directed social graphs.

**Content-aware edges.** Introducing topic-similarity-weighted interaction probabilities would allow primary-topic and MBTI signals to manifest in graph neighborhoods, making the node classification tasks meaningfully harder and more diagnostic.

**Matched evaluation protocol.** Running all three models on both datasets with identical negative sampling (either all-random or all-official hard negatives) would allow a clean comparison of dataset quality independent of the evaluation setup.

**GCN vs. temporal model investigation.** The persistence of GCN dominance across both datasets under the current protocol warrants dedicated ablations: time-window-restricted GCN training, TGAT with dataset-specific hyperparameter tuning, and alternative temporal models (e.g., GraphMixer, DyRep) to determine whether the pattern is model-specific or evaluation-protocol-specific.
