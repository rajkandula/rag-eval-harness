# Results: BEIR SciFact test split

300 queries, 5,183 documents. Latency is median per query on CPU, top-100.

| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 latency (ms) |
|---|---|---|---|---|---|
| bm25 | 0.663 | 0.787 | 0.883 | 0.632 | 0.1 |
| dense (bge-small) | 0.713 | 0.836 | 0.942 | 0.682 | 5.4 |
| hybrid (RRF) | 0.707 | 0.819 | 0.965 | 0.678 | 6.1 |
| hybrid + rerank (MiniLM) | 0.695 | 0.826 | 0.965 | 0.664 | 1834.4 |

## Is the gain real? nDCG@10 vs bm25, paired bootstrap (10k resamples)

| Method | Δ nDCG@10 | 95% CI | Queries better / worse / tied |
|---|---|---|---|
| dense (bge-small) | +0.049 | [+0.014, +0.086] | 83 / 51 / 166 |
| hybrid (RRF) | +0.043 | [+0.022, +0.065] | 67 / 22 / 211 |
| hybrid + rerank (MiniLM) | +0.032 | [-0.001, +0.065] | 69 / 51 / 180 |

## Failure analysis: queries no method retrieves in its top 100

8 of 300 queries. First five, with the gold document's title:

- **Query:** Functional consequences of genomic alterations due to Myelodysplastic syndrome (MDS) are poorly understood due to the lack of an animal model.  
  **Gold:** Establishment of human iPSC-based models for the study and targeting of glioma initiating cells
- **Query:** Healthcare delivery efficiency in crowded delivery centers is impaired by improving structural, logistical, and interpersonal elements.  
  **Gold:** The HIV Treatment Gap: Estimates of the Financial Resources Needed versus Available for Scale-Up of Antiretroviral Therapy in 97 Countries from 2015 to 2020
- **Query:** Immune responses result in the development of inflammatory Th17 cells and anti-inflammatory iTregs.  
  **Gold:** Compromised intestinal epithelial barrier induces adaptive immune compensation that protects from colitis.
- **Query:** Only a minority of cells survive development after differentiation into stress-resistant spores.  
  **Gold:** Exploitative and Hierarchical Antagonism in a Cooperative Bacterium
- **Query:** Primary pro-inflammatory cytokines induce secondary pro- and anti-inflammatory mediators.  
  **Gold:** Inter-individual variability and genetic influences on cytokine responses to bacteria and fungi
