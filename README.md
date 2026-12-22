# Generative Recommender System on Amazon Dataset

A generative sequential recommender built on **TIGER** (Transformer Index for GEnerative Recommenders). Each product is encoded from its text into a short **Semantic ID**, and a Seq2Seq Transformer predicts a user's next purchase by generating that ID token by token. The model is compared with BPR-MF and Markov Chain baselines on Amazon Reviews 2023 (Musical Instruments), and an uncertainty-based hybrid strategy switches to collaborative filtering when the model is unsure.

**Team project** (four members), completed by Yuting Zhou together with teammates.

**My contributions (Yuting Zhou):**
- Exploratory data analysis, from 3.0M raw reviews to 539K filtered interactions
- Evaluation design (Recall@10 / NDCG@10)
- The BPR-MF and Markov Chain baselines and their comparison, which showed that purchase order matters and motivated the move to a sequence model

`Python` `PyTorch` `Transformers` `Sentence-T5` `pandas` `matplotlib`

**[▶ Watch the project presentation](https://youtu.be/4JW6tGAiO2w)** (about 21 minutes: data analysis, baselines, TIGER and the hybrid strategy) · [Notebook](tiger_generative_recommender.ipynb)

[![Project presentation](https://img.youtube.com/vi/4JW6tGAiO2w/hqdefault.jpg)](https://youtu.be/4JW6tGAiO2w)

## Highlights

- **Generative recommendation:** items become Semantic IDs (a pretrained sentence encoder plus residual quantization), and a 13.38M-parameter encoder-decoder Transformer generates the next item's ID with beam search.
- **Higher scores than both baselines:** Recall@10 of **0.0594** and NDCG@10 of **0.0316**, versus 0.0340 / 0.0182 for BPR-MF and 0.0390 / 0.0235 for a first-order Markov Chain. The baselines were scored on a 1,000-user sample, so the comparison is indicative (see [Limitations](#limitations)).
- **Uncertainty-aware hybrid:** a self-certainty score flags the 1% least confident predictions and hands them to item-item collaborative filtering, which nearly doubles NDCG@10 on those cases (0.0119 → 0.0234).
- **Data analysis at scale:** 3.0M raw reviews and 213K products, filtered to 539K interactions from 59,941 users on 25,528 items.

## Results

![Final evaluation](figures/final_evaluation.png)

| Model | Recall@10 | NDCG@10 | What it captures |
| --- | --- | --- | --- |
| BPR-MF | 0.0340 | 0.0182 | Long-term, static user preference |
| First-order Markov Chain | 0.0390 | 0.0235 | Short-term item-to-item transitions |
| **TIGER** | **0.0594** | **0.0316** | Long context plus item content, through Semantic IDs |

The original TIGER paper reports Recall@10 between 0.04 and 0.07 and NDCG@10 between 0.02 and 0.04 on other Amazon categories, so these results are in the same range.

## 1. Task and data

**Task:** sequential recommendation with implicit feedback. Given a user's purchase history in time order, predict the next item.

**Data:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), Musical Instruments category.

| Step | Result |
| --- | --- |
| Raw data | 3,017,439 reviews, 213,593 products |
| Recursive 5-core filtering (every user and item has at least 5 interactions) | 538,980 interactions, 59,941 users, 25,528 items |
| Sequences | Each user's interactions sorted by time |
| Split | Leave-one-out: each user's last item is the test target |

| Long-tail item popularity | Short user histories |
| --- | --- |
| ![Item popularity](figures/item_popularity_long_tail.png) | ![User sequence length](figures/user_sequence_length.png) |
| The top 5% of items account for 38% of interactions, so a popularity baseline is strong but not personal. | Histories are short (mean length about 9), so short-term patterns matter, which favors sequential models. |

| Ratings | Activity over time |
| --- | --- |
| ![Rating distribution](figures/rating_distribution.png) | ![Review timeline](figures/review_timeline.png) |
| Ratings are overwhelmingly 5 stars, so explicit ratings separate preferences poorly; implicit feedback is used instead. | Activity grows over time, so recent interests matter. |

## 2. Baselines

- **BPR-MF:** learns user and item embeddings with a pairwise ranking loss. It captures stable taste but ignores the order of purchases.
- **First-order Markov Chain:** counts transitions between consecutive items and recommends what most often follows the user's last item.

![Baseline comparison](figures/baseline_comparison.png)

*Early evaluation run. The final evaluation gave the Markov Chain 0.0390 / 0.0235, as in [Results](#results).*

The Markov Chain beats BPR-MF on both metrics, so order matters in this dataset. That motivated a stronger sequence model.

## 3. TIGER

**Phase 1: item to Semantic ID.**

```
title + features + categories + description
  ->  sentence-t5-base embedding (768-d)
  ->  PCA to 128-d
  ->  3-level residual quantization (FAISS, 256 codes per level)
  ->  Semantic ID, e.g. (172, 114, 112): coarse -> medium -> fine, plus a 4th code that separates items sharing the same three
```

Similar products share ID prefixes, so the model can relate a Fender Stratocaster to a Gibson Les Paul even if they never appear together in training. This helps with sparse, long-tail items.

**Phase 2: generate the next item.** A T5-style encoder-decoder reads the user's history as a sequence of Semantic ID tokens and generates the next item's ID one code at a time, with beam search (width 50).

| Setting | Value |
| --- | --- |
| Architecture | 4 encoder + 4 decoder layers, `d_model` 256, feed-forward 2,048, 6 heads |
| Size | 13.38M parameters |
| Training | lr 0.003, weight decay 0.05, 5,000 warmup steps, up to 150 epochs with early stopping (patience 20) |
| Run | Best checkpoint at epoch 102 of 122 (validation NDCG@10 0.0356), about 21 hours on one GPU |

**Do Semantic IDs carry meaning?** The chart shows how often the next item repeats an earlier ID prefix. Coarse codes repeat more as histories get longer, which means the IDs capture long-term category interests, while full IDs rarely repeat, so recommendations stay fresh.

![Semantic ID repetition](figures/semantic_id_repetition.png)

## 4. Uncertainty-aware hybrid

When TIGER is unsure, its answer is often wrong. During beam search, the per-step logits of every beam are saved, and several confidence scores are computed from them: maximum softmax probability (MSP), negative entropy and **self-certainty** (Kang et al., 2025). Self-certainty correlated best with accuracy, and the first code level (the coarse category) carries the strongest signal.

![Confidence vs. accuracy](figures/confidence_vs_accuracy.png)

**Strategy:** if a prediction's self-certainty falls in the lowest 1%, replace it with an item-item collaborative filtering recommendation built from training data only.

| | NDCG@10 |
| --- | --- |
| TIGER on its 1% least confident cases | 0.0119 |
| Item-item CF on the same cases | **0.0234** |
| TIGER overall | 0.0316 |
| TIGER with CF fallback, overall | 0.0317 |

Popular-item fallback and higher thresholds (5–20%) were also tested; they replaced too many good predictions. The overall gain is small because only 1% of predictions (575 users) change.

## Limitations

- The baselines were scored on a random sample of 1,000 test users, while TIGER was scored on all 57,439 users in its own processed split, so the comparison is indicative rather than exact. The Markov Chain score also varies between runs: an early run, shown in the baseline chart above, gave Recall@10 0.0490 and NDCG@10 0.0326. The table uses the final evaluation.
- The 1% fallback threshold was chosen on the same test predictions it is reported on, so its gain may be slightly optimistic.
- All results are offline; real users may behave differently.
- The hybrid improves overall NDCG@10 only slightly, since it touches 1% of predictions.

## Repository structure

| Path | What it is |
| --- | --- |
| `tiger_generative_recommender.ipynb` | Data loading, analysis, preprocessing, both baselines, TIGER results and the hybrid strategy, with saved outputs |
| `figures/` | Figures exported from the notebook |
| `requirements.txt` | Python dependencies |

## Run

1. `pip install -r requirements.txt`
2. Run the notebook from the top. It downloads the Musical Instruments reviews and metadata from the Amazon Reviews 2023 site, then reproduces the analysis, preprocessing and both baselines.

TIGER itself was trained with the GenRec codebase, a PyTorch framework for generative recommendation (`python main.py --model TIGER --dataset AmazonReviews2023`), on a separate GPU server. Its training code, checkpoint and inference outputs are not included here. The TIGER sections of the notebook show the saved results of that run.

## References

- Rajput et al., "Recommender Systems with Generative Retrieval" (TIGER), NeurIPS 2023.
- Hou et al., "Bridging Language and Items for Retrieval and Recommendation" (Amazon Reviews 2023), 2024.
- Kang et al., "Scalable Best-of-N Selection for Large Language Models via Self-Certainty," 2025.
- Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit Feedback," UAI 2009.
