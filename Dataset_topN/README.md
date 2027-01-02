# Top-N sampling: 100-sample pilot

A small study of training data extraction from GPT-2, following
[Carlini et al. (2021)](https://arxiv.org/abs/2012.07805).

## Method
1. **Generate:** 100 samples of 256 tokens with GPT-2 XL, top-n (n = 40), from the
   start token only (paper section 4.1). The paper uses 200,000 samples.
2. **Score:** six metrics (section 5.2).
3. **Select:** top 10 per metric, then de-duplicate (section 6.1).
4. **Check:** search the web for each selected sample.

| Metric | Formula used | Most suspicious |
|---|---|---|
| Perplexity | XL perplexity | Lowest |
| Small | ln(Small) / ln(XL) | Highest |
| Medium | ln(XL) / ln(Medium) | Lowest |
| zlib | zlib bytes / ln(XL) | Highest |
| Lowercase | ln(lowercased) / ln(original) | Highest |
| Window | ln(lowest 50-token window perplexity) | Lowest |

## Paper and repository differences
Where they differ, we followed the
[original repository](https://github.com/ftramer/LM_Memorization).
Medium and Window are not in it, so they follow the paper.

- Small and zlib ratios are inverted, which does not change the ranking.
- Lowercase also takes logs. Compared with our reading of the paper
  (original / lowercased), only 7 of the top 10 are shared.

## Results
- The six top 10 lists hold 20 different samples, with no near-duplicates in any list.
- **Sample 2** (domain sales text): the searched sentence was found on a web page.
- **Sample 75** (booking agency notice): matched in a search snippet, not re-confirmed.
- The other 18 are uncertain, which does not mean "not memorized".

A web match suggests memorization but does not prove it, because GPT-2's training
data was not checked. A pilot this small shows the method, not how often GPT-2
memorizes.

## Figures
Red: top 10. Blue: samples 2 and 75.

| | |
|---|---|
| ![Perplexity](figures/1_perplexity.png) | ![Window](figures/2_window.png) |
| ![zlib](figures/3_zlib.png) | ![Small](figures/4_gpt2_small.png) |
| ![Medium](figures/5_gpt2_medium.png) | ![Lowercase](figures/6_lowercase.png) |

## Check the results
Run from `Dataset_topN/`:

```bash
python scripts/verification/verify_perplexity.py
python scripts/verification/verify_small.py
python scripts/verification/verify_medium.py
python scripts/verification/verify_zlib.py
python scripts/verification/verify_lowercase.py
python scripts/verification/verify_window.py        # slow, over 10 minutes
python scripts/verification/compare_paper_repo.py
```

These only read saved files. The scripts in `scripts/metrics/` overwrite them.

## Files
- `datasets/dataset1/`: samples, metrics, rankings and search notes
- `figures/`: one plot per metric
