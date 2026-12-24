# 📝 NLP Assignment — Text Preprocessing & TF-IDF Keyword Extraction on Product Reviews

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLTK](https://img.shields.io/badge/NLTK-3.8%2B-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)

An end-to-end NLP preprocessing pipeline built for a course assignment. 
It processes **50 social-media product reviews** in which emojis were replaced by text tags (e.g., `[SMILING_FACE]`), 
converts the tags back to real emojis, and performs cleaning, tokenization, stopword removal, stemming vs. lemmatization, vocabulary analysis, 
TF-IDF feature extraction, and corpus-level keyword ranking. **Every step prints its output for all 50 reviews.**

---

## 🎯 Assignment Tasks

- [x] Convert emoji text tags → real emojis (before preprocessing)
- [x] Clean text (remove punctuation & numbers, normalize emoji tags)
- [x] Tokenize and remove stopwords
- [x] Apply stemming **and** lemmatization; compare outputs
- [x] Analyze vocabulary size before vs. after preprocessing
- [x] Generate a TF-IDF feature representation
- [x] Extract the top 10 keywords across the dataset
- [x] Reflect on preprocessing decisions and their impact on NLP models

---

## 🗂️ Repository Structure

```
nlp-review-preprocessing/
├── README.md            # this file
├── preprocessing.py     # full pipeline (dataset embedded, prints every step)
└── output.txt           # captured console output of all steps (python pipeline.py > output.txt)
```

## 🔄 Pipeline

```
[SMILING_FACE] tags → 😊 emojis → clean → tokenize → stopwords → stem / lemmatize → vocab audit → TF-IDF → top-10 keywords
```

| Step | What it does | Key decision |
|------|--------------|--------------|
| 0 | Map tags to emojis: `[SMILING_FACE]`→😊, `[HAPPY_FACE]`→😄, `[SAD_FACE]`→😢, `[ANGRY_FACE]`→😠, `[THUMBS_UP]`→👍 | Done **before** cleaning so emojis survive |
| 1 | Lowercase; strip punctuation & numbers; collapse whitespace | **Emojis are whitelisted** and padded with spaces so they remain standalone tokens |
| 2 | Word tokenization + NLTK English stopwords (179 words) | **Negations `{not, no, nor}` are kept** — removing them flips sentiment |
| 3 | Porter stemming vs. WordNet lemmatization with POS tagging | POS-aware lemmatization (`JJ→adj`, `VB→verb`, …) |
| 4 | Token counts & unique vocabulary at 5 stages | Quantifies the effect of each step |
| 5 | `TfidfVectorizer` on lemmatized docs | **Custom tokenizer** (`str.split`) — the default `token_pattern` silently drops emoji tokens |
| 6 | Rank terms by summed TF-IDF across all 50 docs | Reported with and without emojis |
| 7 | Print evidence + reflection | Negation stats, hapax rate, sentiment balance, etc. |

Example (review 2):

```
raw      : Worst delivery ever [ANGRY_FACE] waited 5 days!!!
emoji    : Worst delivery ever 😠 waited 5 days!!!
cleaned  : worst delivery ever 😠 waited days
tokens   : ['worst', 'delivery', 'ever', '😠', 'waited', 'days']
stemmed  : ['worst', 'deliveri', 'ever', '😠', 'wait', 'day']
lemmatized: ['worst', 'delivery', 'ever', '😠', 'wait', 'day']
```

---

## 📊 Results

### Vocabulary size before vs. after

| Stage | Total tokens | Unique vocabulary |
|---|---|---|
| A. Raw (lowercased whitespace tokens) | 299 | **170** |
| B. After cleaning (emoji kept) | 297 | 149 |
| C. After stopword removal (negation-safe) | 247 | 127 |
| D. After Porter stemming | 247 | **119** |
| E. After POS lemmatization | 247 | **120** |

**Vocabulary reduction A → E: 29.4%.** Compression from stemming vs. lemmatization is essentially a tie (119 vs. 120), but lemmatization produces real words.

### TF-IDF representation

- Matrix: **50 reviews × 120 terms**, 247 non-zero entries → **95.88% sparse**
- Review 1 top features: `phone=0.503, amazing=0.420, life=0.420, love=0.420, battery=0.372, 😊=0.281`

### Top 10 keywords (summed TF-IDF across the corpus)

| # | Term | Score | Doc freq | | # | Word-only | Score | Doc freq |
|---|------|-------|----------|---|---|-----------|-------|----------|
| 1 | 😠 | 3.904 | 13 | | 1 | not | 2.386 | 6 |
| 2 | 😄 | 3.645 | 12 | | 2 | quality | 1.968 | 5 |
| 3 | 😊 | 3.641 | 12 | | 3 | battery | 1.838 | 5 |
| 4 | 😢 | 3.443 | 11 | | 4 | poor | 1.804 | 4 |
| 5 | not | 2.386 | 6 | | 5 | fast | 1.782 | 4 |
| 6 | quality | 1.968 | 5 | | 6 | satisfy* | 1.769 | 4 |
| 7 | battery | 1.838 | 5 | | 7 | screen | 1.757 | 4 |
| 8 | poor | 1.804 | 4 | | 8 | work | 1.708 | 4 |
| 9 | fast | 1.782 | 4 | | 9 | delivery | 1.643 | 4 |
| 10 | satisfy* | 1.769 | 4 | | 10 | recommend | 1.467 | 3 |

\* POS-sensitive lemma (`satisfied → satisfy` under a verb reading); see Notes.

### Stemming vs. lemmatization — notable differences

| Token(s) | Porter | POS-lemma | Issue |
|---|---|---|---|
| accessories | `accessori` | `accessory` | Porter produces non-words |
| battery | `batteri` | `battery` | hurts interpretability |
| charging | `charg` | `charge` | |
| **broke / broken** | `broke` / `broken` ✗ | `break` / `break` ✓ | Porter misses irregular verbs |
| **use / useful / uses** | all → `use` ✗ | `use` / `useful` / `use` ✓ | Porter over-merges praise ("very useful") with usage ("daily use") |

---

## 🧠 Reflection — impact of preprocessing decisions

1. **Emojis are features, not noise.** The four sentiment emojis occupy the top-4 TF-IDF slots (corpus: 26 positive-coded vs. 24 negative-coded reviews). Deleting them as "punctuation" would erase the strongest signal — but a classifier may learn *only* the emoji, so run an emoji-ablation to verify genuine text understanding.
2. **Stopword lists can flip labels.** Default NLTK stopwords turn "Not recommended 😠" into "recommended 😠"; **7/50 reviews (14%)** contain negations. Keeping `{not, no, nor}` makes `not` the #1 lexical keyword.
3. **Number/punctuation removal loses task-specific facts.** "waited **5 days**", "cracked in **2 weeks**" (#2, 5, 13) and `!!!` intensity (#1–2) vanish — fine for sentiment BoW, wrong for aspect-based complaint mining. Optionally save side-features (exclamation counts, durations) before stripping.
4. **Lemmatization > stemming for interpretability** at equal compression here: real words, irregular verbs handled, no `useful → use` semantic collision.
5. **POS-tagger errors propagate** into lemmas (`satisfied → satisfy` vs. `satisfied`, `charging → charge` vs. `charging`).
6. **Tiny corpus ⇒ extreme sparsity:** 95.9% zeros and **73/120 terms (61%) are hapax legomena**, which get maximal IDF. Consider `min_df=2`, `sublinear_tf=True`, and `ngram_range=(1,2)` ("battery life", "customer service", "not happy").
7. **Bag-of-words loses order and negation binding** — "not worth it" and "worth every penny" still share `worth`. N-grams or contextual embeddings address this.
8. **Avoid leakage:** fit the vectorizer on training data only and reuse the identical pipeline at inference time.

---

## ⚠️ Notes & Limitations

- Lemma outputs for POS-ambiguous tokens (`satisfied`, `disappointed`, `charging`, `broken`, `lost`) depend on the POS tagger; vocabulary counts may shift by ±1–2 across NLTK versions/taggers. All other results (stemming, stopwords, TF-IDF, rankings) are deterministic.
- Results were cross-validated offline against a bundled morphological lexicon when NLTK's data servers were unreachable; the committed script uses standard NLTK (`WordNetLemmatizer` + `pos_tag`).
- The dataset is small (50 reviews) and emoji-rich by construction — conclusions are illustrative, not production-grade.

## 📚 References

- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python* (NLTK). O'Reilly.
- Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137.
- Fellbaum, C. (1998). *WordNet: An Electronic Lexical Database*. MIT Press.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- scikit-learn `TfidfVectorizer` documentation: https://scikit-learn.org/stable/modules/feature_extraction.html
