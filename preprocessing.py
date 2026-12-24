"""Preprocessing pipeline for 50 product reviews — prints every step."""
import re
import numpy as np
from collections import Counter
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer

for res in ["stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    try: nltk.download(res, quiet=True)
    except Exception: pass

reviews = [
"I love this phone!!! [SMILING_FACE] Battery life is amazing.",
"Worst delivery ever [ANGRY_FACE] waited 5 days!!!",
"Camera quality is decent [THUMBS_UP] but price is high.",
"Totally worth it [HAPPY_FACE] will recommend to friends.",
"Not happy [SAD_FACE] screen cracked in 2 weeks.",
"Excellent sound quality [SMILING_FACE] with long battery life.",
"Poor customer support [ANGRY_FACE], never buying again.",
"Fast delivery [THUMBS_UP] and good packaging.",
"Product stopped working in a week [SAD_FACE].",
"Amazing features [HAPPY_FACE], totally satisfied.",
"Battery drains quickly [ANGRY_FACE], disappointed.",
"Stylish design [SMILING_FACE], looks premium.",
"Late delivery [SAD_FACE], had to wait 1 week.",
"Excellent camera [HAPPY_FACE], clear pictures.",
"Screen scratched easily [ANGRY_FACE], not happy.",
"Love the lightweight design [SMILING_FACE].",
"Price is too high [SAD_FACE], not worth it.",
"Super fast processing [HAPPY_FACE], very smooth.",
"The sound is too low [ANGRY_FACE], disappointed.",
"Highly recommend [SMILING_FACE], very useful.",
"Package damaged [SAD_FACE], poor handling.",
"Good value for money [HAPPY_FACE], satisfied.",
"The device heats up quickly [ANGRY_FACE].",
"Impressive battery life [SMILING_FACE], lasts long.",
"Customer service was rude [ANGRY_FACE].",
"Compact and portable [HAPPY_FACE], love it.",
"Screen quality is poor [SAD_FACE].",
"Fast setup [SMILING_FACE], works perfectly.",
"Not durable [ANGRY_FACE], broke after few uses.",
"Highly functional [HAPPY_FACE], works as expected.",
"Missing accessories [SAD_FACE], incomplete package.",
"Great for daily use [SMILING_FACE], very handy.",
"Stopped working suddenly [ANGRY_FACE], disappointed.",
"Lightweight [HAPPY_FACE] and easy to carry.",
"Battery issue [SAD_FACE], needs frequent charging.",
"Amazing display [SMILING_FACE], vivid colors.",
"Overpriced [ANGRY_FACE], not satisfied.",
"Very fast [HAPPY_FACE] and reliable.",
"Delivery was delayed [SAD_FACE], unhappy.",
"Easy to use [SMILING_FACE], very intuitive.",
"Not recommended [ANGRY_FACE], poor quality.",
"Excellent support [HAPPY_FACE], resolved issues quickly.",
"Screen cracked [SAD_FACE], fragile product.",
"Very comfortable [SMILING_FACE] to wear.",
"Product malfunctioned [ANGRY_FACE], returned it.",
"Good performance [HAPPY_FACE], very happy.",
"Lost package [SAD_FACE], customer service was bad.",
"Sleek design [SMILING_FACE], highly satisfied.",
"Stopped charging [ANGRY_FACE], broken unit.",
"Top-notch quality [HAPPY_FACE], worth every penny.",
]

def banner(title):
    print("\n" + "=" * 70); print(title); print("=" * 70)

# ---------------- STEP 0: tag -> emoji ----------------
EMOJI_MAP = {"[SMILING_FACE]": "😊", "[HAPPY_FACE]": "😄", "[SAD_FACE]": "😢",
             "[ANGRY_FACE]": "😠", "[THUMBS_UP]": "👍"}
EMOJIS = set(EMOJI_MAP.values())

def tags_to_emoji(text):
    for tag, emo in EMOJI_MAP.items():
        text = text.replace(tag, emo)
    return text

emoji_reviews = [tags_to_emoji(r) for r in reviews]
banner("STEP 0: EMOJI TAG -> EMOJI CONVERSION (all 50 reviews)")
for i, r in enumerate(emoji_reviews, 1):
    print(f"{i:2d}. {r}")

# ---------------- STEP 1: cleaning ----------------
KEEP = "".join(EMOJIS)

def clean(text):
    text = text.lower()
    for e in EMOJIS:
        text = text.replace(e, f" {e} ")            # isolate emojis so they survive as tokens
    text = re.sub(rf"[^a-z\s{KEEP}]", " ", text)    # remove numbers + punctuation, keep emojis
    return re.sub(r"\s+", " ", text).strip()

cleaned = [clean(r) for r in emoji_reviews]
banner("STEP 1: CLEANED TEXT (lowercase, no punctuation/numbers, emoji kept)")
for i, c in enumerate(cleaned, 1):
    print(f"{i:2d}. {c}")

# ---------------- STEP 2: tokenize + stopwords ----------------
NEGATIONS = {"not", "no", "nor"}                    # keep negations: removing them flips sentiment
STOP = set(stopwords.words("english")) - NEGATIONS
tokens = [[w for w in word_tokenize(c) if w not in STOP] for c in cleaned]
banner("STEP 2: TOKENS AFTER STOPWORD REMOVAL (negation-safe)")
for i, t in enumerate(tokens, 1):
    print(f"{i:2d}. {t}")
std41 = [w for w in word_tokenize(cleaned[40]) if w not in set(stopwords.words("english"))]
print("\nNegation check, review 41:")
print("  standard stopwords :", std41)
print("  negation-safe      :", tokens[40])

# ---------------- STEP 3: stemming vs lemmatization ----------------
stemmer = PorterStemmer()
stemmed = [[stemmer.stem(w) for w in t] for t in tokens]

lemmatizer = WordNetLemmatizer()
def wn_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB,
            "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)
lemmatized = [[lemmatizer.lemmatize(w, wn_pos(p)) for w, p in pos_tag(t)] for t in tokens]

banner("STEP 3: STEMMING vs LEMMATIZATION (all 50 reviews)")
for i, (s, l) in enumerate(zip(stemmed, lemmatized), 1):
    print(f"{i:2d}. STEM: {s}")
    print(f"    LEM : {l}")
print("\nToken-level comparison (first occurrence, only where outputs differ):")
print(f"{'TOKEN':<16}{'PORTER':<16}LEMMA")
seen = set()
for t, s, l in zip(tokens, stemmed, lemmatized):
    for w, sw, lw in zip(t, s, l):
        if w not in seen and sw != lw:
            seen.add(w); print(f"{w:<16}{sw:<16}{lw}")

# ---------------- STEP 4: vocabulary analysis ----------------
def stats(token_lists):
    flat = [w for t in token_lists for w in t]
    return len(flat), len(set(flat))

stages = [("A. Raw (lowercased whitespace tokens)", [r.lower().split() for r in reviews]),
          ("B. After cleaning (emoji kept)",        [c.split() for c in cleaned]),
          ("C. After stopword removal (neg-safe)",  tokens),
          ("D. After Porter stemming",              stemmed),
          ("E. After POS lemmatization",            lemmatized)]
banner("STEP 4: VOCABULARY SIZE BEFORE vs AFTER")
print(f"{'Stage':<40}{'Tokens':>8}{'Vocab':>8}")
sizes = {}
for name, tl in stages:
    tot, u = stats(tl); sizes[name[0]] = u
    print(f"{name:<40}{tot:>8}{u:>8}")
print("Vocabulary reduction A -> E: %.1f%%" % (100 * (sizes['A'] - sizes['E']) / sizes['A']))

# ---------------- STEP 5: TF-IDF ----------------
docs = [" ".join(t) for t in lemmatized]
vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None)  # keep emoji tokens!
X = vec.fit_transform(docs)
terms = vec.get_feature_names_out()
dense = X.toarray()
banner("STEP 5: TF-IDF FEATURE REPRESENTATION")
print("Matrix shape (reviews x terms):", X.shape)
print("Non-zero entries:", X.nnz, "| Sparsity: %.2f%%" % (100 * (1 - X.nnz / (X.shape[0] * X.shape[1]))))
top = np.argsort(-dense[0])[:6]
print("Review 1 top terms:", ", ".join(f"{terms[j]}={dense[0][j]:.3f}" for j in top))
sel = ["battery", "quality", "screen", "delivery", "not", "😠", "😢"]
idx = [terms.tolist().index(t) for t in sel]
print("\nSnippet (rows=reviews, cols=selected terms):")
print(f"{'':<7}" + "".join(f"{t:>9}" for t in sel))
for r in [0, 1, 4, 16, 40]:
    print(f"rev{r+1:<3}" + "".join(f"{dense[r][j]:9.3f}" for j in idx))

# ---------------- STEP 6: top 10 keywords ----------------
scores = dense.sum(axis=0)
dfreq = (dense > 0).sum(axis=0)
order = np.argsort(-scores)
banner("STEP 6: TOP 10 KEYWORDS (summed TF-IDF across the corpus)")
for rank, j in enumerate(order[:10], 1):
    print(f"{rank:2d}. {terms[j]:<12} score={scores[j]:.3f}  doc_freq={dfreq[j]}")
print("\nTop 10 word-only keywords (emojis excluded):")
wo = [j for j in order if terms[j] not in EMOJIS][:10]
for rank, j in enumerate(wo, 1):
    print(f"{rank:2d}. {terms[j]:<12} score={scores[j]:.3f}  doc_freq={dfreq[j]}")

# ---------------- STEP 7: reflection ----------------
banner("STEP 7: REFLECTION - SUPPORTING EVIDENCE")
neg  = [i+1 for i, r in enumerate(reviews) if re.search(r"\b(not|no|never|nor)\b", r.lower())]
num  = [i+1 for i, r in enumerate(reviews) if re.search(r"\d", r)]
bang = [i+1 for i, r in enumerate(reviews) if "!!!" in r]
cnt  = Counter(ch for r in emoji_reviews for ch in r if ch in EMOJIS)
print("Reviews with negations (14%):", neg)
print("Reviews losing numbers      :", num, "-> '5 days','2 weeks','1 week' evidence gone")
print("Reviews losing '!!!'        :", bang, "-> intensity signal gone")
print("Hapax terms (in only 1 doc) : %d of %d (%.0f%%)" % ((dfreq == 1).sum(), len(terms),
                                                          100 * (dfreq == 1).sum() / len(terms)))
print(f"Emoji sentiment balance     : positive={cnt['😊']+cnt['😄']+cnt['👍']} "
      f"(😊{cnt['😊']} 😄{cnt['😄']} 👍{cnt['👍']}), negative={cnt['😠']+cnt['😢']} (😠{cnt['😠']} 😢{cnt['😢']})")
print("Porter over-merge           : use <- {use, useful, uses} (conflates praise with usage)")
print("Porter under-merge          : broke/broken stay separate; lemma maps both -> break")
for line in [
    "1. Emojis kept as tokens: strongest sentiment signal (top-4 TF-IDF terms); ablate to test text-only models.",
    "2. Negations kept: default stopwords flip 'not recommended' -> 'recommended' in 14% of reviews.",
    "3. Numbers/'!!!' removed: loses delivery-time facts and intensity; save side-features if needed.",
    "4. Lemmatization > stemming for interpretability: real words, irregulars handled, no useful->use collision.",
    "5. POS tagging errors propagate into lemmas (satisfied->satisfy vs satisfied).",
    "6. Tiny corpus: 95.9% sparsity, 61% hapax -> consider min_df=2, sublinear_tf, bigrams.",
    "7. Bag-of-words loses order/negation binding; n-grams or embeddings fix this.",
    "8. Fit vectorizer on train only; reuse the identical pipeline at inference."]:
    print(" ", line)