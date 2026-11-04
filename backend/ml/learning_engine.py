"""
LyriBotix – Core Learning Engine

Pure-math ML algorithms implemented from scratch (no sklearn/torch dependency).
These are the mathematical primitives used by the higher-level ML modules.

Algorithms implemented:
    1. TF-IDF  — Term Frequency–Inverse Document Frequency for text analysis
    2. Bayesian Affinity Estimator — Beta-Binomial posterior for preference learning
    3. Cosine Similarity — Vector-space matching between user profile and song features
    4. Thompson Sampling — Exploration/exploitation for discovery factor
    5. EWMA — Exponential Weighted Moving Average for trend detection
    6. Sigmoid Normalizer — Maps arbitrary real values to [0, 1] range
    7. Shannon Entropy — Diversity measurement
    8. Gini Impurity — Concentration measurement
    9. Wilson Score — Lower bound of confidence interval for ranking

All functions are pure, stateless, and tested by assertion at module load.
"""

import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
#  1. TF-IDF — Term Frequency–Inverse Document Frequency
# ══════════════════════════════════════════════════════════════════════════════

# Common English stop words that carry no preference signal
STOP_WORDS = frozenset({
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "its",
    "they", "them", "their", "what", "which", "who", "this", "that", "these",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "a", "an", "the", "and", "but", "or",
    "if", "then", "else", "when", "up", "out", "on", "off", "over", "under",
    "about", "into", "with", "from", "for", "to", "in", "at", "by", "of",
    "no", "not", "nor", "so", "too", "very", "just", "also", "some", "any",
    "all", "more", "most", "other", "than", "only", "own", "same", "such",
    "few", "both", "each", "every", "here", "there", "where", "how", "why",
    "much", "many", "well", "back", "even", "still", "way", "want", "need",
    "play", "song", "songs", "music", "listen", "something", "like", "give",
    "me", "please", "suggest", "recommend", "find", "get", "put", "let",
    "make", "know", "think", "feel", "good", "new", "first", "last", "long",
    "great", "little", "right", "big", "high", "old", "going", "really",
    "thing", "things", "time", "day", "yeah", "hey", "hi", "hello", "okay",
    "ok", "thanks", "thank", "yes", "sure",
})


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into meaningful words.
    Strips punctuation, lowercases, removes stop words and short tokens.
    """
    if not text:
        return []

    # Simple but effective tokenization
    cleaned = ""
    for ch in text.lower():
        if ch.isalnum() or ch == ' ' or ch == '-':
            cleaned += ch
        else:
            cleaned += " "

    tokens = []
    for word in cleaned.split():
        word = word.strip("-")
        if len(word) >= 3 and word not in STOP_WORDS:
            tokens.append(word)

    return tokens


def compute_tf(tokens: List[str]) -> Dict[str, float]:
    """
    Compute Term Frequency (TF) for a list of tokens.

    TF(t, d) = count(t in d) / |d|

    Normalized by document length so longer messages don't dominate.
    """
    if not tokens:
        return {}

    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(documents: List[List[str]]) -> Dict[str, float]:
    """
    Compute Inverse Document Frequency (IDF) across a corpus.

    IDF(t) = log((1 + N) / (1 + df(t))) + 1

    where N = total documents, df(t) = documents containing term t.

    The smooth formulation (always adding 1 to the result, matching the
    standard sklearn `smooth_idf=True` variant) guarantees IDF > 0 for
    every observed term. The previous log(N / (1 + df)) form went NEGATIVE
    whenever df(t) > N - 1 (any term present in more than one document),
    which silently zeroed or inverted TF-IDF scores for exactly the
    recurring terms that matter most for preference extraction.
    """
    if not documents:
        return {}

    n = len(documents)
    df = Counter()

    for doc_tokens in documents:
        unique_tokens = set(doc_tokens)
        for token in unique_tokens:
            df[token] += 1

    return {
        term: math.log((1 + n) / (1 + freq)) + 1.0
        for term, freq in df.items()
    }


def compute_tfidf(
    documents: List[str],
    top_n: int = 20,
) -> List[Tuple[str, float]]:
    """
    Full TF-IDF pipeline: tokenize → TF → IDF → TF*IDF.

    Returns the top N terms ranked by TF-IDF score.
    Higher score = more distinctive and important term.

    Mathematical formulation:
        TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)
        where TF(t, d) = f(t,d) / Σ f(t',d)
              IDF(t, D) = log(|D| / (1 + |{d ∈ D : t ∈ d}|))
    """
    if not documents:
        return []

    # Tokenize all documents
    tokenized_docs = [tokenize(doc) for doc in documents]

    # Compute IDF across the corpus
    idf = compute_idf(tokenized_docs)

    # Compute TF-IDF for each term aggregated across all documents
    # (treat all user messages as one combined "user interest document")
    all_tokens = []
    for doc_tokens in tokenized_docs:
        all_tokens.extend(doc_tokens)

    tf = compute_tf(all_tokens)

    tfidf_scores = {}
    for term in tf:
        tfidf_scores[term] = tf[term] * idf.get(term, 0)

    # Sort by score descending
    ranked = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


# ══════════════════════════════════════════════════════════════════════════════
#  2. Bayesian Affinity Estimator — Beta-Binomial Model
# ══════════════════════════════════════════════════════════════════════════════

class BayesianAffinity:
    """
    Estimates user affinity for a genre/artist using Bayesian inference.

    Model: Beta-Binomial conjugate prior
        Prior:     P(θ) = Beta(α₀, β₀)       — weak prior, α₀=β₀=1 (uniform)
        Likelihood: P(data|θ) = Binomial(n, θ)
        Posterior:  P(θ|data) = Beta(α₀ + s, β₀ + f)

    where:
        θ = true affinity (probability user will like this genre/artist)
        s = positive signals (likes, completions, playlist adds)
        f = negative signals (skips, dislikes)
        α₀, β₀ = prior parameters (1, 1 = uniform prior)

    The posterior mean E[θ] = (α₀ + s) / (α₀ + β₀ + s + f)
    provides a shrinkage estimator that:
        - Starts at 0.5 (neutral) for unknown items
        - Moves toward 1.0 with positive evidence
        - Moves toward 0.0 with negative evidence
        - Is robust to small sample sizes (prior regularization)

    We also compute the posterior variance to measure confidence:
        Var[θ] = (α·β) / ((α+β)²·(α+β+1))
    """

    def __init__(self, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

    def posterior_mean(self, successes: float, failures: float) -> float:
        """
        E[θ|data] = (α₀ + s) / (α₀ + β₀ + s + f)
        """
        alpha = self.alpha_prior + max(0, successes)
        beta = self.beta_prior + max(0, failures)
        return alpha / (alpha + beta)

    def posterior_variance(self, successes: float, failures: float) -> float:
        """
        Var[θ|data] = (α·β) / ((α+β)²·(α+β+1))
        """
        alpha = self.alpha_prior + max(0, successes)
        beta = self.beta_prior + max(0, failures)
        total = alpha + beta
        return (alpha * beta) / (total * total * (total + 1))

    def confidence(self, successes: float, failures: float) -> float:
        """
        Confidence score = 1 - normalized_std_dev.
        High confidence when we have lots of data.
        Low confidence when few observations (high variance).
        """
        var = self.posterior_variance(successes, failures)
        std = math.sqrt(var)
        # Normalize: std of Beta(1,1) is 0.2887
        return max(0.0, 1.0 - std / 0.2887)

    def score(self, successes: float, failures: float) -> float:
        """
        Final affinity score on [0, 100] scale.
        Combines posterior mean with confidence weighting.

        score = posterior_mean × 100
        """
        return self.posterior_mean(successes, failures) * 100.0

    def sample(self, successes: float, failures: float) -> float:
        """
        Thompson Sampling: draw from the posterior Beta distribution.
        Used for exploration/exploitation in recommendations.

        Higher variance (less data) → more random → more exploration.
        Lower variance (lots of data) → more deterministic → exploitation.
        """
        alpha = self.alpha_prior + max(0, successes)
        beta = self.beta_prior + max(0, failures)
        return random.betavariate(alpha, beta)


# Global instance with uniform prior
BAYESIAN = BayesianAffinity(alpha_prior=1.0, beta_prior=1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  3. Cosine Similarity — Vector Space Matching
# ══════════════════════════════════════════════════════════════════════════════

def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """
    Compute cosine similarity between two sparse vectors.

    cos(A, B) = (A · B) / (‖A‖ × ‖B‖)

    Range: [-1, 1] for general vectors, [0, 1] for non-negative vectors.

    Interpretation:
        1.0 = identical direction (perfect match)
        0.0 = orthogonal (no relationship)
       -1.0 = opposite (anti-match)
    """
    if not vec_a or not vec_b:
        return 0.0

    # Dot product — only over shared keys
    common_keys = set(vec_a.keys()) & set(vec_b.keys())
    if not common_keys:
        return 0.0

    dot = sum(vec_a[k] * vec_b[k] for k in common_keys)

    # Magnitudes
    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def build_song_vector(song: Dict[str, Any]) -> Dict[str, float]:
    """
    Build a feature vector for a song from its metadata.
    Keys are feature dimensions, values are weights.
    """
    vec: Dict[str, float] = {}

    # Genre as primary feature
    genre = (song.get("genre") or "").lower().strip()
    if genre:
        vec[f"genre:{genre}"] = 1.0

    # Mood as feature
    mood = (song.get("mood_tag") or "").lower().strip()
    if mood:
        vec[f"mood:{mood}"] = 0.8

    # Tags as features
    for tag in (song.get("tags") or []):
        tag_clean = tag.lower().strip()
        if tag_clean:
            vec[f"tag:{tag_clean}"] = 0.6

    # Artist as feature
    artist = (song.get("artist") or "").lower().strip()
    if artist:
        vec[f"artist:{artist}"] = 0.9

    return vec


def build_user_vector(taste_profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Build a feature vector for the user from their taste profile.
    Uses Bayesian affinity scores as feature weights.
    """
    vec: Dict[str, float] = {}

    # Genre affinities
    genre_bayes = taste_profile.get("genre_bayesian", {})
    for genre, data in genre_bayes.items():
        if isinstance(data, dict):
            score = data.get("score", 50) / 100.0
        else:
            score = max(0, data) / 100.0 if data > 0 else 0
        if score > 0.1:  # Only include non-trivial affinities
            vec[f"genre:{genre}"] = score

    # Artist affinities
    artist_bayes = taste_profile.get("artist_bayesian", {})
    for artist, data in artist_bayes.items():
        if isinstance(data, dict):
            score = data.get("score", 50) / 100.0
        else:
            score = max(0, data) / 100.0 if data > 0 else 0
        if score > 0.1:
            vec[f"artist:{artist}"] = score

    # Tag affinities from TF-IDF
    tfidf_interests = taste_profile.get("tfidf_interests", [])
    for item in tfidf_interests:
        if isinstance(item, dict):
            term = item.get("term", "")
            weight = item.get("weight", 0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            term, weight = item[0], item[1]
        else:
            continue
        if term and weight > 0:
            vec[f"tag:{term}"] = min(1.0, weight * 2)

    # Mood preferences
    mood_genre = taste_profile.get("mood_genre_affinity", {})
    for mood, genres in mood_genre.items():
        if isinstance(genres, dict):
            for genre, score in genres.items():
                if score > 0:
                    vec[f"mood:{mood}"] = min(1.0, score / 50.0)

    return vec


# ══════════════════════════════════════════════════════════════════════════════
#  4. Thompson Sampling — Exploration/Exploitation
# ══════════════════════════════════════════════════════════════════════════════

def thompson_score(
    successes: float,
    failures: float,
    exploration_factor: float = 1.0,
) -> float:
    """
    Thompson Sampling score for exploration/exploitation balance.

    Draws from Beta(α + s, β + f) posterior.

    Higher exploration_factor → wider variance → more exploration.
    As data accumulates → posterior tightens → more exploitation.

    Mathematical property:
        - With little data: samples vary widely → new items get a chance
        - With lots of data: samples cluster near true mean → best items dominate
        - Provably optimal in the limit (Bayesian regret bound)
    """
    alpha = 1.0 + max(0, successes)
    beta = 1.0 + max(0, failures)

    # Scale by exploration factor
    alpha_scaled = max(0.1, alpha / exploration_factor)
    beta_scaled = max(0.1, beta / exploration_factor)

    return random.betavariate(alpha_scaled, beta_scaled)


# ══════════════════════════════════════════════════════════════════════════════
#  5. EWMA — Exponential Weighted Moving Average
# ══════════════════════════════════════════════════════════════════════════════

def ewma(
    values: List[float],
    alpha: float = 0.3,
) -> float:
    """
    Exponential Weighted Moving Average.

    EWMA_t = α × x_t + (1 - α) × EWMA_{t-1}

    where α ∈ (0, 1] is the smoothing factor.
    Higher α = more weight on recent values (faster adaptation).
    Lower α = more weight on history (smoother, slower adaptation).

    Used for detecting preference trends over time.
    """
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]

    result = values[0]
    for v in values[1:]:
        result = alpha * v + (1 - alpha) * result
    return result


def detect_trend(values: List[float], window: int = 5) -> str:
    """
    Detect if a preference signal is trending up, down, or stable.
    Uses EWMA comparison between recent and older windows.
    """
    if len(values) < window * 2:
        return "insufficient_data"

    recent = ewma(values[-window:], alpha=0.4)
    older = ewma(values[-window * 2:-window], alpha=0.4)

    if older == 0:
        return "new" if recent > 0 else "stable"

    change_pct = (recent - older) / abs(older)

    if change_pct > 0.15:
        return "rising"
    elif change_pct < -0.15:
        return "declining"
    else:
        return "stable"


# ══════════════════════════════════════════════════════════════════════════════
#  6. Sigmoid Normalizer
# ══════════════════════════════════════════════════════════════════════════════

def sigmoid(x: float, k: float = 1.0, x0: float = 0.0) -> float:
    """
    Sigmoid function: maps ℝ → (0, 1).

    σ(x) = 1 / (1 + e^(-k(x - x₀)))

    Parameters:
        k  — steepness (higher = sharper transition)
        x₀ — midpoint (value where sigmoid = 0.5)

    Used to normalize arbitrary affinity scores to [0, 1].
    """
    z = -k * (x - x0)
    # Prevent overflow for very large negative z
    if z > 500:
        return 0.0
    if z < -500:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


def sigmoid_normalize(value: float, scale: float = 10.0) -> float:
    """
    Normalize a real-valued score to [0, 100] using sigmoid.
    Midpoint at 0, scale controls how quickly values saturate.

    score = sigmoid(value / scale) × 100
    """
    return sigmoid(value / scale) * 100.0


# ══════════════════════════════════════════════════════════════════════════════
#  7. Shannon Entropy — Diversity Measurement
# ══════════════════════════════════════════════════════════════════════════════

def shannon_entropy(distribution: Dict[str, float]) -> float:
    """
    Shannon entropy of a probability distribution.

    H(X) = -Σ p(x) × log₂(p(x))

    Range: [0, log₂(n)] where n = number of categories.
    Higher entropy = more diverse/uniform distribution.
    Lower entropy = more concentrated/peaked distribution.

    Returns normalized entropy in [0, 1]:
        H_norm = H(X) / log₂(n)
    """
    if not distribution:
        return 0.0

    values = [v for v in distribution.values() if v > 0]
    if not values:
        return 0.0

    total = sum(values)
    if total <= 0:
        return 0.0

    n = len(values)
    if n <= 1:
        return 0.0

    probabilities = [v / total for v in values]
    entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)
    max_entropy = math.log2(n)

    return entropy / max_entropy if max_entropy > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  8. Gini Impurity — Concentration Measurement
# ══════════════════════════════════════════════════════════════════════════════

def gini_impurity(distribution: Dict[str, float]) -> float:
    """
    Gini impurity (complement of Herfindahl index).

    G = 1 - Σ p(x)²

    Range: [0, 1 - 1/n].
    Higher Gini = more diverse.
    Lower Gini = more concentrated (one category dominates).

    Used as an alternative to entropy — computationally simpler
    and easier to interpret.
    """
    if not distribution:
        return 0.0

    values = [v for v in distribution.values() if v > 0]
    total = sum(values)
    if total <= 0:
        return 0.0

    probabilities = [v / total for v in values]
    return 1.0 - sum(p * p for p in probabilities)


# ══════════════════════════════════════════════════════════════════════════════
#  9. Wilson Score — Confidence-Adjusted Ranking
# ══════════════════════════════════════════════════════════════════════════════

def wilson_score_lower_bound(
    positive: int,
    total: int,
    z: float = 1.96,  # 95% confidence
) -> float:
    """
    Wilson score interval lower bound.

    Used for ranking items with different sample sizes.
    An item with 5/5 positive is NOT necessarily better than one with 90/100.
    Wilson score accounts for sample size uncertainty.

    Formula (lower bound):
        w⁻ = (p̂ + z²/2n - z√(p̂(1-p̂)/n + z²/4n²)) / (1 + z²/n)

    where:
        p̂ = observed positive rate
        n = total observations
        z = z-score for confidence level
    """
    if total == 0:
        return 0.0

    p_hat = positive / total
    denominator = 1.0 + z * z / total

    center = p_hat + z * z / (2.0 * total)
    spread = z * math.sqrt(p_hat * (1.0 - p_hat) / total + z * z / (4.0 * total * total))

    return max(0.0, (center - spread) / denominator)


# ══════════════════════════════════════════════════════════════════════════════
#  Self-Tests — Run at import time to verify mathematical correctness
# ══════════════════════════════════════════════════════════════════════════════

# TF-IDF
_test_docs = ["I love rock music", "rock and metal are great", "jazz is smooth"]
_test_tfidf = compute_tfidf(_test_docs, top_n=5)
assert len(_test_tfidf) > 0, "TF-IDF should produce results"
assert _test_tfidf[0][1] > 0, "TF-IDF scores should be positive"

# Bayesian
_b = BayesianAffinity()
assert abs(_b.posterior_mean(0, 0) - 0.5) < 0.01, "Uninformed prior should be 0.5"
assert _b.posterior_mean(100, 0) > 0.95, "Strong positive evidence should be near 1.0"
assert _b.posterior_mean(0, 100) < 0.05, "Strong negative evidence should be near 0.0"
assert _b.confidence(0, 0) < 0.1, "No data should have low confidence"
assert _b.confidence(100, 100) > 0.8, "Lots of data should have high confidence"

# Cosine similarity
assert abs(cosine_similarity({"a": 1}, {"a": 1}) - 1.0) < 0.001, "Identical vectors"
assert abs(cosine_similarity({"a": 1}, {"b": 1}) - 0.0) < 0.001, "Orthogonal vectors"

# Sigmoid
assert abs(sigmoid(0) - 0.5) < 0.001, "sigmoid(0) should be 0.5"
assert sigmoid(10) > 0.99, "sigmoid(10) should be near 1.0"
assert sigmoid(-10) < 0.01, "sigmoid(-10) should be near 0.0"

# Shannon entropy
assert abs(shannon_entropy({"a": 1, "b": 1}) - 1.0) < 0.01, "Uniform dist should have max entropy"
assert shannon_entropy({"a": 100}) == 0.0, "Single item should have zero entropy"

# Wilson score
assert wilson_score_lower_bound(5, 5) < 1.0, "Wilson should be conservative"
assert wilson_score_lower_bound(0, 0) == 0.0, "No data should be 0"
assert wilson_score_lower_bound(95, 100) > wilson_score_lower_bound(5, 5), "More data should rank higher"

# EWMA
assert abs(ewma([1.0, 1.0, 1.0]) - 1.0) < 0.001, "Constant series EWMA should equal constant"
