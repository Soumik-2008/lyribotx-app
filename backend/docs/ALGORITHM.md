# LyriBotix ML Algorithm — Technical Documentation

## 1. System Overview

LyriBotix uses a **self-learning recommendation engine** that improves with every user interaction. The system implements 9 mathematical algorithms from scratch (no external ML libraries) to create genuinely personalized music recommendations.

```mermaid
graph TD
    A["User Interaction"] --> B["Signal Extraction"]
    B --> C["Bayesian Learning"]
    B --> D["TF-IDF Analysis"]
    B --> E["Mood Correlation"]
    C --> F["User Taste Profile"]
    D --> F
    E --> F
    F --> G["Music DNA"]
    F --> H["Recommendation Engine"]
    H --> I["7-Dimension Scoring"]
    I --> J["Diversity Injection"]
    J --> K["Personalized Recommendations"]
    K --> A
```

> [!IMPORTANT]
> Every algorithm is implemented from scratch in [learning_engine.py](file:///e:/LyriBotix-2/backend/ml/learning_engine.py) with runtime self-tests that verify mathematical correctness at import time.

---

## 2. Learning Signals

The system learns from 14 interaction types, each with a defined signal strength:

| Signal | Weight | Type | When Triggered |
|--------|--------|------|----------------|
| `song_added_to_playlist` | +12.0 | Positive | User saves to playlist |
| `song_liked` | +10.0 | Positive | Explicit like |
| `song_completed` | +7.0 | Positive | >80% completion |
| `chat_interest` | +5.0 | Positive | TF-IDF extracted interest |
| `artist_selected` | +4.0 | Positive | Artist search/selection |
| `genre_selected` | +4.0 | Positive | Genre preference |
| `search_performed` | +3.0 | Positive | Search query |
| `song_played` | +2.0 | Positive | Any play event |
| `mood_detected` | +1.5 | Positive | Mood analysis |
| `playlist_opened` | +1.0 | Positive | Playlist interaction |
| `song_disliked` | -12.0 | Negative | Explicit dislike |
| `early_skip` | -8.0 | Negative | <15% completion |
| `song_skipped` | -5.0 | Negative | Skip event |
| `song_removed_from_playlist` | -4.0 | Negative | Playlist removal |

---

## 3. Algorithm 1: TF-IDF (Term Frequency–Inverse Document Frequency)

**Purpose:** Extract meaningful preference signals from chat messages and search queries.

**Why TF-IDF > keyword counting:** Simple counting treats "I love rock" and "I don't love rock" the same. TF-IDF identifies terms that are *distinctive* to this user — terms they use frequently that are rare in general conversation.

### Mathematical Formulation

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

Where:

$$\text{TF}(t, d) = \frac{f(t, d)}{\sum_{t' \in d} f(t', d)}$$

$$\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

> [!NOTE]
> The smoothed formulation (matching sklearn's `smooth_idf=True`) guarantees **IDF > 0 for every observed term**. The earlier `log(|D| / (1 + df))` variant turned negative whenever a term appeared in more than one document — silently zeroing or inverting TF-IDF for exactly the recurring terms that carry the strongest preference signal. Regression-tested in `backend/tests/test_learning_engine.py`.

### Implementation Details

- **Tokenization:** Strips punctuation, lowercases, removes 100+ stop words (common words that carry no preference signal like "I", "want", "please", "music")
- **Temporal boosting:** Recent messages are duplicated in the corpus (messages from last 2 weeks get 3× weight), so recent interests dominate
- **Search query amplification:** Search queries are weighted 3× more than chat messages because searching is a stronger intent signal
- **Classification:** TF-IDF terms are automatically classified into genres, activities, and general interests using domain dictionaries

### Example

```
User messages:
  "play me some lofi beats for studying"
  "I want ambient chill music"  
  "lofi hip hop for late night coding"
  "something relaxing please"

TF-IDF extracts: lofi (0.058), ambient (0.058), chill (0.058), studying (0.058)
                  → These are the DISTINCTIVE terms (common words filtered out)
```

**File:** [chat_interest_analyzer.py](file:///e:/LyriBotix-2/backend/ml/chat_interest_analyzer.py)

---

## 4. Algorithm 2: Bayesian Beta-Binomial Preference Learning

**Purpose:** Estimate user affinity for each genre, artist, and tag.

**Why Bayesian > simple counting:** A user who liked 3/3 rock songs is NOT necessarily a rock fan — they might have just started using the app. Bayesian inference accounts for sample size uncertainty through the prior.

### Mathematical Model

**Prior:** $P(\theta) = \text{Beta}(\alpha_0, \beta_0)$ with $\alpha_0 = \beta_0 = 1$ (uniform prior)

**Posterior after observations:**

$$P(\theta | \text{data}) = \text{Beta}(\alpha_0 + s, \beta_0 + f)$$

Where:
- $s$ = sum of temporally-decayed positive signal weights
- $f$ = sum of temporally-decayed negative signal weights
- $\theta$ = true affinity (probability user likes this genre/artist)

**Posterior mean (affinity estimate):**

$$E[\theta | \text{data}] = \frac{\alpha_0 + s}{\alpha_0 + \beta_0 + s + f}$$

**Key properties:**
- **No data:** $E[\theta] = \frac{1}{2} = 0.50$ → neutral (50/100)
- **5 likes, 0 skips:** $E[\theta] = \frac{6}{7} = 0.857$ → strong positive (85.7/100)
- **50 likes, 2 skips:** $E[\theta] = \frac{51}{54} = 0.944$ → very strong (94.4/100)
- **0 likes, 10 skips:** $E[\theta] = \frac{1}{12} = 0.083$ → strong negative (8.3/100)
- **5 likes, 5 skips:** $E[\theta] = \frac{6}{12} = 0.50$ → ambivalent (50/100)

### Temporal Decay

Signals are weighted by recency:

$$w(t) = w_{\text{base}} \times 0.5^{t_{\text{days}} / 30}$$

A signal from 30 days ago has half the weight of a signal from today. This ensures preferences evolve naturally — a user who loved jazz last month but now listens to rock will see their jazz affinity decay while rock rises.

### Confidence Estimation

$$\text{Var}[\theta | \text{data}] = \frac{\alpha \cdot \beta}{(\alpha + \beta)^2 \cdot (\alpha + \beta + 1)}$$

$$\text{confidence} = 1 - \frac{\sqrt{\text{Var}[\theta]}}{0.2887}$$

Where 0.2887 is the standard deviation of the uninformed Beta(1,1) distribution.

**File:** [preference_trainer.py](file:///e:/LyriBotix-2/backend/ml/preference_trainer.py)

---

## 5. Algorithm 3: Cosine Similarity (Vector Space Matching)

**Purpose:** Match user preferences to song features.

### Mathematical Formulation

$$\cos(\mathbf{u}, \mathbf{s}) = \frac{\mathbf{u} \cdot \mathbf{s}}{\|\mathbf{u}\| \times \|\mathbf{s}\|}$$

### Vector Construction

**User vector** (from taste profile):
```
user = {
    "genre:rock": 0.85,      # Bayesian affinity
    "genre:ambient": 0.72,
    "artist:radiohead": 0.91,
    "tag:lofi": 0.65,         # TF-IDF weight
    "mood:calm": 0.80,
}
```

**Song vector** (from metadata):
```
song = {
    "genre:rock": 1.0,
    "tag:alternative": 0.6,
    "artist:radiohead": 0.9,
    "mood:calm": 0.8,
}
```

**Result:** High cosine similarity → song matches user's taste profile.

**Range:** [0, 1] for non-negative vectors
- 1.0 = perfect match
- 0.0 = no overlap

**File:** [ranking_engine.py](file:///e:/LyriBotix-2/backend/ml/ranking_engine.py)

---

## 6. Algorithm 4: Thompson Sampling (Exploration/Exploitation)

**Purpose:** Balance between recommending known-good songs (exploitation) vs. new/unknown songs (exploration).

### The Problem

Pure exploitation (always recommend highest-rated) creates a "filter bubble" — the user never discovers new music. Pure exploration (random) wastes the user's time.

### Solution: Thompson Sampling

Draw a sample from the Bayesian posterior:

$$\tilde{\theta} \sim \text{Beta}(\alpha_0 + s, \beta_0 + f)$$

**Key insight:** 
- **Few observations** → wide posterior → samples vary greatly → new items sometimes get high scores (exploration)
- **Many observations** → narrow posterior → samples cluster near true mean → best items consistently win (exploitation)

### Example

```
Genre "rock" (50 likes, 3 skips):
  β-posterior is tight around 0.93
  Thompson samples: [0.91, 0.94, 0.92, 0.93, 0.95] → consistently high

Genre "jazz" (2 likes, 1 skip):  
  β-posterior is wide around 0.60
  Thompson samples: [0.23, 0.87, 0.45, 0.71, 0.33] → high variance!
  → Sometimes jazz gets a chance, sometimes it doesn't
```

Thompson Sampling is **provably optimal** — it achieves the Bayesian optimal regret bound, meaning it makes the minimum number of suboptimal recommendations before converging to the best choices.

**File:** [ranking_engine.py](file:///e:/LyriBotix-2/backend/ml/ranking_engine.py)

---

## 7. Algorithm 5: EWMA (Exponential Weighted Moving Average)

**Purpose:** Detect preference trends over time.

### Formula

$$\text{EWMA}_t = \alpha \cdot x_t + (1 - \alpha) \cdot \text{EWMA}_{t-1}$$

With $\alpha = 0.3$ (moderate reactivity).

### Usage

- **Listening Depth:** EWMA of song completion rates → tracks how deeply users engage over time
- **Trend Detection:** Compare recent EWMA vs. older EWMA to detect rising/declining preferences
- A genre is "rising" if recent EWMA > older EWMA by >15%

**File:** [user_profile_builder.py](file:///e:/LyriBotix-2/backend/ml/user_profile_builder.py)

---

## 8. Algorithm 6: Shannon Entropy (Diversity Measurement)

**Purpose:** Measure how diverse a user's listening habits are.

### Formula

$$H(X) = -\sum_{x} p(x) \log_2 p(x)$$

Normalized to [0, 1]:

$$H_{\text{norm}} = \frac{H(X)}{\log_2 n}$$

### Usage in Music DNA

| Dimension | Formula | Interpretation |
|-----------|---------|----------------|
| Genre Explorer | $H_{\text{norm}}(\text{genre dist}) \times 100$ | High = listens to many genres |
| Mood Explorer | $H_{\text{norm}}(\text{mood dist}) \times 100$ | High = experiences many moods |
| Rhythm of Life | $(1 - H_{\text{norm}}(\text{hour dist})) \times 100$ | High = concentrated listening times |

---

## 9. Algorithm 7: Gini Impurity (Concentration)

**Purpose:** Measure how concentrated listening is on specific artists.

$$G = 1 - \sum_{i} p_i^2$$

**Usage:** Artist Loyalty = $(1 - G) \times 100$

A user who listens to 1 artist has $G = 0$ → loyalty = 100. A user who spreads evenly across 10 artists has $G \approx 0.9$ → loyalty = 10.

---

## 10. Algorithm 8: Wilson Score (Confidence-Adjusted Ranking)

**Purpose:** Rank items accounting for sample size uncertainty.

### Formula

$$w^{-} = \frac{\hat{p} + \frac{z^2}{2n} - z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

### Why Wilson > simple ratio

| Song | Likes | Total | Simple Ratio | Wilson Lower Bound |
|------|-------|-------|--------------|--------------------|
| A | 5 | 5 | 100% | 56.6% |
| B | 95 | 100 | 95% | 89.5% |

Song B is correctly ranked higher than Song A because we have more evidence.

---

## 11. Algorithm 9: Sigmoid Normalization

**Purpose:** Map arbitrary real-valued scores to [0, 100].

$$\sigma(x) = \frac{1}{1 + e^{-x/k}}$$

Score = $\sigma(x) \times 100$

Properties:
- $\sigma(0) = 50$ (neutral midpoint)
- Smoothly approaches 0 and 100 at extremes
- Prevents any single dimension from dominating

---

## 12. The 7-Dimension Scoring Engine

Every song candidate is scored on 7 dimensions:

```mermaid
graph LR
    S["Song Candidate"] --> D1["D1: Mood Match<br/>weight=0.25"]
    S --> D2["D2: Genre Affinity<br/>weight=0.20"]
    S --> D3["D3: Artist Affinity<br/>weight=0.15"]
    S --> D4["D4: Listening History<br/>weight=0.10"]
    S --> D5["D5: Chat Context<br/>weight=0.10"]
    S --> D6["D6: User Preferences<br/>weight=0.10"]
    S --> D7["D7: Discovery Factor<br/>weight=0.10"]
    D1 --> F["Final Score"]
    D2 --> F
    D3 --> F
    D4 --> F
    D5 --> F
    D6 --> F
    D7 --> F
```

$$\text{Score} = \sum_{i=1}^{7} w_i \times D_i(\text{song}, \text{user})$$

$$\sum_{i=1}^{7} w_i = 1.00 \quad \text{(verified by runtime assertion)}$$

| Dimension | Algorithm Used | What It Measures |
|-----------|---------------|------------------|
| D1: Mood Match | Bayesian mood-genre correlation + sigmoid | Does this song fit the current mood? |
| D2: Genre Affinity | Beta-Binomial posterior mean | Does the user like this genre? |
| D3: Artist Affinity | Beta-Binomial posterior mean | Does the user like this artist? |
| D4: Listening History | Wilson score lower bound | Has the user positively engaged with this before? |
| D5: Chat Context | Cosine similarity (user TF-IDF vec, song vec) | Does this match chat-extracted interests? |
| D6: User Preferences | Cosine similarity (full profile vec, song vec) | Does this match the overall taste profile? |
| D7: Discovery Factor | Thompson Sampling from Beta posterior | Is this an exciting new discovery? |

---

## 13. Music DNA — Behavioral Fingerprint

8 data-driven dimensions computed from real user behavior:

| Dimension | Algorithm | Formula |
|-----------|-----------|---------|
| Listening Depth | EWMA | $\text{EWMA}(\text{completion\_rates}, \alpha=0.3)$ |
| Mood Explorer | Shannon Entropy | $H_{\text{norm}}(\text{mood\_dist}) \times 100$ |
| Genre Explorer | Shannon Entropy | $H_{\text{norm}}(\text{genre\_dist}) \times 100$ |
| Discovery Appetite | Ratio | $\frac{|\text{unique\_artists}|}{|\text{total\_plays}|} \times 150$ |
| Artist Loyalty | Gini Impurity | $(1 - G(\text{artist\_dist})) \times 100$ |
| Rhythm of Life | Shannon Entropy | $(1 - H_{\text{norm}}(\text{hour\_dist})) \times 100$ |
| Engagement Level | Sigmoid | $\sigma(\text{rate}/5) \times 100$ |
| Curator | Wilson Score | $w^{-}(\text{playlist\_events}) \times 100$ |

---

## 14. Full Recommendation Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant G as Gemini AI
    participant ML as ML Pipeline
    participant J as Music Streaming API
    participant DB as MongoDB

    U->>G: "Play me lofi for studying"
    G->>ML: {mood: "focused", genre: "lofi", intent: "study"}
    
    par Load User Context
        ML->>DB: Get Bayesian Taste Profile
        ML->>DB: Get Music DNA
        ML->>DB: Get Mood Correlations
        ML->>DB: Get TF-IDF Chat Interests
    end
    
    ML->>ML: Smart Tag Selection<br/>(learned tags > static tags)
    
    par Multi-Source Candidate Fetch
        ML->>J: Artist search (if specified)
        ML->>J: Text search (if query)
        ML->>J: Mood tag search (primary)
        ML->>J: Genre tracks (from taste profile)
        ML->>J: Popular fallback
    end
    
    ML->>ML: 7-Dimension Scoring<br/>(Bayesian + Cosine + Thompson)
    ML->>ML: Diversity Injection<br/>(max 2/artist, 4/genre)
    ML->>U: Personalized Results + Scores
    
    Note over ML,DB: Every interaction triggers<br/>Bayesian posterior update
```

---

## 15. How It Learns

### Feedback Loop

Every interaction automatically triggers:
1. **Preference Trainer** — Updates Bayesian posteriors for genre/artist/tag
2. **Mood Correlation** — Updates mood-to-genre correlation with temporal decay
3. **TF-IDF Refresh** — Re-extracts interests from recent chat/search (every 10th message)
4. **DNA Rebuild** — Recomputes behavioral fingerprint (every 5th message)

### Cold Start → Warm User

| Stage | Interactions | Behavior |
|-------|-------------|----------|
| Cold Start | 0-5 | Bayesian prior dominates (50/100 for everything). Thompson sampling provides maximum exploration. |
| Early Learning | 5-20 | Posteriors begin shifting. Genre/artist preferences emerge. TF-IDF starts extracting patterns from chat. |
| Warm User | 20-100 | Confident posteriors. Thompson sampling shifts to exploitation. Mood correlations become reliable. DNA is meaningful. |
| Expert | 100+ | Fine-grained preferences. Wilson scores stabilize. Trend detection identifies evolving tastes. |

---

## 16. Files Reference

| File | Algorithms | Purpose |
|------|-----------|---------|
| [learning_engine.py](file:///e:/LyriBotix-2/backend/ml/learning_engine.py) | TF-IDF, Bayesian, Cosine, Thompson, EWMA, Sigmoid, Entropy, Gini, Wilson | Core math primitives |
| [preference_trainer.py](file:///e:/LyriBotix-2/backend/ml/preference_trainer.py) | Bayesian Beta-Binomial, TF-IDF, Shannon Entropy, Wilson Score | Learns genre/artist/tag affinities |
| [user_profile_builder.py](file:///e:/LyriBotix-2/backend/ml/user_profile_builder.py) | Shannon Entropy, Gini Impurity, EWMA, Sigmoid, Wilson | Builds 8-dimension Music DNA |
| [ranking_engine.py](file:///e:/LyriBotix-2/backend/ml/ranking_engine.py) | Bayesian Posterior, Cosine Similarity, Thompson Sampling, Wilson Score, Sigmoid | 7-dimension scoring engine |
| [chat_interest_analyzer.py](file:///e:/LyriBotix-2/backend/ml/chat_interest_analyzer.py) | TF-IDF, Temporal Weighting | Extracts interests from chat |
| [mood_correlation_engine.py](file:///e:/LyriBotix-2/backend/ml/mood_correlation_engine.py) | Temporal Decay, Correlation Scoring | Learns mood-music mappings |
| [recommendation_engine.py](file:///e:/LyriBotix-2/backend/ml/recommendation_engine.py) | Pipeline Orchestration | Unifies all ML systems |
