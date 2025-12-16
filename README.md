# Polymarket–Kalshi Market Matching System

## Overview

This system identifies equivalent prediction markets across **Polymarket** and **Kalshi** by analyzing semantic meaning, event timing, and key entities. It combines multiple signals—text embeddings, entity overlap, date proximity, and metadata—into interpretable confidence scores to match markets that refer to the same real-world outcome, even when their wording, timing, or resolution criteria differ slightly.



- **Semantic Analysis**: Uses text embeddings to capture meaning beyond exact wording
- **Entity Extraction**: Identifies organizations, people, locations, and events
- **Temporal Alignment**: Measures date proximity while allowing for platform timing differences
- **Interpretable Scores**: Each match includes feature contributions explaining why markets were matched
- **Conservative Thresholds**: Prioritizes precision over recall to minimize false positives

---

## Market Equivalence Definition

Two markets are considered **equivalent** if they refer to the same real-world outcome, even when:

- **Wording differs**: "Will the Fed raise rates?" vs "Federal Reserve rate hike?"
- **Timing differs**: Markets may open/close at different times on each platform
- **Resolution phrasing differs**: "Yes/No" vs "Will happen/Won't happen"
- **Scope differs slightly**: "Q1 2024" vs "First quarter 2024"

The system focuses on **semantic meaning** rather than exact text matching, recognizing that platforms may phrase questions differently while asking about the same underlying event.

### Example of Equivalent Markets

**Polymarket**: "Will the Federal Reserve raise interest rates in Q1 2024?"

**Kalshi**: "Fed rate hike in first quarter 2024?"

**Match**: ✅ **Equivalent** — Both refer to the same Fed decision in Q1 2024, despite different wording.

---

## System Architecture

The matching system operates in five stages:

### Stage 1: Data Ingestion
- Connects to Polymarket and Kalshi APIs
- Fetches active markets from both platforms
- Normalizes data into a consistent format

### Stage 2: Preprocessing and Normalization
- Cleans and normalizes text (lowercase, punctuation removal, whitespace normalization)
- Extracts and standardizes dates
- Identifies entities (organizations, people, locations, events)
- Filters inactive/non-tradable markets

### Stage 3: Feature Extraction
- **Semantic Similarity**: Generates text embeddings and computes cosine similarity
- **Entity Overlap**: Measures shared entities using Jaccard similarity
- **Date Proximity**: Calculates temporal alignment with exponential decay
- **Metadata Similarity**: Compares status, platform, and structural features

### Stage 4: Matching
- Combines features into weighted confidence scores
- Ranks Kalshi markets for each Polymarket market
- Applies conservative thresholds (≥0.50 minimum, ≥0.75 high-confidence)
- Selects best matches, allowing multiple if they exceed high-confidence threshold

### Stage 5: Output Formatting
- Formats matches into clean, structured JSON
- Includes confidence scores and feature contributions
- Provides summary statistics

---

## Features and Signals

### 1. Semantic Similarity (40% weight)

**Purpose**: Primary signal capturing the meaning of market questions.

**Method**: 
- Generates text embeddings using sentence transformers (`all-MiniLM-L6-v2`)
- Computes cosine similarity between combined title + subtitle text
- Also computes title-only and subtitle-only similarities

**Why it matters**: Different platforms phrase questions differently, but semantic similarity captures the underlying meaning.

**Example**: 
- "Interest rate increase" vs "Rate hike" → High semantic similarity

### 2. Entity Overlap (25% weight)

**Purpose**: Constraint signal to reduce false positives by matching key entities.

**Method**:
- Extracts entities: organizations (Fed, FOMC, SEC), people (names), locations (countries, cities), events (elections, meetings)
- Computes Jaccard similarity (intersection over union)
- Includes partial matches (substring matching)

**Why it matters**: Markets discussing similar topics but different events (e.g., different FOMC meetings) will have low entity overlap.

**Example**:
- "March FOMC meeting" vs "June FOMC meeting" → Low entity overlap (different dates)
- "Federal Reserve rate decision" vs "ECB rate decision" → Low entity overlap (different organizations)

### 3. Date Proximity (20% weight)

**Purpose**: Constraint signal ensuring temporal alignment while allowing platform timing differences.

**Method**:
- Extracts dates from market text
- Standardizes to ISO format (YYYY-MM-DD)
- Uses exponential decay: same day = 1.0, 30 days = ~0.1, beyond 30 days = 0.0

**Why it matters**: Markets may open/close at different times, but large date discrepancies indicate different events.

**Example**:
- "Election Nov 5" vs "Election Nov 8" → Moderate date proximity (3-day difference)
- "FOMC March 2024" vs "FOMC June 2024" → Low date proximity (3-month difference)

### 4. Metadata Similarity (15% weight)

**Purpose**: Supporting signal comparing market structure and status.

**Method**:
- Compares status (active/closed)
- Platform difference bonus (cross-platform matching)
- Title length similarity

**Why it matters**: Provides additional context but is less important than semantic and entity signals.

---

## Assumptions and Edge Cases

### Assumptions

1. **Market Equivalence**: Markets are equivalent if they refer to the same real-world outcome, regardless of wording differences.

2. **Semantic Primacy**: Semantic similarity is the primary signal, with entity and date acting as constraints.

3. **Temporal Flexibility**: Exact date alignment is not required, but large discrepancies reduce confidence.

4. **Conservative Matching**: Precision is prioritized over recall—better to miss matches than create false positives.

### Edge Cases and Handling

#### 1. Recurring Events

**Problem**: Markets may appear similar but refer to different instances (e.g., multiple FOMC meetings, elections with runoffs).

**Handling**:
- Date proximity strongly penalizes different dates
- Entity extraction captures specific instances (e.g., "March FOMC")
- Conservative thresholds prevent false matches

**Example**: "FOMC meeting March 2024" vs "FOMC meeting June 2024" → Low confidence due to date mismatch

#### 2. Multi-Day Events

**Problem**: Events spanning multiple days may have overlapping but not identical date ranges.

**Handling**:
- Date proximity allows small differences (< 30 days)
- Entity overlap captures event names
- Semantic similarity ensures core event matches

**Example**: "Election Day Nov 5" vs "Election results by Nov 8" → Can match with reduced date score

#### 3. Resolution Criteria Differences

**Problem**: Markets may have different resolution rules or scopes (e.g., annual vs quarterly).

**Handling**:
- Conservative thresholds prevent forced matches
- Entity extraction captures temporal scope differences
- Date proximity penalizes different timeframes

**Example**: "GDP growth > 2% in 2024" vs "GDP growth > 2% in Q4 2024" → Moderate confidence, won't match unless high-confidence threshold exceeded

#### 4. Missing Data

**Problem**: Some markets may have missing dates, incomplete entities, or ambiguous text.

**Handling**:
- Missing dates: Low but non-zero score (0.1)
- Missing entities: Zero overlap, but other signals still contribute
- Ambiguous text: Semantic similarity may still capture meaning

**Limitation**: Missing data reduces match quality but doesn't prevent matching entirely.

---

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)

### Dependencies

Install required packages:

```bash
pip install requests cryptography sentence-transformers numpy scikit-learn
```

Required packages:
- `requests` - API communication
- `cryptography` - Kalshi API authentication
- `sentence-transformers` - Text embeddings
- `numpy` - Numerical operations
- `scikit-learn` - Similarity calculations

### API Credentials

#### Kalshi API

You need:
- **API Key ID**: Your Kalshi API key ID
- **Private Key**: RSA private key in PEM format

Get credentials from: [Kalshi API Documentation](https://tradedocs.kalshi.com/)

#### Polymarket API

No authentication required for public market data.

---

## Usage

### Basic Usage

1. **Update credentials** in `market_fetcher.py`:

```python
KALSHI_API_KEY_ID = "your-api-key-id"
KALSHI_PRIVATE_KEY = """-----BEGIN RSA PRIVATE KEY-----
your-private-key-here
-----END RSA PRIVATE KEY-----"""
```

2. **Run the script**:

```bash
# Activate virtual environment
source venv/bin/activate

# Run the matching system
python market_fetcher.py
```

### Configuration Options

You can customize the matching behavior:

```python
# In market_fetcher.py, modify MarketMatcher initialization:

matcher = MarketMatcher(
    semantic_weight=0.40,      # Weight for semantic similarity
    entity_weight=0.25,        # Weight for entity overlap
    date_weight=0.20,          # Weight for date proximity
    metadata_weight=0.15,      # Weight for metadata similarity
    min_confidence_threshold=0.50,    # Minimum confidence to match
    high_confidence_threshold=0.75     # Threshold for multiple matches
)
```

### Programmatic Usage

```python
from market_fetcher import MarketDataFetcher

# Initialize
fetcher = MarketDataFetcher(KALSHI_API_KEY_ID, KALSHI_PRIVATE_KEY)

# Fetch markets (50 from each platform)
markets = fetcher.fetch_all_markets(kalshi_limit=50, polymarket_limit=50)

# Preprocess
preprocessed = fetcher.preprocess_all_markets(filter_inactive=True)

# Extract features
features = fetcher.extract_all_features()

# Find matches
matches = fetcher.find_matches(allow_multiple_matches=True)

# Format and export
formatted_output = fetcher.export_matches_json(
    output_file="matches_formatted.json",
    include_best_only=False
)
```

---

## Output Format

### Formatted Matches JSON

The system produces `matches_formatted.json` with the following structure:

```json
{
  "matches": [
    {
      "polymarket_condition_id": "0xabc123...",
      "kalshi_market_id": "KXELEC-2024",
      "confidence": 0.8234,
      "matching_features": ["semantic_similarity", "entity_match", "date_match"],
      "market_titles": {
        "polymarket": "Will the Federal Reserve raise interest rates in Q1 2024?",
        "kalshi": "Fed rate hike in first quarter 2024?"
      },
      "feature_details": [
        {
          "feature": "semantic_similarity",
          "contribution": 0.3294,
          "raw_value": 0.8234,
          "description": "Semantic similarity between market texts"
        },
        {
          "feature": "entity_overlap",
          "contribution": 0.2058,
          "raw_value": 0.8234,
          "description": "Overlap in extracted entities"
        }
      ]
    }
  ],
  "total_matches": 42,
  "summary": {
    "total_matches": 42,
    "high_confidence_count": 15,
    "medium_confidence_count": 20,
    "low_confidence_count": 7,
    "average_confidence": 0.6543,
    "max_confidence": 0.9234,
    "min_confidence": 0.5123,
    "high_confidence_threshold": 0.75,
    "unique_polymarket_markets": 35,
    "unique_kalshi_markets": 38
  }
}
```

### Output Files

The system generates several output files:

1. **`markets.json`**: Raw market data from both platforms
2. **`markets_preprocessed.json`**: Preprocessed markets with cleaned text and entities
3. **`market_features.json`**: Feature scores for all market pairs
4. **`market_matches.json`**: Raw match results with full details
5. **`matches_formatted.json`**: Clean, structured matches for review

---

## Understanding Confidence Scores

### Score Interpretation

- **0.75 - 1.0**: High confidence — Strong match with multiple supporting signals
- **0.50 - 0.75**: Medium confidence — Reasonable match, may require review
- **0.00 - 0.50**: Low confidence — Weak match, likely false positive

### Feature Contributions

Each match includes feature contributions showing which signals supported the match:

- **Semantic contribution**: How much text similarity contributed
- **Entity contribution**: How much entity overlap contributed
- **Date contribution**: How much date alignment contributed
- **Metadata contribution**: How much metadata similarity contributed

These contributions sum to the total confidence score, making matches explainable.

---

## Engineering Tradeoffs

### Design Decisions

#### 1. Weighted Combination vs. Machine Learning

**Choice**: Explicit weighted combination of features

**Tradeoff**:
- ✅ **Pros**: Interpretable, explainable, easy to debug
- ❌ **Cons**: May be less accurate than trained models

**Rationale**: Transparency and explainability are prioritized over potential accuracy gains.

#### 2. Conservative Thresholds

**Choice**: High confidence thresholds (≥0.50 minimum, ≥0.75 high-confidence)

**Tradeoff**:
- ✅ **Pros**: High precision, fewer false positives
- ❌ **Cons**: Lower recall, may miss some valid matches

**Rationale**: False positives are costly—better to miss matches than create incorrect ones.

#### 3. Pattern-Based Entity Extraction

**Choice**: Pattern matching and keyword lists rather than advanced NER

**Tradeoff**:
- ✅ **Pros**: Fast, no training data required, predictable
- ❌ **Cons**: May miss nuanced entities or extract false positives

**Rationale**: Simplicity and speed prioritized; can be improved with NER models later.

#### 4. Fixed Temporal Window

**Choice**: Fixed 30-day window for date proximity

**Tradeoff**:
- ✅ **Pros**: Simple, consistent behavior
- ❌ **Cons**: May not be appropriate for all event types

**Rationale**: Works well for most cases; event-specific constraints can be added later.

---

## Potential Improvements

### Short-Term Improvements

1. **Event-Type-Specific Temporal Constraints**
   - FOMC meetings: 0-day tolerance (exact date required)
   - Elections: 7-day tolerance (allows result reporting delays)
   - Earnings: 14-day tolerance (allows reporting windows)
   - Annual events: 90-day tolerance

2. **Enhanced Entity Recognition**
   - Replace pattern-based extraction with spaCy or transformer-based NER
   - Normalize entity aliases (e.g., "Fed" → "Federal Reserve")
   - Extract relationships between entities

3. **Resolution Rule Parsing**
   - Extract thresholds: "> 2%", "≥ 50%"
   - Extract timeframes: "in 2024", "by Q4"
   - Extract scopes: "annual", "quarterly"

### Medium-Term Improvements

4. **Domain-Specific Embeddings**
   - Fine-tune sentence transformers on financial/political text
   - Use specialized models (FinBERT, PoliBERT)
   - Combine multiple embeddings for different aspects

5. **Confidence Score Calibration**
   - Use Platt scaling or isotonic regression
   - Calibrate scores to represent true probabilities
   - Enable better threshold selection

6. **Market Type Classification**
   - Classify markets by type (financial, political, sports)
   - Apply type-specific weights and thresholds
   - Optimize matching for different categories

### Long-Term Improvements

7. **Supervised Calibration**
   - Collect labeled matching data
   - Train weights using logistic regression or gradient boosting
   - Optimize thresholds based on precision/recall trade-offs

8. **Active Learning Loop**
   - Incorporate reviewer feedback
   - Retrain or adjust weights based on corrections
   - Continuously improve matching accuracy

9. **Multi-Platform Support**
   - Extend to additional prediction market platforms
   - Generalize matching logic for N-way matching
   - Support for market clusters (multiple equivalent markets)

---

## Limitations

### Known Limitations

1. **Text Quality Dependence**: System depends on quality of market titles/descriptions
2. **Embedding Limitations**: Generic embeddings may not capture domain-specific nuances
3. **Entity Extraction**: Pattern-based extraction may miss complex entities
4. **Temporal Constraints**: Fixed 30-day window may not suit all event types
5. **No Resolution Parsing**: Doesn't parse or compare resolution criteria
6. **No Supervised Learning**: Weights and thresholds are heuristic, not data-driven

### Mitigation Strategies

- Conservative thresholds reduce false positives
- Multiple feature signals provide redundancy
- Interpretable scores enable manual review
- Documentation explains assumptions and edge cases

---

## Validation and Testing

### Recommended Validation Steps

1. **Manual Review**: Review a random sample of matches (e.g., 100 matches)
2. **Edge Case Testing**: Test known edge cases (recurring events, resolution differences)
3. **Threshold Analysis**: Analyze precision/recall at different thresholds
4. **Feature Ablation**: Test performance with different feature combinations

### Metrics

- **Precision**: % of matches that are correct
- **Recall**: % of true matches that were found (requires ground truth)
- **F1 Score**: Harmonic mean of precision and recall

---

## Documentation

For detailed technical documentation on assumptions, edge cases, and design decisions, see:

- **`MATCHING_DOCUMENTATION.md`**: Comprehensive technical documentation

---

## Troubleshooting

### Common Issues

**No matches found**:
- Check that markets from both platforms were fetched
- Verify preprocessing completed successfully
- Try lowering confidence thresholds (with caution)

**Low confidence scores**:
- Check text quality of market titles
- Verify date extraction is working
- Review entity extraction results

**False positives**:
- Increase confidence thresholds
- Review feature contributions to identify issues
- Consider adding domain-specific constraints

---

## License

[Add your license information here]

---

## Contact

For questions, issues, or suggestions, please refer to the code documentation or contact the development team.

