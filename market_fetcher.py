import requests
import time
import json
import base64
import re
from datetime import datetime, timedelta
from typing import Iterator, Dict, List, Optional, Set, Tuple
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.backends import default_backend
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not available. Using fallback embedding method.")


class KalshiAPI:
    """Client for Kalshi API with RSA-PSS authentication."""
    
    BASE_URL = "https://api.elections.kalshi.com"
    
    def __init__(self, api_key_id: str, private_key_pem: str):
        """
        Initialize Kalshi API client.
        
        Args:
            api_key_id: The API key ID
            private_key_pem: RSA private key in PEM format
        """
        self.api_key_id = api_key_id
        self.private_key = serialization.load_pem_private_key(
            private_key_pem.encode(),
            password=None,
            backend=default_backend()
        )
    
    def _generate_signature(self, path: str, method: str, body: str = "") -> str:
        """
        Generate RSA-PSS signature for Kalshi API authentication.
        
        Args:
            path: API endpoint path
            method: HTTP method (GET, POST, etc.)
            body: Request body (empty string for GET requests)
        
        Returns:
            Base64-encoded signature
        """
        timestamp = str(int(time.time()))
        message = f"{method}\n{path}\n{timestamp}\n{body}"
        
        signature = self.private_key.sign(
            message.encode(),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )
        
        return base64.b64encode(signature).decode()
    
    def _make_request(self, endpoint: str, method: str = "GET", params: Optional[Dict] = None) -> Dict:
        """
        Make authenticated request to Kalshi API.
        
        Args:
            endpoint: API endpoint path
            method: HTTP method
            params: Query parameters
        
        Returns:
            JSON response as dictionary
        """
        url = f"{self.BASE_URL}{endpoint}"
        body = ""
        path_for_signature = endpoint
        
        signature = self._generate_signature(path_for_signature, method, body)
        timestamp = str(int(time.time()))
        
        headers = {
            "X-Kalshi-Api-Key": self.api_key_id,
            "X-Kalshi-Api-Timestamp": timestamp,
            "X-Kalshi-Api-Signature": signature,
            "Content-Type": "application/json"
        }
        
        response = requests.request(method, url, headers=headers, params=params)
        response.raise_for_status()
        return response.json()
    
    def get_all_markets(self) -> Iterator[Dict]:
        """
        Retrieve all active markets from Kalshi, handling pagination.
        
        Yields:
            Normalized market dictionaries
        """
        cursor = None
        limit = 200
        
        while True:
            params = {
                "limit": limit,
                "status": "open"  # Only get active/open markets
            }
            
            if cursor:
                params["cursor"] = cursor
            
            try:
                response = self._make_request("/trade-api/v2/markets", params=params)
                
                markets = response.get("markets", [])
                if not markets:
                    break
                
                for market in markets:
                    yield self._normalize_kalshi_market(market)
                
                # Check for pagination - Kalshi uses 'cursor' or 'next_cursor'
                cursor = response.get("cursor") or response.get("next_cursor")
                if not cursor:
                    break
                    
            except requests.exceptions.RequestException as e:
                print(f"Error fetching Kalshi markets: {e}")
                break
    
    def _normalize_kalshi_market(self, market: Dict) -> Dict:
        """
        Normalize a Kalshi market to internal format.
        
        Args:
            market: Raw market data from Kalshi API
        
        Returns:
            Normalized market dictionary
        """
        return {
            "id": market.get("ticker", ""),
            "platform": "Kalshi",
            "title": market.get("title", ""),
            "status": market.get("status", ""),
            "yes_sub_title": market.get("yes_sub_title", "")
        }


class PolymarketAPI:
    """Client for Polymarket API."""

    BASE_URL = "https://gamma-api.polymarket.com"  # Correct base URL

    def __init__(self):
        """Initialize Polymarket API client."""
        pass

    def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> List[Dict]:
        """
        Make request to Polymarket API.

        Args:
            endpoint: API endpoint path
            params: Query parameters

        Returns:
            JSON response (list or dict depending on endpoint)
        """
        url = f"{self.BASE_URL}{endpoint}"
        headers = {
            "Accept": "application/json",
            "User-Agent": "MarketMatcher/1.0"
        }

        response = requests.get(url, headers=headers, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    def get_all_markets(self) -> Iterator[Dict]:
        """
        Retrieve all active markets from Polymarket.

        Yields:
            Normalized market dictionaries
        """
        try:
            # Polymarket's API returns all markets in a single call
            # The endpoint is /markets with optional filters
            params = {
                "closed": "false",  # Only active markets
                "limit": 100  # Adjust as needed
            }

            markets = self._make_request("/markets", params=params)

            # The API returns a list directly
            if isinstance(markets, list):
                for market in markets:
                    # Filter for active markets
                    if market.get("active", False) and not market.get("closed", True):
                        yield self._normalize_polymarket_market(market)
            else:
                print(f"Unexpected response format from Polymarket: {type(markets)}")

        except requests.exceptions.RequestException as e:
            print(f"Error fetching Polymarket markets: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response status: {e.response.status_code}")
                print(f"Response body: {e.response.text[:500]}")

    def _normalize_polymarket_market(self, market: Dict) -> Dict:
        """
        Normalize a Polymarket market to internal format.

        Args:
            market: Raw market data from Polymarket API

        Returns:
            Normalized market dictionary
        """
        # Extract ID - try multiple possible field names
        market_id = (market.get("condition_id") or
                    market.get("conditionId") or
                    market.get("id") or
                    market.get("market_id") or "")

        # Extract title/question
        title = (market.get("question") or
                market.get("title") or
                market.get("description", ""))

        # Extract status
        if market.get("closed", False):
            status = "closed"
        elif market.get("active", False):
            status = "active"
        else:
            status = "unknown"

        # Extract subtitle - Polymarket may have this in various fields
        yes_sub_title = (market.get("outcomePrices") or
                        market.get("outcome") or
                        market.get("description", ""))

        return {
            "id": str(market_id),
            "platform": "Polymarket",
            "title": title,
            "status": status,
            "yes_sub_title": str(yes_sub_title) if yes_sub_title else ""
        }


class MarketPreprocessor:
    """Preprocesses and normalizes market data for comparison."""
    
    # Common stopwords and non-informative tokens
    STOPWORDS = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
        'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
        'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have',
        'had', 'what', 'said', 'each', 'which', 'their', 'if', 'up', 'out',
        'many', 'then', 'them', 'these', 'so', 'some', 'her', 'would', 'make',
        'like', 'into', 'him', 'has', 'two', 'more', 'very', 'after', 'words',
        'long', 'than', 'first', 'been', 'call', 'who', 'oil', 'its', 'now',
        'find', 'down', 'day', 'did', 'get', 'come', 'made', 'may', 'part'
    }
    
    # Financial and political terms to preserve
    FINANCIAL_TERMS = {
        'federal reserve', 'fed', 'fomc', 'interest rate', 'inflation', 'cpi',
        'gdp', 'unemployment', 'jobs report', 'nfp', 'nonfarm payrolls',
        'treasury', 'bond', 'yield', 'stock', 'market', 'dow', 's&p', 'nasdaq',
        'bitcoin', 'crypto', 'currency', 'dollar', 'euro', 'yen', 'yuan'
    }
    
    POLITICAL_TERMS = {
        'election', 'president', 'senate', 'house', 'congress', 'democrat',
        'republican', 'gop', 'biden', 'trump', 'vote', 'polling', 'primary',
        'caucus', 'impeachment', 'supreme court', 'scotus', 'cabinet'
    }
    
    # Date patterns
    DATE_PATTERNS = [
        (r'\b(Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|September|Oct|October|Nov|November|Dec|December)\s+(\d{1,2}),?\s+(\d{4})\b', '%B %d %Y'),
        (r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b', '%m/%d/%Y'),
        (r'\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b', '%Y-%m-%d'),
        (r'\b(Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|September|Oct|October|Nov|November|Dec|December)\s+(\d{1,2})\b', '%B %d'),
        (r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2})\b', '%m/%d/%y'),
    ]
    
    # Entity patterns for extraction
    ORGANIZATION_PATTERNS = [
        r'\b(Federal Reserve|Fed|FOMC|ECB|European Central Bank|Bank of England|BOJ|Bank of Japan)\b',
        r'\b(SEC|FDA|EPA|DOJ|FBI|CIA|NSA|DHS)\b',
        r'\b(Apple|Google|Microsoft|Amazon|Meta|Facebook|Tesla|NVIDIA|AMD|Intel)\b',
        r'\b(Democratic Party|Republican Party|GOP|DNC|RNC)\b',
    ]
    
    PERSON_PATTERNS = [
        r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b',  # Full names
    ]
    
    LOCATION_PATTERNS = [
        r'\b(United States|USA|US|America|China|Japan|Germany|UK|United Kingdom|France|Italy|Spain|Canada|Mexico|Brazil|India|Russia)\b',
        r'\b(New York|Los Angeles|Chicago|Houston|Phoenix|Philadelphia|San Antonio|San Diego|Dallas|San Jose|Washington DC|DC)\b',
    ]
    
    EVENT_PATTERNS = [
        r'\b(election|primary|caucus|debate|convention|inauguration|impeachment|trial|hearing|meeting|conference)\b',
        r'\b(FOMC meeting|Fed meeting|rate decision|jobs report|CPI|inflation report|GDP|earnings|quarterly report)\b',
    ]
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text by converting to lowercase, removing punctuation,
        normalizing whitespace, and removing non-informative tokens.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned and normalized text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Replace punctuation with spaces (preserve some meaningful punctuation)
        text = re.sub(r'[^\w\s\-]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Split into tokens
        tokens = text.split()
        
        # Filter out stopwords but preserve meaningful terms
        cleaned_tokens = []
        for token in tokens:
            # Keep if it's a financial/political term or not a stopword
            if (len(token) > 2 and token not in self.STOPWORDS) or \
               any(term in token for term in self.FINANCIAL_TERMS) or \
               any(term in token for term in self.POLITICAL_TERMS):
                cleaned_tokens.append(token)
        
        return ' '.join(cleaned_tokens)
    
    def extract_date(self, text: str) -> Optional[str]:
        """
        Extract and standardize dates from text.
        
        Args:
            text: Text that may contain dates
            
        Returns:
            ISO format date string (YYYY-MM-DD) or None
        """
        if not text:
            return None
        
        current_year = datetime.now().year
        
        for pattern, date_format in self.DATE_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    date_str = match.group(0)
                    # Try to parse the date
                    if '%Y' in date_format:
                        dt = datetime.strptime(date_str, date_format)
                    else:
                        # For dates without year, assume current or next year
                        dt = datetime.strptime(date_str, date_format)
                        dt = dt.replace(year=current_year)
                        if dt < datetime.now():
                            dt = dt.replace(year=current_year + 1)
                    
                    return dt.strftime('%Y-%m-%d')
                except (ValueError, AttributeError):
                    continue
        
        return None
    
    def extract_entities(self, text: str) -> List[str]:
        """
        Extract entities (organizations, people, locations, events) from text.
        
        Args:
            text: Text to extract entities from
            
        Returns:
            List of normalized entity strings
        """
        if not text:
            return []
        
        entities = set()
        text_lower = text.lower()
        
        # Extract organizations
        for pattern in self.ORGANIZATION_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.add(match.group(0).lower())
        
        # Extract people (full names)
        matches = re.finditer(self.PERSON_PATTERNS[0], text)
        for match in matches:
            name = match.group(0).lower()
            # Filter out common false positives
            if name not in ['will be', 'will have', 'will not']:
                entities.add(name)
        
        # Extract locations
        for pattern in self.LOCATION_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.add(match.group(0).lower())
        
        # Extract events
        for pattern in self.EVENT_PATTERNS:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                entities.add(match.group(0).lower())
        
        # Extract financial/political terms
        for term in self.FINANCIAL_TERMS:
            if term in text_lower:
                entities.add(term)
        
        for term in self.POLITICAL_TERMS:
            if term in text_lower:
                entities.add(term)
        
        return sorted(list(entities))
    
    def normalize_status(self, status: str) -> str:
        """
        Normalize status field to standard values.
        
        Args:
            status: Raw status string
            
        Returns:
            Normalized status: 'active', 'closed', or 'unknown'
        """
        status_lower = status.lower() if status else ""
        
        if status_lower in ['active', 'open', 'tradable', 'live']:
            return 'active'
        elif status_lower in ['closed', 'resolved', 'settled', 'ended']:
            return 'closed'
        else:
            return 'unknown'
    
    def is_active(self, status: str) -> bool:
        """
        Check if market is active/tradable.
        
        Args:
            status: Market status
            
        Returns:
            True if market is active
        """
        normalized = self.normalize_status(status)
        return normalized == 'active'
    
    def preprocess_market(self, market: Dict, filter_inactive: bool = True) -> Optional[Dict]:
        """
        Preprocess and normalize a single market.
        
        Args:
            market: Raw market dictionary
            filter_inactive: If True, filter out inactive markets
            
        Returns:
            Preprocessed market dictionary or None if filtered out
        """
        # Filter inactive markets if requested
        if filter_inactive and not self.is_active(market.get('status', '')):
            return None
        
        # Clean text fields
        title_clean = self.clean_text(market.get('title', ''))
        yes_sub_title_clean = self.clean_text(market.get('yes_sub_title', ''))
        
        # Extract date from title and yes_sub_title
        date_from_title = self.extract_date(market.get('title', ''))
        date_from_subtitle = self.extract_date(market.get('yes_sub_title', ''))
        standardized_date = date_from_title or date_from_subtitle
        
        # Extract entities from both fields
        title_entities = self.extract_entities(market.get('title', ''))
        subtitle_entities = self.extract_entities(market.get('yes_sub_title', ''))
        all_entities = sorted(list(set(title_entities + subtitle_entities)))
        
        # Build preprocessed market
        preprocessed = {
            'id': market.get('id', ''),
            'platform': market.get('platform', ''),
            'title': market.get('title', ''),  # Keep original for reference
            'title_clean': title_clean,
            'yes_sub_title': market.get('yes_sub_title', ''),  # Keep original
            'yes_sub_title_clean': yes_sub_title_clean,
            'status': self.normalize_status(market.get('status', '')),
            'standardized_date': standardized_date,
            'entities': all_entities
        }
        
        return preprocessed
    
    def preprocess_markets(self, markets: List[Dict], filter_inactive: bool = True) -> List[Dict]:
        """
        Preprocess a list of markets.
        
        Args:
            markets: List of raw market dictionaries
            filter_inactive: If True, filter out inactive markets
            
        Returns:
            List of preprocessed market dictionaries
        """
        preprocessed = []
        for market in markets:
            processed = self.preprocess_market(market, filter_inactive)
            if processed:
                preprocessed.append(processed)
        
        return preprocessed


class MarketFeatureExtractor:
    """Extracts features for matching markets across platforms."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the feature extractor.
        
        Args:
            model_name: Name of the sentence transformer model to use
        """
        self.embedding_model = None
        self.use_fallback = False
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                print(f"Loading embedding model: {model_name}...")
                self.embedding_model = SentenceTransformer(model_name)
                print("Embedding model loaded successfully.")
            except Exception as e:
                print(f"Warning: Could not load sentence transformer model: {e}")
                print("Using fallback TF-IDF based embedding method.")
                self.use_fallback = True
        else:
            self.use_fallback = True
        
        # Cache for embeddings
        self.embedding_cache: Dict[str, np.ndarray] = {}
    
    def _get_text_embedding_fallback(self, text: str) -> np.ndarray:
        """
        Fallback embedding method using simple word frequency.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        # Simple bag-of-words style embedding
        words = text.lower().split()
        # Create a simple frequency-based vector (normalized)
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        # Normalize
        total = sum(word_counts.values())
        if total == 0:
            return np.zeros(100)  # Return zero vector
        
        # Create a simple hash-based embedding
        embedding = np.zeros(100)
        for word, count in word_counts.items():
            # Use hash to map words to dimensions
            idx = hash(word) % 100
            embedding[idx] += count / total
        
        return embedding / np.linalg.norm(embedding) if np.linalg.norm(embedding) > 0 else embedding
    
    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Generate text embedding for semantic similarity.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        if not text:
            text = ""
        
        # Check cache
        cache_key = text[:100]  # Use first 100 chars as key
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        # Generate embedding
        if self.use_fallback or self.embedding_model is None:
            embedding = self._get_text_embedding_fallback(text)
        else:
            embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        
        # Cache it
        self.embedding_cache[cache_key] = embedding
        return embedding
    
    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute semantic similarity between two texts using embeddings.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0 and 1
        """
        if not text1 or not text2:
            return 0.0
        
        # Combine title and subtitle for each market
        embedding1 = self.get_text_embedding(text1)
        embedding2 = self.get_text_embedding(text2)
        
        # Compute cosine similarity
        similarity = cosine_similarity(
            embedding1.reshape(1, -1),
            embedding2.reshape(1, -1)
        )[0][0]
        
        # Ensure score is between 0 and 1
        return max(0.0, min(1.0, float(similarity)))
    
    def compute_date_proximity(self, date1: Optional[str], date2: Optional[str], 
                              max_days: int = 30) -> float:
        """
        Compute date proximity score between two dates.
        
        Args:
            date1: First date in YYYY-MM-DD format or None
            date2: Second date in YYYY-MM-DD format or None
            max_days: Maximum days difference for full score (default: 30)
            
        Returns:
            Proximity score between 0 and 1
        """
        if not date1 or not date2:
            # If one or both dates are missing, return low score
            return 0.1 if (date1 or date2) else 0.0
        
        try:
            dt1 = datetime.strptime(date1, '%Y-%m-%d')
            dt2 = datetime.strptime(date2, '%Y-%m-%d')
            
            # Calculate days difference
            days_diff = abs((dt1 - dt2).days)
            
            # Convert to similarity score (exponential decay)
            # Same day = 1.0, max_days = 0.1, beyond max_days = 0.0
            if days_diff == 0:
                return 1.0
            elif days_diff <= max_days:
                # Exponential decay: score = exp(-days_diff / (max_days / 2))
                score = np.exp(-days_diff / (max_days / 3))
                return max(0.1, float(score))
            else:
                return 0.0
        except (ValueError, TypeError):
            return 0.0
    
    def compute_entity_overlap(self, entities1: List[str], entities2: List[str]) -> float:
        """
        Compute entity overlap score between two entity lists.
        
        Args:
            entities1: First list of entities
            entities2: Second list of entities
            
        Returns:
            Overlap score between 0 and 1
        """
        if not entities1 or not entities2:
            return 0.0
        
        # Convert to sets for comparison
        set1 = set(entities1)
        set2 = set(entities2)
        
        if not set1 or not set2:
            return 0.0
        
        # Compute Jaccard similarity (intersection over union)
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        if union == 0:
            return 0.0
        
        jaccard = intersection / union
        
        # Also compute partial matches (substring matches)
        partial_matches = 0
        for e1 in set1:
            for e2 in set2:
                if e1 in e2 or e2 in e1:
                    partial_matches += 1
                    break
        
        # Combine exact and partial matches
        exact_score = jaccard
        partial_score = partial_matches / max(len(set1), len(set2)) if set1 or set2 else 0
        
        # Weighted combination (70% exact, 30% partial)
        overlap_score = 0.7 * exact_score + 0.3 * partial_score
        
        return min(1.0, float(overlap_score))
    
    def compute_metadata_similarity(self, market1: Dict, market2: Dict) -> float:
        """
        Compute metadata-based similarity features.
        
        Args:
            market1: First market dictionary
            market2: Second market dictionary
            
        Returns:
            Metadata similarity score between 0 and 1
        """
        score = 0.0
        factors = 0
        
        # Status similarity (both should be active for good match)
        status1 = market1.get('status', '').lower()
        status2 = market2.get('status', '').lower()
        if status1 == status2:
            score += 1.0
        factors += 1
        
        # Platform difference (should be different platforms)
        platform1 = market1.get('platform', '')
        platform2 = market2.get('platform', '')
        if platform1 != platform2:
            score += 1.0  # Bonus for cross-platform matching
        factors += 1
        
        # Title length similarity (similar length might indicate similar complexity)
        title1_len = len(market1.get('title', ''))
        title2_len = len(market2.get('title', ''))
        if title1_len > 0 and title2_len > 0:
            len_ratio = min(title1_len, title2_len) / max(title1_len, title2_len)
            score += len_ratio
            factors += 1
        
        return score / factors if factors > 0 else 0.0
    
    def extract_features(self, polymarket_market: Dict, kalshi_market: Dict) -> Dict:
        """
        Extract all features for a Polymarket-Kalshi market pair.
        
        Args:
            polymarket_market: Preprocessed Polymarket market
            kalshi_market: Preprocessed Kalshi market
            
        Returns:
            Dictionary containing all feature scores
        """
        # Combine title and subtitle for semantic comparison
        poly_text = f"{polymarket_market.get('title_clean', '')} {polymarket_market.get('yes_sub_title_clean', '')}".strip()
        kalshi_text = f"{kalshi_market.get('title_clean', '')} {kalshi_market.get('yes_sub_title_clean', '')}".strip()
        
        # Compute semantic similarity
        semantic_score = self.compute_semantic_similarity(poly_text, kalshi_text)
        
        # Also compute title-only and subtitle-only similarities
        title_similarity = self.compute_semantic_similarity(
            polymarket_market.get('title_clean', ''),
            kalshi_market.get('title_clean', '')
        )
        subtitle_similarity = self.compute_semantic_similarity(
            polymarket_market.get('yes_sub_title_clean', ''),
            kalshi_market.get('yes_sub_title_clean', '')
        )
        
        # Compute date proximity
        date_proximity = self.compute_date_proximity(
            polymarket_market.get('standardized_date'),
            kalshi_market.get('standardized_date')
        )
        
        # Compute entity overlap
        entity_overlap = self.compute_entity_overlap(
            polymarket_market.get('entities', []),
            kalshi_market.get('entities', [])
        )
        
        # Compute metadata similarity
        metadata_score = self.compute_metadata_similarity(polymarket_market, kalshi_market)
        
        # Build feature set
        features = {
            'semantic_similarity': semantic_score,
            'title_similarity': title_similarity,
            'subtitle_similarity': subtitle_similarity,
            'date_proximity': date_proximity,
            'entity_overlap': entity_overlap,
            'metadata_similarity': metadata_score,
            'polymarket_id': polymarket_market.get('id', ''),
            'kalshi_id': kalshi_market.get('id', ''),
            'polymarket_title': polymarket_market.get('title', ''),
            'kalshi_title': kalshi_market.get('title', '')
        }
        
        return features
    
    def extract_features_for_all_pairs(self, polymarket_markets: List[Dict], 
                                      kalshi_markets: List[Dict]) -> List[Dict]:
        """
        Extract features for all possible Polymarket-Kalshi pairs.
        
        Args:
            polymarket_markets: List of preprocessed Polymarket markets
            kalshi_markets: List of preprocessed Kalshi markets
            
        Returns:
            List of feature dictionaries for each pair
        """
        features_list = []
        total_pairs = len(polymarket_markets) * len(kalshi_markets)
        
        print(f"\nExtracting features for {total_pairs} market pairs...")
        
        pair_count = 0
        for poly_market in polymarket_markets:
            for kalshi_market in kalshi_markets:
                features = self.extract_features(poly_market, kalshi_market)
                features_list.append(features)
                pair_count += 1
                
                if pair_count % 100 == 0:
                    print(f"  Processed {pair_count}/{total_pairs} pairs...")
        
        print(f"Feature extraction complete: {len(features_list)} pairs processed.")
        
        return features_list


class MarketMatcher:
    """Matches Polymarket and Kalshi markets using feature-based confidence scores."""
    
    def __init__(self, 
                 semantic_weight: float = 0.40,
                 entity_weight: float = 0.25,
                 date_weight: float = 0.20,
                 metadata_weight: float = 0.15,
                 min_confidence_threshold: float = 0.50,
                 high_confidence_threshold: float = 0.75):
        """
        Initialize the market matcher with configurable weights and thresholds.
        
        Args:
            semantic_weight: Weight for semantic similarity features (default: 0.40)
            entity_weight: Weight for entity overlap (default: 0.25)
            date_weight: Weight for date proximity (default: 0.20)
            metadata_weight: Weight for metadata similarity (default: 0.15)
            min_confidence_threshold: Minimum confidence to consider a match (default: 0.50)
            high_confidence_threshold: Threshold for high-confidence matches (default: 0.75)
        """
        # Normalize weights to sum to 1.0
        total_weight = semantic_weight + entity_weight + date_weight + metadata_weight
        self.semantic_weight = semantic_weight / total_weight
        self.entity_weight = entity_weight / total_weight
        self.date_weight = date_weight / total_weight
        self.metadata_weight = metadata_weight / total_weight
        
        self.min_confidence_threshold = min_confidence_threshold
        self.high_confidence_threshold = high_confidence_threshold
        
        self.matches: List[Dict] = []
    
    def compute_confidence_score(self, features: Dict) -> Tuple[float, Dict]:
        """
        Compute confidence score from features using weighted contributions.
        
        Args:
            features: Feature dictionary for a market pair
            
        Returns:
            Tuple of (confidence_score, feature_contributions)
        """
        # Extract feature values
        semantic_sim = features.get('semantic_similarity', 0.0)
        title_sim = features.get('title_similarity', 0.0)
        subtitle_sim = features.get('subtitle_similarity', 0.0)
        entity_overlap = features.get('entity_overlap', 0.0)
        date_proximity = features.get('date_proximity', 0.0)
        metadata_sim = features.get('metadata_similarity', 0.0)
        
        # Combine semantic features (weighted average of combined, title, subtitle)
        # Title similarity is more important than subtitle
        semantic_component = (
            0.5 * semantic_sim +  # Combined similarity
            0.3 * title_sim +    # Title similarity
            0.2 * subtitle_sim   # Subtitle similarity
        )
        
        # Compute weighted contributions
        semantic_contribution = self.semantic_weight * semantic_component
        entity_contribution = self.entity_weight * entity_overlap
        date_contribution = self.date_weight * date_proximity
        metadata_contribution = self.metadata_weight * metadata_sim
        
        # Total confidence score
        confidence_score = (
            semantic_contribution +
            entity_contribution +
            date_contribution +
            metadata_contribution
        )
        
        # Track individual contributions for explainability
        contributions = {
            'semantic': semantic_contribution,
            'entity': entity_contribution,
            'date': date_contribution,
            'metadata': metadata_contribution,
            'semantic_component': semantic_component,
            'entity_overlap': entity_overlap,
            'date_proximity': date_proximity,
            'metadata_similarity': metadata_sim
        }
        
        return confidence_score, contributions
    
    def find_matches(self, features_list: List[Dict], 
                    allow_multiple_matches: bool = True) -> List[Dict]:
        """
        Find matches between Polymarket and Kalshi markets.
        
        Args:
            features_list: List of feature dictionaries for all pairs
            allow_multiple_matches: If True, allow multiple Kalshi matches per Polymarket
            
        Returns:
            List of match dictionaries with confidence scores and explanations
        """
        print(f"\nMatching markets from {len(features_list)} feature pairs...")
        
        # Group features by Polymarket ID
        polymarket_groups: Dict[str, List[Dict]] = {}
        for features in features_list:
            poly_id = features.get('polymarket_id', '')
            if poly_id not in polymarket_groups:
                polymarket_groups[poly_id] = []
            polymarket_groups[poly_id].append(features)
        
        print(f"Processing {len(polymarket_groups)} Polymarket markets...")
        
        matches = []
        processed_count = 0
        
        for poly_id, pair_features in polymarket_groups.items():
            # Compute confidence scores for all pairs with this Polymarket market
            scored_pairs = []
            for features in pair_features:
                confidence, contributions = self.compute_confidence_score(features)
                
                scored_pairs.append({
                    'features': features,
                    'confidence': confidence,
                    'contributions': contributions
                })
            
            # Sort by confidence (descending)
            scored_pairs.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Select matches based on thresholds
            if allow_multiple_matches:
                # Allow multiple matches if they exceed high confidence threshold
                selected_pairs = [
                    pair for pair in scored_pairs 
                    if pair['confidence'] >= self.high_confidence_threshold
                ]
                # If no high-confidence matches, take the best one if above minimum threshold
                if not selected_pairs and scored_pairs:
                    best_pair = scored_pairs[0]
                    if best_pair['confidence'] >= self.min_confidence_threshold:
                        selected_pairs = [best_pair]
            else:
                # Single best match only if above threshold
                if scored_pairs and scored_pairs[0]['confidence'] >= self.min_confidence_threshold:
                    selected_pairs = [scored_pairs[0]]
                else:
                    selected_pairs = []
            
            # Create match records
            for pair in selected_pairs:
                match = {
                    'polymarket_id': pair['features'].get('polymarket_id', ''),
                    'kalshi_id': pair['features'].get('kalshi_id', ''),
                    'polymarket_title': pair['features'].get('polymarket_title', ''),
                    'kalshi_title': pair['features'].get('kalshi_title', ''),
                    'confidence_score': pair['confidence'],
                    'feature_contributions': pair['contributions'],
                    'raw_features': {
                        'semantic_similarity': pair['features'].get('semantic_similarity', 0.0),
                        'title_similarity': pair['features'].get('title_similarity', 0.0),
                        'subtitle_similarity': pair['features'].get('subtitle_similarity', 0.0),
                        'entity_overlap': pair['features'].get('entity_overlap', 0.0),
                        'date_proximity': pair['features'].get('date_proximity', 0.0),
                        'metadata_similarity': pair['features'].get('metadata_similarity', 0.0)
                    },
                    'match_explanation': self._generate_explanation(pair['confidence'], pair['contributions'])
                }
                matches.append(match)
            
            processed_count += 1
            if processed_count % 10 == 0:
                print(f"  Processed {processed_count}/{len(polymarket_groups)} Polymarket markets...")
        
        # Sort all matches by confidence (descending)
        matches.sort(key=lambda x: x['confidence_score'], reverse=True)
        
        self.matches = matches
        
        print(f"\nMatching complete:")
        print(f"  Total matches found: {len(matches)}")
        print(f"  High-confidence matches (≥{self.high_confidence_threshold}): {sum(1 for m in matches if m['confidence_score'] >= self.high_confidence_threshold)}")
        print(f"  Medium-confidence matches (≥{self.min_confidence_threshold}): {sum(1 for m in matches if self.min_confidence_threshold <= m['confidence_score'] < self.high_confidence_threshold)}")
        
        return matches
    
    def _generate_explanation(self, confidence: float, contributions: Dict) -> str:
        """
        Generate human-readable explanation for a match.
        
        Args:
            confidence: Overall confidence score
            contributions: Feature contribution dictionary
            
        Returns:
            Explanation string
        """
        parts = []
        
        # Identify top contributing features
        contrib_items = [
            ('semantic', contributions['semantic']),
            ('entity', contributions['entity']),
            ('date', contributions['date']),
            ('metadata', contributions['metadata'])
        ]
        contrib_items.sort(key=lambda x: x[1], reverse=True)
        
        # Build explanation
        parts.append(f"Confidence: {confidence:.3f}")
        parts.append("Top contributions:")
        
        for feature_name, contrib_value in contrib_items[:2]:  # Top 2 features
            if contrib_value > 0.05:  # Only mention if meaningful
                percentage = (contrib_value / confidence * 100) if confidence > 0 else 0
                parts.append(f"  - {feature_name}: {contrib_value:.3f} ({percentage:.1f}%)")
        
        # Add specific details
        if contributions['entity_overlap'] > 0.3:
            parts.append(f"  - Strong entity overlap: {contributions['entity_overlap']:.3f}")
        
        if contributions['date_proximity'] > 0.5:
            parts.append(f"  - Close date alignment: {contributions['date_proximity']:.3f}")
        
        if contributions['semantic_component'] > 0.5:
            parts.append(f"  - High semantic similarity: {contributions['semantic_component']:.3f}")
        
        return " | ".join(parts)
    
    def get_matches(self) -> List[Dict]:
        """
        Get the computed matches.
        
        Returns:
            List of match dictionaries
        """
        return self.matches
    
    def get_matches_by_polymarket(self, polymarket_id: str) -> List[Dict]:
        """
        Get all matches for a specific Polymarket market.
        
        Args:
            polymarket_id: Polymarket market ID
            
        Returns:
            List of matches for that Polymarket market
        """
        return [m for m in self.matches if m['polymarket_id'] == polymarket_id]
    
    def get_matches_by_kalshi(self, kalshi_id: str) -> List[Dict]:
        """
        Get all matches for a specific Kalshi market.
        
        Args:
            kalshi_id: Kalshi market ID
            
        Returns:
            List of matches for that Kalshi market
        """
        return [m for m in self.matches if m['kalshi_id'] == kalshi_id]


class MatchFormatter:
    """Formats matches into clean, structured output for inspection and validation."""
    
    def __init__(self, high_confidence_threshold: float = 0.75):
        """
        Initialize the match formatter.
        
        Args:
            high_confidence_threshold: Threshold for including multiple matches per market
        """
        self.high_confidence_threshold = high_confidence_threshold
    
    def format_matches(self, matches: List[Dict], 
                      include_best_only: bool = False) -> List[Dict]:
        """
        Format matches into clean, structured output.
        
        Args:
            matches: List of match dictionaries from matcher
            include_best_only: If True, only include best match per Polymarket market
            
        Returns:
            List of formatted match dictionaries
        """
        if not matches:
            return []
        
        # Group matches by Polymarket ID
        polymarket_groups: Dict[str, List[Dict]] = {}
        for match in matches:
            poly_id = match.get('polymarket_id', '')
            if poly_id not in polymarket_groups:
                polymarket_groups[poly_id] = []
            polymarket_groups[poly_id].append(match)
        
        formatted_matches = []
        
        for poly_id, market_matches in polymarket_groups.items():
            # Sort by confidence (descending)
            market_matches.sort(key=lambda x: x.get('confidence_score', 0) if 'confidence_score' in x else x.get('confidence', 0), reverse=True)
            
            # Determine which matches to include
            if include_best_only:
                # Only best match
                selected_matches = [market_matches[0]] if market_matches else []
            else:
                # Include best match, plus any that exceed high confidence threshold
                selected_matches = [market_matches[0]]  # Always include best
                
                # Add additional high-confidence matches
                for match in market_matches[1:]:
                    conf = match.get('confidence_score', 0) if 'confidence_score' in match else match.get('confidence', 0)
                    if conf >= self.high_confidence_threshold:
                        selected_matches.append(match)
            
            # Format each selected match
            for match in selected_matches:
                formatted = self._format_single_match(match)
                formatted_matches.append(formatted)
        
        # Sort all formatted matches by confidence (descending)
        formatted_matches.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        return formatted_matches
    
    def _format_single_match(self, match: Dict) -> Dict:
        """
        Format a single match into clean structure.
        
        Args:
            match: Raw match dictionary
            
        Returns:
            Formatted match dictionary
        """
        confidence = match.get('confidence_score', 0.0)
        contributions = match.get('feature_contributions', {})
        raw_features = match.get('raw_features', {})
        
        # Extract meaningful feature contributions (only those > 0.05)
        meaningful_features = []
        
        # Semantic features
        semantic_contrib = contributions.get('semantic', 0.0)
        if semantic_contrib > 0.05:
            semantic_component = contributions.get('semantic_component', 0.0)
            meaningful_features.append({
                'feature': 'semantic_similarity',
                'contribution': round(semantic_contrib, 4),
                'raw_value': round(semantic_component, 4),
                'description': f'Semantic similarity between market texts'
            })
        
        # Entity overlap
        entity_contrib = contributions.get('entity', 0.0)
        if entity_contrib > 0.05:
            entity_overlap = contributions.get('entity_overlap', 0.0)
            meaningful_features.append({
                'feature': 'entity_overlap',
                'contribution': round(entity_contrib, 4),
                'raw_value': round(entity_overlap, 4),
                'description': f'Overlap in extracted entities (organizations, people, locations, events)'
            })
        
        # Date proximity
        date_contrib = contributions.get('date', 0.0)
        if date_contrib > 0.05:
            date_proximity = contributions.get('date_proximity', 0.0)
            meaningful_features.append({
                'feature': 'date_proximity',
                'contribution': round(date_contrib, 4),
                'raw_value': round(date_proximity, 4),
                'description': f'Proximity of event dates'
            })
        
        # Metadata similarity
        metadata_contrib = contributions.get('metadata', 0.0)
        if metadata_contrib > 0.05:
            metadata_sim = contributions.get('metadata_similarity', 0.0)
            meaningful_features.append({
                'feature': 'metadata_similarity',
                'contribution': round(metadata_contrib, 4),
                'raw_value': round(metadata_sim, 4),
                'description': f'Similarity in market metadata (status, platform, structure)'
            })
        
        # Build formatted match with titles and numeric feature values
        # Convert matching_features to array of strings as required
        feature_names = []
        feature_values = {}  # Store numeric values for each feature
        
        for feat in meaningful_features:
            feature_name = feat['feature']
            raw_value = feat['raw_value']
            
            # Map to assignment format names
            if feature_name == 'semantic_similarity':
                feature_names.append('semantic_similarity')
                feature_values['semantic_similarity'] = raw_value
            elif feature_name == 'entity_overlap':
                feature_names.append('entity_match')
                feature_values['entity_match'] = raw_value
            elif feature_name == 'date_proximity':
                feature_names.append('date_match')
                feature_values['date_match'] = raw_value
            elif feature_name == 'metadata_similarity':
                feature_names.append('metadata_match')
                feature_values['metadata_match'] = raw_value
        
        # Get all raw feature values (even if not in meaningful_features)
        raw_features = match.get('raw_features', {})
        
        # Include all feature values, using 0.0 if not present
        all_feature_values = {
            'semantic_similarity': round(raw_features.get('semantic_similarity', 0.0), 4),
            'entity_match': round(raw_features.get('entity_overlap', 0.0), 4),
            'date_match': round(raw_features.get('date_proximity', 0.0), 4),
            'metadata_match': round(raw_features.get('metadata_similarity', 0.0), 4)
        }
        
        # Build formatted match with titles and feature values
        formatted = {
            'polymarket_condition_id': match.get('polymarket_id', ''),
            'kalshi_market_id': match.get('kalshi_id', ''),
            'polymarket_title': match.get('polymarket_title', ''),
            'kalshi_title': match.get('kalshi_title', ''),
            'confidence': round(confidence, 4),
            'matching_features': feature_names,
            'feature_values': all_feature_values
        }
        
        return formatted
    
    def format_to_json(self, matches: List[Dict], 
                     include_best_only: bool = False,
                     include_summary: bool = True) -> Dict:
        """
        Format matches into a complete JSON structure with summary.
        
        Args:
            matches: List of match dictionaries
            include_best_only: If True, only include best match per Polymarket market
            include_summary: If True, include summary statistics
            
        Returns:
            Dictionary with matches and optional summary
        """
        formatted_matches = self.format_matches(matches, include_best_only=include_best_only)
        
        output = {
            'matches': formatted_matches,
            'total_matches': len(formatted_matches)
        }
        
        if include_summary:
            # Calculate summary statistics
            if formatted_matches:
                confidences = [m['confidence'] for m in formatted_matches]
                output['summary'] = {
                    'total_matches': len(formatted_matches),
                    'high_confidence_count': sum(1 for c in confidences if c >= self.high_confidence_threshold),
                    'medium_confidence_count': sum(1 for c in confidences if 0.50 <= c < self.high_confidence_threshold),
                    'low_confidence_count': sum(1 for c in confidences if c < 0.50),
                    'average_confidence': round(sum(confidences) / len(confidences), 4),
                    'max_confidence': round(max(confidences), 4),
                    'min_confidence': round(min(confidences), 4),
                    'high_confidence_threshold': self.high_confidence_threshold
                }
                
                # Count unique Polymarket and Kalshi markets
                unique_polymarket = len(set(m['polymarket_condition_id'] for m in formatted_matches))
                unique_kalshi = len(set(m['kalshi_market_id'] for m in formatted_matches))
                output['summary']['unique_polymarket_markets'] = unique_polymarket
                output['summary']['unique_kalshi_markets'] = unique_kalshi
            else:
                output['summary'] = {
                    'total_matches': 0,
                    'message': 'No matches found'
                }
        
        return output


class MarketDataFetcher:
    """Main class to fetch and normalize markets from both platforms."""
    
    def __init__(self, kalshi_api_key_id: str, kalshi_private_key: str):
        """
        Initialize the market data fetcher.
        
        Args:
            kalshi_api_key_id: Kalshi API key ID
            kalshi_private_key: Kalshi RSA private key in PEM format
        """
        self.kalshi_client = KalshiAPI(kalshi_api_key_id, kalshi_private_key)
        self.polymarket_client = PolymarketAPI()
        self.preprocessor = MarketPreprocessor()
        self.feature_extractor = MarketFeatureExtractor()
        self.matcher = MarketMatcher()
        self.formatter = MatchFormatter()
        self.markets: List[Dict] = []
        self.preprocessed_markets: List[Dict] = []
        self.market_features: List[Dict] = []
        self.matches: List[Dict] = []
        self.formatted_matches: List[Dict] = []
    
    def fetch_all_markets(self, kalshi_limit: int = 1000, polymarket_limit: int = 1000) -> List[Dict]:
        """
        Fetch markets from both platforms and normalize them.
        Fetches specified number from each platform.
        
        Args:
            kalshi_limit: Number of markets to fetch from Kalshi (default: 1000)
            polymarket_limit: Number of markets to fetch from Polymarket (default: 1000)
        
        Returns:
            List of normalized market dictionaries
        """
        print(f"Fetching {kalshi_limit} markets from Kalshi and {polymarket_limit} from Polymarket...")
        
        print("\nFetching markets from Kalshi...")
        kalshi_count = 0
        for market in self.kalshi_client.get_all_markets():
            if kalshi_count >= kalshi_limit:
                break
            self.markets.append(market)
            kalshi_count += 1
            if kalshi_count % 10 == 0:
                print(f"  Fetched {kalshi_count}/{kalshi_limit} Kalshi markets...")
        
        print(f"Total Kalshi markets: {kalshi_count}")
        
        print("\nFetching markets from Polymarket...")
        polymarket_count = 0
        for market in self.polymarket_client.get_all_markets():
            if polymarket_count >= polymarket_limit:
                break
            self.markets.append(market)
            polymarket_count += 1
            if polymarket_count % 10 == 0:
                print(f"  Fetched {polymarket_count}/{polymarket_limit} Polymarket markets...")
        
        print(f"Total Polymarket markets: {polymarket_count}")
        print(f"\nTotal markets fetched: {len(self.markets)}")
        
        return self.markets
    
    def get_markets(self) -> List[Dict]:
        """
        Get the fetched markets.
        
        Returns:
            List of normalized market dictionaries
        """
        return self.markets
    
    def preprocess_all_markets(self, filter_inactive: bool = True) -> List[Dict]:
        """
        Preprocess and normalize all fetched markets.
        
        Args:
            filter_inactive: If True, filter out inactive/non-tradable markets
            
        Returns:
            List of preprocessed market dictionaries
        """
        print("\nPreprocessing and normalizing markets...")
        self.preprocessed_markets = self.preprocessor.preprocess_markets(
            self.markets, 
            filter_inactive=filter_inactive
        )
        
        print(f"Preprocessed {len(self.preprocessed_markets)} markets")
        if filter_inactive:
            filtered_count = len(self.markets) - len(self.preprocessed_markets)
            if filtered_count > 0:
                print(f"Filtered out {filtered_count} inactive markets")
        
        return self.preprocessed_markets
    
    def get_preprocessed_markets(self) -> List[Dict]:
        """
        Get the preprocessed markets.
        
        Returns:
            List of preprocessed market dictionaries
        """
        return self.preprocessed_markets
    
    def extract_all_features(self) -> List[Dict]:
        """
        Extract features for all Polymarket-Kalshi market pairs.
        
        Returns:
            List of feature dictionaries for each pair
        """
        if not self.preprocessed_markets:
            print("Warning: No preprocessed markets found. Run preprocess_all_markets() first.")
            return []
        
        # Separate markets by platform
        polymarket_markets = [m for m in self.preprocessed_markets if m.get('platform') == 'Polymarket']
        kalshi_markets = [m for m in self.preprocessed_markets if m.get('platform') == 'Kalshi']
        
        if not polymarket_markets or not kalshi_markets:
            print(f"Warning: Need markets from both platforms. Found {len(polymarket_markets)} Polymarket and {len(kalshi_markets)} Kalshi markets.")
            return []
        
        # Extract features for all pairs
        self.market_features = self.feature_extractor.extract_features_for_all_pairs(
            polymarket_markets,
            kalshi_markets
        )
        
        return self.market_features
    
    def get_market_features(self) -> List[Dict]:
        """
        Get the extracted market features.
        
        Returns:
            List of feature dictionaries
        """
        return self.market_features
    
    def find_matches(self, allow_multiple_matches: bool = True) -> List[Dict]:
        """
        Find matches between Polymarket and Kalshi markets.
        
        Args:
            allow_multiple_matches: If True, allow multiple Kalshi matches per Polymarket
            
        Returns:
            List of match dictionaries
        """
        if not self.market_features:
            print("Warning: No features found. Run extract_all_features() first.")
            return []
        
        # Use matcher to find matches
        self.matches = self.matcher.find_matches(
            self.market_features,
            allow_multiple_matches=allow_multiple_matches
        )
        
        return self.matches
    
    def get_matches(self) -> List[Dict]:
        """
        Get the computed matches.
        
        Returns:
            List of match dictionaries
        """
        return self.matches
    
    def format_matches(self, include_best_only: bool = False) -> List[Dict]:
        """
        Format matches into clean, structured output.
        
        Args:
            include_best_only: If True, only include best match per Polymarket market
            
        Returns:
            List of formatted match dictionaries
        """
        if not self.matches:
            print("Warning: No matches found. Run find_matches() first.")
            return []
        
        self.formatted_matches = self.formatter.format_matches(
            self.matches,
            include_best_only=include_best_only
        )
        
        return self.formatted_matches
    
    def get_formatted_matches(self) -> List[Dict]:
        """
        Get the formatted matches.
        
        Returns:
            List of formatted match dictionaries
        """
        return self.formatted_matches
    
    def export_matches_json(self, output_file: str = "matches.json",
                           include_best_only: bool = False) -> List[Dict]:
        """
        Export formatted matches to JSON file in exact format specified.
        
        Args:
            output_file: Path to output JSON file
            include_best_only: If True, only include best match per Polymarket market
            
        Returns:
            List of formatted match dictionaries
        """
        formatted_matches = self.formatter.format_matches(
            self.matches,
            include_best_only=include_best_only
        )
        
        # Output just the array of matches in exact format
        with open(output_file, "w") as f:
            json.dump(formatted_matches, f, indent=2)
        
        return formatted_matches


if __name__ == "__main__":
    # Kalshi credentials
    KALSHI_API_KEY_ID = "e1ba5c55-7875-4f89-b23a-d98edae02779"
    KALSHI_PRIVATE_KEY = """-----BEGIN RSA PRIVATE KEY-----
MIIEpAIBAAKCAQEA1TrXzmeWMY2wvXj1SmTDuM5hNmpaS9eJ1fHRGg3vXka+GV78
rxZx41mWljjjkynYw1GzsTDZaSLiQsvq/kFLgBrAJHJZ6m9y0EAdczpooEgfFFqy
8ygekcr4yCGXBwyigVE9wIfXI3J1qMkBx8L0yAPB7t7z3bIrsQ4tbhmKG9saISyc
93e06EWO+VHpVvpAf9OXkfD7GIHjdxWeXBWhR8UoG8RDcNyiC8j3T51oyq+/nM6f
/z+5UOtzd9APUH/uRFFFezxfrRxEASe2MPue1QbsyIO68xsZptmEl8o6NCLmvkoE
cJVLpG7a0c0hok5o3sljKH3N+Fo2ph2GpKk9XwIDAQABAoIBABUNzVc1BTB5ZBUh
R18EGgs6XYDo+Wd5rcNxMAtZiuQNKiIJLfv/xFkFdIf6sAXM4PlQLOT3BNCLwDmG
NvrJ6bGJcqVmoRgzzutfGUlSYBhLZr40wmyd7n7Iws3H+0iX58fLBMTo5MY8O//h
cQqPZmoFbPWwD/Y47HV8B+JSJT/gsUzFp7SftCKsSmGzvoGmn0TB31VkOXJqmFma
Kt8j5A/AXfnEp0BLDq25DO6WLXlRYRnO6nCLADsqQgBtKbFy1ezvlkZWcmMqkdrC
WnlWTg+7vs2BKYCfXgF5JtEiUFEhhXCT3QW2ixlMIX5hLx6ZKtM27nlxbLddS/Kq
HuGx8AkCgYEA53kZZ+RLcxcEM6sUc1ap/XZoIweJtjRb+auVNzb853zSxxDEK5wb
JA+OiSyYzBZhVYpAnQ6YDItjNRUgCrELYodL4ESBIi5FVjT007ahdCAoiUGJI2ng
Jq/wQ/I0PkPeKOwumxneRRwfVdQ543d9M+vfVwDZ0Qs2KS4+34q1g9sCgYEA69Lh
xs6Y5sW55bDSSBg+L4SlpWNfwkZMLZhJ/NT+paF4Q8MsC3NYGjiHtO0NZG3GTrpz
kyloYtNHtoFriHS1VQjMxmsfEFT8UDZzoxLee6WlM6X/BcMIwr7tCfZJDzoOcOj2
HwUoN6JVL1wttZJCGPbNBZzI+Kl9pWyNc6PAJc0CgYEAjLSiavLtolJVbYsLbWk7
ACYf+1szrRx65HQWym+UoKrR/cwFU3UbUnpabKw9XaIlHLhjupUKfGWmsrfauGUS
xJv11agOz1ZNM7AROzkDP/HkcjryQCK17Q56APOUKl1bCIk5c3LwGBaWPbg6UDls
VEmHg/2yak5kZ/gCpCRPXo0CgYBAscKkoqrJrHa6L48Qni35JT+4JpHvnw9o9r1d
ciVF1Q1EMbfUkFkcIGQCW4HwCjl8AaSRO6vaaLHkvI5+id3xLQ/YYyzLczUg4D9K
/nMwopm2mJRkxUOTAYPP1tPmLHwnt5FFo0mMMamC65vSkwQ1CwflwURVC1Jf3m7T
yZl+BQKBgQDCVQ0K4CppBCRFpujoliSG7x4pd91QKloRMhC/AwdoWmVxi6zpd+WQ
+15PhK6YLrudeIJNzWzbuG0g++y0tyQVpJhumFYyHHr9ZY4egLhESNt2F7Zngfs6
In6pH4cspKQ/EVb/idWsHn/9wE0e5C1U45uQ61ahTxnlAiQMhPcUEg==
-----END RSA PRIVATE KEY-----"""
    
    # Initialize fetcher
    fetcher = MarketDataFetcher(KALSHI_API_KEY_ID, KALSHI_PRIVATE_KEY)
    
    # Fetch all markets
    markets = fetcher.fetch_all_markets()
    
    # Print summary
    print("\n" + "="*60)
    print("MARKET FETCHING SUMMARY")
    print("="*60)
    
    kalshi_markets = [m for m in markets if m["platform"] == "Kalshi"]
    polymarket_markets = [m for m in markets if m["platform"] == "Polymarket"]
    
    print(f"Kalshi markets: {len(kalshi_markets)}")
    print(f"Polymarket markets: {len(polymarket_markets)}")
    print(f"Total markets: {len(markets)}")
    
    # Preprocess and normalize markets
    preprocessed_markets = fetcher.preprocess_all_markets(filter_inactive=True)
    
    print("\n" + "="*60)
    print("PREPROCESSING SUMMARY")
    print("="*60)
    
    preprocessed_kalshi = [m for m in preprocessed_markets if m["platform"] == "Kalshi"]
    preprocessed_polymarket = [m for m in preprocessed_markets if m["platform"] == "Polymarket"]
    
    print(f"Preprocessed Kalshi markets: {len(preprocessed_kalshi)}")
    print(f"Preprocessed Polymarket markets: {len(preprocessed_polymarket)}")
    print(f"Total preprocessed markets: {len(preprocessed_markets)}")
    
    # Extract features for all market pairs
    print("\n" + "="*60)
    print("FEATURE EXTRACTION")
    print("="*60)
    
    market_features = fetcher.extract_all_features()
    
    if market_features:
        print(f"\nExtracted features for {len(market_features)} market pairs")
    else:
        print("No features extracted. Make sure you have markets from both platforms.")
    
    # Find matches between markets
    print("\n" + "="*60)
    print("MARKET MATCHING")
    print("="*60)
    
    matches = fetcher.find_matches(allow_multiple_matches=True)
    
    # Always output matches JSON file, even if empty
    print("\n" + "="*60)
    print("OUTPUTTING MATCHES")
    print("="*60)
    
    formatted_matches = fetcher.export_matches_json(
        output_file="matches.json",
        include_best_only=False  # Include multiple matches if high confidence
    )
    
    print(f"\nMatches saved to matches.json")
    print(f"Total matches: {len(formatted_matches)}")
    
    if formatted_matches:
        # Calculate summary statistics
        confidences = [m['confidence'] for m in formatted_matches]
        high_conf = sum(1 for c in confidences if c >= 0.75)
        med_conf = sum(1 for c in confidences if 0.50 <= c < 0.75)
        low_conf = sum(1 for c in confidences if c < 0.50)
        
        print(f"\nMatch Summary:")
        print(f"  High confidence (≥0.75): {high_conf}")
        print(f"  Medium confidence (0.50-0.75): {med_conf}")
        print(f"  Low confidence (<0.50): {low_conf}")
        print(f"  Average confidence: {sum(confidences) / len(confidences):.4f}")
    else:
        print("\nNo matches found. Output file contains empty array.")

