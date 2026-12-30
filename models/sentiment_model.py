import nltk
import logging

# Configure logger
logger = logging.getLogger(__name__)

# Ensure NLTK VADER Lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    logger.info("NLTK VADER Lexicon not found. Downloading...")
    nltk.download('vader_lexicon', quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Try importing transformers for advanced FinBERT sentiment
TRANSFORMERS_AVAILABLE = False
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
    logger.info("Transformers library is available. FinBERT model support active.")
except ImportError:
    logger.info("Transformers library is not available. Defaulting strictly to VADER sentiment.")

class SentimentAnalyzer:
    """
    Analyzes news headlines and summaries for sentiment.
    Uses NLTK VADER by default and supports FinBERT if transformers are available.
    """
    def __init__(self, use_transformers=False):
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        self.vader_sia = SentimentIntensityAnalyzer()
        self.finbert_pipeline = None
        
        if self.use_transformers:
            try:
                logger.info("Initializing FinBERT pipeline (this may download weights on first startup)...")
                # finbert-tone is a lightweight FinBERT model specialized for tone analysis
                self.finbert_pipeline = pipeline(
                    "sentiment-analysis", 
                    model="yiyanghkust/finbert-tone",
                    tokenizer="yiyanghkust/finbert-tone"
                )
                logger.info("FinBERT pipeline successfully loaded.")
            except Exception as e:
                logger.error(f"Failed to load FinBERT pipeline: {e}. Falling back to VADER.")
                self.use_transformers = False

    def analyze(self, text: str) -> dict:
        """
        Analyzes the input text and returns sentiment scores and label.
        
        Parameters:
        text (str): Title or body of the news article.
        
        Returns:
        dict: {
            'compound': float (-1.0 to 1.0),
            'label': str ('Positive', 'Neutral', 'Negative'),
            'method': str ('VADER' or 'FinBERT')
        }
        """
        if not text or not isinstance(text, str) or len(text.strip()) == 0:
            return {'compound': 0.0, 'label': 'Neutral', 'method': 'None'}

        if self.use_transformers and self.finbert_pipeline:
            try:
                # FinBERT inference
                # Model returns format: [{'label': 'Positive', 'score': 0.999}]
                # Tone labels: Neutral, Positive, Negative
                result = self.finbert_pipeline(text[:512])[0]  # Truncate text to fit model length
                label = result['label'].capitalize()
                raw_score = result['score']
                
                # Convert probability score to pseudo-compound score
                if label == 'Positive':
                    compound = raw_score
                elif label == 'Negative':
                    compound = -raw_score
                else:
                    compound = 0.0
                    
                return {
                    'compound': float(compound),
                    'label': label,
                    'method': 'FinBERT'
                }
            except Exception as e:
                logger.warning(f"FinBERT prediction failed: {e}. Falling back to VADER.")

        # VADER Analysis
        scores = self.vader_sia.polarity_scores(text)
        compound = scores['compound']
        
        # Classify based on compound score
        if compound >= 0.05:
            label = 'Positive'
        elif compound <= -0.05:
            label = 'Negative'
        else:
            label = 'Neutral'
            
        return {
            'compound': float(compound),
            'label': label,
            'method': 'VADER'
        }
