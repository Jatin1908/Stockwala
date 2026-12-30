import re
import html
import logging
import datetime
import urllib.request
# pyrefly: ignore [missing-import]
import feedparser
import pandas as pd

from config import Config
from models.sentiment_model import SentimentAnalyzer
from services.db_service import get_db_connection

# Configure logger
logger = logging.getLogger(__name__)

TAG_RE = re.compile(r'<[^>]+>')
WS_RE = re.compile(r'\s+')


def _clean_html(raw_text: str) -> str:
    """Strips HTML tags and unescapes entities from RSS feed text."""
    if not raw_text:
        return ''
    text = html.unescape(str(raw_text))
    text = TAG_RE.sub(' ', text)
    return WS_RE.sub(' ', text).strip()


class SentimentService:
    """
    Fetches financial news via RSS and runs sentiment analysis.
    Saves sentiment scores to the SQLite database.
    """

    def __init__(self):
        self.analyzer = SentimentAnalyzer(use_transformers=False)
        logger.info("Initialized Sentiment Service.")

    def fetch_and_analyze_news(self, timeout_seconds: int = 8) -> int:
        """
        Polls configured RSS news feeds with timeout protection, matches articles
        to registered stocks, analyzes sentiment, and writes new entries to SQLite.
        """
        logger.info("Starting financial news synchronization...")
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT id, ticker, name FROM stocks")
        stocks = [dict(r) for r in cursor.fetchall()]

        if not stocks:
            logger.warning("No stocks registered in database. Cannot associate news.")
            conn.close()
            return 0

        new_articles_count = 0

        for feed_url in Config.NEWS_FEEDS:
            try:
                logger.info(f"Parsing RSS feed: {feed_url}")
                req = urllib.request.Request(
                    feed_url,
                    headers={'User-Agent': 'Mozilla/5.0 (compatible; StockwalaBot/1.0)'}
                )
                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    feed_bytes = resp.read()
                feed = feedparser.parse(feed_bytes)

                for entry in feed.entries[:40]:
                    title = _clean_html(entry.get('title', ''))
                    if not title:
                        continue
                    summary = _clean_html(entry.get('summary', entry.get('description', '')))
                    if len(summary) > 400:
                        summary = summary[:397].rstrip() + '...'
                    link = entry.get('link', '') or ''
                    source_obj = entry.get('source', {})
                    if isinstance(source_obj, dict):
                        source = _clean_html(source_obj.get('title') or source_obj.get('value') or 'Financial Feed')
                    else:
                        source = 'Financial Feed'

                    # Parse publication time
                    published_at = datetime.datetime.now()
                    if entry.get('published_parsed'):
                        published_at = datetime.datetime(*entry.published_parsed[:6])
                    elif entry.get('published'):
                        try:
                            published_at = pd.to_datetime(entry.published).to_pydatetime().replace(tzinfo=None)
                        except Exception:
                            pass

                    # Match news to stocks based on ticker or core company name
                    haystack = f" {title.lower()} {summary.lower()} "
                    matched_stock_ids = []
                    for stock in stocks:
                        ticker_lower = stock['ticker'].lower()
                        cleaned_name = (
                            stock['name'].lower()
                            .replace('inc.', '').replace('inc', '')
                            .replace('corporation', '').replace('corp.', '')
                            .replace('com', '').replace('ltd.', '').replace(',', '').replace('.', '')
                        )
                        name_words = [w for w in cleaned_name.split() if len(w) > 3]
                        ticker_match = f" {ticker_lower} " in haystack or f"${ticker_lower}" in haystack
                        name_match = any(f" {word} " in haystack for word in name_words)
                        if ticker_match or name_match:
                            matched_stock_ids.append(stock['id'])

                    # General market news falls back to all tracked stocks
                    if not matched_stock_ids:
                        matched_stock_ids = [s['id'] for s in stocks]

                    sentiment_res = self.analyzer.analyze(f"{title}. {summary}")
                    score = sentiment_res['compound']
                    label = sentiment_res['label']

                    for stock_id in matched_stock_ids:
                        cursor.execute(
                            "SELECT id FROM news_sentiment WHERE stock_id = ? AND title = ?",
                            (stock_id, title)
                        )
                        if not cursor.fetchone():
                            cursor.execute(
                                """
                                INSERT INTO news_sentiment
                                    (stock_id, title, summary, source, published_at, sentiment_score, sentiment_label, url)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    stock_id, title, summary, source,
                                    published_at.strftime('%Y-%m-%d %H:%M:%S'),
                                    score, label, link
                                )
                            )
                            new_articles_count += 1
            except Exception as e:
                logger.error(f"Error parsing news feed {feed_url}: {e}")

        conn.commit()
        conn.close()
        logger.info(f"News synchronization complete. Added {new_articles_count} new article ratings.")
        return new_articles_count

    @staticmethod
    def get_stock_sentiment_summary(stock_id: int) -> dict:
        """
        Calculates aggregate sentiment score, average label, and recent news list for a stock.
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT AVG(sentiment_score) as avg_score, COUNT(id) as total FROM news_sentiment WHERE stock_id = ?",
            (stock_id,)
        )
        avg_row = cursor.fetchone()
        avg_score = avg_row['avg_score'] if avg_row and avg_row['avg_score'] is not None else 0.0
        total_articles = avg_row['total'] or 0

        cursor.execute(
            """
            SELECT sentiment_label, COUNT(id) as count
            FROM news_sentiment
            WHERE stock_id = ?
            GROUP BY sentiment_label
            """,
            (stock_id,)
        )
        counts = {r['sentiment_label']: r['count'] for r in cursor.fetchall()}

        cursor.execute(
            """
            SELECT title, summary, source, published_at, sentiment_score, sentiment_label, url
            FROM news_sentiment
            WHERE stock_id = ?
            ORDER BY published_at DESC LIMIT 6
            """,
            (stock_id,)
        )
        recent_news = []
        for r in cursor.fetchall():
            item = dict(r)
            item['summary'] = _clean_html(item.get('summary') or '')
            item['title'] = _clean_html(item.get('title') or '')
            recent_news.append(item)

        conn.close()

        if avg_score >= 0.05:
            avg_label = "Positive"
        elif avg_score <= -0.05:
            avg_label = "Negative"
        else:
            avg_label = "Neutral"

        return {
            'avg_score': round(float(avg_score), 3),
            'avg_label': avg_label,
            'total_articles': total_articles,
            'positive_count': counts.get('Positive', 0),
            'neutral_count': counts.get('Neutral', 0),
            'negative_count': counts.get('Negative', 0),
            'recent_news': recent_news
        }

    @staticmethod
    def get_news_articles(ticker: str | None = None, label: str | None = None, search: str | None = None, limit: int = 60) -> list:
        """
        Retrieves filtered financial news articles across all or selected stocks.
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        clauses = []
        params = []

        if ticker:
            clauses.append("UPPER(s.ticker) = ?")
            params.append(ticker.upper().strip())
        if label and label in ('Positive', 'Neutral', 'Negative'):
            clauses.append("n.sentiment_label = ?")
            params.append(label)
        if search:
            clauses.append("(LOWER(n.title) LIKE ? OR LOWER(COALESCE(n.summary, '')) LIKE ? OR LOWER(COALESCE(n.source, '')) LIKE ?)")
            like = f"%{search.lower().strip()}%"
            params.extend([like, like, like])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT n.id, n.title, n.summary, n.source, n.published_at,
                   n.sentiment_score, n.sentiment_label, n.url, s.ticker, s.name
            FROM news_sentiment n
            JOIN stocks s ON n.stock_id = s.id
            {where_sql}
            ORDER BY n.published_at DESC
            LIMIT ?
        """
        params.append(limit)
        cursor.execute(sql, params)
        rows = []
        for r in cursor.fetchall():
            item = dict(r)
            item['title'] = _clean_html(item.get('title') or '')
            item['summary'] = _clean_html(item.get('summary') or '')
            rows.append(item)
        conn.close()
        return rows

    @staticmethod
    def get_sentiment_distribution(ticker: str | None = None) -> dict:
        """Returns Positive/Neutral/Negative counts and per-ticker average sentiment."""
        conn = get_db_connection()
        cursor = conn.cursor()

        if ticker:
            cursor.execute(
                """
                SELECT n.sentiment_label, COUNT(n.id) as count
                FROM news_sentiment n
                JOIN stocks s ON n.stock_id = s.id
                WHERE UPPER(s.ticker) = ?
                GROUP BY n.sentiment_label
                """,
                (ticker.upper().strip(),)
            )
        else:
            cursor.execute(
                "SELECT sentiment_label, COUNT(id) as count FROM news_sentiment GROUP BY sentiment_label"
            )
        counts = {r['sentiment_label']: r['count'] for r in cursor.fetchall()}

        cursor.execute(
            """
            SELECT s.ticker, AVG(n.sentiment_score) as avg_score, COUNT(n.id) as total
            FROM stocks s
            LEFT JOIN news_sentiment n ON s.id = n.stock_id
            GROUP BY s.id, s.ticker
            ORDER BY s.ticker ASC
            """
        )
        by_ticker = [
            {
                'ticker': r['ticker'],
                'avg_score': round(float(r['avg_score']), 3) if r['avg_score'] is not None else 0.0,
                'total': r['total'] or 0
            }
            for r in cursor.fetchall()
        ]
        conn.close()

        return {
            'positive': counts.get('Positive', 0),
            'neutral': counts.get('Neutral', 0),
            'negative': counts.get('Negative', 0),
            'total': sum(counts.values()),
            'by_ticker': by_ticker,
        }
