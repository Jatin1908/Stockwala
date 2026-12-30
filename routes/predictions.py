import csv
import io
import datetime
import logging
from xml.sax.saxutils import escape as xml_escape
from flask import Blueprint, render_template, request, flash, redirect, url_for, Response
# pyrefly: ignore [missing-import]
from flask_login import login_required, current_user
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from config import Config
from services.db_service import get_db_connection, get_user_preferences
from services.stock_service import StockService
from services.sentiment_service import SentimentService
from services.ml_service import MLService

# Configure logger
logger = logging.getLogger(__name__)

predictions_bp = Blueprint('predictions', __name__)


@predictions_bp.route('/predictions', methods=['GET', 'POST'])
@login_required
def index():
    """
    AI Forecasting Workspace. Supports single-model prediction and
    4-model ensemble comparison mode, plus technical indicator signals & news context.
    """
    stocks = StockService.get_all_registered_stocks()
    prefs = get_user_preferences(current_user.id)

    valid_tickers = {s['ticker'] for s in stocks}
    fallback_ticker = prefs['default_ticker'] if prefs['default_ticker'] in valid_tickers else (stocks[0]['ticker'] if stocks else 'AAPL')

    if request.method == 'POST':
        selected_ticker = (request.form.get('ticker') or fallback_ticker).upper().strip()
        selected_model = request.form.get('model') or prefs['default_model']
        action_mode = request.form.get('action_mode', 'single')
        try:
            selected_horizon = int(request.form.get('horizon', prefs['default_horizon']))
            if selected_horizon not in Config.SUPPORTED_HORIZONS:
                selected_horizon = 1
        except (ValueError, TypeError):
            selected_horizon = 1
    else:
        selected_ticker = (request.args.get('ticker') or fallback_ticker).upper().strip()
        selected_model = request.args.get('model') or prefs['default_model']
        action_mode = 'compare' if request.args.get('mode') == 'compare' else 'single'
        try:
            selected_horizon = int(request.args.get('horizon', prefs['default_horizon']))
            if selected_horizon not in Config.SUPPORTED_HORIZONS:
                selected_horizon = 1
        except (ValueError, TypeError):
            selected_horizon = 1

    if selected_model != 'ALL' and selected_model not in Config.SUPPORTED_MODELS:
        selected_model = 'Random Forest'
    if action_mode == 'compare' or selected_model == 'ALL':
        action_mode = 'compare'

    prediction_result = None
    comparison_result = None
    sentiment_summary = None
    latest_prices = None
    technical_signals = None

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, sector FROM stocks WHERE UPPER(ticker) = ?", (selected_ticker,))
    stock_row = cursor.fetchone()
    conn.close()

    if request.method == 'POST':
        if not stock_row:
            flash(f"Ticker '{selected_ticker}' is not registered. Please add it first.", "warning")
        else:
            stock_id = stock_row['id']
            stock_name = stock_row['name']

            try:
                # 1. Load stock data once and reuse across snapshot, indicators & inference
                stock_df = StockService.get_stock_data(selected_ticker)
                latest_prices = StockService.extract_latest_price_details(stock_df)
                indicator_payload = StockService.get_stock_indicators_payload(stock_df, limit=60)
                technical_signals = indicator_payload.get('latest_signals')

                # 2. Sentiment summary (skip slow RSS sync if toggled off; otherwise refresh safely)
                sync_news = request.form.get('sync_news') == '1'
                if sync_news:
                    SentimentService().fetch_and_analyze_news()
                sentiment_summary = SentimentService.get_stock_sentiment_summary(stock_id)

                # 3. Run prediction or 4-model comparison
                if action_mode == 'compare':
                    comparison_result = MLService.compare_all_models(
                        ticker=selected_ticker,
                        horizon_days=selected_horizon,
                        df=stock_df
                    )
                    comparison_result['stock_name'] = stock_name
                    flash(f"All 4 models compared successfully for {selected_ticker} ({selected_horizon}d horizon)!", "success")
                else:
                    prediction_result = MLService.predict_stock_price(
                        ticker=selected_ticker,
                        model_name=selected_model,
                        horizon_days=selected_horizon,
                        df=stock_df
                    )
                    prediction_result['stock_name'] = stock_name
                    flash(f"{selected_model} forecast generated for {selected_ticker}!", "success")
            except Exception as e:
                logger.error(f"Error generating predictions for {selected_ticker}: {e}")
                flash(f"Failed to generate predictions: {e}", "danger")

    return render_template(
        'prediction.html',
        stocks=stocks,
        supported_models=Config.SUPPORTED_MODELS,
        selected_ticker=selected_ticker,
        selected_horizon=selected_horizon,
        selected_model=selected_model,
        action_mode=action_mode,
        result=prediction_result,
        comparison=comparison_result,
        sentiment=sentiment_summary,
        prices=latest_prices,
        signals=technical_signals,
    )


@predictions_bp.route('/predictions/export/csv')
@login_required
def export_csv():
    """Exports predictions stored in SQLite to a filtered downloadable CSV."""
    ticker = request.args.get('ticker', '').upper().strip() or None
    model = request.args.get('model', '').strip() or None
    search = request.args.get('q', '').strip() or None
    horizon_raw = request.args.get('horizon', '').strip()
    horizon = None
    if horizon_raw:
        try:
            horizon = int(horizon_raw)
        except ValueError:
            horizon = None

    rows = MLService.get_prediction_history(
        ticker=ticker,
        model_name=model,
        horizon=horizon,
        search=search,
        limit=1000
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        'ID', 'Ticker', 'Stock Name', 'Model Name', 'Prediction Date',
        'Target Date', 'Predicted Price', 'Actual Price', 'Error ($)', 'Horizon (Days)', 'Created At'
    ])

    for r in rows:
        err = ''
        if r['actual_price'] is not None:
            err = f"{r['predicted_price'] - r['actual_price']:.2f}"
        writer.writerow([
            r['id'], r['ticker'], r['name'], r['model_name'], r['prediction_date'],
            r['target_date'], round(r['predicted_price'], 4),
            round(r['actual_price'], 4) if r['actual_price'] is not None else '',
            err, r['horizon_days'], r['created_at']
        ])

    response = Response(output.getvalue(), mimetype='text/csv')
    filename = f"predictions_export_{ticker or 'all'}_{datetime.date.today()}.csv"
    response.headers.set('Content-Disposition', 'attachment', filename=filename)
    return response


@predictions_bp.route('/predictions/export/pdf')
@login_required
def export_pdf():
    """Generates a polished PDF analysis report for a stock including metrics and indicators."""
    ticker = request.args.get('ticker', 'AAPL').upper().strip()
    model = request.args.get('model', 'Random Forest')
    try:
        horizon = int(request.args.get('horizon', 1))
        if horizon not in Config.SUPPORTED_HORIZONS:
            horizon = 1
    except (ValueError, TypeError):
        horizon = 1

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, sector FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
    stock_row = cursor.fetchone()

    if not stock_row:
        conn.close()
        flash(f"Stock {ticker} not found.", "danger")
        return redirect(url_for('predictions.index'))

    stock_id = stock_row['id']
    stock_name = stock_row['name']
    stock_sector = stock_row['sector'] or 'Unknown'

    cursor.execute(
        """
        SELECT * FROM predictions
        WHERE stock_id = ? AND horizon_days = ?
        ORDER BY created_at DESC LIMIT 4
        """,
        (stock_id, horizon)
    )
    recent_preds = cursor.fetchall()
    conn.close()

    selected_pred = next((p for p in recent_preds if p['model_name'] == model), recent_preds[0] if recent_preds else None)
    sentiment = SentimentService.get_stock_sentiment_summary(stock_id)
    stock_df = StockService.get_stock_data(ticker)
    latest_prices = StockService.extract_latest_price_details(stock_df)
    signals = StockService.get_stock_indicators_payload(stock_df, limit=60).get('latest_signals', {})
    model_metrics = MLService.get_latest_model_metrics(ticker=ticker, horizon_days=horizon)

    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=22, textColor=colors.HexColor('#4F46E5'), spaceAfter=10)
    subtitle_style = ParagraphStyle('SubTitleStyle', parent=styles['Normal'], fontSize=9.5, textColor=colors.HexColor('#64748B'), spaceAfter=20)
    section_heading = ParagraphStyle('SectionHeading', parent=styles['Heading2'], fontSize=13, textColor=colors.HexColor('#0F172A'), spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle('BodyStyle', parent=styles['BodyText'], fontSize=10, spaceAfter=8)

    elements = []
    elements.append(Paragraph(f"Stockwala AI Analysis Report: {xml_escape(ticker)}", title_style))
    elements.append(Paragraph(
        f"Company: {xml_escape(stock_name)}  |  Sector: {xml_escape(stock_sector)}  |  Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        subtitle_style
    ))

    # Section 1: Latest Market Prices
    elements.append(Paragraph("1. Market Snapshot & Technical Signals", section_heading))
    price_data = [
        ['Metric', 'Value', 'Indicator', 'Signal / Value'],
        ['Date', latest_prices['date'], 'RSI (14)', f"{signals.get('rsi', 'N/A')} ({signals.get('rsi_label', '')})"],
        ['Open Price', f"${latest_prices['open']:.2f}", 'MACD Line', f"{signals.get('macd', 'N/A')} ({signals.get('macd_label', '')})"],
        ['High / Low', f"${latest_prices['high']:.2f} / ${latest_prices['low']:.2f}", 'SMA 10 / 50', f"${signals.get('sma_10', 0):.2f} / ${signals.get('sma_50', 0):.2f}"],
        ['Close Price', f"${latest_prices['close']:.2f}", 'Trend', signals.get('trend_label', 'N/A')],
        ['Volume', f"{latest_prices['volume']:,}", '52W High / Low', f"${signals.get('high_52w', 0):.2f} / ${signals.get('low_52w', 0):.2f}"],
        ['Daily Change', f"${latest_prices['change']:.2f} ({latest_prices['pct_change']:.2f}%)", 'Bollinger Bands', signals.get('bb_label', 'N/A')],
    ]
    t_price = Table(price_data, colWidths=[110, 140, 110, 175])
    t_price.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EEF2FF')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1E1B4B')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(t_price)
    elements.append(Spacer(1, 10))

    # Section 2: Forecast
    elements.append(Paragraph("2. AI Price Forecast", section_heading))
    if selected_pred:
        pred_val = float(selected_pred['predicted_price'])
        current_close = latest_prices['close']
        change_val = pred_val - current_close
        change_pct = (change_val / current_close) * 100 if current_close else 0.0
        direction = "UPWARDS" if change_val >= 0 else "DOWNWARDS"
        color_hex = "#059669" if change_val >= 0 else "#DC2626"
        elements.append(Paragraph(
            f"Based on <b>{xml_escape(str(selected_pred['model_name']))}</b> over a <b>{horizon}-day</b> horizon, "
            f"the forecasted close price for {xml_escape(ticker)} on <b>{selected_pred['target_date']}</b> is "
            f"<b>${pred_val:.2f}</b> (<font color='{color_hex}'>{direction} ${abs(change_val):.2f} / {change_pct:+.2f}%</font>).",
            body_style
        ))

        pred_rows = [['Model', 'Target Date', 'Forecast ($)', 'Val Accuracy', 'RMSE']]
        for p in recent_preds:
            m_info = model_metrics.get(p['model_name'], {})
            pred_rows.append([
                p['model_name'],
                p['target_date'],
                f"${p['predicted_price']:.2f}",
                f"{m_info['accuracy']}%" if 'accuracy' in m_info else 'N/A',
                f"{m_info['rmse']:.2f}" if 'rmse' in m_info else 'N/A',
            ])
        t_pred = Table(pred_rows, colWidths=[150, 105, 100, 95, 85])
        t_pred.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EEF2FF')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(t_pred)
    else:
        elements.append(Paragraph("No prediction has been calculated yet for this horizon.", body_style))

    elements.append(Spacer(1, 10))

    # Section 3: Sentiment
    elements.append(Paragraph("3. News Sentiment Summary", section_heading))
    elements.append(Paragraph(
        f"Aggregate Sentiment: <b>{sentiment['avg_label']}</b> (score: <b>{sentiment['avg_score']}</b>) across <b>{sentiment['total_articles']}</b> analyzed articles.",
        body_style
    ))
    sent_table = Table([
        ['Rating', 'Positive', 'Neutral', 'Negative'],
        [sentiment['avg_label'], sentiment['positive_count'], sentiment['neutral_count'], sentiment['negative_count']]
    ], colWidths=[135, 135, 135, 130])
    sent_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EEF2FF')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(sent_table)
    elements.append(Spacer(1, 8))

    if sentiment['recent_news']:
        elements.append(Paragraph("Recent Financial Headlines:", ParagraphStyle('Sub', parent=styles['Normal'], fontSize=9.5, fontName='Helvetica-Bold', spaceAfter=4)))
        news_rows = [['Source', 'Headline', 'Sentiment']]
        for n in sentiment['recent_news'][:4]:
            news_rows.append([
                Paragraph(xml_escape(str(n['source'])), styles['Normal']),
                Paragraph(xml_escape(str(n['title'])), styles['Normal']),
                f"{n['sentiment_label']} ({n['sentiment_score']:.2f})"
            ])
        t_news = Table(news_rows, colWidths=[110, 315, 110])
        t_news.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EEF2FF')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8.5),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('PADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(t_news)

    doc.build(elements)
    pdf_buffer.seek(0)
    response = Response(pdf_buffer.getvalue(), mimetype='application/pdf')
    filename = f"stock_analysis_report_{ticker}_{datetime.date.today()}.pdf"
    response.headers.set('Content-Disposition', 'attachment', filename=filename)
    return response
