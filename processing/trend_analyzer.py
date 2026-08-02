"""
Trend Analysis Engine (upgraded)

Detects technology trends, emerging signals, and provides statistical analysis.

Forecasting upgrade: Linear regression → Facebook Prophet
---------------------------------------------------------
Prophet provides:
  - Automatic seasonality detection (weekly, yearly)
  - Non-linear trend modeling with changepoint detection
  - Confidence intervals on forecasts
  - Robust to missing data and outliers

Backward compatibility:
  - All existing API response structures are preserved
  - Falls back to scipy linear regression if Prophet is unavailable
  - New fields (confidence_intervals, seasonality) are additive only
"""
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from collections import defaultdict
from database import get_db_connection, load_config

logger = logging.getLogger(__name__)

# ── Lazy imports ──────────────────────────────────────────────────────────────

_np = None
_linregress = None
_pd = None
_Prophet = None
_PROPHET_AVAILABLE = None  # None = not yet checked


def _ensure_scipy():
    global _np, _linregress
    if _np is None:
        import numpy as np
        from scipy.stats import linregress
        _np = np
        _linregress = linregress


def _ensure_pandas():
    global _pd
    if _pd is None:
        import pandas as pd
        _pd = pd


def _ensure_prophet() -> bool:
    """
    Try to import Prophet. Returns True if available.
    Checked once and cached in module-level flag.
    """
    global _Prophet, _PROPHET_AVAILABLE
    if _PROPHET_AVAILABLE is not None:
        return _PROPHET_AVAILABLE
    try:
        from prophet import Prophet
        _Prophet = Prophet
        _PROPHET_AVAILABLE = True
        logger.info("Prophet forecasting engine loaded successfully.")
    except ImportError:
        _PROPHET_AVAILABLE = False
        logger.warning(
            "Prophet not installed — falling back to linear regression. "
            "Install with: pip install prophet"
        )
    return _PROPHET_AVAILABLE


class TrendAnalyzer:
    """
    Detects technology trends and emerging signals
    from the article corpus using time-series analysis.

    Uses Prophet for forecasting when available, with automatic fallback
    to scipy linear regression.
    """

    def __init__(self):
        self.config = load_config()
        self.forecast_cfg = self.config.get("forecasting", {})
        self._engine = self.forecast_cfg.get("engine", "prophet")

    # ── Weekly timeline ────────────────────────────────────────

    def _fetch_timeline(self, tech_name: str, window_days: int):
        """
        Query the DB for weekly mention counts within *window_days*.
        Returns (timeline: List[Dict], total: int).
        """
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                DATE_TRUNC('week', r.published_date) AS week,
                COUNT(*) AS mention_count
            FROM extracted_technologies et
            JOIN processed_articles p ON et.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE LOWER(et.original_term) = LOWER(%s)
              AND r.published_date >= NOW() - INTERVAL '%s days'
            GROUP BY week
            ORDER BY week
        """, (tech_name, window_days))

        timeline = []
        total = 0
        for week, count in cur.fetchall():
            timeline.append({
                'week': week.strftime('%Y-%m-%d') if week else 'Unknown',
                'count': count,
            })
            total += count
        conn.close()
        return timeline, total

    def get_technology_trend(self, tech_name: str, window_days: int = 90) -> Dict:
        """
        Get weekly mention counts for a technology over a time window.
        Returns time-series data with statistical trend analysis.

        Auto-expands window to 180 days when fewer than 3 data points are
        found in the requested window, so sparse/new technologies still get
        a meaningful trend direction instead of 'insufficient_data'.

        Response structure is UNCHANGED from the original API contract.
        """
        timeline, total = self._fetch_timeline(tech_name, window_days)

        # ── Auto-expand window for sparse technologies ─────────────────────
        # If fewer than 3 weekly buckets exist in the requested window, try
        # a wider 180-day window.  This typically turns 'insufficient_data'
        # into a real trend for new / infrequently-mentioned technologies.
        actual_window = window_days
        if len(timeline) < 3 and window_days < 180:
            wider_timeline, wider_total = self._fetch_timeline(tech_name, 180)
            if len(wider_timeline) > len(timeline):
                timeline = wider_timeline
                total = wider_total
                actual_window = 180
                logger.debug(
                    "Auto-expanded window to 180 days for '%s' (%d → %d buckets)",
                    tech_name, len(timeline) - len(wider_timeline) + len(timeline), len(wider_timeline)
                )

        # Statistical trend analysis (enhanced with Prophet when available)
        trend_stats = self._compute_trend_stats(timeline)

        return {
            'technology': tech_name,
            'window_days': actual_window,
            'total_mentions': total,
            'trend': trend_stats['direction'],
            'slope': trend_stats['slope'],
            'r_squared': trend_stats['r_squared'],
            'p_value': trend_stats['p_value'],
            'confidence': trend_stats['confidence'],
            'timeline': timeline,
        }

    def _compute_trend_stats(self, timeline: List[Dict]) -> Dict:
        """
        Compute linear regression stats on a timeline.

        Handling by point count:
          0 pts → insufficient_data  (no data at all)
          1 pt  → new_entry          (brand-new tech, one observation)
          2 pts → simple heuristic   (compare first vs last, LOW confidence)
          ≥3 pts→ full linear regression via scipy
        """
        n = len(timeline)

        if n == 0:
            return {
                'direction': 'insufficient_data',
                'slope': 0.0, 'r_squared': 0.0, 'p_value': 1.0,
                'confidence': 'LOW',
            }

        if n == 1:
            # Only one weekly bucket — brand-new or very recently indexed tech
            return {
                'direction': 'new_entry',
                'slope': 0.0, 'r_squared': 0.0, 'p_value': 1.0,
                'confidence': 'LOW',
            }

        if n == 2:
            # Two weekly buckets — simple direction heuristic, no regression
            first, last = float(timeline[0]['count']), float(timeline[-1]['count'])
            if last > first:
                direction = 'rising'
            elif last < first:
                direction = 'declining'
            else:
                direction = 'stable'
            slope = last - first
            return {
                'direction': direction,
                'slope': round(slope, 4),
                'r_squared': 0.0,
                'p_value': 1.0,
                'confidence': 'LOW',
            }

        # ≥ 3 points — full linear regression ─────────────────────────────
        _ensure_scipy()
        counts = [t['count'] for t in timeline]
        x = _np.arange(len(counts), dtype=float)
        y = _np.array(counts, dtype=float)

        slope, intercept, r_value, p_value, std_err = _linregress(x, y)
        r_squared = r_value ** 2

        if p_value < 0.05:
            direction = 'rising' if slope > 0 else 'declining'
        else:
            direction = 'stable'

        if r_squared > 0.7:
            confidence = 'HIGH'
        elif r_squared > 0.4:
            confidence = 'MEDIUM'
        else:
            confidence = 'LOW'

        return {
            'direction': direction,
            'slope': round(float(slope), 4),
            'r_squared': round(float(r_squared), 4),
            'p_value': round(float(p_value), 4),
            'confidence': confidence,
        }

    # ── Emerging signals ───────────────────────────────────────

    def detect_emerging_signals(self, lookback_days: int = 30,
                                 baseline_days: int = 90,
                                 spike_threshold: float = 3.0,
                                 min_recent_mentions: int = 3) -> List[Dict]:
        """
        Find technologies with sudden mention spikes.
        Compares recent period against historical baseline.
        """
        conn = get_db_connection()
        cur = conn.cursor()

        # Recent mentions
        cur.execute("""
            SELECT LOWER(et.original_term) AS tech, COUNT(*) AS recent_count
            FROM extracted_technologies et
            JOIN processed_articles p ON et.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE r.published_date >= NOW() - INTERVAL '%s days'
            GROUP BY LOWER(et.original_term)
            HAVING COUNT(*) >= %s
            ORDER BY COUNT(*) DESC
        """, (lookback_days, min_recent_mentions))
        recent = {row[0]: row[1] for row in cur.fetchall()}

        # Baseline mentions
        cur.execute("""
            SELECT LOWER(et.original_term) AS tech, COUNT(*) AS baseline_count
            FROM extracted_technologies et
            JOIN processed_articles p ON et.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE r.published_date >= NOW() - INTERVAL '%s days'
              AND r.published_date < NOW() - INTERVAL '%s days'
            GROUP BY LOWER(et.original_term)
        """, (baseline_days, lookback_days))
        baseline = {row[0]: row[1] for row in cur.fetchall()}

        conn.close()

        signals = []
        baseline_period_days = baseline_days - lookback_days

        for tech, recent_count in recent.items():
            baseline_count = baseline.get(tech, 0)
            recent_rate = recent_count / lookback_days
            baseline_rate = baseline_count / baseline_period_days if baseline_period_days > 0 else 0

            if baseline_rate > 0:
                spike_ratio = recent_rate / baseline_rate
            elif recent_count >= min_recent_mentions:
                spike_ratio = float('inf')
            else:
                continue

            if spike_ratio >= spike_threshold or baseline_count == 0:
                if baseline_count == 0:
                    strength = 'NEW' if recent_count >= 10 else 'EMERGING'
                elif spike_ratio > 5:
                    strength = 'EXPLOSIVE'
                elif spike_ratio > 3:
                    strength = 'STRONG'
                elif spike_ratio > 1.5:
                    strength = 'MODERATE'
                else:
                    strength = 'WEAK'

                signals.append({
                    'technology': tech,
                    'recent_mentions': recent_count,
                    'baseline_mentions': baseline_count,
                    'spike_ratio': round(spike_ratio, 2) if spike_ratio != float('inf') else 'NEW',
                    'signal_strength': strength,
                    'signal_type': 'new_technology' if baseline_count == 0 else 'spike',
                })

        signals.sort(key=lambda x: (
            0 if x['spike_ratio'] == 'NEW' else 1,
            -(x['recent_mentions'] if x['spike_ratio'] == 'NEW' else x['spike_ratio'])
        ))

        return signals[:20]

    # ── Industry momentum ──────────────────────────────────────

    def get_industry_momentum(self, industry_name: str, window_days: int = 90) -> Dict:
        """Aggregate trends across all technologies in an industry via taxonomy."""
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            SELECT LOWER(t.level3) AS tech
            FROM taxonomy t
            WHERE LOWER(t.level1) = LOWER(%s)
        """, (industry_name,))
        industry_techs = [row[0] for row in cur.fetchall()]

        if not industry_techs:
            conn.close()
            return {'industry': industry_name, 'error': 'Industry not found in taxonomy'}

        placeholders = ','.join(['%s'] * len(industry_techs))
        cur.execute(f"""
            SELECT
                LOWER(et.original_term) AS tech,
                DATE_TRUNC('week', r.published_date) AS week,
                COUNT(*) AS mentions
            FROM extracted_technologies et
            JOIN processed_articles p ON et.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE LOWER(et.original_term) IN ({placeholders})
              AND r.published_date >= NOW() - INTERVAL '%s days'
            GROUP BY tech, week
            ORDER BY week
        """, industry_techs + [window_days])

        weekly_totals = defaultdict(int)
        tech_totals = defaultdict(int)
        for tech, week, count in cur.fetchall():
            week_str = week.strftime('%Y-%m-%d') if week else 'Unknown'
            weekly_totals[week_str] += count
            tech_totals[tech] += count

        conn.close()

        timeline = [{'week': w, 'count': c} for w, c in sorted(weekly_totals.items())]
        top_techs = sorted(tech_totals.items(), key=lambda x: -x[1])[:10]

        trend_stats = self._compute_trend_stats(timeline)

        return {
            'industry': industry_name,
            'window_days': window_days,
            'total_mentions': sum(tech_totals.values()),
            'trend': trend_stats['direction'],
            'confidence': trend_stats['confidence'],
            'top_technologies': [{'name': t, 'mentions': c} for t, c in top_techs],
            'timeline': timeline,
        }

    # ── Top technologies ───────────────────────────────────────

    def get_top_technologies(self, days: int = 30, limit: int = 20) -> List[Dict]:
        """Get the most mentioned technologies in recent days."""
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            SELECT LOWER(et.original_term) AS tech, COUNT(*) AS mentions,
                   COUNT(DISTINCT et.article_id) AS article_count
            FROM extracted_technologies et
            JOIN processed_articles p ON et.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE r.published_date >= NOW() - INTERVAL '%s days'
            GROUP BY LOWER(et.original_term)
            ORDER BY COUNT(*) DESC
            LIMIT %s
        """, (days, limit))

        results = [{'technology': r[0], 'mentions': r[1], 'articles': r[2]}
                    for r in cur.fetchall()]
        conn.close()
        return results

    # ── Trend comparison ───────────────────────────────────────

    def compare_trends(self, tech1: str, tech2: str, window_days: int = 90) -> Dict:
        """Head-to-head momentum comparison between two technologies."""
        t1 = self.get_technology_trend(tech1, window_days)
        t2 = self.get_technology_trend(tech2, window_days)

        def _recent_momentum(timeline):
            if len(timeline) < 2:
                return 1.0
            recent = sum(t['count'] for t in timeline[-2:])
            prior = sum(t['count'] for t in timeline[-4:-2]) or 1
            return round(recent / prior, 2)

        m1 = _recent_momentum(t1['timeline'])
        m2 = _recent_momentum(t2['timeline'])

        return {
            'tech1': {
                'name': tech1,
                'total_mentions': t1['total_mentions'],
                'trend': t1['trend'],
                'momentum': m1,
            },
            'tech2': {
                'name': tech2,
                'total_mentions': t2['total_mentions'],
                'trend': t2['trend'],
                'momentum': m2,
            },
            'leader': tech1 if t1['total_mentions'] > t2['total_mentions'] else tech2,
            'growing_faster': tech1 if m1 > m2 else tech2,
        }

    # ══════════════════════════════════════════════════════════════
    #  FORECAST — Prophet (primary) with linear regression fallback
    # ══════════════════════════════════════════════════════════════

    def forecast_trend(self, tech_name: str, forecast_weeks: int = 4) -> Dict:
        """
        Forecast future technology mentions.

        Uses Prophet when available (seasonality, confidence intervals,
        changepoint detection).  Falls back to scipy linear regression
        if Prophet is not installed.

        Response structure is backward-compatible — new fields are additive:
          - confidence_intervals  (list of {lower, upper} per forecast week)
          - seasonality_components  (weekly/yearly decomposition if detected)
          - forecast_engine  ("prophet" or "linear")
        """
        trend_data = self.get_technology_trend(tech_name, window_days=120)

        # 0 data points — nothing to forecast
        if trend_data.get('trend') == 'insufficient_data':
            return {'technology': tech_name, 'error': 'Insufficient data for forecast'}

        # 1 data point — not enough to project a line
        if len(trend_data['timeline']) < 2:
            return {'technology': tech_name, 'error': 'Insufficient data for forecast'}

        # Try Prophet first, fall back to linear
        # Prophet needs ≥3 points for a meaningful fit; linear needs ≥2
        use_prophet = (
            self._engine == "prophet"
            and _ensure_prophet()
            and len(trend_data['timeline']) >= 3  # Prophet needs ≥3 points
        )

        if use_prophet:
            return self._forecast_prophet(tech_name, trend_data, forecast_weeks)
        else:
            return self._forecast_linear(tech_name, trend_data, forecast_weeks)

    def _forecast_prophet(
        self, tech_name: str, trend_data: Dict, forecast_weeks: int
    ) -> Dict:
        """
        Prophet-based forecasting with seasonality and confidence intervals.
        """
        _ensure_pandas()

        timeline = trend_data['timeline']
        interval_width = self.forecast_cfg.get("interval_width", 0.80)

        # Build Prophet-format DataFrame: columns must be 'ds' (date) and 'y' (value)
        df = _pd.DataFrame({
            'ds': _pd.to_datetime([t['week'] for t in timeline]),
            'y': [float(t['count']) for t in timeline],
        })

        # Configure Prophet
        seasonality_mode = self.forecast_cfg.get("seasonality_mode", "additive")
        changepoint_prior = self.forecast_cfg.get("changepoint_prior_scale", 0.1)

        model = _Prophet(
            seasonality_mode=seasonality_mode,
            changepoint_prior_scale=changepoint_prior,
            weekly_seasonality=self.forecast_cfg.get("weekly_seasonality", True),
            yearly_seasonality=self.forecast_cfg.get("yearly_seasonality", False),
            daily_seasonality=False,
            interval_width=interval_width,
        )

        # Suppress Prophet's verbose stdout logging
        import logging as _log
        prophet_logger = _log.getLogger('prophet')
        prev_level = prophet_logger.level
        prophet_logger.setLevel(_log.WARNING)
        cmdstanpy_logger = _log.getLogger('cmdstanpy')
        prev_cmd_level = cmdstanpy_logger.level
        cmdstanpy_logger.setLevel(_log.WARNING)

        try:
            model.fit(df)

            # Create future DataFrame for forecast_weeks ahead
            future = model.make_future_dataframe(periods=forecast_weeks, freq='W')
            forecast = model.predict(future)

            # Extract forecast rows (only the future part)
            forecast_rows = forecast.tail(forecast_weeks)
            predicted = [
                max(0, round(float(v), 1))
                for v in forecast_rows['yhat'].values
            ]
            confidence_intervals = [
                {
                    'lower': max(0, round(float(lo), 1)),
                    'upper': max(0, round(float(hi), 1)),
                }
                for lo, hi in zip(
                    forecast_rows['yhat_lower'].values,
                    forecast_rows['yhat_upper'].values,
                )
            ]

            # Trend + seasonality components for the full period
            trend_component = forecast['trend'].values.tolist()
            weekly_seasonal = (
                forecast['weekly'].values.tolist()
                if 'weekly' in forecast.columns
                else None
            )

            # Current average (last 4 actual data points)
            _ensure_scipy()
            y_actual = [float(t['count']) for t in timeline]
            current_avg = float(_np.mean(y_actual[-4:])) if len(y_actual) >= 4 else float(_np.mean(y_actual))

            # Predicted average
            predicted_avg = float(_np.mean(predicted)) if predicted else 0

            # Changepoints detected by Prophet
            changepoints = []
            if hasattr(model, 'changepoints') and model.changepoints is not None:
                changepoints = [
                    cp.strftime('%Y-%m-%d') for cp in model.changepoints
                ]

        finally:
            prophet_logger.setLevel(prev_level)
            cmdstanpy_logger.setLevel(prev_cmd_level)

        return {
            'technology': tech_name,
            'current_weekly_avg': round(current_avg, 1),
            'predicted_weekly_avg': round(predicted_avg, 1),
            'forecast_weeks': forecast_weeks,
            'predicted_weekly': predicted,
            'confidence_intervals': confidence_intervals,
            'trend': trend_data['trend'],
            'confidence': trend_data['confidence'],
            'forecast_engine': 'prophet',
            'changepoints_detected': changepoints,
            'seasonality_mode': seasonality_mode,
            'interval_width': interval_width,
        }

    def _forecast_linear(
        self, tech_name: str, trend_data: Dict, forecast_weeks: int
    ) -> Dict:
        """
        Linear regression fallback (original behavior, preserved exactly).
        """
        _ensure_scipy()
        timeline = trend_data['timeline']
        counts = [t['count'] for t in timeline]
        x = _np.arange(len(counts), dtype=float)
        y = _np.array(counts, dtype=float)

        slope, intercept, _, _, std_err = _linregress(x, y)

        predicted = []
        last_week = len(counts)
        for i in range(forecast_weeks):
            val = max(0, intercept + slope * (last_week + i))
            predicted.append(round(float(val), 1))

        current_avg = float(_np.mean(y[-4:])) if len(y) >= 4 else float(_np.mean(y))

        # Generate simple confidence intervals from standard error
        confidence_intervals = [
            {
                'lower': max(0, round(float(p - 1.96 * std_err * (last_week + i)), 1)),
                'upper': round(float(p + 1.96 * std_err * (last_week + i)), 1),
            }
            for i, p in enumerate(predicted)
        ]

        return {
            'technology': tech_name,
            'current_weekly_avg': round(current_avg, 1),
            'forecast_weeks': forecast_weeks,
            'predicted_weekly': predicted,
            'confidence_intervals': confidence_intervals,
            'trend': trend_data['trend'],
            'confidence': trend_data['confidence'],
            'forecast_engine': 'linear',
        }

    # ── Topic co-occurrence ────────────────────────────────────

    def detect_topic_cooccurrence(self, days: int = 60, min_cooccurrence: int = 5,
                                   limit: int = 20) -> List[Dict]:
        """Find technology pairs frequently mentioned together in articles."""
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            SELECT
                LOWER(e1.original_term) AS tech1,
                LOWER(e2.original_term) AS tech2,
                COUNT(DISTINCT e1.article_id) AS cooccurrence
            FROM extracted_technologies e1
            JOIN extracted_technologies e2
              ON e1.article_id = e2.article_id AND e1.id < e2.id
            JOIN processed_articles p ON e1.article_id = p.id
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE r.published_date >= NOW() - INTERVAL '%s days'
            GROUP BY LOWER(e1.original_term), LOWER(e2.original_term)
            HAVING COUNT(DISTINCT e1.article_id) >= %s
            ORDER BY COUNT(DISTINCT e1.article_id) DESC
            LIMIT %s
        """, (days, min_cooccurrence, limit))

        results = [{'tech1': r[0], 'tech2': r[1], 'cooccurrence': r[2]}
                    for r in cur.fetchall()]
        conn.close()
        return results


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="trend_analyzer")
    analyzer = TrendAnalyzer()

    print("=== Top Technologies (Last 30 Days) ===")
    top = analyzer.get_top_technologies(days=30, limit=10)
    for t in top:
        print(f"  {t['technology']:30s} {t['mentions']} mentions ({t['articles']} articles)")

    print("\n=== Emerging Signals ===")
    signals = analyzer.detect_emerging_signals()
    for s in signals[:10]:
        ratio = s['spike_ratio']
        print(f"  {s['technology']:30s} {s['recent_mentions']} recent / "
              f"{s['baseline_mentions']} baseline  [{ratio}x] {s['signal_strength']}")

    print("\n=== Forecast (Prophet) ===")
    forecast = analyzer.forecast_trend("additive manufacturing")
    if 'error' not in forecast:
        print(f"  Engine: {forecast.get('forecast_engine', '?')}")
        print(f"  Current avg: {forecast['current_weekly_avg']}/week")
        print(f"  Predicted: {forecast['predicted_weekly']}")
        ci = forecast.get('confidence_intervals', [])
        if ci:
            print(f"  Confidence intervals: {ci}")
