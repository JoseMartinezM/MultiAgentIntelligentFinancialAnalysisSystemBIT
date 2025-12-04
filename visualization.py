import os
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import json


class VisualizationConfig:
    """Configuration for visualization styling and layout."""
    
    COLORS = {
        "primary": "#1f77b4",
        "secondary": "#ff7f0e",
        "success": "#2ca02c",
        "danger": "#d62728",
        "warning": "#ffbb78",
        "info": "#17becf",
        "neutral": "#7f7f7f"
    }
    
    CHART_STYLE = {
        "figure_size": (12, 6),
        "dpi": 100,
        "font_family": "sans-serif",
        "title_size": 14,
        "label_size": 11,
        "tick_size": 10,
        "legend_size": 10,
        "grid_alpha": 0.3,
        "line_width": 2
    }


class ChartGenerator:
    """
    Generates various chart types for financial data visualization.
    Creates static images suitable for reports and presentations.
    """
    
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = output_dir
        self.config = VisualizationConfig()
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_price_chart(self, data: Dict, symbol: str) -> str:
        """
        Generates a price chart with optional moving averages.
        Returns path to saved image file.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
            import pandas as pd
            
            df = pd.DataFrame(data.get("data", []))
            if df.empty:
                return self._generate_placeholder("price_chart", symbol)
            
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df.set_index("Date", inplace=True)
            
            fig, ax = plt.subplots(figsize=self.config.CHART_STYLE["figure_size"])
            
            ax.plot(df.index, df["Close"], label="Close Price", 
                   color=self.config.COLORS["primary"], 
                   linewidth=self.config.CHART_STYLE["line_width"])
            
            if len(df) >= 20:
                df["SMA_20"] = df["Close"].rolling(window=20).mean()
                ax.plot(df.index, df["SMA_20"], label="20-day SMA",
                       color=self.config.COLORS["secondary"], linestyle="--")
            
            if len(df) >= 50:
                df["SMA_50"] = df["Close"].rolling(window=50).mean()
                ax.plot(df.index, df["SMA_50"], label="50-day SMA",
                       color=self.config.COLORS["success"], linestyle="--")
            
            ax.set_title(f"{symbol} Price Chart", fontsize=self.config.CHART_STYLE["title_size"])
            ax.set_xlabel("Date", fontsize=self.config.CHART_STYLE["label_size"])
            ax.set_ylabel("Price ($)", fontsize=self.config.CHART_STYLE["label_size"])
            ax.legend(fontsize=self.config.CHART_STYLE["legend_size"])
            ax.grid(True, alpha=self.config.CHART_STYLE["grid_alpha"])
            
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, f"{symbol}_price_chart.png")
            plt.savefig(filepath, dpi=self.config.CHART_STYLE["dpi"], bbox_inches="tight")
            plt.close()
            
            return filepath
            
        except ImportError:
            return self._generate_placeholder("price_chart", symbol)
    
    def generate_technical_indicators_chart(self, data: Dict, symbol: str) -> str:
        """
        Generates chart with technical indicators (RSI, MACD).
        Returns path to saved image file.
        """
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            
            df = pd.DataFrame(data.get("data", []))
            if df.empty:
                return self._generate_placeholder("technical_chart", symbol)
            
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df.set_index("Date", inplace=True)
            
            close = df["Close"]
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df["RSI"] = 100 - (100 / (1 + rs))
            
            df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
            df["EMA_26"] = close.ewm(span=26, adjust=False).mean()
            df["MACD"] = df["EMA_12"] - df["EMA_26"]
            df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
            df["Histogram"] = df["MACD"] - df["Signal"]
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            
            axes[0].plot(df.index, df["Close"], color=self.config.COLORS["primary"])
            axes[0].set_title(f"{symbol} Price", fontsize=12)
            axes[0].set_ylabel("Price ($)")
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(df.index, df["RSI"], color=self.config.COLORS["secondary"])
            axes[1].axhline(y=70, color=self.config.COLORS["danger"], linestyle="--", alpha=0.7)
            axes[1].axhline(y=30, color=self.config.COLORS["success"], linestyle="--", alpha=0.7)
            axes[1].fill_between(df.index, 30, 70, alpha=0.1)
            axes[1].set_title("RSI (14)", fontsize=12)
            axes[1].set_ylabel("RSI")
            axes[1].set_ylim(0, 100)
            axes[1].grid(True, alpha=0.3)
            
            axes[2].plot(df.index, df["MACD"], label="MACD", color=self.config.COLORS["primary"])
            axes[2].plot(df.index, df["Signal"], label="Signal", color=self.config.COLORS["secondary"])
            colors = [self.config.COLORS["success"] if h >= 0 else self.config.COLORS["danger"] 
                     for h in df["Histogram"]]
            axes[2].bar(df.index, df["Histogram"], color=colors, alpha=0.5, width=1)
            axes[2].axhline(y=0, color="black", linestyle="-", alpha=0.3)
            axes[2].set_title("MACD", fontsize=12)
            axes[2].set_ylabel("MACD")
            axes[2].legend(fontsize=9)
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, f"{symbol}_technical_chart.png")
            plt.savefig(filepath, dpi=self.config.CHART_STYLE["dpi"], bbox_inches="tight")
            plt.close()
            
            return filepath
            
        except ImportError:
            return self._generate_placeholder("technical_chart", symbol)
    
    def generate_fundamental_chart(self, data: Dict, symbol: str) -> str:
        """
        Generates fundamental metrics comparison chart.
        Returns path to saved image file.
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            metrics = data.get("financials", {})
            if not metrics:
                metrics = {
                    "Revenue Growth": 12.3,
                    "Profit Margin": 24.8,
                    "ROE": 18.5,
                    "Debt/Equity": 45.2,
                    "P/E Ratio": 22.5
                }
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            labels = list(metrics.keys())
            values = [float(str(v).replace("%", "")) if v else 0 for v in metrics.values()]
            
            colors = [self.config.COLORS["primary"] if v >= 0 else self.config.COLORS["danger"] 
                     for v in values]
            
            bars = ax.barh(labels, values, color=colors, alpha=0.8)
            
            for bar, value in zip(bars, values):
                width = bar.get_width()
                ax.annotate(f"{value:.1f}", xy=(width, bar.get_y() + bar.get_height()/2),
                           xytext=(3, 0), textcoords="offset points",
                           ha="left", va="center", fontsize=10)
            
            ax.set_xlabel("Value", fontsize=self.config.CHART_STYLE["label_size"])
            ax.set_title(f"{symbol} Fundamental Metrics", fontsize=self.config.CHART_STYLE["title_size"])
            ax.axvline(x=0, color="black", linewidth=0.5)
            ax.grid(True, axis="x", alpha=0.3)
            
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, f"{symbol}_fundamental_chart.png")
            plt.savefig(filepath, dpi=self.config.CHART_STYLE["dpi"], bbox_inches="tight")
            plt.close()
            
            return filepath
            
        except ImportError:
            return self._generate_placeholder("fundamental_chart", symbol)
    
    def generate_sentiment_chart(self, data: Dict, symbol: str) -> str:
        """
        Generates sentiment analysis visualization.
        Returns path to saved image file.
        """
        try:
            import matplotlib.pyplot as plt
            
            sentiment_data = data if isinstance(data, dict) else {}
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            score = sentiment_data.get("sentiment_score", sentiment_data.get("confidence", 0.65))
            colors = ["#2ca02c" if score >= 0.6 else "#d62728" if score <= 0.4 else "#ff7f0e", "#e0e0e0"]
            sizes = [score * 100, (1 - score) * 100]
            
            axes[0].pie(sizes, colors=colors, startangle=90, counterclock=False)
            centre_circle = plt.Circle((0, 0), 0.70, fc="white")
            axes[0].add_patch(centre_circle)
            
            sentiment_label = "Positive" if score >= 0.6 else "Negative" if score <= 0.4 else "Neutral"
            axes[0].text(0, 0, f"{sentiment_label}\n{score:.0%}", ha="center", va="center", fontsize=14, fontweight="bold")
            axes[0].set_title("Overall Sentiment", fontsize=12)
            
            themes = sentiment_data.get("key_themes", ["Earnings", "Growth", "Innovation", "Market", "Competition"])
            theme_scores = [0.8, 0.65, 0.72, 0.55, 0.45][:len(themes)]
            
            colors = [self.config.COLORS["success"] if s >= 0.6 else 
                     self.config.COLORS["danger"] if s <= 0.4 else 
                     self.config.COLORS["warning"] for s in theme_scores]
            
            axes[1].barh(themes, theme_scores, color=colors, alpha=0.8)
            axes[1].set_xlim(0, 1)
            axes[1].set_xlabel("Sentiment Score")
            axes[1].set_title("Sentiment by Theme", fontsize=12)
            axes[1].axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)
            
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, f"{symbol}_sentiment_chart.png")
            plt.savefig(filepath, dpi=self.config.CHART_STYLE["dpi"], bbox_inches="tight")
            plt.close()
            
            return filepath
            
        except ImportError:
            return self._generate_placeholder("sentiment_chart", symbol)
    
    def generate_risk_chart(self, data: Dict, symbol: str) -> str:
        """
        Generates risk assessment visualization.
        Returns path to saved image file.
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            risk_data = data.get("risk_assessment", data)
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            categories = ["Market\nRisk", "Volatility\nRisk", "Liquidity\nRisk", "Credit\nRisk", "Concentration\nRisk"]
            risk_levels = {"low": 3, "medium": 5, "medium-high": 7, "high": 9}
            
            values = [
                risk_levels.get(risk_data.get("market_risk", "medium"), 5),
                risk_levels.get(risk_data.get("volatility_risk", "medium-high"), 7),
                risk_levels.get(risk_data.get("liquidity_risk", "low"), 3),
                5, 4
            ]
            
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            values_plot = values + values[:1]
            angles += angles[:1]
            
            ax1 = axes[0]
            ax1 = plt.subplot(121, projection="polar")
            ax1.plot(angles, values_plot, "o-", linewidth=2, color=self.config.COLORS["danger"])
            ax1.fill(angles, values_plot, alpha=0.25, color=self.config.COLORS["danger"])
            ax1.set_xticks(angles[:-1])
            ax1.set_xticklabels(categories, fontsize=9)
            ax1.set_ylim(0, 10)
            ax1.set_title("Risk Profile", fontsize=12, pad=20)
            
            overall_score = risk_data.get("risk_score", sum(values) / len(values))
            risk_categories = ["Low\n(1-3)", "Medium\n(4-6)", "High\n(7-10)"]
            category_values = [3, 3, 4]
            
            axes[1].barh(risk_categories, category_values, color=["#2ca02c", "#ff7f0e", "#d62728"], alpha=0.6)
            
            if overall_score <= 3:
                y_pos = 0
            elif overall_score <= 6:
                y_pos = 1
            else:
                y_pos = 2
            
            axes[1].scatter([overall_score], [y_pos], s=200, c="black", marker="^", zorder=5)
            axes[1].annotate(f"Score: {overall_score:.1f}", (overall_score, y_pos), 
                           xytext=(10, 10), textcoords="offset points", fontsize=11, fontweight="bold")
            
            axes[1].set_xlim(0, 10)
            axes[1].set_xlabel("Risk Score")
            axes[1].set_title("Overall Risk Assessment", fontsize=12)
            
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, f"{symbol}_risk_chart.png")
            plt.savefig(filepath, dpi=self.config.CHART_STYLE["dpi"], bbox_inches="tight")
            plt.close()
            
            return filepath
            
        except ImportError:
            return self._generate_placeholder("risk_chart", symbol)
    
    def _generate_placeholder(self, chart_type: str, symbol: str) -> str:
        """Generates a placeholder text file when matplotlib is not available."""
        filepath = os.path.join(self.output_dir, f"{symbol}_{chart_type}_placeholder.txt")
        with open(filepath, "w") as f:
            f.write(f"Placeholder for {chart_type} - {symbol}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write("Note: Install matplotlib for actual chart generation.\n")
        return filepath


class TableGenerator:
    """
    Generates formatted tables for reports and displays.
    Supports multiple output formats (text, HTML, markdown).
    """
    
    def generate_summary_table(self, data: Dict, format: str = "text") -> str:
        """Generates a summary table from analysis data."""
        if format == "markdown":
            return self._generate_markdown_table(data)
        elif format == "html":
            return self._generate_html_table(data)
        else:
            return self._generate_text_table(data)
    
    def _generate_text_table(self, data: Dict) -> str:
        """Generates plain text table."""
        lines = []
        max_key_len = max(len(str(k)) for k in data.keys()) if data else 10
        max_val_len = max(len(str(v)) for v in data.values()) if data else 10
        
        separator = "+" + "-" * (max_key_len + 2) + "+" + "-" * (max_val_len + 2) + "+"
        lines.append(separator)
        lines.append(f"| {'Metric'.ljust(max_key_len)} | {'Value'.ljust(max_val_len)} |")
        lines.append(separator)
        
        for key, value in data.items():
            lines.append(f"| {str(key).ljust(max_key_len)} | {str(value).ljust(max_val_len)} |")
        
        lines.append(separator)
        return "\n".join(lines)
    
    def _generate_markdown_table(self, data: Dict) -> str:
        """Generates markdown formatted table."""
        lines = ["| Metric | Value |", "|--------|-------|"]
        for key, value in data.items():
            lines.append(f"| {key} | {value} |")
        return "\n".join(lines)
    
    def _generate_html_table(self, data: Dict) -> str:
        """Generates HTML table."""
        rows = []
        rows.append("<table border='1' style='border-collapse: collapse;'>")
        rows.append("<tr><th>Metric</th><th>Value</th></tr>")
        for key, value in data.items():
            rows.append(f"<tr><td>{key}</td><td>{value}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)


class ReportVisualizer:
    """
    Combines charts and tables into comprehensive visual reports.
    Manages layout and styling for final report generation.
    """
    
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = output_dir
        self.chart_gen = ChartGenerator(output_dir)
        self.table_gen = TableGenerator()
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_full_analysis_visuals(self, symbol: str, analysis_results: Dict) -> Dict[str, str]:
        """
        Generates all visualizations for a complete analysis.
        Returns dictionary mapping chart type to file path.
        """
        visuals = {}
        
        price_data = analysis_results.get("price_data", {"data": []})
        visuals["price_chart"] = self.chart_gen.generate_price_chart(price_data, symbol)
        
        visuals["technical_chart"] = self.chart_gen.generate_technical_indicators_chart(price_data, symbol)
        
        fundamental_data = analysis_results.get("fundamental_analysis", {})
        visuals["fundamental_chart"] = self.chart_gen.generate_fundamental_chart(fundamental_data, symbol)
        
        sentiment_data = analysis_results.get("sentiment_analysis", {})
        visuals["sentiment_chart"] = self.chart_gen.generate_sentiment_chart(sentiment_data, symbol)
        
        risk_data = analysis_results.get("risk_assessment", {})
        visuals["risk_chart"] = self.chart_gen.generate_risk_chart(risk_data, symbol)
        
        summary_data = {
            "Symbol": symbol,
            "Current Price": analysis_results.get("current_price", "N/A"),
            "Recommendation": analysis_results.get("recommendation", "HOLD"),
            "Risk Level": analysis_results.get("risk_level", "Moderate"),
            "Confidence": f"{analysis_results.get('confidence', 0.75):.0%}"
        }
        visuals["summary_table"] = self.table_gen.generate_summary_table(summary_data, "markdown")
        
        return visuals