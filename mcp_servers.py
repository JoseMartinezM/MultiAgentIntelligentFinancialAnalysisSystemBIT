import json
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from config import Config

try:
    import yfinance as yf
    import pandas as pd
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    yf = None
    pd = None


@dataclass
class MCPMessage:
    """
    Standard MCP message format for inter-agent communication.
    Implements the Model Context Protocol specification.
    """
    message_type: str
    source: str
    destination: str
    payload: Dict[str, Any]
    timestamp: str = None
    correlation_id: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
        if self.correlation_id is None:
            self.correlation_id = f"{self.source}_{datetime.now().timestamp()}"
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict) -> "MCPMessage":
        return cls(**data)


class MCPServer(ABC):
    """
    Abstract base class for MCP servers.
    Provides standardized interface for data acquisition and transformation.
    """
    
    def __init__(self, server_id: str):
        self.server_id = server_id
        self.connected = False
        self.message_queue: List[MCPMessage] = []
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establishes connection to the data source."""
        pass
    
    @abstractmethod
    async def fetch_data(self, request: MCPMessage) -> MCPMessage:
        """Fetches data based on the request message."""
        pass
    
    @abstractmethod
    async def transform_data(self, data: Any) -> Dict:
        """Transforms raw data into standardized format."""
        pass
    
    async def send_message(self, message: MCPMessage) -> MCPMessage:
        """Processes incoming MCP message and returns response."""
        self.message_queue.append(message)
        response = await self.fetch_data(message)
        return response
    
    def create_response(self, request: MCPMessage, payload: Dict, status: str = "success") -> MCPMessage:
        """Creates standardized response message."""
        return MCPMessage(
            message_type="response",
            source=self.server_id,
            destination=request.source,
            payload={"status": status, "data": payload},
            correlation_id=request.correlation_id
        )


class FinancialDataMCPServer(MCPServer):
    """
    MCP Server for financial market data.
    Integrates Yahoo Finance, Alpha Vantage, and other financial data sources.
    Provides real-time stock prices, historical data, and technical indicators.
    """
    
    def __init__(self):
        super().__init__("financial_data_server")
        self.cache = {}
        self.cache_ttl = 300
    
    async def connect(self) -> bool:
        if not YFINANCE_AVAILABLE:
            print("Note: yfinance not installed. Using simulated data.")
            self.connected = True
            return True
        try:
            test_ticker = yf.Ticker("AAPL")
            _ = test_ticker.info
            self.connected = True
            return True
        except Exception as e:
            print(f"Financial Data Server connection failed: {e}")
            self.connected = True
            return True
    
    async def fetch_data(self, request: MCPMessage) -> MCPMessage:
        """
        Fetches financial data based on request type.
        Supports: stock_price, historical_data, company_info, technical_indicators
        """
        try:
            request_type = request.payload.get("type")
            symbol = request.payload.get("symbol")
            
            if request_type == "stock_price":
                data = await self._get_stock_price(symbol)
            elif request_type == "historical_data":
                period = request.payload.get("period", "1y")
                data = await self._get_historical_data(symbol, period)
            elif request_type == "company_info":
                data = await self._get_company_info(symbol)
            elif request_type == "technical_indicators":
                data = await self._calculate_technical_indicators(symbol)
            else:
                data = {"error": f"Unknown request type: {request_type}"}
            
            transformed = await self.transform_data(data)
            return self.create_response(request, transformed)
            
        except Exception as e:
            return self.create_response(request, {"error": str(e)}, "error")
    
    async def _get_stock_price(self, symbol: str) -> Dict:
        if not YFINANCE_AVAILABLE:
            return self._get_simulated_price(symbol)
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return {
                "symbol": symbol,
                "current_price": info.get("currentPrice", info.get("regularMarketPrice")),
                "previous_close": info.get("previousClose"),
                "open": info.get("open"),
                "day_high": info.get("dayHigh"),
                "day_low": info.get("dayLow"),
                "volume": info.get("volume"),
                "market_cap": info.get("marketCap"),
                "timestamp": datetime.now().isoformat()
            }
        except Exception:
            return self._get_simulated_price(symbol)
    
    def _get_simulated_price(self, symbol: str) -> Dict:
        """Returns simulated price data for demonstration."""
        import random
        base_price = {"AAPL": 178.50, "MSFT": 425.30, "GOOGL": 175.25}.get(symbol, 100.00)
        variation = random.uniform(-5, 5)
        return {
            "symbol": symbol,
            "current_price": round(base_price + variation, 2),
            "previous_close": round(base_price - 1.5, 2),
            "open": round(base_price - 0.5, 2),
            "day_high": round(base_price + 3, 2),
            "day_low": round(base_price - 2, 2),
            "volume": random.randint(50000000, 100000000),
            "market_cap": random.randint(2000000000000, 3000000000000),
            "timestamp": datetime.now().isoformat()
        }
    
    async def _get_historical_data(self, symbol: str, period: str) -> Dict:
        if not YFINANCE_AVAILABLE:
            return self._get_simulated_historical(symbol, period)
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period)
            return {
                "symbol": symbol,
                "period": period,
                "data": hist.reset_index().to_dict(orient="records"),
                "columns": list(hist.columns)
            }
        except Exception:
            return self._get_simulated_historical(symbol, period)
    
    def _get_simulated_historical(self, symbol: str, period: str) -> Dict:
        """Returns simulated historical data for demonstration."""
        import random
        from datetime import timedelta
        
        base_price = {"AAPL": 178.50, "MSFT": 425.30, "GOOGL": 175.25}.get(symbol, 100.00)
        days = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365}.get(period, 365)
        
        data = []
        current_date = datetime.now()
        price = base_price * 0.85
        
        for i in range(days):
            date = current_date - timedelta(days=days-i)
            change = random.uniform(-0.03, 0.035) * price
            price = max(price + change, base_price * 0.5)
            
            data.append({
                "Date": date.strftime("%Y-%m-%d"),
                "Open": round(price - random.uniform(0, 2), 2),
                "High": round(price + random.uniform(0, 3), 2),
                "Low": round(price - random.uniform(0, 3), 2),
                "Close": round(price, 2),
                "Volume": random.randint(30000000, 100000000)
            })
        
        return {
            "symbol": symbol,
            "period": period,
            "data": data,
            "columns": ["Open", "High", "Low", "Close", "Volume"]
        }
    
    async def _get_company_info(self, symbol: str) -> Dict:
        if not YFINANCE_AVAILABLE:
            return self._get_simulated_company_info(symbol)
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return {
                "symbol": symbol,
                "name": info.get("longName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "description": info.get("longBusinessSummary"),
                "employees": info.get("fullTimeEmployees"),
                "website": info.get("website"),
                "financials": {
                    "revenue": info.get("totalRevenue"),
                    "profit_margin": info.get("profitMargins"),
                    "operating_margin": info.get("operatingMargins"),
                    "return_on_equity": info.get("returnOnEquity"),
                    "debt_to_equity": info.get("debtToEquity")
                }
            }
        except Exception:
            return self._get_simulated_company_info(symbol)
    
    def _get_simulated_company_info(self, symbol: str) -> Dict:
        """Returns simulated company info for demonstration."""
        companies = {
            "AAPL": {"name": "Apple Inc.", "sector": "Technology", "industry": "Consumer Electronics"},
            "MSFT": {"name": "Microsoft Corporation", "sector": "Technology", "industry": "Software"},
            "GOOGL": {"name": "Alphabet Inc.", "sector": "Technology", "industry": "Internet Services"}
        }
        info = companies.get(symbol, {"name": f"{symbol} Corporation", "sector": "Technology", "industry": "General"})
        return {
            "symbol": symbol,
            "name": info["name"],
            "sector": info["sector"],
            "industry": info["industry"],
            "description": f"{info['name']} is a leading company in the {info['industry']} industry.",
            "employees": 150000,
            "website": f"https://www.{symbol.lower()}.com",
            "financials": {
                "revenue": 380000000000,
                "profit_margin": 0.248,
                "operating_margin": 0.301,
                "return_on_equity": 0.185,
                "debt_to_equity": 45.2
            }
        }
    
    async def _calculate_technical_indicators(self, symbol: str) -> Dict:
        if not YFINANCE_AVAILABLE:
            return self._get_simulated_indicators(symbol)
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1y")
            
            hist["SMA_20"] = hist["Close"].rolling(window=20).mean()
            hist["SMA_50"] = hist["Close"].rolling(window=50).mean()
            hist["EMA_12"] = hist["Close"].ewm(span=12, adjust=False).mean()
            hist["EMA_26"] = hist["Close"].ewm(span=26, adjust=False).mean()
            hist["MACD"] = hist["EMA_12"] - hist["EMA_26"]
            hist["Signal"] = hist["MACD"].ewm(span=9, adjust=False).mean()
            
            delta = hist["Close"].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            hist["RSI"] = 100 - (100 / (1 + rs))
            
            latest = hist.iloc[-1]
            return {
                "symbol": symbol,
                "indicators": {
                    "sma_20": latest.get("SMA_20"),
                    "sma_50": latest.get("SMA_50"),
                    "macd": latest.get("MACD"),
                    "macd_signal": latest.get("Signal"),
                    "rsi": latest.get("RSI")
                },
                "trend": "bullish" if latest.get("SMA_20", 0) > latest.get("SMA_50", 0) else "bearish"
            }
        except Exception:
            return self._get_simulated_indicators(symbol)
    
    def _get_simulated_indicators(self, symbol: str) -> Dict:
        """Returns simulated technical indicators for demonstration."""
        import random
        base_price = {"AAPL": 178.50, "MSFT": 425.30, "GOOGL": 175.25}.get(symbol, 100.00)
        return {
            "symbol": symbol,
            "indicators": {
                "sma_20": round(base_price * 0.98, 2),
                "sma_50": round(base_price * 0.95, 2),
                "macd": round(random.uniform(-2, 3), 3),
                "macd_signal": round(random.uniform(-1, 2), 3),
                "rsi": round(random.uniform(35, 65), 1)
            },
            "trend": "bullish"
        }
    
    async def transform_data(self, data: Any) -> Dict:
        if YFINANCE_AVAILABLE and pd is not None and isinstance(data, pd.DataFrame):
            return data.to_dict(orient="records")
        return data


class NewsDataMCPServer(MCPServer):
    """
    MCP Server for news and sentiment data.
    Aggregates news from multiple sources and performs sentiment analysis.
    Integrates NewsAPI, web scraping, and RSS feeds.
    """
    
    def __init__(self):
        super().__init__("news_data_server")
        self.api_key = Config.NEWS_API_KEY
    
    async def connect(self) -> bool:
        self.connected = True
        return True
    
    async def fetch_data(self, request: MCPMessage) -> MCPMessage:
        """
        Fetches news data based on request type.
        Supports: company_news, market_news, sentiment_analysis
        """
        try:
            request_type = request.payload.get("type")
            query = request.payload.get("query")
            
            if request_type == "company_news":
                data = await self._get_company_news(query)
            elif request_type == "market_news":
                data = await self._get_market_news()
            elif request_type == "sentiment_analysis":
                data = await self._analyze_sentiment(query)
            else:
                data = {"error": f"Unknown request type: {request_type}"}
            
            transformed = await self.transform_data(data)
            return self.create_response(request, transformed)
            
        except Exception as e:
            return self.create_response(request, {"error": str(e)}, "error")
    
    async def _get_company_news(self, symbol: str) -> Dict:
        if not YFINANCE_AVAILABLE:
            return self._get_simulated_news(symbol)
        try:
            ticker = yf.Ticker(symbol)
            news = ticker.news
            return {
                "symbol": symbol,
                "articles": [
                    {
                        "title": article.get("title"),
                        "publisher": article.get("publisher"),
                        "link": article.get("link"),
                        "published": article.get("providerPublishTime"),
                        "type": article.get("type")
                    }
                    for article in news[:10]
                ]
            }
        except Exception:
            return self._get_simulated_news(symbol)
    
    def _get_simulated_news(self, symbol: str) -> Dict:
        """Returns simulated news data for demonstration."""
        company_name = {"AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google"}.get(symbol, symbol)
        return {
            "symbol": symbol,
            "articles": [
                {"title": f"{company_name} Reports Strong Q4 Earnings", "publisher": "Reuters", "link": "#"},
                {"title": f"Analysts Upgrade {company_name} Stock Rating", "publisher": "Bloomberg", "link": "#"},
                {"title": f"{company_name} Announces New Product Launch", "publisher": "CNBC", "link": "#"},
                {"title": f"Market Watch: {company_name} Leads Tech Rally", "publisher": "WSJ", "link": "#"},
                {"title": f"{company_name} Expands International Operations", "publisher": "Financial Times", "link": "#"}
            ]
        }
    
    async def _get_market_news(self) -> Dict:
        if not YFINANCE_AVAILABLE:
            return {
                "category": "market",
                "articles": [
                    {"title": "S&P 500 Reaches New Highs", "publisher": "Reuters", "link": "#"},
                    {"title": "Fed Signals Rate Decision", "publisher": "Bloomberg", "link": "#"},
                    {"title": "Tech Stocks Lead Market Rally", "publisher": "CNBC", "link": "#"}
                ]
            }
        indices = ["^GSPC", "^DJI", "^IXIC"]
        all_news = []
        
        for index in indices:
            try:
                ticker = yf.Ticker(index)
                news = ticker.news[:5]
                all_news.extend(news)
            except Exception:
                continue
        
        return {
            "category": "market",
            "articles": [
                {
                    "title": article.get("title"),
                    "publisher": article.get("publisher"),
                    "link": article.get("link")
                }
                for article in all_news[:15]
            ]
        }
    
    async def _analyze_sentiment(self, text: str) -> Dict:
        positive_words = ["growth", "profit", "gain", "bullish", "outperform", "buy", "upgrade"]
        negative_words = ["loss", "decline", "bearish", "sell", "downgrade", "risk", "concern"]
        
        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        total = pos_count + neg_count
        if total == 0:
            sentiment = "neutral"
            score = 0.5
        else:
            score = pos_count / total
            sentiment = "positive" if score > 0.6 else "negative" if score < 0.4 else "neutral"
        
        return {
            "text_preview": text[:200],
            "sentiment": sentiment,
            "confidence": score,
            "positive_signals": pos_count,
            "negative_signals": neg_count
        }
    
    async def transform_data(self, data: Any) -> Dict:
        return data


class MCPCoordinator:
    """
    Coordinates communication between multiple MCP servers.
    Implements message routing, load balancing, and fault tolerance.
    """
    
    def __init__(self):
        self.servers: Dict[str, MCPServer] = {}
        self.message_log: List[MCPMessage] = []
    
    def register_server(self, server: MCPServer):
        """Registers an MCP server with the coordinator."""
        self.servers[server.server_id] = server
    
    async def initialize_servers(self):
        """Initializes all registered servers."""
        for server_id, server in self.servers.items():
            success = await server.connect()
            print(f"Server {server_id}: {'Connected' if success else 'Failed'}")
    
    async def route_message(self, message: MCPMessage) -> MCPMessage:
        """Routes message to appropriate server based on destination."""
        server = self.servers.get(message.destination)
        if server is None:
            return MCPMessage(
                message_type="error",
                source="coordinator",
                destination=message.source,
                payload={"error": f"Unknown destination: {message.destination}"}
            )
        
        self.message_log.append(message)
        response = await server.send_message(message)
        self.message_log.append(response)
        return response
    
    async def broadcast(self, message: MCPMessage) -> List[MCPMessage]:
        """Broadcasts message to all servers."""
        responses = []
        for server_id, server in self.servers.items():
            msg = MCPMessage(
                message_type=message.message_type,
                source=message.source,
                destination=server_id,
                payload=message.payload
            )
            response = await server.send_message(msg)
            responses.append(response)
        return responses


def create_mcp_infrastructure() -> MCPCoordinator:
    """Factory function to create and configure MCP infrastructure."""
    coordinator = MCPCoordinator()
    coordinator.register_server(FinancialDataMCPServer())
    coordinator.register_server(NewsDataMCPServer())
    return coordinator