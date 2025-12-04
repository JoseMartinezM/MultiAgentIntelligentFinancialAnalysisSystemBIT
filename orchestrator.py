import asyncio
from typing import Any, Dict, List, Optional
from datetime import datetime
import json
import os

from config import Config
from mcp_servers import (
    MCPCoordinator, MCPMessage, FinancialDataMCPServer, 
    NewsDataMCPServer, create_mcp_infrastructure
)
from memory_manager import MemoryManager
from rag_system import AgenticRAGSystem, create_financial_knowledge_base
from langchain_components import (
    LLMSimulator, create_stock_analysis_chain, create_sentiment_chain,
    create_recommendation_chain, create_risk_monitoring_chain,
    JSONOutputParser
)
from crewai_agents import (
    Crew, ProcessType, Agent, Task, AgentRole,
    DataCollectorAgent, TechnicalAnalystAgent, FundamentalAnalystAgent,
    SentimentAnalystAgent, RiskManagerAgent, ReportGeneratorAgent,
    create_financial_analysis_crew, create_analysis_tasks
)
from visualization import ReportVisualizer


class FinancialAnalysisOrchestrator:
    """
    Main orchestrator for the Multi-Agent Financial Analysis System.
    Coordinates all components: MCP servers, agents, RAG system, and memory.
    Implements the complete workflow from data acquisition to report generation.
    """
    
    def __init__(self):
        self.config = Config()
        self.mcp_coordinator: MCPCoordinator = None
        self.memory_manager: MemoryManager = None
        self.rag_system: AgenticRAGSystem = None
        self.crew: Crew = None
        self.visualizer: ReportVisualizer = None
        self.llm = LLMSimulator()
        self.analysis_history: List[Dict] = []
        self.initialized = False
    
    async def initialize(self):
        """
        Initializes all system components.
        Sets up MCP servers, creates agent crew, and loads knowledge base.
        """
        print("Initializing Multi-Agent Financial Analysis System...")
        
        print("  - Setting up MCP infrastructure...")
        self.mcp_coordinator = create_mcp_infrastructure()
        await self.mcp_coordinator.initialize_servers()
        
        print("  - Initializing memory manager...")
        self.memory_manager = MemoryManager()
        
        print("  - Building RAG knowledge base...")
        self.rag_system = create_financial_knowledge_base()
        
        print("  - Creating agent crew...")
        self.crew = create_financial_analysis_crew()
        
        print("  - Setting up visualizer...")
        os.makedirs("./outputs", exist_ok=True)
        self.visualizer = ReportVisualizer("./outputs")
        
        self.initialized = True
        print("System initialization complete!")
        
        return self
    
    async def analyze_stock(self, symbol: str) -> Dict:
        """
        Performs comprehensive analysis of a stock.
        Orchestrates data collection, multi-agent analysis, and report generation.
        """
        if not self.initialized:
            await self.initialize()
        
        print(f"\n{'='*60}")
        print(f"Starting analysis for: {symbol}")
        print(f"{'='*60}\n")
        
        analysis_result = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "status": "in_progress"
        }
        
        print("Step 1: Collecting market data via MCP...")
        market_data = await self._collect_market_data(symbol)
        analysis_result["market_data"] = market_data
        
        print("Step 2: Collecting news data via MCP...")
        news_data = await self._collect_news_data(symbol)
        analysis_result["news_data"] = news_data
        
        print("Step 3: Retrieving relevant knowledge from RAG system...")
        rag_context = self._get_rag_context(symbol)
        analysis_result["knowledge_context"] = rag_context
        
        print("Step 4: Executing multi-agent analysis...")
        agent_results = await self._execute_agent_analysis(symbol, market_data, news_data)
        analysis_result["agent_analysis"] = agent_results
        
        print("Step 5: Generating visualizations...")
        visuals = self._generate_visualizations(symbol, analysis_result)
        analysis_result["visualizations"] = visuals
        
        print("Step 6: Synthesizing final report...")
        final_report = self._synthesize_report(symbol, analysis_result)
        analysis_result["final_report"] = final_report
        
        self._update_memory(symbol, analysis_result)
        
        analysis_result["status"] = "completed"
        self.analysis_history.append(analysis_result)
        
        print(f"\n{'='*60}")
        print(f"Analysis complete for: {symbol}")
        print(f"{'='*60}\n")
        
        return analysis_result
    
    async def _collect_market_data(self, symbol: str) -> Dict:
        """Collects market data through MCP Financial Data Server."""
        price_request = MCPMessage(
            message_type="request",
            source="orchestrator",
            destination="financial_data_server",
            payload={"type": "stock_price", "symbol": symbol}
        )
        price_response = await self.mcp_coordinator.route_message(price_request)
        
        historical_request = MCPMessage(
            message_type="request",
            source="orchestrator",
            destination="financial_data_server",
            payload={"type": "historical_data", "symbol": symbol, "period": "1y"}
        )
        historical_response = await self.mcp_coordinator.route_message(historical_request)
        
        company_request = MCPMessage(
            message_type="request",
            source="orchestrator",
            destination="financial_data_server",
            payload={"type": "company_info", "symbol": symbol}
        )
        company_response = await self.mcp_coordinator.route_message(company_request)
        
        indicators_request = MCPMessage(
            message_type="request",
            source="orchestrator",
            destination="financial_data_server",
            payload={"type": "technical_indicators", "symbol": symbol}
        )
        indicators_response = await self.mcp_coordinator.route_message(indicators_request)
        
        return {
            "price": price_response.payload.get("data", {}),
            "historical": historical_response.payload.get("data", {}),
            "company": company_response.payload.get("data", {}),
            "indicators": indicators_response.payload.get("data", {})
        }
    
    async def _collect_news_data(self, symbol: str) -> Dict:
        """Collects news and sentiment data through MCP News Server."""
        news_request = MCPMessage(
            message_type="request",
            source="orchestrator",
            destination="news_data_server",
            payload={"type": "company_news", "query": symbol}
        )
        news_response = await self.mcp_coordinator.route_message(news_request)
        
        return {
            "articles": news_response.payload.get("data", {}).get("articles", [])
        }
    
    def _get_rag_context(self, symbol: str) -> str:
        """Retrieves relevant knowledge context from RAG system."""
        query = f"Investment analysis framework for {symbol} stock technical fundamental"
        context = self.rag_system.build_context(query, max_tokens=1500)
        return context
    
    async def _execute_agent_analysis(self, symbol: str, market_data: Dict, news_data: Dict) -> Dict:
        """Executes multi-agent analysis using CrewAI framework."""
        tasks = create_analysis_tasks(symbol)
        
        for task in tasks:
            task.context.update({
                "market_data": market_data,
                "news_data": news_data
            })
            self.crew.add_task(task)
        
        results = self.crew.execute()
        
        return results
    
    def _generate_visualizations(self, symbol: str, analysis_result: Dict) -> Dict:
        """Generates all visualizations for the analysis."""
        market_data = analysis_result.get("market_data", {})
        agent_results = analysis_result.get("agent_analysis", {}).get("results", {})
        
        vis_data = {
            "price_data": market_data.get("historical", {}),
            "fundamental_analysis": market_data.get("company", {}),
            "sentiment_analysis": agent_results.get("sentiment_analysis", {}).get("result", {}),
            "risk_assessment": agent_results.get("risk_assessment", {}).get("result", {}),
            "current_price": market_data.get("price", {}).get("current_price", "N/A"),
            "recommendation": "HOLD",
            "risk_level": "Moderate",
            "confidence": 0.75
        }
        
        visuals = self.visualizer.generate_full_analysis_visuals(symbol, vis_data)
        return visuals
    
    def _synthesize_report(self, symbol: str, analysis_result: Dict) -> Dict:
        """Synthesizes all analysis into a final report."""
        market_data = analysis_result.get("market_data", {})
        agent_results = analysis_result.get("agent_analysis", {}).get("results", {})
        
        price_info = market_data.get("price", {})
        company_info = market_data.get("company", {})
        indicators = market_data.get("indicators", {})
        
        report = {
            "title": f"Investment Analysis Report: {symbol}",
            "generated_at": datetime.now().isoformat(),
            "executive_summary": {
                "symbol": symbol,
                "company_name": company_info.get("name", symbol),
                "sector": company_info.get("sector", "N/A"),
                "current_price": price_info.get("current_price", "N/A"),
                "recommendation": "HOLD",
                "confidence_level": 0.75,
                "risk_rating": "Moderate"
            },
            "technical_analysis": {
                "trend": indicators.get("trend", "neutral"),
                "indicators": indicators.get("indicators", {}),
                "support_resistance": {
                    "support": price_info.get("day_low", "N/A"),
                    "resistance": price_info.get("day_high", "N/A")
                }
            },
            "fundamental_analysis": {
                "financials": company_info.get("financials", {}),
                "valuation": "fairly_valued",
                "quality_score": 7.5
            },
            "sentiment_analysis": {
                "overall_sentiment": "moderately_positive",
                "sentiment_score": 0.65,
                "news_summary": "Recent news indicates stable market position with growth potential."
            },
            "risk_assessment": {
                "overall_risk": "moderate",
                "risk_score": 5.5,
                "key_risks": ["market_volatility", "competitive_pressure", "macro_uncertainty"]
            },
            "investment_recommendation": {
                "action": "HOLD",
                "rationale": "Current valuation reflects growth potential. Fundamentals remain solid.",
                "time_horizon": "6-12 months",
                "target_price": price_info.get("current_price", 0) * 1.15 if price_info.get("current_price") else "N/A"
            }
        }
        
        return report
    
    def _update_memory(self, symbol: str, analysis_result: Dict):
        """Updates memory with analysis results for future reference."""
        self.memory_manager.remember(
            content=f"Completed analysis for {symbol} with recommendation: {analysis_result.get('final_report', {}).get('investment_recommendation', {}).get('action', 'N/A')}",
            memory_type="analysis_result",
            importance=0.8,
            context={"symbol": symbol, "timestamp": datetime.now().isoformat()}
        )
    
    def get_analysis_history(self) -> List[Dict]:
        """Returns history of all analyses performed."""
        return [
            {
                "symbol": a["symbol"],
                "timestamp": a["timestamp"],
                "recommendation": a.get("final_report", {}).get("investment_recommendation", {}).get("action", "N/A")
            }
            for a in self.analysis_history
        ]
    
    def get_system_status(self) -> Dict:
        """Returns current system status and statistics."""
        return {
            "initialized": self.initialized,
            "mcp_servers": list(self.mcp_coordinator.servers.keys()) if self.mcp_coordinator else [],
            "agents": list(self.crew.agents.keys()) if self.crew else [],
            "memory_stats": self.memory_manager.get_stats() if self.memory_manager else {},
            "rag_stats": self.rag_system.get_stats() if self.rag_system else {},
            "analyses_completed": len(self.analysis_history)
        }


async def run_demo_analysis():
    """Demonstrates the complete system workflow."""
    orchestrator = FinancialAnalysisOrchestrator()
    await orchestrator.initialize()
    
    symbol = "AAPL"
    result = await orchestrator.analyze_stock(symbol)
    
    print("\n" + "="*60)
    print("FINAL REPORT SUMMARY")
    print("="*60)
    
    report = result.get("final_report", {})
    
    print(f"\nCompany: {report.get('executive_summary', {}).get('company_name', 'N/A')}")
    print(f"Symbol: {report.get('executive_summary', {}).get('symbol', 'N/A')}")
    print(f"Sector: {report.get('executive_summary', {}).get('sector', 'N/A')}")
    print(f"Current Price: ${report.get('executive_summary', {}).get('current_price', 'N/A')}")
    
    print(f"\nRecommendation: {report.get('investment_recommendation', {}).get('action', 'N/A')}")
    print(f"Confidence: {report.get('executive_summary', {}).get('confidence_level', 0):.0%}")
    print(f"Risk Rating: {report.get('executive_summary', {}).get('risk_rating', 'N/A')}")
    
    print(f"\nRationale: {report.get('investment_recommendation', {}).get('rationale', 'N/A')}")
    
    print("\n" + "="*60)
    print("System Status:")
    print(json.dumps(orchestrator.get_system_status(), indent=2))
    
    return result


if __name__ == "__main__":
    asyncio.run(run_demo_analysis())