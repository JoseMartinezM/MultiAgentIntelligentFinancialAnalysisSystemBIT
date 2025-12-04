#!/usr/bin/env python3
"""
Multi-Agent Intelligent Financial Analysis System
================================================

This is the main entry point for the Multi-Agent Financial Analysis System.
The system demonstrates a comprehensive implementation of:
- Multi-Agent Architecture using CrewAI patterns
- MCP (Model Context Protocol) for data integration
- Agentic RAG for knowledge retrieval
- Memory Management for context persistence
- LangChain components for LLM orchestration

Usage:
    python main.py [symbol]
    
    symbol: Stock symbol to analyze (default: AAPL)

Example:
    python main.py MSFT
    python main.py GOOGL
"""

import asyncio
import sys
import json
from datetime import datetime

from orchestrator import FinancialAnalysisOrchestrator
from config import Config


def print_banner():
    """Prints the system banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║     Multi-Agent Intelligent Financial Analysis System                        ║
║     ─────────────────────────────────────────────────                        ║
║                                                                              ║
║     Built with: LangChain + CrewAI + MCP Protocol                            ║
║     Beijing Institute of Technology - Big Data Analytics Course              ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_section(title: str):
    """Prints a formatted section header."""
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def format_price(price) -> str:
    """Formats price for display."""
    if price is None or price == "N/A":
        return "N/A"
    try:
        return f"${float(price):,.2f}"
    except (ValueError, TypeError):
        return str(price)


def format_percent(value) -> str:
    """Formats percentage for display."""
    if value is None or value == "N/A":
        return "N/A"
    try:
        return f"{float(value):.1%}"
    except (ValueError, TypeError):
        return str(value)


async def run_analysis(symbol: str):
    """
    Executes the complete financial analysis workflow for a given stock symbol.
    Coordinates all system components and generates comprehensive output.
    """
    print_banner()
    
    print_section("System Initialization")
    Config.validate()
    
    orchestrator = FinancialAnalysisOrchestrator()
    await orchestrator.initialize()
    
    print_section(f"Analyzing: {symbol}")
    result = await orchestrator.analyze_stock(symbol)
    
    print_section("Analysis Results")
    
    report = result.get("final_report", {})
    exec_summary = report.get("executive_summary", {})
    tech_analysis = report.get("technical_analysis", {})
    fund_analysis = report.get("fundamental_analysis", {})
    sentiment = report.get("sentiment_analysis", {})
    risk = report.get("risk_assessment", {})
    recommendation = report.get("investment_recommendation", {})
    
    print("\n  EXECUTIVE SUMMARY")
    print(f"  {'─'*40}")
    print(f"  Company:        {exec_summary.get('company_name', 'N/A')}")
    print(f"  Symbol:         {exec_summary.get('symbol', 'N/A')}")
    print(f"  Sector:         {exec_summary.get('sector', 'N/A')}")
    print(f"  Current Price:  {format_price(exec_summary.get('current_price'))}")
    print(f"  Recommendation: {exec_summary.get('recommendation', 'N/A')}")
    print(f"  Confidence:     {format_percent(exec_summary.get('confidence_level'))}")
    print(f"  Risk Rating:    {exec_summary.get('risk_rating', 'N/A')}")
    
    print("\n  TECHNICAL ANALYSIS")
    print(f"  {'─'*40}")
    print(f"  Trend:          {tech_analysis.get('trend', 'N/A')}")
    indicators = tech_analysis.get('indicators', {})
    if indicators:
        print(f"  RSI:            {indicators.get('rsi', 'N/A')}")
        print(f"  MACD:           {indicators.get('macd', 'N/A')}")
        print(f"  SMA 20:         {format_price(indicators.get('sma_20'))}")
        print(f"  SMA 50:         {format_price(indicators.get('sma_50'))}")
    support_res = tech_analysis.get('support_resistance', {})
    print(f"  Support:        {format_price(support_res.get('support'))}")
    print(f"  Resistance:     {format_price(support_res.get('resistance'))}")
    
    print("\n  FUNDAMENTAL ANALYSIS")
    print(f"  {'─'*40}")
    print(f"  Valuation:      {fund_analysis.get('valuation', 'N/A')}")
    print(f"  Quality Score:  {fund_analysis.get('quality_score', 'N/A')}/10")
    financials = fund_analysis.get('financials', {})
    if financials:
        print(f"  Revenue:        {financials.get('revenue', 'N/A')}")
        print(f"  Profit Margin:  {financials.get('profit_margin', 'N/A')}")
        print(f"  ROE:            {financials.get('return_on_equity', 'N/A')}")
    
    print("\n  SENTIMENT ANALYSIS")
    print(f"  {'─'*40}")
    print(f"  Overall:        {sentiment.get('overall_sentiment', 'N/A')}")
    print(f"  Score:          {format_percent(sentiment.get('sentiment_score'))}")
    print(f"  Summary:        {sentiment.get('news_summary', 'N/A')[:60]}...")
    
    print("\n  RISK ASSESSMENT")
    print(f"  {'─'*40}")
    print(f"  Overall Risk:   {risk.get('overall_risk', 'N/A')}")
    print(f"  Risk Score:     {risk.get('risk_score', 'N/A')}/10")
    key_risks = risk.get('key_risks', [])
    if key_risks:
        print(f"  Key Risks:      {', '.join(key_risks[:3])}")
    
    print("\n  INVESTMENT RECOMMENDATION")
    print(f"  {'─'*40}")
    print(f"  Action:         {recommendation.get('action', 'N/A')}")
    print(f"  Time Horizon:   {recommendation.get('time_horizon', 'N/A')}")
    print(f"  Target Price:   {format_price(recommendation.get('target_price'))}")
    print(f"  Rationale:      {recommendation.get('rationale', 'N/A')}")
    
    print_section("Generated Visualizations")
    visuals = result.get("visualizations", {})
    for chart_type, filepath in visuals.items():
        if filepath and not filepath.endswith(".txt"):
            print(f"  ✓ {chart_type}: {filepath}")
        elif filepath:
            print(f"  ○ {chart_type}: {filepath} (placeholder)")
    
    print_section("System Statistics")
    status = orchestrator.get_system_status()
    print(f"  MCP Servers:      {len(status.get('mcp_servers', []))}")
    print(f"  Active Agents:    {len(status.get('agents', []))}")
    print(f"  Analyses Done:    {status.get('analyses_completed', 0)}")
    
    memory_stats = status.get("memory_stats", {})
    print(f"  Memory Items:     {memory_stats.get('short_term_items', 0)} short-term")
    
    rag_stats = status.get("rag_stats", {})
    print(f"  RAG Documents:    {rag_stats.get('documents_indexed', 0)}")
    print(f"  RAG Queries:      {rag_stats.get('queries_processed', 0)}")
    
    output_file = f"./outputs/{symbol}_analysis_report.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Full report saved to: {output_file}")
    
    print_section("Analysis Complete")
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Symbol: {symbol}")
    print(f"  Recommendation: {recommendation.get('action', 'N/A')}")
    print()
    
    return result


def main():
    """Main entry point for the application."""
    symbol = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    symbol = symbol.upper()
    
    try:
        result = asyncio.run(run_analysis(symbol))
        return 0
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        return 1
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())