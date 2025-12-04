from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import asyncio
import json
from config import Config
from langchain_components import LLMSimulator, JSONOutputParser


class AgentRole(Enum):
    """Enumeration of agent roles in the multi-agent system."""
    DATA_COLLECTOR = "data_collector"
    TECHNICAL_ANALYST = "technical_analyst"
    FUNDAMENTAL_ANALYST = "fundamental_analyst"
    SENTIMENT_ANALYST = "sentiment_analyst"
    RISK_MANAGER = "risk_manager"
    REPORT_GENERATOR = "report_generator"
    COORDINATOR = "coordinator"


@dataclass
class AgentConfig:
    """Configuration for an individual agent."""
    role: AgentRole
    goal: str
    backstory: str
    tools: List[str] = field(default_factory=list)
    allow_delegation: bool = False
    verbose: bool = True
    max_iterations: int = 10
    memory: bool = True


@dataclass
class Task:
    """
    Represents a task to be executed by an agent.
    Contains description, expected output, and execution parameters.
    """
    task_id: str
    description: str
    expected_output: str
    agent_role: AgentRole
    context: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    async_execution: bool = False
    output_format: str = "json"
    status: str = "pending"
    result: Any = None
    started_at: str = None
    completed_at: str = None
    
    def mark_started(self):
        self.status = "running"
        self.started_at = datetime.now().isoformat()
    
    def mark_completed(self, result: Any):
        self.status = "completed"
        self.result = result
        self.completed_at = datetime.now().isoformat()
    
    def mark_failed(self, error: str):
        self.status = "failed"
        self.result = {"error": error}
        self.completed_at = datetime.now().isoformat()


class Agent:
    """
    Base agent class implementing core agent functionality.
    Handles task execution, tool usage, and inter-agent communication.
    """
    
    def __init__(self, config: AgentConfig, llm: LLMSimulator = None):
        self.config = config
        self.llm = llm or LLMSimulator()
        self.task_history: List[Task] = []
        self.messages: List[Dict] = []
        self.state: Dict[str, Any] = {}
    
    @property
    def role(self) -> AgentRole:
        return self.config.role
    
    def execute_task(self, task: Task) -> Dict:
        """
        Executes a task and returns the result.
        Generates appropriate response based on agent role.
        """
        task.mark_started()
        
        try:
            prompt = self._build_prompt(task)
            response = self.llm.invoke(prompt)
            
            parser = JSONOutputParser()
            parsed_result = parser.parse(response)
            
            task.mark_completed(parsed_result)
            self.task_history.append(task)
            
            return {
                "status": "success",
                "task_id": task.task_id,
                "result": parsed_result,
                "agent": self.config.role.value
            }
            
        except Exception as e:
            task.mark_failed(str(e))
            return {
                "status": "error",
                "task_id": task.task_id,
                "error": str(e),
                "agent": self.config.role.value
            }
    
    def _build_prompt(self, task: Task) -> str:
        """Builds execution prompt from task and agent context."""
        return f"""Role: {self.config.role.value}
Goal: {self.config.goal}
Background: {self.config.backstory}

Task: {task.description}

Context:
{json.dumps(task.context, indent=2)}

Expected Output Format: {task.expected_output}

Provide your analysis in valid JSON format."""
    
    def receive_message(self, message: Dict):
        """Receives message from another agent."""
        self.messages.append({
            "received_at": datetime.now().isoformat(),
            **message
        })
    
    def send_message(self, recipient: "Agent", content: Dict):
        """Sends message to another agent."""
        message = {
            "from": self.config.role.value,
            "to": recipient.config.role.value,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        recipient.receive_message(message)
        return message
    
    def get_state(self) -> Dict:
        """Returns current agent state."""
        return {
            "role": self.config.role.value,
            "tasks_completed": len([t for t in self.task_history if t.status == "completed"]),
            "tasks_failed": len([t for t in self.task_history if t.status == "failed"]),
            "messages_received": len(self.messages),
            "state": self.state
        }


class DataCollectorAgent(Agent):
    """
    Agent responsible for collecting financial data from multiple sources.
    Aggregates market data, news, and alternative data.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.DATA_COLLECTOR,
            goal="Collect comprehensive financial data from multiple sources",
            backstory="Expert data engineer with experience in financial data pipelines",
            tools=["yahoo_finance", "news_api", "sec_filings"],
            allow_delegation=False
        )
        super().__init__(config, llm)
    
    def collect_market_data(self, symbols: List[str]) -> Dict:
        """Collects market data for given symbols."""
        return {
            "symbols": symbols,
            "data_type": "market_data",
            "timestamp": datetime.now().isoformat(),
            "status": "collected"
        }
    
    def collect_news(self, query: str) -> Dict:
        """Collects relevant news articles."""
        return {
            "query": query,
            "data_type": "news",
            "articles_count": 10,
            "timestamp": datetime.now().isoformat()
        }


class TechnicalAnalystAgent(Agent):
    """
    Agent specialized in technical analysis.
    Analyzes price patterns, indicators, and chart formations.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.TECHNICAL_ANALYST,
            goal="Provide accurate technical analysis and identify trading signals",
            backstory="Chartered Market Technician with 15 years of experience",
            tools=["technical_indicators", "chart_patterns"],
            allow_delegation=True
        )
        super().__init__(config, llm)
    
    def analyze_indicators(self, data: Dict) -> Dict:
        """Analyzes technical indicators."""
        return {
            "trend": "bullish",
            "support": 145.50,
            "resistance": 158.25,
            "signals": ["MACD crossover", "RSI neutral"],
            "recommendation": "hold"
        }


class FundamentalAnalystAgent(Agent):
    """
    Agent specialized in fundamental analysis.
    Evaluates company financials, industry position, and valuation.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.FUNDAMENTAL_ANALYST,
            goal="Evaluate company fundamentals and intrinsic value",
            backstory="CFA charterholder with equity research background",
            tools=["financial_statements", "valuation_models"],
            allow_delegation=True
        )
        super().__init__(config, llm)
    
    def analyze_financials(self, data: Dict) -> Dict:
        """Analyzes company financials."""
        return {
            "valuation": "fairly_valued",
            "pe_ratio": 22.5,
            "growth_rate": "12%",
            "moat": "strong",
            "quality_score": 7.5
        }


class SentimentAnalystAgent(Agent):
    """
    Agent specialized in sentiment analysis.
    Analyzes news, social media, and market sentiment.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.SENTIMENT_ANALYST,
            goal="Gauge market sentiment from multiple data sources",
            backstory="NLP specialist with focus on financial text analysis",
            tools=["sentiment_analyzer", "social_media_scraper"],
            allow_delegation=False
        )
        super().__init__(config, llm)
    
    def analyze_sentiment(self, content: str) -> Dict:
        """Analyzes sentiment of given content."""
        return {
            "sentiment": "positive",
            "score": 0.72,
            "confidence": 0.85,
            "key_themes": ["earnings", "growth", "innovation"]
        }


class RiskManagerAgent(Agent):
    """
    Agent responsible for risk assessment and monitoring.
    Evaluates portfolio risk, market risk, and provides risk mitigation strategies.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.RISK_MANAGER,
            goal="Identify and quantify investment risks",
            backstory="FRM certified risk professional with institutional experience",
            tools=["risk_calculator", "var_model", "stress_test"],
            allow_delegation=True
        )
        super().__init__(config, llm)
    
    def assess_risk(self, position: Dict) -> Dict:
        """Assesses risk for a given position."""
        return {
            "risk_score": 5.5,
            "var_95": 2500,
            "max_drawdown": "15%",
            "sharpe_ratio": 1.2,
            "risk_factors": ["market", "volatility", "liquidity"]
        }


class ReportGeneratorAgent(Agent):
    """
    Agent responsible for generating investment reports.
    Synthesizes analysis from all agents into comprehensive reports.
    """
    
    def __init__(self, llm: LLMSimulator = None):
        config = AgentConfig(
            role=AgentRole.REPORT_GENERATOR,
            goal="Generate clear and actionable investment reports",
            backstory="Financial writer with experience in institutional research",
            tools=["report_template", "visualization"],
            allow_delegation=False
        )
        super().__init__(config, llm)
    
    def generate_report(self, analyses: Dict) -> Dict:
        """Generates comprehensive report from analyses."""
        return {
            "title": "Investment Analysis Report",
            "date": datetime.now().isoformat(),
            "sections": ["executive_summary", "technical", "fundamental", "sentiment", "risk", "recommendation"],
            "recommendation": "HOLD",
            "confidence": 0.75
        }


class ProcessType(Enum):
    """Enumeration of task execution process types."""
    SEQUENTIAL = "sequential"
    HIERARCHICAL = "hierarchical"
    PARALLEL = "parallel"


class Crew:
    """
    Manages a crew of agents and orchestrates task execution.
    Implements different process types for task coordination.
    """
    
    def __init__(self, agents: List[Agent], process: ProcessType = ProcessType.SEQUENTIAL):
        self.agents = {agent.role: agent for agent in agents}
        self.process = process
        self.tasks: List[Task] = []
        self.execution_log: List[Dict] = []
        self.coordinator = self.agents.get(AgentRole.COORDINATOR)
    
    def add_task(self, task: Task):
        """Adds a task to the crew's task queue."""
        self.tasks.append(task)
    
    def get_agent(self, role: AgentRole) -> Optional[Agent]:
        """Gets an agent by role."""
        return self.agents.get(role)
    
    def execute(self) -> Dict:
        """
        Executes all tasks according to the defined process.
        Returns aggregated results from all agents.
        """
        if self.process == ProcessType.SEQUENTIAL:
            return self._execute_sequential()
        elif self.process == ProcessType.HIERARCHICAL:
            return self._execute_hierarchical()
        elif self.process == ProcessType.PARALLEL:
            return self._execute_parallel()
        else:
            raise ValueError(f"Unknown process type: {self.process}")
    
    def _execute_sequential(self) -> Dict:
        """Executes tasks sequentially in order."""
        results = {}
        
        for task in self.tasks:
            agent = self.agents.get(task.agent_role)
            if agent is None:
                results[task.task_id] = {"error": f"No agent for role {task.agent_role}"}
                continue
            
            for dep_id in task.dependencies:
                if dep_id in results:
                    task.context[f"dep_{dep_id}"] = results[dep_id]
            
            result = agent.execute_task(task)
            results[task.task_id] = result
            
            self.execution_log.append({
                "task_id": task.task_id,
                "agent": task.agent_role.value,
                "status": result["status"],
                "timestamp": datetime.now().isoformat()
            })
        
        return {
            "process": "sequential",
            "tasks_executed": len(self.tasks),
            "results": results
        }
    
    def _execute_hierarchical(self) -> Dict:
        """Executes tasks with coordinator delegation."""
        if not self.coordinator:
            return self._execute_sequential()
        
        results = {}
        
        for task in self.tasks:
            agent = self.agents.get(task.agent_role)
            if agent is None:
                continue
            
            self.coordinator.send_message(agent, {
                "type": "task_assignment",
                "task_id": task.task_id
            })
            
            result = agent.execute_task(task)
            results[task.task_id] = result
            
            agent.send_message(self.coordinator, {
                "type": "task_completion",
                "task_id": task.task_id,
                "result_summary": result.get("status")
            })
        
        return {
            "process": "hierarchical",
            "coordinator": self.coordinator.role.value,
            "tasks_executed": len(self.tasks),
            "results": results
        }
    
    def _execute_parallel(self) -> Dict:
        """Simulates parallel task execution."""
        results = {}
        
        independent_tasks = [t for t in self.tasks if not t.dependencies]
        dependent_tasks = [t for t in self.tasks if t.dependencies]
        
        for task in independent_tasks:
            agent = self.agents.get(task.agent_role)
            if agent:
                results[task.task_id] = agent.execute_task(task)
        
        for task in dependent_tasks:
            for dep_id in task.dependencies:
                if dep_id in results:
                    task.context[f"dep_{dep_id}"] = results[dep_id]
            
            agent = self.agents.get(task.agent_role)
            if agent:
                results[task.task_id] = agent.execute_task(task)
        
        return {
            "process": "parallel",
            "independent_tasks": len(independent_tasks),
            "dependent_tasks": len(dependent_tasks),
            "results": results
        }
    
    def get_execution_summary(self) -> Dict:
        """Returns summary of crew execution."""
        return {
            "total_agents": len(self.agents),
            "total_tasks": len(self.tasks),
            "completed_tasks": len([t for t in self.tasks if t.status == "completed"]),
            "failed_tasks": len([t for t in self.tasks if t.status == "failed"]),
            "execution_log": self.execution_log[-10:]
        }


def create_financial_analysis_crew() -> Crew:
    """
    Factory function to create a complete financial analysis crew.
    Includes all specialized agents configured for collaboration.
    """
    agents = [
        DataCollectorAgent(),
        TechnicalAnalystAgent(),
        FundamentalAnalystAgent(),
        SentimentAnalystAgent(),
        RiskManagerAgent(),
        ReportGeneratorAgent()
    ]
    
    return Crew(agents, ProcessType.SEQUENTIAL)


def create_analysis_tasks(symbol: str) -> List[Task]:
    """Creates a complete set of analysis tasks for a given stock symbol."""
    return [
        Task(
            task_id="collect_data",
            description=f"Collect comprehensive market data for {symbol}",
            expected_output="JSON with price data, company info, and news",
            agent_role=AgentRole.DATA_COLLECTOR,
            context={"symbol": symbol}
        ),
        Task(
            task_id="technical_analysis",
            description=f"Perform technical analysis on {symbol}",
            expected_output="JSON with indicators, signals, and trend analysis",
            agent_role=AgentRole.TECHNICAL_ANALYST,
            dependencies=["collect_data"]
        ),
        Task(
            task_id="fundamental_analysis",
            description=f"Analyze fundamentals of {symbol}",
            expected_output="JSON with valuation metrics and quality assessment",
            agent_role=AgentRole.FUNDAMENTAL_ANALYST,
            dependencies=["collect_data"]
        ),
        Task(
            task_id="sentiment_analysis",
            description=f"Analyze market sentiment for {symbol}",
            expected_output="JSON with sentiment scores and key themes",
            agent_role=AgentRole.SENTIMENT_ANALYST,
            dependencies=["collect_data"]
        ),
        Task(
            task_id="risk_assessment",
            description=f"Assess investment risks for {symbol}",
            expected_output="JSON with risk scores and factors",
            agent_role=AgentRole.RISK_MANAGER,
            dependencies=["technical_analysis", "fundamental_analysis"]
        ),
        Task(
            task_id="generate_report",
            description=f"Generate comprehensive investment report for {symbol}",
            expected_output="Complete investment analysis report",
            agent_role=AgentRole.REPORT_GENERATOR,
            dependencies=["technical_analysis", "fundamental_analysis", "sentiment_analysis", "risk_assessment"]
        )
    ]