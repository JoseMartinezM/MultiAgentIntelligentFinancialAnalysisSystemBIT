from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
import json
import re
from config import Config


@dataclass
class PromptTemplate:
    """
    Template for generating prompts with variable substitution.
    Supports conditional sections and formatting options.
    """
    template: str
    input_variables: List[str]
    partial_variables: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.partial_variables is None:
            self.partial_variables = {}
    
    def format(self, **kwargs) -> str:
        """Formats template with provided variables."""
        all_vars = {**self.partial_variables, **kwargs}
        
        missing = [v for v in self.input_variables if v not in all_vars]
        if missing:
            raise ValueError(f"Missing required variables: {missing}")
        
        result = self.template
        for var, value in all_vars.items():
            result = result.replace(f"{{{var}}}", str(value))
        
        return result


class OutputParser:
    """
    Base class for parsing LLM outputs into structured formats.
    Ensures consistent output formatting across the system.
    """
    
    def parse(self, text: str) -> Any:
        raise NotImplementedError
    
    def get_format_instructions(self) -> str:
        raise NotImplementedError


class JSONOutputParser(OutputParser):
    """
    Parses LLM output as JSON.
    Handles common JSON formatting issues in LLM responses.
    """
    
    def __init__(self, schema: Dict = None):
        self.schema = schema or {}
    
    def parse(self, text: str) -> Dict:
        """
        Parses text to extract JSON content.
        Handles markdown code blocks and common formatting issues.
        """
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if json_match:
            text = json_match.group(1)
        
        text = text.strip()
        if not text.startswith('{') and not text.startswith('['):
            start = text.find('{')
            if start == -1:
                start = text.find('[')
            if start != -1:
                text = text[start:]
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_text": text, "parse_error": True}
    
    def get_format_instructions(self) -> str:
        if self.schema:
            return f"Respond with valid JSON matching this schema: {json.dumps(self.schema)}"
        return "Respond with valid JSON."


class StructuredOutputParser(OutputParser):
    """
    Parses structured outputs with labeled sections.
    Format: LABEL: content
    """
    
    def __init__(self, fields: List[str]):
        self.fields = fields
    
    def parse(self, text: str) -> Dict:
        """Parses text into structured fields."""
        result = {}
        
        for field in self.fields:
            pattern = rf'{field}:\s*(.*?)(?=(?:{"|".join(self.fields)}):|$)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                result[field.lower()] = match.group(1).strip()
            else:
                result[field.lower()] = ""
        
        return result
    
    def get_format_instructions(self) -> str:
        fields_str = "\n".join([f"{field}: <your response>" for field in self.fields])
        return f"Format your response with these labeled sections:\n{fields_str}"


class LLMSimulator:
    """
    Simulates LLM responses for testing without API calls.
    Generates contextually appropriate mock responses.
    """
    
    def __init__(self, model: str = "gpt-4"):
        self.model = model
        self.call_count = 0
    
    def invoke(self, prompt: str) -> str:
        """Generates simulated LLM response based on prompt content."""
        self.call_count += 1
        
        if "analyze" in prompt.lower() and "stock" in prompt.lower():
            return self._stock_analysis_response(prompt)
        elif "sentiment" in prompt.lower():
            return self._sentiment_response(prompt)
        elif "recommendation" in prompt.lower():
            return self._recommendation_response(prompt)
        elif "risk" in prompt.lower():
            return self._risk_response(prompt)
        else:
            return self._generic_response(prompt)
    
    def _stock_analysis_response(self, prompt: str) -> str:
        return """{
    "analysis_type": "technical_fundamental",
    "summary": "Based on technical indicators and fundamental metrics, the stock shows moderate bullish signals.",
    "technical_indicators": {
        "trend": "bullish",
        "support_level": 145.50,
        "resistance_level": 158.25,
        "rsi": 55.3,
        "macd_signal": "buy"
    },
    "fundamental_metrics": {
        "pe_ratio": 22.5,
        "revenue_growth": "12.3%",
        "profit_margin": "24.8%"
    },
    "confidence": 0.75
}"""
    
    def _sentiment_response(self, prompt: str) -> str:
        return """{
    "overall_sentiment": "moderately_positive",
    "sentiment_score": 0.65,
    "key_themes": ["earnings beat", "market expansion", "supply chain concerns"],
    "news_summary": "Recent news indicates positive earnings momentum with some supply chain headwinds.",
    "social_sentiment": "positive",
    "analyst_consensus": "buy"
}"""
    
    def _recommendation_response(self, prompt: str) -> str:
        return """{
    "recommendation": "HOLD",
    "target_price": 165.00,
    "time_horizon": "6 months",
    "risk_level": "moderate",
    "rationale": "Current valuation reflects growth potential. Wait for better entry point.",
    "key_factors": [
        "Strong fundamentals",
        "High current valuation",
        "Market uncertainty"
    ],
    "alternatives": ["MSFT", "GOOGL"]
}"""
    
    def _risk_response(self, prompt: str) -> str:
        return """{
    "risk_assessment": {
        "overall_risk": "moderate",
        "risk_score": 5.5,
        "market_risk": "medium",
        "volatility_risk": "medium-high",
        "liquidity_risk": "low"
    },
    "risk_factors": [
        "Market volatility",
        "Interest rate sensitivity",
        "Competitive pressure"
    ],
    "mitigation_strategies": [
        "Diversification",
        "Position sizing",
        "Stop-loss orders"
    ]
}"""
    
    def _generic_response(self, prompt: str) -> str:
        return json.dumps({
            "response": "Analysis completed successfully.",
            "data_processed": True,
            "timestamp": datetime.now().isoformat()
        })


class Chain:
    """
    Base chain class implementing the runnable interface.
    Chains can be composed using the | operator.
    """
    
    def __init__(self, name: str):
        self.name = name
        self.input_keys: List[str] = []
        self.output_keys: List[str] = []
    
    def invoke(self, inputs: Dict) -> Dict:
        """Executes the chain with given inputs."""
        raise NotImplementedError
    
    def __or__(self, other: "Chain") -> "SequentialChain":
        """Enables chain composition using | operator."""
        return SequentialChain([self, other])


class LLMChain(Chain):
    """
    Chain that invokes an LLM with a prompt template.
    Handles prompt formatting, LLM invocation, and output parsing.
    """
    
    def __init__(self, name: str, prompt: PromptTemplate, llm: LLMSimulator, output_parser: OutputParser = None):
        super().__init__(name)
        self.prompt = prompt
        self.llm = llm
        self.output_parser = output_parser or JSONOutputParser()
        self.input_keys = prompt.input_variables
        self.output_keys = ["result"]
    
    def invoke(self, inputs: Dict) -> Dict:
        """
        Formats prompt, calls LLM, and parses output.
        Returns dictionary with parsed result.
        """
        formatted_prompt = self.prompt.format(**inputs)
        llm_response = self.llm.invoke(formatted_prompt)
        parsed_output = self.output_parser.parse(llm_response)
        
        return {
            "result": parsed_output,
            "raw_response": llm_response,
            "chain_name": self.name
        }


class SequentialChain(Chain):
    """
    Executes multiple chains in sequence.
    Output of each chain becomes input to the next.
    """
    
    def __init__(self, chains: List[Chain]):
        super().__init__("sequential")
        self.chains = chains
        self.input_keys = chains[0].input_keys if chains else []
        self.output_keys = chains[-1].output_keys if chains else []
    
    def invoke(self, inputs: Dict) -> Dict:
        """Executes all chains in sequence."""
        current_inputs = inputs.copy()
        
        for chain in self.chains:
            result = chain.invoke(current_inputs)
            current_inputs.update(result)
        
        return current_inputs


class TransformChain(Chain):
    """
    Chain that applies a transformation function to inputs.
    Useful for data preprocessing and formatting.
    """
    
    def __init__(self, name: str, transform_func: Callable, input_keys: List[str], output_keys: List[str]):
        super().__init__(name)
        self.transform_func = transform_func
        self.input_keys = input_keys
        self.output_keys = output_keys
    
    def invoke(self, inputs: Dict) -> Dict:
        """Applies transformation function to inputs."""
        relevant_inputs = {k: inputs[k] for k in self.input_keys if k in inputs}
        result = self.transform_func(relevant_inputs)
        return {k: result.get(k) for k in self.output_keys if k in result}


class RouterChain(Chain):
    """
    Routes inputs to different chains based on a routing function.
    Enables conditional chain execution.
    """
    
    def __init__(self, name: str, routes: Dict[str, Chain], router_func: Callable):
        super().__init__(name)
        self.routes = routes
        self.router_func = router_func
    
    def invoke(self, inputs: Dict) -> Dict:
        """Routes to appropriate chain and executes."""
        route_key = self.router_func(inputs)
        
        if route_key not in self.routes:
            raise ValueError(f"Unknown route: {route_key}")
        
        chain = self.routes[route_key]
        result = chain.invoke(inputs)
        result["route_taken"] = route_key
        return result


STOCK_ANALYSIS_PROMPT = PromptTemplate(
    template="""You are a financial analyst. Analyze the following stock data and provide insights.

Stock: {symbol}
Current Price: {current_price}
Historical Data: {historical_data}
Technical Indicators: {technical_indicators}

Provide a comprehensive analysis including:
1. Technical analysis (trend, support/resistance levels)
2. Fundamental metrics interpretation
3. Risk assessment
4. Short-term outlook

{format_instructions}""",
    input_variables=["symbol", "current_price", "historical_data", "technical_indicators", "format_instructions"]
)

SENTIMENT_ANALYSIS_PROMPT = PromptTemplate(
    template="""Analyze the sentiment of the following financial news and social media content.

Content to analyze:
{content}

Company/Topic: {topic}

Provide:
1. Overall sentiment (positive/negative/neutral)
2. Sentiment score (0-1)
3. Key themes and topics
4. Notable concerns or opportunities

{format_instructions}""",
    input_variables=["content", "topic", "format_instructions"]
)

INVESTMENT_RECOMMENDATION_PROMPT = PromptTemplate(
    template="""Based on the following analysis, provide an investment recommendation.

Technical Analysis: {technical_analysis}
Fundamental Analysis: {fundamental_analysis}
Sentiment Analysis: {sentiment_analysis}
Risk Assessment: {risk_assessment}

Investment Profile:
- Risk Tolerance: {risk_tolerance}
- Time Horizon: {time_horizon}

Provide a clear recommendation with:
1. Action (BUY/HOLD/SELL)
2. Target price
3. Stop-loss level
4. Key rationale
5. Risk factors

{format_instructions}""",
    input_variables=["technical_analysis", "fundamental_analysis", "sentiment_analysis", 
                     "risk_assessment", "risk_tolerance", "time_horizon", "format_instructions"]
)

RISK_MONITORING_PROMPT = PromptTemplate(
    template="""Evaluate the risk factors for the following investment position.

Position: {position}
Current Market Conditions: {market_conditions}
Portfolio Context: {portfolio_context}

Assess:
1. Market risk
2. Volatility risk
3. Liquidity risk
4. Concentration risk
5. Overall risk score (1-10)

Provide mitigation recommendations.

{format_instructions}""",
    input_variables=["position", "market_conditions", "portfolio_context", "format_instructions"]
)


def create_stock_analysis_chain(llm: LLMSimulator = None) -> LLMChain:
    """Creates a chain for comprehensive stock analysis."""
    llm = llm or LLMSimulator()
    return LLMChain(
        name="stock_analysis",
        prompt=STOCK_ANALYSIS_PROMPT,
        llm=llm,
        output_parser=JSONOutputParser()
    )


def create_sentiment_chain(llm: LLMSimulator = None) -> LLMChain:
    """Creates a chain for sentiment analysis."""
    llm = llm or LLMSimulator()
    return LLMChain(
        name="sentiment_analysis",
        prompt=SENTIMENT_ANALYSIS_PROMPT,
        llm=llm,
        output_parser=JSONOutputParser()
    )


def create_recommendation_chain(llm: LLMSimulator = None) -> LLMChain:
    """Creates a chain for investment recommendations."""
    llm = llm or LLMSimulator()
    return LLMChain(
        name="investment_recommendation",
        prompt=INVESTMENT_RECOMMENDATION_PROMPT,
        llm=llm,
        output_parser=JSONOutputParser()
    )


def create_risk_monitoring_chain(llm: LLMSimulator = None) -> LLMChain:
    """Creates a chain for risk monitoring."""
    llm = llm or LLMSimulator()
    return LLMChain(
        name="risk_monitoring",
        prompt=RISK_MONITORING_PROMPT,
        llm=llm,
        output_parser=JSONOutputParser()
    )


def create_analysis_router(llm: LLMSimulator = None) -> RouterChain:
    """
    Creates a router chain that directs to appropriate analysis chain
    based on query type.
    """
    llm = llm or LLMSimulator()
    
    routes = {
        "technical": create_stock_analysis_chain(llm),
        "sentiment": create_sentiment_chain(llm),
        "recommendation": create_recommendation_chain(llm),
        "risk": create_risk_monitoring_chain(llm)
    }
    
    def router_func(inputs: Dict) -> str:
        query = inputs.get("query", "").lower()
        if "sentiment" in query or "news" in query:
            return "sentiment"
        elif "recommend" in query or "buy" in query or "sell" in query:
            return "recommendation"
        elif "risk" in query:
            return "risk"
        else:
            return "technical"
    
    return RouterChain("analysis_router", routes, router_func)