import json
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import deque
import hashlib
from config import Config


@dataclass
class MemoryItem:
    """
    Represents a single memory item with content and metadata.
    Used for both short-term and long-term memory storage.
    """
    content: str
    memory_type: str
    importance: float
    timestamp: str
    context: Dict[str, Any]
    embedding: Optional[List[float]] = None
    access_count: int = 0
    last_accessed: str = None
    
    def __post_init__(self):
        if self.last_accessed is None:
            self.last_accessed = self.timestamp
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @property
    def memory_id(self) -> str:
        return hashlib.md5(f"{self.content}{self.timestamp}".encode()).hexdigest()[:12]


class ShortTermMemory:
    """
    Manages short-term/working memory with sliding window.
    Stores recent interactions and analysis results for immediate context.
    Implements FIFO eviction when capacity is reached.
    """
    
    def __init__(self, window_size: int = None):
        self.window_size = window_size or Config.MEMORY_WINDOW_SIZE
        self.buffer: deque = deque(maxlen=self.window_size)
        self.session_context: Dict[str, Any] = {}
    
    def add(self, content: str, memory_type: str, context: Dict = None, importance: float = 0.5):
        """Adds new item to short-term memory."""
        item = MemoryItem(
            content=content,
            memory_type=memory_type,
            importance=importance,
            timestamp=datetime.now().isoformat(),
            context=context or {}
        )
        self.buffer.append(item)
        return item
    
    def get_recent(self, n: int = 5) -> List[MemoryItem]:
        """Retrieves n most recent memory items."""
        return list(self.buffer)[-n:]
    
    def get_by_type(self, memory_type: str) -> List[MemoryItem]:
        """Retrieves all items of a specific type."""
        return [item for item in self.buffer if item.memory_type == memory_type]
    
    def get_context_string(self) -> str:
        """Returns formatted string of recent memory for LLM context."""
        items = self.get_recent(self.window_size)
        if not items:
            return "No recent context available."
        
        context_parts = []
        for item in items:
            context_parts.append(f"[{item.memory_type}] {item.content}")
        return "\n".join(context_parts)
    
    def set_session_context(self, key: str, value: Any):
        """Sets a session-level context variable."""
        self.session_context[key] = value
    
    def get_session_context(self, key: str) -> Any:
        """Gets a session-level context variable."""
        return self.session_context.get(key)
    
    def clear(self):
        """Clears all short-term memory."""
        self.buffer.clear()
        self.session_context.clear()


class LongTermMemory:
    """
    Manages long-term persistent memory.
    Stores important insights, learned patterns, and user preferences.
    Implements importance-based retention and periodic consolidation.
    """
    
    def __init__(self, importance_threshold: float = None):
        self.importance_threshold = importance_threshold or Config.LONG_TERM_MEMORY_THRESHOLD
        self.storage: Dict[str, MemoryItem] = {}
        self.index: Dict[str, List[str]] = {}
    
    def store(self, item: MemoryItem) -> bool:
        """
        Stores item in long-term memory if importance exceeds threshold.
        Returns True if stored, False if rejected.
        """
        if item.importance < self.importance_threshold:
            return False
        
        memory_id = item.memory_id
        self.storage[memory_id] = item
        
        if item.memory_type not in self.index:
            self.index[item.memory_type] = []
        self.index[item.memory_type].append(memory_id)
        
        return True
    
    def retrieve(self, memory_id: str) -> Optional[MemoryItem]:
        """Retrieves a specific memory item by ID."""
        item = self.storage.get(memory_id)
        if item:
            item.access_count += 1
            item.last_accessed = datetime.now().isoformat()
        return item
    
    def search_by_type(self, memory_type: str) -> List[MemoryItem]:
        """Searches memories by type."""
        ids = self.index.get(memory_type, [])
        return [self.storage[mid] for mid in ids if mid in self.storage]
    
    def search_by_keywords(self, keywords: List[str]) -> List[MemoryItem]:
        """Searches memories containing any of the keywords."""
        results = []
        for item in self.storage.values():
            if any(kw.lower() in item.content.lower() for kw in keywords):
                results.append(item)
        return sorted(results, key=lambda x: x.importance, reverse=True)
    
    def get_summary(self) -> Dict:
        """Returns summary statistics of long-term memory."""
        return {
            "total_items": len(self.storage),
            "types": {k: len(v) for k, v in self.index.items()},
            "avg_importance": sum(i.importance for i in self.storage.values()) / max(len(self.storage), 1)
        }
    
    def consolidate(self) -> int:
        """
        Consolidates memory by removing low-access items.
        Returns number of items removed.
        """
        to_remove = []
        for mid, item in self.storage.items():
            if item.access_count == 0 and item.importance < 0.8:
                to_remove.append(mid)
        
        for mid in to_remove:
            item = self.storage.pop(mid)
            if item.memory_type in self.index:
                self.index[item.memory_type].remove(mid)
        
        return len(to_remove)
    
    def save_to_file(self, filepath: str):
        """Persists long-term memory to file."""
        data = {
            "storage": {k: v.to_dict() for k, v in self.storage.items()},
            "index": self.index
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    
    def load_from_file(self, filepath: str):
        """Loads long-term memory from file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            self.storage = {k: MemoryItem(**v) for k, v in data["storage"].items()}
            self.index = data["index"]
        except FileNotFoundError:
            pass


class MemoryCompressor:
    """
    Compresses and summarizes memory content to extract key information.
    Reduces memory footprint while preserving essential insights.
    """
    
    def __init__(self, compression_ratio: float = None):
        self.compression_ratio = compression_ratio or Config.MEMORY_COMPRESSION_RATIO
    
    def compress(self, items: List[MemoryItem]) -> MemoryItem:
        """
        Compresses multiple memory items into a single summary item.
        Uses extractive summarization to preserve key points.
        """
        if not items:
            return None
        
        combined_content = " ".join([item.content for item in items])
        sentences = combined_content.split(". ")
        
        scored_sentences = []
        for sentence in sentences:
            score = len(sentence.split()) * 0.1
            if any(kw in sentence.lower() for kw in ["important", "key", "significant", "critical"]):
                score += 0.5
            scored_sentences.append((sentence, score))
        
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        target_count = max(1, int(len(sentences) * self.compression_ratio))
        summary_sentences = [s[0] for s in scored_sentences[:target_count]]
        
        avg_importance = sum(item.importance for item in items) / len(items)
        
        return MemoryItem(
            content=". ".join(summary_sentences),
            memory_type="compressed_summary",
            importance=min(1.0, avg_importance + 0.1),
            timestamp=datetime.now().isoformat(),
            context={
                "original_count": len(items),
                "compression_ratio": self.compression_ratio,
                "source_types": list(set(item.memory_type for item in items))
            }
        )
    
    def extract_key_insights(self, items: List[MemoryItem]) -> List[str]:
        """Extracts key insights from memory items."""
        insights = []
        for item in items:
            if item.importance > 0.7:
                insights.append(item.content[:200])
        return insights[:10]


class MemoryManager:
    """
    Unified interface for managing all memory systems.
    Coordinates between short-term, long-term memory and compression.
    Implements cross-session context management.
    """
    
    def __init__(self):
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory()
        self.compressor = MemoryCompressor()
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def remember(self, content: str, memory_type: str, importance: float = 0.5, context: Dict = None):
        """
        Adds new memory, automatically routing to appropriate storage.
        High-importance items go to both short and long-term memory.
        """
        item = self.short_term.add(content, memory_type, context, importance)
        
        if importance >= self.long_term.importance_threshold:
            self.long_term.store(item)
        
        return item
    
    def recall_recent(self, n: int = 5) -> List[MemoryItem]:
        """Recalls recent items from short-term memory."""
        return self.short_term.get_recent(n)
    
    def recall_by_topic(self, keywords: List[str]) -> List[MemoryItem]:
        """Recalls items related to keywords from all memory systems."""
        short_term_results = [
            item for item in self.short_term.buffer
            if any(kw.lower() in item.content.lower() for kw in keywords)
        ]
        long_term_results = self.long_term.search_by_keywords(keywords)
        
        all_results = short_term_results + long_term_results
        seen = set()
        unique_results = []
        for item in all_results:
            if item.memory_id not in seen:
                seen.add(item.memory_id)
                unique_results.append(item)
        
        return sorted(unique_results, key=lambda x: x.importance, reverse=True)
    
    def get_analysis_context(self) -> str:
        """Returns formatted context for analysis tasks."""
        recent = self.short_term.get_context_string()
        
        important_long_term = self.long_term.search_by_type("analysis_result")[:3]
        long_term_str = "\n".join([f"[Historical] {item.content}" for item in important_long_term])
        
        return f"Recent Context:\n{recent}\n\nHistorical Insights:\n{long_term_str}"
    
    def consolidate_session(self):
        """
        Consolidates current session memories.
        Compresses short-term memory and promotes important items.
        """
        short_term_items = list(self.short_term.buffer)
        if len(short_term_items) > 5:
            compressed = self.compressor.compress(short_term_items)
            if compressed:
                self.long_term.store(compressed)
        
        self.long_term.consolidate()
    
    def save_state(self, filepath: str = None):
        """Saves memory state to persistent storage."""
        filepath = filepath or f"memory_state_{self.session_id}.json"
        self.long_term.save_to_file(filepath)
    
    def load_state(self, filepath: str):
        """Loads memory state from persistent storage."""
        self.long_term.load_from_file(filepath)
    
    def get_stats(self) -> Dict:
        """Returns statistics about memory usage."""
        return {
            "short_term_items": len(self.short_term.buffer),
            "long_term_summary": self.long_term.get_summary(),
            "session_id": self.session_id
        }