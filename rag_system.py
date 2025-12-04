import os
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json
import hashlib
from config import Config


@dataclass
class Document:
    """
    Represents a document in the knowledge base.
    Contains content, metadata, and embedding information.
    """
    content: str
    metadata: Dict[str, Any]
    doc_id: str = None
    embedding: List[float] = None
    
    def __post_init__(self):
        if self.doc_id is None:
            self.doc_id = hashlib.md5(self.content[:100].encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict:
        return {
            "content": self.content,
            "metadata": self.metadata,
            "doc_id": self.doc_id
        }


class DocumentChunker:
    """
    Splits documents into chunks for embedding and retrieval.
    Uses semantic chunking based on sentence boundaries.
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_document(self, document: Document) -> List[Document]:
        """
        Splits a document into overlapping chunks.
        Preserves sentence boundaries when possible.
        """
        content = document.content
        sentences = content.replace("\n", " ").split(". ")
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            
            if current_length + sentence_len > self.chunk_size and current_chunk:
                chunk_content = ". ".join(current_chunk)
                chunks.append(Document(
                    content=chunk_content,
                    metadata={
                        **document.metadata,
                        "chunk_index": len(chunks),
                        "parent_doc_id": document.doc_id
                    }
                ))
                
                overlap_sentences = current_chunk[-2:] if len(current_chunk) > 2 else current_chunk[-1:]
                current_chunk = overlap_sentences
                current_length = sum(len(s) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_length += sentence_len
        
        if current_chunk:
            chunk_content = ". ".join(current_chunk)
            chunks.append(Document(
                content=chunk_content,
                metadata={
                    **document.metadata,
                    "chunk_index": len(chunks),
                    "parent_doc_id": document.doc_id
                }
            ))
        
        return chunks


class SimpleVectorStore:
    """
    Simple in-memory vector store using cosine similarity.
    For production, replace with ChromaDB or FAISS.
    """
    
    def __init__(self):
        self.documents: List[Document] = []
        self.embeddings: List[List[float]] = []
    
    def add_documents(self, documents: List[Document], embeddings: List[List[float]]):
        """Adds documents with their embeddings to the store."""
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb
            self.documents.append(doc)
            self.embeddings.append(emb)
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Searches for most similar documents using cosine similarity.
        Returns documents with their similarity scores.
        """
        if not self.embeddings:
            return []
        
        similarities = []
        for i, emb in enumerate(self.embeddings):
            sim = self._cosine_similarity(query_embedding, emb)
            similarities.append((self.documents[i], sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculates cosine similarity between two vectors."""
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x ** 2 for x in a) ** 0.5
        norm_b = sum(x ** 2 for x in b) ** 0.5
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)
    
    def get_all_documents(self) -> List[Document]:
        """Returns all documents in the store."""
        return self.documents
    
    def clear(self):
        """Clears all documents from the store."""
        self.documents.clear()
        self.embeddings.clear()


class SimpleEmbedder:
    """
    Simple embedding generator using TF-IDF-like approach.
    For production, use OpenAI embeddings or sentence-transformers.
    """
    
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
    
    def fit(self, documents: List[str]):
        """Builds vocabulary from documents."""
        word_counts = {}
        doc_counts = {}
        
        for doc in documents:
            words = set(doc.lower().split())
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
                doc_counts[word] = doc_counts.get(word, 0) + 1
        
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        self.vocabulary = {word: i for i, (word, _) in enumerate(sorted_words[:self.vocab_size])}
        
        n_docs = len(documents)
        import math
        self.idf = {word: math.log(n_docs / (count + 1)) for word, count in doc_counts.items()}
    
    def embed(self, text: str) -> List[float]:
        """Generates embedding vector for text."""
        words = text.lower().split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        embedding = [0.0] * self.vocab_size
        max_freq = max(word_freq.values()) if word_freq else 1
        
        for word, freq in word_freq.items():
            if word in self.vocabulary:
                idx = self.vocabulary[word]
                tf = freq / max_freq
                idf = self.idf.get(word, 1.0)
                embedding[idx] = tf * idf
        
        norm = sum(x ** 2 for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for multiple texts."""
        return [self.embed(text) for text in texts]


class RetrievalStrategy:
    """
    Base class for retrieval strategies.
    Implements different retrieval approaches based on query type.
    """
    
    def retrieve(self, query: str, store: SimpleVectorStore, embedder: SimpleEmbedder, top_k: int = 5) -> List[Document]:
        raise NotImplementedError


class DenseRetrieval(RetrievalStrategy):
    """
    Dense retrieval using semantic similarity.
    Best for concept-based queries.
    """
    
    def retrieve(self, query: str, store: SimpleVectorStore, embedder: SimpleEmbedder, top_k: int = 5) -> List[Document]:
        query_embedding = embedder.embed(query)
        results = store.search(query_embedding, top_k)
        return [doc for doc, _ in results]


class KeywordRetrieval(RetrievalStrategy):
    """
    Keyword-based retrieval using exact matching.
    Best for specific entity queries.
    """
    
    def retrieve(self, query: str, store: SimpleVectorStore, embedder: SimpleEmbedder, top_k: int = 5) -> List[Document]:
        query_words = set(query.lower().split())
        scored_docs = []
        
        for doc in store.get_all_documents():
            doc_words = set(doc.content.lower().split())
            overlap = len(query_words & doc_words)
            if overlap > 0:
                scored_docs.append((doc, overlap))
        
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs[:top_k]]


class HybridRetrieval(RetrievalStrategy):
    """
    Combines dense and keyword retrieval.
    Uses reciprocal rank fusion for result merging.
    """
    
    def __init__(self):
        self.dense = DenseRetrieval()
        self.keyword = KeywordRetrieval()
    
    def retrieve(self, query: str, store: SimpleVectorStore, embedder: SimpleEmbedder, top_k: int = 5) -> List[Document]:
        dense_results = self.dense.retrieve(query, store, embedder, top_k * 2)
        keyword_results = self.keyword.retrieve(query, store, embedder, top_k * 2)
        
        scores = {}
        k = 60
        
        for rank, doc in enumerate(dense_results):
            scores[doc.doc_id] = scores.get(doc.doc_id, 0) + 1 / (k + rank + 1)
        
        for rank, doc in enumerate(keyword_results):
            scores[doc.doc_id] = scores.get(doc.doc_id, 0) + 1 / (k + rank + 1)
        
        doc_map = {doc.doc_id: doc for doc in dense_results + keyword_results}
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        return [doc_map[doc_id] for doc_id in sorted_ids[:top_k]]


class QueryClassifier:
    """
    Classifies query type to select appropriate retrieval strategy.
    Uses simple heuristics for classification.
    """
    
    def __init__(self):
        self.entity_keywords = ["price", "stock", "company", "ticker", "symbol", "ceo", "revenue"]
        self.concept_keywords = ["how", "why", "explain", "what is", "relationship", "compare"]
        self.analysis_keywords = ["analyze", "predict", "forecast", "trend", "recommend"]
    
    def classify(self, query: str) -> str:
        """
        Classifies query into: entity, concept, or analysis.
        Returns query type string.
        """
        query_lower = query.lower()
        
        entity_score = sum(1 for kw in self.entity_keywords if kw in query_lower)
        concept_score = sum(1 for kw in self.concept_keywords if kw in query_lower)
        analysis_score = sum(1 for kw in self.analysis_keywords if kw in query_lower)
        
        max_score = max(entity_score, concept_score, analysis_score)
        
        if max_score == 0:
            return "hybrid"
        elif entity_score == max_score:
            return "entity"
        elif concept_score == max_score:
            return "concept"
        else:
            return "analysis"


class AgenticRAGSystem:
    """
    Agentic RAG system with dynamic retrieval strategy selection.
    Implements self-correcting retrieval and hallucination prevention.
    """
    
    def __init__(self):
        self.chunker = DocumentChunker()
        self.vector_store = SimpleVectorStore()
        self.embedder = SimpleEmbedder()
        self.query_classifier = QueryClassifier()
        self.strategies = {
            "entity": KeywordRetrieval(),
            "concept": DenseRetrieval(),
            "analysis": HybridRetrieval(),
            "hybrid": HybridRetrieval()
        }
        self.retrieval_history: List[Dict] = []
    
    def add_documents(self, documents: List[Document]):
        """
        Adds documents to the knowledge base.
        Chunks, embeds, and indexes documents.
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)
        
        texts = [chunk.content for chunk in all_chunks]
        self.embedder.fit(texts)
        embeddings = self.embedder.embed_batch(texts)
        
        self.vector_store.add_documents(all_chunks, embeddings)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieves relevant documents using dynamic strategy selection.
        Logs retrieval for analysis and improvement.
        """
        query_type = self.query_classifier.classify(query)
        strategy = self.strategies[query_type]
        
        results = strategy.retrieve(query, self.vector_store, self.embedder, top_k)
        
        self.retrieval_history.append({
            "query": query,
            "query_type": query_type,
            "num_results": len(results),
            "timestamp": datetime.now().isoformat()
        })
        
        return results
    
    def retrieve_with_verification(self, query: str, top_k: int = 5) -> Tuple[List[Document], float]:
        """
        Retrieves documents with confidence scoring.
        Returns documents and confidence score.
        """
        results = self.retrieve(query, top_k)
        
        if not results:
            return [], 0.0
        
        query_words = set(query.lower().split())
        coverage_scores = []
        
        for doc in results:
            doc_words = set(doc.content.lower().split())
            coverage = len(query_words & doc_words) / max(len(query_words), 1)
            coverage_scores.append(coverage)
        
        confidence = sum(coverage_scores) / len(coverage_scores) if coverage_scores else 0.0
        return results, confidence
    
    def build_context(self, query: str, max_tokens: int = 2000) -> str:
        """
        Builds context string for LLM from retrieved documents.
        Implements token-aware truncation.
        """
        results, confidence = self.retrieve_with_verification(query)
        
        context_parts = []
        current_tokens = 0
        
        for doc in results:
            doc_tokens = len(doc.content.split()) * 1.3
            if current_tokens + doc_tokens > max_tokens:
                break
            
            source = doc.metadata.get("source", "Knowledge Base")
            context_parts.append(f"[Source: {source}]\n{doc.content}")
            current_tokens += doc_tokens
        
        context = "\n\n".join(context_parts)
        
        if confidence < 0.3:
            context += "\n\n[Note: Retrieved context may have limited relevance. Verify information carefully.]"
        
        return context
    
    def get_anti_hallucination_prompt(self, query: str) -> str:
        """
        Generates prompt additions to prevent hallucination.
        Includes grounding instructions and verification requirements.
        """
        context = self.build_context(query)
        
        return f"""Based on the following verified information from our knowledge base:

{context}

IMPORTANT INSTRUCTIONS:
1. Only use information explicitly stated in the context above.
2. If the context doesn't contain relevant information, say "I don't have verified information about this."
3. Cite the source when making specific claims.
4. For numerical data (prices, percentages), only use exact figures from the context.
5. Distinguish between facts and analysis/opinions.

Query: {query}

Response (grounded in the provided context):"""
    
    def get_stats(self) -> Dict:
        """Returns statistics about the RAG system."""
        return {
            "documents_indexed": len(self.vector_store.documents),
            "vocabulary_size": len(self.embedder.vocabulary),
            "queries_processed": len(self.retrieval_history),
            "recent_queries": self.retrieval_history[-5:]
        }


def create_financial_knowledge_base() -> AgenticRAGSystem:
    """
    Factory function to create a pre-populated financial knowledge base.
    Includes basic financial concepts and analysis frameworks.
    """
    rag = AgenticRAGSystem()
    
    financial_docs = [
        Document(
            content="Technical analysis involves studying price charts and using indicators like Moving Averages, RSI, and MACD to predict future price movements. The 50-day and 200-day moving averages are commonly used to identify trends. RSI above 70 indicates overbought conditions, while below 30 indicates oversold.",
            metadata={"source": "Technical Analysis Guide", "category": "analysis"}
        ),
        Document(
            content="Fundamental analysis evaluates a company's financial health by examining financial statements, revenue growth, profit margins, P/E ratio, debt-to-equity ratio, and market position. A P/E ratio below industry average may indicate undervaluation.",
            metadata={"source": "Fundamental Analysis Guide", "category": "analysis"}
        ),
        Document(
            content="Risk management in investing involves diversification across asset classes, position sizing, stop-loss orders, and portfolio rebalancing. The general rule is to never risk more than 2% of portfolio on a single trade.",
            metadata={"source": "Risk Management Guide", "category": "strategy"}
        ),
        Document(
            content="Market sentiment analysis uses indicators like VIX (fear index), put/call ratio, and investor surveys to gauge market mood. High VIX values (above 30) typically indicate fear and potential buying opportunities.",
            metadata={"source": "Sentiment Analysis Guide", "category": "analysis"}
        ),
        Document(
            content="Portfolio allocation strategies include Modern Portfolio Theory, which optimizes risk-adjusted returns. A balanced portfolio typically allocates 60% to equities, 30% to bonds, and 10% to alternatives.",
            metadata={"source": "Portfolio Strategy Guide", "category": "strategy"}
        )
    ]
    
    rag.add_documents(financial_docs)
    return rag