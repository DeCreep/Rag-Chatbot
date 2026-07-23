import os
import json
import pickle
import logging
from dataclasses import dataclass
from typing import List, Optional
import re

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from crawler import PageData

from config import (
    EMBEDDING_MODEL,
    VECTOR_STORE_PATH,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    page_url: str
    page_title: str
    text: str
    metadata: dict = None


class Embedder:
    def __init__(self):
        logger.info("بارگذاری مدل embedding: %s", EMBEDDING_MODEL)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.chunks: list[Chunk] = []
        self.index = None
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
        
    
    def _detect_structure(self, text: str) -> dict:
        """تشخیص نوع محتوا"""
        
        # شناسایی جدول قیمت
        price_pattern = r'(?:قیمت|هزینه|تعرفه)[^\n]*[:：]\s*[\d,۰-۹.]+\s*(?:تومان|ریال)'
        price_matches = re.findall(price_pattern, text, re.IGNORECASE)
        
        # شناسایی لیست
        list_pattern = r'^[\s]*[-•●▪]\s+.+$'
        list_matches = re.findall(list_pattern, text, re.MULTILINE)
        
        # شناسایی جدول
        table_pattern = r'\|.+\|'
        table_matches = re.findall(table_pattern, text)
        
        return {
            'has_prices': len(price_matches) > 0,
            'has_list': len(list_matches) > 2,
            'has_table': len(table_matches) > 2,
            'price_count': len(price_matches),
            'list_items': len(list_matches)
        }
    
    def _extract_price_blocks(self, text: str) -> List[str]:
        """استخراج بلوک‌های حاوی قیمت"""
        blocks = []
        
        # الگوی گسترده‌تر
        pattern = r'(?:قیمت|هزینه|تعرفه|مبلغ)[^\n]*[:：][^\n]*(?:\n[^\n]*[:：][^\n]*)*'
        matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
        
        for match in matches:
            start = max(0, match.start() - 100)  # ۱۰۰ کاراکتر قبل
            end = min(len(text), match.end() + 100)  # ۱۰۰ کاراکتر بعد
            block = text[start:end].strip()
            
            if len(block) > 50:
                blocks.append(block)
        
        return blocks
    
    def _split_text_smart(self, text: str, page_title: str, page_url: str) -> List[dict]:
        """تقسیم هوشمند با حفظ ساختار"""
        
        structure = self._detect_structure(text)
        chunks_data = []
        
        if structure['has_prices']:
            logger.info(f"🔢 {structure['price_count']} مورد قیمت پیدا شد - استخراج دقیق")
            
            price_blocks = self._extract_price_blocks(text)
            
            for i, block in enumerate(price_blocks):
                chunks_data.append({
                    'text': block,
                    'metadata': {
                        'type': 'price_table',
                        'section': f'جدول قیمت {i+1}',
                        'priority': 'high'  
                    }
                })
            
            remaining_text = text
            for block in price_blocks:
                remaining_text = remaining_text.replace(block, '')
            
            if len(remaining_text.strip()) > 100:
                remaining_chunks = self._sliding_window_split(remaining_text)
                for chunk in remaining_chunks:
                    chunks_data.append({
                        'text': chunk,
                        'metadata': {
                            'type': 'general',
                            'section': 'محتوای عمومی',
                            'priority': 'medium'
                        }
                    })
        
        elif structure['has_list']:
            logger.info(f"📋 {structure['list_items']} آیتم لیست پیدا شد")
            
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            
            current_chunk = ""
            for para in paragraphs:
                if len(current_chunk) + len(para) < CHUNK_SIZE * 1.5:  
                    current_chunk += para + "\n\n"
                else:
                    if current_chunk:
                        chunks_data.append({
                            'text': current_chunk.strip(),
                            'metadata': {
                                'type': 'structured_list',
                                'section': 'لیست ساختاریافته',
                                'priority': 'medium'
                            }
                        })
                    current_chunk = para + "\n\n"
            
            if current_chunk:
                chunks_data.append({
                    'text': current_chunk.strip(),
                    'metadata': {
                        'type': 'structured_list',
                        'section': 'لیست ساختاریافته',
                        'priority': 'medium'
                    }
                })
        
        else:
            chunks = self._sliding_window_split(text)
            for chunk in chunks:
                chunks_data.append({
                    'text': chunk,
                    'metadata': {
                        'type': 'paragraph',
                        'section': 'متن عادی',
                        'priority': 'low'
                    }
                })
        
        return chunks_data
    
    def _sliding_window_split(self, text: str) -> List[str]:
        """Sliding window با overlap زیاد"""
        chunks = []
        
        overlap = CHUNK_OVERLAP * 2
        size = CHUNK_SIZE
        
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end]
            
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > size * 0.7:  
                    chunk = chunk[:break_point + 1]
            
            if len(chunk.strip()) > 50:
                chunks.append(chunk.strip())
            
            start += (size - overlap)
        
        return chunks
    
    def build_chunks(self, pages: list[PageData]) -> list[Chunk]:
        """
        هر صفحه = یک chunk کامل (page-level embedding)
        بهترین روش برای سایت‌های خدماتی با جداول قیمت
        """
        self.chunks = []

        for i, page in enumerate(pages):
            text = page.content.strip()

            if len(text) < 50:
                continue

            self.chunks.append(
                Chunk(
                    chunk_id=i,
                    page_url=page.url,
                    page_title=page.title,
                    text=text
                )
            )

        logger.info(
            "%d chunk ساخته شد (هر صفحه = یک chunk)",
            len(self.chunks)
        )
        return self.chunks
    
    def build_index(self, progress_callback=None) -> None:
        texts = [f"passage: {c.text}" for c in self.chunks] 
        
        
        if not self.chunks:
            raise ValueError("ابتدا build_chunks را صدا بزنید.")
        
        if len(self.chunks) == 0:
            raise ValueError("هیچ chunk معتبری ساخته نشد.")
        
        logger.info("در حال embed کردن chunkها...")
        
        texts = [chunk.text for chunk in self.chunks]
        
        embeddings = []
        batch_size = 32
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            embeddings.append(batch_embeddings)
            
            if progress_callback:
                progress_callback(min((i + batch_size) / len(texts), 1.0))
        
        embeddings = np.vstack(embeddings)
        
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        
        logger.info(f"✅ Index ساخته شد: {self.index.ntotal} بردار")
    
    def save(self) -> None:
        """ذخیره index و chunks"""
        
        index_path = os.path.join(VECTOR_STORE_PATH, "index.faiss")
        chunks_path = os.path.join(VECTOR_STORE_PATH, "chunks.pkl")
        metadata_path = os.path.join(VECTOR_STORE_PATH, "metadata.json")
        
        faiss.write_index(self.index, index_path)
        
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        unique_pages = set(chunk.page_url for chunk in self.chunks)
        metadata = {
            'num_chunks': len(self.chunks),
            'num_pages': len(unique_pages),
            'model': EMBEDDING_MODEL
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"✅ ذخیره شد در {VECTOR_STORE_PATH}")
    
    @classmethod
    def load(cls) -> 'Embedder':
        """بارگذاری از دیسک"""
        
        embedder = cls()
        
        index_path = os.path.join(VECTOR_STORE_PATH, "index.faiss")
        chunks_path = os.path.join(VECTOR_STORE_PATH, "chunks.pkl")
        
        embedder.index = faiss.read_index(index_path)
        
        with open(chunks_path, 'rb') as f:
            embedder.chunks = pickle.load(f)
        
        logger.info(f"✅ بارگذاری شد: {len(embedder.chunks)} chunk")
        
        return embedder
    def search_hybrid(self, query: str, top_k: int = 10, keyword_weight: float = 0.3) -> list:
        """ترکیب semantic search با keyword matching"""
        semantic_results = self.search(query, top_k=top_k * 2)
        
        query_words = set(query.replace('،', ' ').split())
        
        scored = []
        for chunk, sem_score in semantic_results:
            text_lower = chunk.text
            keyword_hits = sum(1 for w in query_words if w in text_lower)
            keyword_score = keyword_hits / max(len(query_words), 1)
            
            final_score = (1 - keyword_weight) * sem_score + keyword_weight * keyword_score
            scored.append((chunk, final_score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def exists() -> bool:
        """بررسی وجود vector store"""
        index_path = os.path.join(VECTOR_STORE_PATH, "index.faiss")
        chunks_path = os.path.join(VECTOR_STORE_PATH, "chunks.pkl")
        
        return os.path.exists(index_path) and os.path.exists(chunks_path)
    
    def search(self, query: str, top_k: int = 5) -> List[Chunk]:
        query_embedding = self.model.encode(
            [f"query: {query}"],  
            normalize_embeddings=True
        )   
        """جستجوی semantic"""
        
        if not self.index:
            raise ValueError("Index ساخته نشده است.")
        
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )
        
        search_k = min(top_k, len(self.chunks))
        
        distances, indices = self.index.search(query_embedding, search_k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append((chunk, dist))
        
        return [chunk for chunk, _ in results[:top_k]]
