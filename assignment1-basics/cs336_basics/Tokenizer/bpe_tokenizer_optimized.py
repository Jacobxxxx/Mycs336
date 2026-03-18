import regex
from typing import Iterable, Iterator, List, Dict, Tuple, Optional
import os

# Pre-compile the pattern globally to avoid recompilation overhead
# This pattern matches contractions, letters, numbers, punctuation, or whitespace
PAT_STR = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_COMPILED = regex.compile(PAT_STR)

class Tokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: List[str] = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        
        # 1. Priority Map (Lookup table)
        self.merges_priority_map = {pair: i for i, pair in enumerate(self.merges)}
        
        # 2. Bytes to ID Map
        self.bytes_to_id = {v: k for k, v in self.vocab.items()}
        
        # 3. Cache (CRITICAL OPTIMIZATION)
        # Stores mapping from raw word bytes -> List of Token IDs
        self.cache: Dict[bytes, List[int]] = {}

        # 4. Pre-compile Special Token Regex
        if self.special_tokens:
            # Sort by length descending to match longest tokens first
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            # Create a capturing group so split() returns the delimiters
            pattern_str = f'({"|".join(map(regex.escape, sorted_special_tokens))})'
            self.special_pattern = regex.compile(pattern_str)
        else:
            self.special_pattern = None

    def _get_bpe_merges(self, piece: bytes) -> List[int]:
        """
        Calculates BPE for a word. 
        Returns a list of Token IDs (int) directly to optimize caching.
        """
        # 1. Check Cache
        if piece in self.cache:
            return self.cache[piece]

        # 2. Initialize parts (Initial state: one byte per part)
        parts = [bytes([b]) for b in piece]
        
        # 3. Iterative Merging
        while len(parts) > 1:
            min_rank = float('inf')
            best_pair = None
            
            # Optimization: Linear scan without creating intermediate sets
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i+1])
                rank = self.merges_priority_map.get(pair)
                
                # We want the pair with the lowest rank index (highest priority)
                if rank is not None and rank < min_rank:
                    min_rank = rank
                    best_pair = pair

            # If no pair is found in the merge list, we are done
            if best_pair is None:
                break

            # Reconstruct the list with the merge applied
            new_parts = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i+1]) == best_pair:
                    new_parts.append(parts[i] + parts[i+1])
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            parts = new_parts

        # 4. Convert result to IDs and Cache it
        token_ids = [self.bytes_to_id[p] for p in parts]
        self.cache[piece] = token_ids
        return token_ids

    def encode(self, text: str) -> List[int]:
        if not text:
            return []

        final_ids = []
        
        # Split by special tokens if they exist
        if self.special_pattern:
            chunks = self.special_pattern.split(text)
        else:
            chunks = [text]

        for chunk in chunks:
            if not chunk:
                continue

            # Check if this chunk is a special token
            if chunk in self.special_tokens:
                final_ids.append(self.bytes_to_id[chunk.encode('utf-8')])
                continue

            # Process regular text
            # findall returns a list of strings
            words = PAT_COMPILED.findall(chunk)
            
            for word in words:
                word_bytes = word.encode('utf-8')
                # Use the cached helper function
                final_ids.extend(self._get_bpe_merges(word_bytes))
                
        return final_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: List[int]) -> str:
        # Optimized: Generator expression inside join is usually fast enough
        # Converting to bytearray can sometimes be slightly faster for massive lists
        res = []
        for i in ids:
            token_bytes = self.vocab.get(i)
            if token_bytes:
                res.append(token_bytes)
        return b''.join(res).decode("utf-8", errors="replace")