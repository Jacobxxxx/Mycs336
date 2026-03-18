import os
import collections
from typing import List, Tuple, Dict, Set
import regex
from collections import defaultdict
import pickle
from tqdm import tqdm  # 必须导入 tqdm

def train_bpe(input_path: str | os.PathLike, vocab_size: int, special_tokens: list[str], **kwargs):
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocab_size 必须是一个正整数。")

    # 1. 初始化基础词表
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    current_next_id: int = 256
    existing_bytes_value: Set[bytes] = set(vocab.values())

    for special in special_tokens:
        special_bytes = special.encode("utf-8")
        if special_bytes not in existing_bytes_value:
            vocab[current_next_id] = special_bytes
            current_next_id += 1
            existing_bytes_value.add(special_bytes)

    # 2. 读取文本
    print(f"正在读取文件: {input_path}...")
    try:
        with open(input_path, 'r', encoding="utf-8", errors="ignore") as f:
            # 如果文件极大，建议只读取前 100MB 进行测试： f.read(100 * 1024 * 1024)
            text = f.read()
    except FileNotFoundError:
        text = ""

    # 3. 预分词
    print("正在进行预分词...")
    chunks = regex.split('|'.join(map(regex.escape, special_tokens)), text)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    
    word_freqs = defaultdict(int)
    compiled_pat = regex.compile(PAT)

    # 【新增】预分词进度条
    for chunk in tqdm(chunks, desc="预分词处理", unit="chunk"):
        words = compiled_pat.findall(chunk)
        for word in words:
            word_bytes = word.encode("utf-8")
            # 使用 tuple(bytes([b])...) 确保每个字符是独立的 bytes 对象
            tokens = tuple(bytes([b]) for b in word_bytes)
            word_freqs[tokens] += 1

    # 转换为列表结构
    vocab_list = [[list(tokens), freq] for tokens, freq in word_freqs.items()]

    # 4. 构建初始统计信息
    print("正在构建初始统计索引...")
    pair_counts = defaultdict(int)
    pair_indices = defaultdict(set) 

    # 【新增】构建索引进度条
    for i, (tokens, freq) in enumerate(tqdm(vocab_list, desc="构建索引", unit="word")):
        for j in range(len(tokens) - 1):
            pair = (tokens[j], tokens[j+1])
            pair_counts[pair] += freq
            pair_indices[pair].add(i)

    merges: List[Tuple[bytes, bytes]] = []

    # 5. 主循环
    print(f"开始 BPE 合并 (目标: {vocab_size})...")
    
    # 【新增】合并循环进度条
    # 计算需要合并的次数
    num_merges = vocab_size - len(vocab)
    pbar = tqdm(total=num_merges, desc="BPE合并中", unit="merge")

    while len(vocab) < vocab_size:
        if not pair_counts:
            break

        # Tie-Breaking: 选择 count 最大，且 pair 字典序最小的
        best_pair = max(pair_counts.keys(), key=lambda p: (pair_counts[p], p))
        
        # 记录 merge
        merges.append(best_pair)
        new_token_bytes = best_pair[0] + best_pair[1]
        vocab[current_next_id] = new_token_bytes
        current_next_id += 1

        # 更新进度条
        pbar.update(1)

        # 获取所有包含 best_pair 的单词索引
        words_indices_to_update = list(pair_indices[best_pair])
        
        del pair_counts[best_pair]
        del pair_indices[best_pair]

        for word_idx in words_indices_to_update:
            item = vocab_list[word_idx]
            tokens = item[0]
            freq = item[1]
            
            i = 0
            while i < len(tokens) - 1:
                # 检查是否匹配 best_pair
                if tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                    # 1. 处理左边
                    if i > 0:
                        prev_pair = (tokens[i-1], tokens[i])
                        pair_counts[prev_pair] -= freq
                        if pair_counts[prev_pair] <= 0:
                            if prev_pair in pair_counts: del pair_counts[prev_pair]
                            if prev_pair in pair_indices: pair_indices[prev_pair].discard(word_idx)
                        
                        new_prev_pair = (tokens[i-1], new_token_bytes)
                        pair_counts[new_prev_pair] += freq
                        pair_indices[new_prev_pair].add(word_idx)

                    # 2. 处理右边
                    if i < len(tokens) - 2:
                        next_pair = (tokens[i+1], tokens[i+2])
                        if next_pair in pair_counts:
                            pair_counts[next_pair] -= freq
                            if pair_counts[next_pair] <= 0:
                                del pair_counts[next_pair]
                                if next_pair in pair_indices: pair_indices[next_pair].discard(word_idx)

                        new_next_pair = (new_token_bytes, tokens[i+2])
                        pair_counts[new_next_pair] += freq
                        pair_indices[new_next_pair].add(word_idx)

                    # 执行合并
                    tokens[i] = new_token_bytes
                    del tokens[i+1]
                else:
                    i += 1
    
    pbar.close() # 关闭进度条

    # 保存结果
    print("正在保存 .pkl 文件...")
    with open("vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    return vocab, merges