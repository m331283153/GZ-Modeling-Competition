"""
关键词快速匹配模块
使用 pyahocorasick 实现 Aho-Corasick 多模式字符串匹配
"""

import os
import ahocorasick
import pandas as pd
from typing import List, Dict, Set, Tuple, Optional
from pathlib import Path


class KeywordMatcher:
    """关键词匹配器 - 使用 Aho-Corasick 算法实现高效匹配"""

    def __init__(self, keywords_dir: str = "关键词2", length_threshold: int = 4):
        """
        初始化关键词匹配器

        Args:
            keywords_dir: 关键词文件目录
            length_threshold: 关键词长度阈值，长关键词(>阈值)命中1个即算命中，短关键词(<=阈值)需要命中2个才算命中
        """
        self.keywords_dir = Path(keywords_dir)
        self.length_threshold = length_threshold
        self.automaton = ahocorasick.Automaton()
        self.category_automatons: Dict[int, ahocorasick.Automaton] = {}  # 分类ID -> 单分类自动机
        self.category_keywords: Dict[int, List[str]] = {}  # 分类ID -> 关键词列表
        self.category_map: Dict[str, str] = {}  # 关键词 -> 分类
        self.category_names: Dict[int, str] = {}  # 分类ID -> 分类名称
        self.loaded = False

    def load_keywords(self) -> None:
        """
        加载所有关键词文件并构建自动机
        """
        # 获取所有 csv 文件并按数字排序
        files = sorted(self.keywords_dir.glob("*.csv"), key=lambda x: int(x.stem))

        for file in files:
            category_id = int(file.stem)
            # 读取关键词文件，无表头
            df = pd.read_csv(file, header=None, dtype=str, keep_default_na=False)
            keywords = df[0].astype(str).tolist()

            # 为每个关键词添加到自动机
            for keyword in keywords:
                keyword = keyword.strip()
                if keyword and keyword not in self.category_map:
                    # 存储分类ID作为值
                    self.automaton.add_word(keyword, category_id)
                    self.category_map[keyword] = str(category_id)

            # 存储分类名称映射（这里使用文件名或可自定义）
            self.category_names[category_id] = f"category_{category_id}"

        # 构建自动机
        self.automaton.make_automaton()
        self.loaded = True

        print(f"已加载 {len(files)} 个分类，共 {len(self.category_map)} 个关键词")

    def load_category_keywords(self, category_id: int) -> ahocorasick.Automaton:
        """
        加载单个分类的关键词并构建独立自动机

        Args:
            category_id: 分类ID

        Returns:
            该分类的自动机
        """
        # 如果已缓存，直接返回
        if category_id in self.category_automatons:
            return self.category_automatons[category_id]

        file_path = self.keywords_dir / f"{category_id}.csv"
        if not file_path.exists():
            print(f"[KEYWORD] 分类 {category_id} 的关键词文件不存在")
            return None

        automaton = ahocorasick.Automaton()
        df = pd.read_csv(file_path, header=None, dtype=str, keep_default_na=False)
        keywords = df[0].astype(str).tolist()

        cleaned_keywords = []
        for keyword in keywords:
            keyword = keyword.strip()
            if keyword:
                automaton.add_word(keyword, category_id)
                cleaned_keywords.append(keyword)

        automaton.make_automaton()
        self.category_automatons[category_id] = automaton
        self.category_keywords[category_id] = cleaned_keywords

        print(f"[KEYWORD] 已加载分类 {category_id} 的 {len(cleaned_keywords)} 个关键词")
        return automaton

    def match(self, text: str) -> List[Tuple[int, int, str]]:
        """
        匹配文本中的关键词

        Args:
            text: 待匹配的文本

        Returns:
            匹配结果列表，每个元素为 (结束位置, 分类ID, 关键词)
        """
        if not self.loaded:
            self.load_keywords()

        return list(self.automaton.iter(text))

    def match_category(self, text: str, category_id: int, length_threshold: Optional[int] = None) -> bool:
        """
        匹配文本中是否包含指定分类的关键词

        匹配规则：
        - 关键词长度 > 阈值：单个命中即算命中
        - 关键词长度 <= 阈值：需要命中两个不同的关键词才算命中

        Args:
            text: 待匹配的文本
            category_id: 分类ID
            length_threshold: 可选，覆盖默认的长度阈值

        Returns:
            是否匹配到该分类的关键词
        """
        if category_id not in self.category_keywords:
            if self.load_category_keywords(category_id) is None:
                return False

        threshold = length_threshold if length_threshold is not None else self.length_threshold
        keywords = self.category_keywords.get(category_id, [])
        if not keywords:
            return False

        short_hit_count = 0  # 短关键词（长度<=阈值）命中数

        for keyword in keywords:
            if keyword in text:
                if len(keyword) > threshold:
                    # 长关键词命中1个即算命中
                    return True
                else:
                    short_hit_count += 1
                    if short_hit_count >= 2:
                        # 短关键词命中2个即算命中
                        return True

        return False

    def get_matched_keywords(self, text: str) -> List[str]:
        """
        获取匹配到的关键词列表

        Args:
            text: 待匹配的文本

        Returns:
            匹配到的关键词列表
        """
        matches = self.match(text)
        return [keyword for _, _, keyword in matches]

    def get_matched_categories(self, text: str) -> Set[int]:
        """
        获取匹配到的分类ID集合

        Args:
            text: 待匹配的文本

        Returns:
            匹配到的分类ID集合
        """
        matches = self.match(text)
        return set(category_id for _, category_id, _ in matches)

    def has_match(self, text: str, category_id: Optional[int] = None) -> bool:
        """
        检查文本中是否包含关键词

        Args:
            text: 待匹配的文本
            category_id: 可选，指定检查的分类ID

        Returns:
            是否匹配到关键词
        """
        if category_id is not None:
            return category_id in self.get_matched_categories(text)
        return len(self.match(text)) > 0

    def get_category_names(self) -> Dict[int, str]:
        """
        获取分类ID到名称的映射

        Returns:
            分类映射字典
        """
        if not self.loaded:
            self.load_keywords()
        return self.category_names


# 全局关键词匹配器实例
_KEYWORD_MATCHER = None
_KEYWORD_MATCHER_LOCK = None

def _get_keyword_matcher(keywords_dir: str = "", length_threshold: int = 4) -> KeywordMatcher:
    """
    获取全局关键词匹配器实例（单例）

    Args:
        keywords_dir: 关键词目录，默认为环境变量或"关键词2"
        length_threshold: 关键词长度阈值，长关键词命中1个即算命中，短关键词需命中2个才算命中

    Returns:
        关键词匹配器实例
    """
    global _KEYWORD_MATCHER, _KEYWORD_MATCHER_LOCK
    if _KEYWORD_MATCHER is None:
        import threading
        _KEYWORD_MATCHER_LOCK = _KEYWORD_MATCHER_LOCK or threading.Lock()
        with _KEYWORD_MATCHER_LOCK:
            if _KEYWORD_MATCHER is None:
                dir_path = keywords_dir or os.environ.get("KEYWORDS_DIR", "关键词2")
                # 从环境变量读取长度阈值
                env_threshold = int(os.environ.get("KEYWORD_MATCH_LENGTH_THRESHOLD", str(length_threshold)))
                _KEYWORD_MATCHER = KeywordMatcher(dir_path, length_threshold=env_threshold)
    return _KEYWORD_MATCHER