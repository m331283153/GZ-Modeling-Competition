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
        加载所有关键词文件并构建全局AC自动机（一次性构建，一次性扫描）
        """
        # 获取所有 csv 文件并按数字排序
        files = sorted(self.keywords_dir.glob("*.csv"), key=lambda x: int(x.stem))

        for file in files:
            category_id = int(file.stem)
            # 读取关键词文件，无表头
            df = pd.read_csv(file, header=None, dtype=str, keep_default_na=False)
            keywords = df[0].astype(str).tolist()

            # 为每个关键词添加到自动机，value 存 (category_id, keyword)
            # 这样一次扫描就能同时拿到分类ID和命中的关键词
            cleaned = []
            for keyword in keywords:
                keyword = keyword.strip()
                if keyword and keyword not in self.category_map:
                    self.automaton.add_word(keyword, (category_id, keyword))
                    self.category_map[keyword] = str(category_id)
                if keyword:
                    cleaned.append(keyword)
            self.category_keywords[category_id] = cleaned

            # 存储分类名称映射
            self.category_names[category_id] = f"category_{category_id}"

        # 构建自动机（O(N) 构建失败指针）
        self.automaton.make_automaton()
        self.loaded = True

        total = sum(len(v) for v in self.category_keywords.values())
        print(f"已加载 {len(files)} 个分类，共 {total} 个关键词（全局AC自动机）")

    def load_category_keywords(self, category_id: int) -> ahocorasick.Automaton:
        """
        加载单个分类的关键词列表（仅用于兼容旧接口，实际匹配由全局自动机完成）

        Args:
            category_id: 分类ID

        Returns:
            占位 True（兼容接口）
        """
        # 触发全局加载
        if not self.loaded:
            self.load_keywords()

        if category_id not in self.category_keywords:
            # 尝试单独加载该分类文件
            file_path = self.keywords_dir / f"{category_id}.csv"
            if not file_path.exists():
                print(f"[KEYWORD] 分类 {category_id} 的关键词文件不存在")
                return None
            df = pd.read_csv(file_path, header=None, dtype=str, keep_default_na=False)
            cleaned = []
            for keyword in df[0].astype(str).tolist():
                keyword = keyword.strip()
                if keyword:
                    cleaned.append(keyword)
                    self.automaton.add_word(keyword, (category_id, keyword))
            self.category_keywords[category_id] = cleaned
            self.automaton.make_automaton()
            self.category_names[category_id] = f"category_{category_id}"

        return True

    def match_all(self, text: str) -> Dict[int, Dict[str, int]]:
        """
        【核心优化】使用全局AC自动机一次扫描，返回所有分类的命中统计

        复杂度：O(text_length + 命中数)

        Args:
            text: 待匹配的文本

        Returns:
            {
                category_id: {
                    'long': 长关键词命中数（去重）,
                    'short': 短关键词命中数（去重）,
                    'total': 总命中数
                },
                ...
            }
            没有命中的分类不会出现在结果中
        """
        if not self.loaded:
            self.load_keywords()

        if not text:
            return {}

        threshold = self.length_threshold
        # 用 set 去重（同一关键词多次匹配只算1次）
        long_hits: Dict[int, set] = {}
        short_hits: Dict[int, set] = {}

        for end_idx, (cat_id, keyword) in self.automaton.iter(text):
            if len(keyword) >= threshold:
                bucket = long_hits
            else:
                bucket = short_hits
            if cat_id not in bucket:
                bucket[cat_id] = set()
            bucket[cat_id].add(keyword)

        # 合并结果
        result = {}
        for cat_id in set(list(long_hits.keys()) + list(short_hits.keys())):
            l = len(long_hits.get(cat_id, set()))
            s = len(short_hits.get(cat_id, set()))
            result[cat_id] = {'long': l, 'short': s, 'total': l + s}
        return result

    def match(self, text: str) -> List[Tuple[int, int, str]]:
        """
        匹配文本中的关键词（兼容旧接口）

        Args:
            text: 待匹配的文本

        Returns:
            匹配结果列表，每个元素为 (结束位置, 分类ID, 关键词)
        """
        if not self.loaded:
            self.load_keywords()

        return [(end_idx, cat_id, keyword) for end_idx, (cat_id, keyword) in self.automaton.iter(text)]

    def match_category(self, text: str, category_id: int, length_threshold: Optional[int] = None) -> bool:
        """
        【优化版】使用全局AC自动机匹配指定分类

        匹配规则：
        - 关键词长度 >= 阈值：单个命中即算命中
        - 关键词长度 < 阈值：需要命中两个不同的关键词才算命中

        复杂度：O(text_length + 命中数)

        Args:
            text: 待匹配的文本
            category_id: 分类ID
            length_threshold: 可选，覆盖默认的长度阈值

        Returns:
            是否匹配到该分类的关键词
        """
        # 确保该分类已加载
        if category_id not in self.category_keywords:
            if self.load_category_keywords(category_id) is None:
                return False

        stats = self.match_all(text)
        cat_stats = stats.get(category_id)
        if not cat_stats:
            return False

        # 长关键词命中1个即算命中
        if cat_stats['long'] >= 1:
            return True
        # 短关键词命中2个即算命中
        if cat_stats['short'] >= 2:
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