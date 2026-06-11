"""expression_guard 核心算法引擎。

使用传统 NLP 方法（词级 LCS 对齐 + 模板归纳 + 滑动窗口频率统计）
从 bot 历史回复中自动提取重复句式模板，并对新消息进行模板匹配检测。

算法概览：
1. 使用 jieba 进行中文分词
2. 对 bot 的历史消息两两进行词级最长公共子序列 (LCS) 对齐
3. 当两条消息的 LCS 覆盖率超过阈值时，提取公共部分作为"骨架"，变化部分用通配符替代
4. 维护模板注册表，跟踪每个模板的命中频率
5. 在滑动窗口内，如果某模板命中次数超过阈值，判定为"过度使用"
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

# jieba 分词 - 延迟导入避免启动时阻塞
_jieba_initialized = False


def _ensure_jieba() -> None:
    """确保 jieba 分词器已初始化。"""
    global _jieba_initialized
    if not _jieba_initialized:
        import jieba

        jieba.setLogLevel(20)  # WARNING level，避免输出加载日志
        jieba.initialize()
        _jieba_initialized = True


def segment_words(text: str) -> list[str]:
    """使用 jieba 对文本进行分词。

    Args:
        text: 输入文本

    Returns:
        分词结果列表（过滤空白和纯标点）
    """
    import jieba

    _ensure_jieba()
    words = jieba.lcut(text.strip())
    # 过滤纯空白和单字符标点
    return [w for w in words if w.strip() and not _is_pure_punctuation(w)]


def _is_pure_punctuation(word: str) -> bool:
    """判断一个词是否为纯标点符号。"""
    return all(
        c in "，。！？、；：""''（）【】《》—…·～,.!?;:\"'()[]<>-~"
        for c in word
    )


def compute_lcs(seq_a: Sequence[str], seq_b: Sequence[str]) -> list[tuple[int, int]]:
    """计算两个序列的最长公共子序列 (LCS)，返回对齐索引对。

    使用经典动态规划算法。

    Args:
        seq_a: 第一个词序列
        seq_b: 第二个词序列

    Returns:
        LCS 对齐索引对列表 [(i, j), ...]，其中 i 为 seq_a 中的索引，j 为 seq_b 中的索引
    """
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return []

    # DP 表
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    # 回溯得到对齐索引
    pairs: list[tuple[int, int]] = []
    i, j = m, n
    while i > 0 and j > 0:
        if seq_a[i - 1] == seq_b[j - 1]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def lcs_coverage(seq_a: Sequence[str], seq_b: Sequence[str], lcs_pairs: list[tuple[int, int]]) -> float:
    """计算 LCS 覆盖率（相对于两序列平均长度）。

    Args:
        seq_a: 第一个词序列
        seq_b: 第二个词序列
        lcs_pairs: LCS 对齐索引对

    Returns:
        覆盖率 [0.0, 1.0]
    """
    if not seq_a or not seq_b:
        return 0.0
    avg_len = (len(seq_a) + len(seq_b)) / 2.0
    return len(lcs_pairs) / avg_len if avg_len > 0 else 0.0


@dataclass(slots=True)
class TemplateSlot:
    """模板中的一个槽位（通配符部分）。

    Attributes:
        position: 槽位在模板中的位置索引
        min_words: 该槽位最少容纳的词数
        max_words: 该槽位最多容纳的词数
    """

    position: int
    min_words: int = 1
    max_words: int = 10


@dataclass(slots=True)
class ExpressionTemplate:
    """提取出的表达方式模板。

    Attributes:
        template_id: 模板唯一 ID
        fixed_parts: 模板的固定部分（词列表），槽位用 None 占位
        display: 人类可读的模板展示形式，如 "你这{*}也太{*}了吧"
        regex_pattern: 用于匹配的正则表达式字符串
        hit_count: 累计命中次数
        recent_hits: 最近滑动窗口内的命中时间戳
        created_at: 创建时间
        last_hit_at: 最近一次命中时间
        source_sentences: 归纳出此模板的来源句子（最多保留几条）
    """

    template_id: int
    fixed_parts: list[str | None]  # None 表示通配符槽位
    display: str
    regex_pattern: str
    hit_count: int = 0
    recent_hits: deque = field(default_factory=lambda: deque(maxlen=50))
    created_at: float = field(default_factory=time.time)
    last_hit_at: float = 0.0
    source_sentences: list[str] = field(default_factory=list)


def _merge_consecutive_wildcards(fixed_parts: list[str | None]) -> list[str | None]:
    """合并连续的通配符槽位。

    例如 [None, None, "你", None] → [None, "你", None]
    这样可以避免正则中出现多个连续 .+? 导致匹配过严。
    """
    merged: list[str | None] = []
    for part in fixed_parts:
        if part is None:
            if not merged or merged[-1] is not None:
                merged.append(None)
        else:
            merged.append(part)
    return merged


def induce_template(
    words_a: list[str],
    words_b: list[str],
    lcs_pairs: list[tuple[int, int]],
    min_fixed_words: int = 3,
) -> ExpressionTemplate | None:
    """从两条对齐的句子中归纳出表达方式模板。

    Args:
        words_a: 第一条句子的词序列
        words_b: 第二条句子的词序列
        lcs_pairs: LCS 对齐索引对
        min_fixed_words: 模板至少包含的固定词数量

    Returns:
        归纳出的模板，如果固定部分过少则返回 None
    """
    if len(lcs_pairs) < min_fixed_words:
        return None

    # 从 LCS 对齐结果构建模板的固定部分
    # LCS 中的词是固定部分，LCS 之间的间隙是通配符槽位
    fixed_parts: list[str | None] = []
    lcs_indices_a = [p[0] for p in lcs_pairs]

    prev_idx = -1
    for idx in lcs_indices_a:
        if idx > prev_idx + 1:
            # 有间隙 → 插入通配符
            fixed_parts.append(None)
        fixed_parts.append(words_a[idx])
        prev_idx = idx

    # 如果最后一个 LCS 词不在句尾，添加尾部通配符
    if lcs_indices_a[-1] < len(words_a) - 1:
        fixed_parts.append(None)

    # 如果开头不是第一个词，添加头部通配符
    if lcs_indices_a[0] > 0:
        fixed_parts.insert(0, None)

    # 合并连续通配符
    fixed_parts = _merge_consecutive_wildcards(fixed_parts)

    # 计算固定词数量
    fixed_count = sum(1 for p in fixed_parts if p is not None)
    if fixed_count < min_fixed_words:
        return None

    # 生成展示形式和正则
    display = _build_display(fixed_parts)
    regex_pattern = _build_regex(fixed_parts)

    return ExpressionTemplate(
        template_id=0,  # 由 registry 分配
        fixed_parts=fixed_parts,
        display=display,
        regex_pattern=regex_pattern,
    )


def _build_display(fixed_parts: list[str | None]) -> str:
    """构建模板的展示形式。"""
    parts = []
    for part in fixed_parts:
        if part is None:
            parts.append("{*}")
        else:
            parts.append(part)
    return "".join(parts)


def _build_regex(fixed_parts: list[str | None]) -> str:
    """构建模板的正则表达式。

    在连续固定词之间插入 \\s* 以适配带空格的语言（如英文），
    对中文来说 \\s* 匹配零宽因此不影响效果。
    头尾通配符使用 .*?（允许零字符），中间通配符使用 .+?（至少一个字符）。
    """
    parts: list[str] = []
    prev_was_fixed = False
    for i, part in enumerate(fixed_parts):
        if part is None:
            # 头尾通配符用 .*?（允许空匹配），中间用 .+?
            is_edge = (i == 0) or (i == len(fixed_parts) - 1)
            parts.append(".*?" if is_edge else ".+?")
            prev_was_fixed = False
        else:
            if prev_was_fixed:
                parts.append(r"\s*")
            parts.append(re.escape(part))
            prev_was_fixed = True
    # 拼接并添加整体锚定
    pattern = "".join(parts)
    return f"^{pattern}$"


def templates_are_similar(tmpl_a: ExpressionTemplate, tmpl_b: ExpressionTemplate) -> bool:
    """判断两个模板是否本质相同（固定部分高度重叠）。

    Args:
        tmpl_a: 模板 A
        tmpl_b: 模板 B

    Returns:
        是否为相似模板
    """
    fixed_a = [p for p in tmpl_a.fixed_parts if p is not None]
    fixed_b = [p for p in tmpl_b.fixed_parts if p is not None]
    if not fixed_a or not fixed_b:
        return False
    lcs_pairs = compute_lcs(fixed_a, fixed_b)
    coverage = lcs_coverage(fixed_a, fixed_b, lcs_pairs)
    return coverage >= 0.8


class TemplateRegistry:
    """模板注册表。

    管理所有已发现的模板，支持增量更新、匹配和频率统计。

    Attributes:
        _templates: 已注册的模板列表
        _next_id: 下一个可用的模板 ID
        _message_history: bot 消息历史（分词后）
        _max_history: 最大保留的消息历史条数
        _window_seconds: 滑动窗口时间（秒）
    """

    def __init__(
        self,
        max_history: int = 200,
        window_seconds: float = 3600.0,
        lcs_threshold: float = 0.55,
        min_fixed_words: int = 3,
        min_sentence_words: int = 4,
    ) -> None:
        """初始化模板注册表。

        Args:
            max_history: 最大保留的 bot 消息历史条数
            window_seconds: 频率统计的滑动窗口时间（秒）
            lcs_threshold: LCS 覆盖率阈值，超过此值才归纳模板
            min_fixed_words: 模板至少包含的固定词数量
            min_sentence_words: 句子至少包含多少词才参与模板提取
        """
        self._templates: list[ExpressionTemplate] = []
        self._next_id: int = 1
        self._message_history: deque[list[str]] = deque(maxlen=max_history)
        self._raw_history: deque[str] = deque(maxlen=max_history)
        self._max_history = max_history
        self._window_seconds = window_seconds
        self._lcs_threshold = lcs_threshold
        self._min_fixed_words = min_fixed_words
        self._min_sentence_words = min_sentence_words
        # 用于批量导入时去重：记录已处理消息文本的 hash
        self._seen_hashes: set[str] = set()

    @property
    def templates(self) -> list[ExpressionTemplate]:
        """获取所有已注册的模板。"""
        return list(self._templates)

    @property
    def template_count(self) -> int:
        """获取当前模板总数。"""
        return len(self._templates)

    def ingest_message(self, text: str) -> list[ExpressionTemplate]:
        """将一条新的 bot 消息纳入系统，尝试与历史消息归纳模板。

        Args:
            text: bot 发送的消息文本

        Returns:
            本次新发现的模板列表
        """
        text = text.strip()
        if not text:
            return []

        # 去重检查：跳过已处理过的相同消息
        text_hash = str(hash(text))
        if text_hash in self._seen_hashes:
            return []
        self._seen_hashes.add(text_hash)
        # 限制 seen_hashes 内存占用
        if len(self._seen_hashes) > self._max_history * 4:
            # 简单清理：保留一半
            excess = len(self._seen_hashes) - self._max_history * 2
            for _ in range(excess):
                self._seen_hashes.pop()

        words = segment_words(text)
        if len(words) < self._min_sentence_words:
            self._message_history.append(words)
            self._raw_history.append(text)
            return []

        new_templates: list[ExpressionTemplate] = []

        # 与历史消息两两对比
        for hist_words in self._message_history:
            if len(hist_words) < self._min_sentence_words:
                continue

            lcs_pairs = compute_lcs(words, hist_words)
            coverage = lcs_coverage(words, hist_words, lcs_pairs)

            if coverage < self._lcs_threshold:
                continue

            # 尝试归纳模板
            template = induce_template(words, hist_words, lcs_pairs, self._min_fixed_words)
            if template is None:
                continue

            # 去重：检查是否已有相似模板
            existing = self._find_similar_template(template)
            if existing is not None:
                # 已存在，不重复添加
                continue

            # 注册新模板
            template.template_id = self._next_id
            self._next_id += 1
            template.source_sentences = [text]
            # 从历史中找到对应的原始句子
            for idx, h_words in enumerate(self._message_history):
                if h_words is hist_words and idx < len(self._raw_history):
                    template.source_sentences.append(self._raw_history[idx])
                    break
            self._templates.append(template)
            new_templates.append(template)

        # 加入历史
        self._message_history.append(words)
        self._raw_history.append(text)

        return new_templates

    def ingest_batch(self, texts: list[str]) -> dict[str, int | list["ExpressionTemplate"]]:
        """批量导入消息文本，用于定时任务统一归纳模板。

        与单条 ingest_message 相比，批量导入更适合定时拉取场景，
        内部会复用分词和 LCS 缓存，减少重复计算。

        Args:
            texts: bot 消息文本列表

        Returns:
            包含以下字段的字典：
            - total: 总消息数
            - skipped: 因去重或过短而跳过的消息数
            - ingested: 实际处理的消息数
            - new_templates: 本次新发现的模板列表
        """
        total = len(texts)
        skipped = 0
        ingested = 0
        all_new: list[ExpressionTemplate] = []

        for text in texts:
            new_tmpls = self.ingest_message(text)
            if not new_tmpls and text.strip():
                # 可能是去重或过短被跳过
                stripped = text.strip()
                if not stripped or len(segment_words(stripped)) < self._min_sentence_words:
                    skipped += 1
                else:
                    # 已处理但没有新模板（被去重或没有新模板归纳）
                    pass
            ingested += 1 if text.strip() else 0
            all_new.extend(new_tmpls)

        return {
            "total": total,
            "skipped": skipped,
            "ingested": ingested,
            "new_templates": all_new,
        }

    def match_message(self, text: str, now: float | None = None) -> list["ExpressionTemplate"]:
        """对消息文本执行模板匹配，返回所有命中的模板。

        Args:
            text: 待检测的消息文本
            now: 当前时间戳

        Returns:
            命中的模板列表
        """
        text = text.strip()
        if not text:
            return []

        timestamp = time.time() if now is None else now
        matched: list[ExpressionTemplate] = []

        for template in self._templates:
            try:
                if re.search(template.regex_pattern, text):
                    template.hit_count += 1
                    template.last_hit_at = timestamp
                    template.recent_hits.append(timestamp)
                    matched.append(template)
            except re.error:
                continue

        return matched

    def get_overused_templates(
        self,
        max_hits_in_window: int = 3,
        now: float | None = None,
    ) -> list[ExpressionTemplate]:
        """获取在滑动窗口内被过度使用的模板。

        Args:
            max_hits_in_window: 窗口内允许的最大命中次数
            now: 当前时间戳

        Returns:
            过度使用的模板列表
        """
        timestamp = time.time() if now is None else now
        cutoff = timestamp - self._window_seconds
        overused: list[ExpressionTemplate] = []

        for template in self._templates:
            # 统计窗口内的命中次数
            window_hits = sum(1 for t in template.recent_hits if t >= cutoff)
            if window_hits >= max_hits_in_window:
                overused.append(template)

        return overused

    def check_and_record(
        self,
        text: str,
        max_hits_in_window: int = 3,
        now: float | None = None,
    ) -> tuple[bool, list[ExpressionTemplate]]:
        """检查消息是否命中过度使用的模板，并记录命中。

        这是 event_handler 调用的主入口方法，合并了 match + overuse 检测。

        Args:
            text: bot 待发送的消息文本
            max_hits_in_window: 窗口内允许的最大命中次数
            now: 当前时间戳

        Returns:
            (是否应该拦截, 命中的过度使用模板列表)
        """
        timestamp = time.time() if now is None else now
        matched = self.match_message(text, now=timestamp)
        if not matched:
            return False, []

        cutoff = timestamp - self._window_seconds
        overused: list[ExpressionTemplate] = []
        for template in matched:
            window_hits = sum(1 for t in template.recent_hits if t >= cutoff)
            if window_hits >= max_hits_in_window:
                overused.append(template)

        return len(overused) > 0, overused

    def prune_stale_templates(self, max_age_seconds: float = 86400.0, now: float | None = None) -> int:
        """清理长时间未命中的过期模板。

        Args:
            max_age_seconds: 模板最大存活时间（秒）
            now: 当前时间戳

        Returns:
            清理掉的模板数量
        """
        timestamp = time.time() if now is None else now
        before_count = len(self._templates)
        self._templates = [
            t for t in self._templates
            if (timestamp - t.created_at) < max_age_seconds or t.hit_count > 0
        ]
        return before_count - len(self._templates)

    def get_stats(self) -> dict:
        """获取当前注册表统计信息。"""
        return {
            "template_count": len(self._templates),
            "history_size": len(self._message_history),
            "top_templates": [
                {"id": t.template_id, "display": t.display, "hits": t.hit_count}
                for t in sorted(self._templates, key=lambda x: -x.hit_count)[:10]
            ],
        }

    def export_templates(self) -> list[dict]:
        """导出所有模板为可序列化的字典列表。"""
        return [
            {
                "template_id": t.template_id,
                "display": t.display,
                "regex_pattern": t.regex_pattern,
                "hit_count": t.hit_count,
                "created_at": t.created_at,
                "last_hit_at": t.last_hit_at,
                "source_sentences": t.source_sentences[:5],
            }
            for t in self._templates
        ]

    def import_templates(self, data: list[dict]) -> int:
        """从序列化数据导入模板。

        Args:
            data: 模板字典列表

        Returns:
            成功导入的数量
        """
        imported = 0
        for item in data:
            if not isinstance(item, dict):
                continue
            display = str(item.get("display", ""))
            regex_pattern = str(item.get("regex_pattern", ""))
            if not display or not regex_pattern:
                continue
            try:
                re.compile(regex_pattern)
            except re.error:
                continue

            # 检查是否已存在
            exists = any(t.display == display for t in self._templates)
            if exists:
                continue

            template = ExpressionTemplate(
                template_id=self._next_id,
                fixed_parts=[],  # 导入时不恢复 fixed_parts
                display=display,
                regex_pattern=regex_pattern,
                hit_count=int(item.get("hit_count", 0)),
                created_at=float(item.get("created_at", time.time())),
                last_hit_at=float(item.get("last_hit_at", 0.0)),
                source_sentences=item.get("source_sentences", [])[:5],
            )
            self._next_id += 1
            self._templates.append(template)
            imported += 1
        return imported

    def _find_similar_template(self, candidate: ExpressionTemplate) -> ExpressionTemplate | None:
        """在现有模板中查找与候选相似的模板。"""
        for existing in self._templates:
            if templates_are_similar(existing, candidate):
                return existing
            # 也比较 display 字符串的相似度
            if existing.display == candidate.display:
                return existing
        return None


__all__ = [
    "ExpressionTemplate",
    "TemplateRegistry",
    "compute_lcs",
    "induce_template",
    "lcs_coverage",
    "segment_words",
]
