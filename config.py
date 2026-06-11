"""expression_guard 插件配置。

配置文件默认路径：config/plugins/expression_guard/config.toml
"""

from __future__ import annotations

from typing import ClassVar

from src.core.components.base.config import BaseConfig, Field, SectionBase, config_section


class ExpressionGuardConfig(BaseConfig):
    """表达方式防重复守卫插件配置。"""

    config_name: ClassVar[str] = "config"
    config_description: ClassVar[str] = "表达方式防重复守卫插件配置"

    @config_section("plugin")
    class PluginSection(SectionBase):
        """插件基础设置。"""

        enabled: bool = Field(
            default=True,
            description="是否启用表达方式防重复守卫",
        )
        intercept_enabled: bool = Field(
            default=True,
            description="是否在检测到过度重复时拦截消息（False 则仅记录日志）",
        )

    @config_section("engine")
    class EngineSection(SectionBase):
        """模板提取引擎设置。"""

        max_history: int = Field(
            default=200,
            description="保留的 bot 历史消息最大条数，用于模板提取",
        )
        lcs_threshold: float = Field(
            default=0.55,
            description="LCS 覆盖率阈值（0-1），超过此值的两条消息才会归纳模板",
        )
        min_fixed_words: int = Field(
            default=3,
            description="模板至少包含的固定词数量",
        )
        min_sentence_words: int = Field(
            default=4,
            description="句子至少包含多少词才参与模板提取",
        )
        max_templates: int = Field(
            default=100,
            description="最多保留的模板数量，超出则淘汰低频模板",
        )
        template_max_age_hours: float = Field(
            default=72.0,
            description="模板最大存活时间（小时），超过且无命中的模板会被清理",
        )

    @config_section("detection")
    class DetectionSection(SectionBase):
        """重复检测设置。"""

        window_seconds: float = Field(
            default=3600.0,
            description="滑动窗口时间（秒），在此时间窗口内统计模板命中频率",
        )
        max_hits_in_window: int = Field(
            default=3,
            description="窗口内同一模板允许的最大命中次数，超过则判定为过度使用",
        )
        cooldown_seconds: float = Field(
            default=60.0,
            description="拦截冷却时间（秒），避免短时间内反复拦截同一会话",
        )

    @config_section("schedule")
    class ScheduleSection(SectionBase):
        """定时批量提取设置。

        通过 scheduler 定期拉取 bot 历史消息进行模板归纳，
        替代在发送事件热路径上做模板提取的方式。
        """

        interval_seconds: int = Field(
            default=300,
            description="调度任务执行间隔（秒），即每隔多久拉取一次新消息",
        )
        lookback_hours: float = Field(
            default=6.0,
            description="每次拉取时向前回溯的时间窗口（小时）",
        )
        max_messages: int = Field(
            default=200,
            description="每次调度最多拉取的 bot 消息条数（按 person_id 精确查询）",
        )
        startup_delay_seconds: float = Field(
            default=30.0,
            description="插件加载后延迟多久执行第一次调度（秒），避免启动时数据库未就绪",
        )

    @config_section("prompt")
    class PromptSection(SectionBase):
        """提示词注入设置。"""

        inject_anti_repetition: bool = Field(
            default=True,
            description="是否在检测到重复模板后注入反重复提示到下次生成",
        )
        reminder_template: str = Field(
            default=(
                "注意：你最近频繁使用以下句式模板，请在本次回复中避免使用类似结构，"
                "尝试用更多样的表达方式：\n{templates}"
            ),
            description="反重复提示模板，{templates} 将被替换为过度使用的模板列表",
        )

    @config_section("persistence")
    class PersistenceSection(SectionBase):
        """持久化设置。"""

        auto_save: bool = Field(
            default=True,
            description="是否自动持久化模板数据",
        )
        save_interval_seconds: float = Field(
            default=300.0,
            description="自动保存间隔（秒）",
        )
        store_name: str = Field(
            default="expression_guard",
            description="JSON 存储命名空间",
        )

    plugin: PluginSection = Field(default_factory=PluginSection)
    engine: EngineSection = Field(default_factory=EngineSection)
    detection: DetectionSection = Field(default_factory=DetectionSection)
    schedule: ScheduleSection = Field(default_factory=ScheduleSection)
    prompt: PromptSection = Field(default_factory=PromptSection)
    persistence: PersistenceSection = Field(default_factory=PersistenceSection)
