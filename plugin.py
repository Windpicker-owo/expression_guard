"""expression_guard 插件入口。

表达方式防重复守卫插件：通过传统 NLP 算法（词级 LCS + 模板归纳 + 频率统计）
自动从 bot 的历史回复中提取重复句式模板，并在检测到过度使用时拦截消息，
同时注入反重复提示引导模型使用更多样的表达方式。

架构：
- 定时任务（scheduler）定期拉取 bot 历史消息进行模板归纳（批量提取）
- ON_MESSAGE_SENT 事件处理器仅负责检测重复和拦截（不在热路径上做模板提取）
- ON_CHATTER_STEP 事件处理器负责在生成前注入反重复提示
"""

from __future__ import annotations

import time
from typing import Any

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.api.storage_api import load_json, save_json
from src.app.plugin_system.base import BasePlugin, register_plugin
from src.kernel.scheduler import TriggerType, get_unified_scheduler

from .config import ExpressionGuardConfig
from .event_handler import (
    ExpressionGuardPromptInjector,
    ExpressionGuardSentHandler,
    ExpressionGuardStartupHandler,
)
from .template_engine import TemplateRegistry

logger = get_logger("expression_guard")

_TASK_NAME_INGEST = "expression_guard_ingest"
_TASK_NAME_MAINTENANCE = "expression_guard_maintenance"


def _get_registry(plugin: Any) -> TemplateRegistry:
    """获取绑定到插件实例的模板注册表。"""
    registry = getattr(plugin, "_expression_guard_registry", None)
    if isinstance(registry, TemplateRegistry):
        return registry

    config = plugin.config if isinstance(plugin.config, ExpressionGuardConfig) else ExpressionGuardConfig()
    registry = TemplateRegistry(
        max_history=config.engine.max_history,
        window_seconds=config.detection.window_seconds,
        lcs_threshold=config.engine.lcs_threshold,
        min_fixed_words=config.engine.min_fixed_words,
        min_sentence_words=config.engine.min_sentence_words,
    )
    setattr(plugin, "_expression_guard_registry", registry)
    return registry


def _get_config(plugin: Any) -> ExpressionGuardConfig:
    """获取插件配置。"""
    if isinstance(getattr(plugin, "config", None), ExpressionGuardConfig):
        return plugin.config
    return ExpressionGuardConfig()


@register_plugin
class ExpressionGuardPlugin(BasePlugin):
    """表达方式防重复守卫插件。

    使用传统 NLP 算法自动发现 bot 回复中的重复句式，
    并通过消息拦截 + 提示注入的双重机制引导模型避免套用固定模板。

    模板提取由 scheduler 定时任务完成，不在消息发送热路径上做计算。
    """

    plugin_name: str = "expression_guard"
    plugin_description: str = "基于传统算法的表达方式防重复守卫，自动提取句式模板并检测过度使用"
    plugin_version: str = "1.0.0"

    configs: list[type] = [ExpressionGuardConfig]
    dependent_components: list[str] = []

    def __init__(self, config: ExpressionGuardConfig | None = None) -> None:
        """初始化插件。"""
        super().__init__(config)
        self._schedule_ids: list[str] = []
        self._last_ingest_timestamp: float = 0.0  # 上次批量提取的时间戳

    def get_components(self) -> list[type]:
        """返回插件组件类。"""
        if isinstance(self.config, ExpressionGuardConfig) and not self.config.plugin.enabled:
            return []
        return [
            ExpressionGuardStartupHandler,
            ExpressionGuardSentHandler,
            ExpressionGuardPromptInjector,
        ]

    async def on_plugin_loaded(self) -> None:
        """插件加载后：恢复持久化数据。

        scheduler 定时任务注册延迟到 ON_START 事件触发时执行，
        因为 on_plugin_loaded 时调度器尚未启动。
        """

        config = _get_config(self)

        # 恢复持久化的模板数据
        if config.persistence.auto_save:
            await self._restore_templates()

        # 初始化 _last_ingest_timestamp：
        # 首次运行从当前时间回溯 lookback_hours，后续从上次提取时间继续
        lookback_seconds = config.schedule.lookback_hours * 3600.0
        self._last_ingest_timestamp = time.time() - lookback_seconds

        logger.info("expression_guard 插件加载完成")

    async def on_plugin_unloaded(self) -> None:
        """插件卸载时：保存数据并移除 scheduler 任务。"""

        # 最终保存
        config = _get_config(self)
        if config.persistence.auto_save:
            await self._save_templates()

        # 移除 scheduler 注册的任务
        if self._schedule_ids:
            scheduler = get_unified_scheduler()
            for schedule_id in self._schedule_ids:
                try:
                    await scheduler.remove_schedule(schedule_id)
                except Exception:
                    pass
            self._schedule_ids.clear()

        logger.info("expression_guard 插件卸载完成")

    # ==================== Scheduler 注册 ====================

    async def _register_schedules(self) -> None:
        """注册定时任务。"""
        config = _get_config(self)
        ingest_interval = max(60, config.schedule.interval_seconds)
        # 维护任务间隔：取保存间隔和模板清理间隔的较小值，确保定期持久化
        save_interval = config.persistence.save_interval_seconds
        prune_interval = max(3600.0, config.engine.template_max_age_hours * 3600.0 / 5)
        maintenance_interval = min(save_interval, prune_interval)
        startup_delay = max(0.0, config.schedule.startup_delay_seconds)

        scheduler = get_unified_scheduler()

        # 注册定时提取任务
        ingest_id = await scheduler.create_schedule(
            callback=self._ingestion_job,
            trigger_type=TriggerType.TIME,
            trigger_config={
                "delay_seconds": startup_delay,
                "interval_seconds": ingest_interval,
            },
            is_recurring=True,
            task_name=_TASK_NAME_INGEST,
            force_overwrite=True,
        )

        # 注册定时清理 + 持久化任务
        maintenance_id = await scheduler.create_schedule(
            callback=self._maintenance_job,
            trigger_type=TriggerType.TIME,
            trigger_config={
                "delay_seconds": startup_delay + 60,
                "interval_seconds": maintenance_interval,
            },
            is_recurring=True,
            task_name=_TASK_NAME_MAINTENANCE,
            force_overwrite=True,
        )

        self._schedule_ids = [ingest_id, maintenance_id]
        logger.info(
            f"expression_guard 定时任务已注册: "
            f"ingest_interval={ingest_interval}s, "
            f"maintenance_interval={maintenance_interval:.0f}s"
        )

    # ==================== 启动时一次性执行 ====================

    async def _startup_once(self) -> None:
        """启动时立即执行一次提取 + 持久化，确保模板数据不会丢失。

        由 ExpressionGuardStartupHandler 在 ON_START 事件中调用。
        """
        await self._ingestion_job()

        config = _get_config(self)
        if config.persistence.auto_save:
            await self._save_templates()

    # ==================== 定时提取任务 ====================

    async def _ingestion_job(self) -> None:
        """定时任务：从 message_api 拉取 bot 历史消息并批量提取模板。

        使用 get_messages_by_time_for_users 直接按 person_id 查询 bot 消息，
        limit 直接作用于 bot 消息数量，避免拉取大量无关消息。

        工作流程：
        1. 按 person_id=["bot"] 查询时间窗口内的 bot 消息
        2. 提取文本并批量导入模板引擎
        3. 更新 _last_ingest_timestamp
        """
        from src.app.plugin_system.api import message_api

        config = _get_config(self)
        registry = _get_registry(self)
        now = time.time()

        start_time = self._last_ingest_timestamp
        end_time = now

        # 直接查询 bot 消息，limit 精确控制 bot 消息数量
        try:
            messages = await message_api.get_messages_by_time_for_users(
                start_time=start_time,
                end_time=end_time,
                person_ids=["bot"],
                limit=config.schedule.max_messages,
                limit_mode="latest",
            )
        except Exception as exc:
            logger.warning(f"expression_guard 拉取消息失败: {exc}")
            return

        if not messages:
            logger.debug(
                f"expression_guard 定时提取无新 bot 消息: "
                f"window=[{start_time:.0f} -> {end_time:.0f}]"
            )
            self._last_ingest_timestamp = now
            return

        # 提取消息文本（仅处理文本消息，跳过表情包/图片/语音等非文本类型）
        bot_texts: list[str] = []
        for msg in messages:
            msg_type = str(msg.get("message_type") or "")
            if msg_type and msg_type != "text":
                continue
            text = str(msg.get("processed_plain_text") or msg.get("content") or "").strip()
            if text:
                bot_texts.append(text)

        if not bot_texts:
            logger.debug(
                f"expression_guard 定时提取无有效文本: "
                f"bot_msgs={len(messages)}, window=[{start_time:.0f} -> {end_time:.0f}]"
            )
            self._last_ingest_timestamp = now
            return

        # 批量导入
        result = registry.ingest_batch(bot_texts)
        new_templates = result.get("new_templates", [])
        new_displays = [t.display for t in new_templates[:5]]

        logger.info(
            f"expression_guard 定时提取完成: "
            f"bot_msgs={len(bot_texts)}, "
            f"new_templates={len(new_templates)}"
            + (f", samples={new_displays}" if new_templates else "")
        )

        self._last_ingest_timestamp = now

    # ==================== 定时清理 + 持久化任务 ====================

    async def _maintenance_job(self) -> None:
        """定时任务：清理过期模板 + 持久化当前模板数据。"""
        config = _get_config(self)
        registry = _get_registry(self)

        # 清理过期模板
        max_age = config.engine.template_max_age_hours * 3600.0
        pruned = registry.prune_stale_templates(max_age_seconds=max_age)
        if pruned > 0:
            logger.info(f"expression_guard 清理过期模板: count={pruned}")

        # 持久化
        if config.persistence.auto_save:
            await self._save_templates()

    # ==================== 持久化 ====================

    async def _restore_templates(self) -> None:
        """从 JSON 存储恢复模板数据。"""
        config = _get_config(self)
        try:
            data = await load_json(config.persistence.store_name, "templates")
            if data and isinstance(data.get("templates"), list):
                registry = _get_registry(self)
                imported = registry.import_templates(data["templates"])
                # 恢复上次提取时间戳
                last_ts = float(data.get("last_ingest_timestamp", 0.0))
                if last_ts > 0:
                    self._last_ingest_timestamp = last_ts
                if imported > 0:
                    logger.info(f"已恢复持久化模板: count={imported}")
        except Exception as exc:
            logger.warning(f"恢复模板数据失败: {exc}")

    async def _save_templates(self) -> None:
        """将模板数据保存到 JSON 存储。"""
        config = _get_config(self)
        try:
            registry = _get_registry(self)
            templates = registry.export_templates()
            await save_json(
                config.persistence.store_name,
                "templates",
                {
                    "templates": templates,
                    "stats": registry.get_stats(),
                    "last_ingest_timestamp": self._last_ingest_timestamp,
                },
            )
        except Exception as exc:
            logger.warning(f"保存模板数据失败: {exc}")
