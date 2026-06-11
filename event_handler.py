"""expression_guard 事件处理器。

包含三个核心处理器：
1. ExpressionGuardStartupHandler: 监听 ON_START，在 scheduler 就绪后注册定时任务
2. ExpressionGuardSentHandler: 监听 ON_MESSAGE_SENT，对 bot 发出的消息执行重复检测
3. ExpressionGuardPromptInjector: 监听 ON_CHATTER_STEP，在生成前注入反重复提示
"""

from __future__ import annotations

import time
from typing import Any

from src.app.plugin_system.api.event_api import create_temporary_handler, unregister_temporary_handler
from src.app.plugin_system.api.log_api import get_logger
from src.core.components.base import BaseEventHandler
from src.core.components.types import EventType
from src.core.models.message import Message
from src.core.prompt.template import PROMPT_BUILD_EVENT
from src.kernel.event import EventDecision

from .config import ExpressionGuardConfig
from .template_engine import TemplateRegistry

logger = get_logger("expression_guard.event_handler")


def _resolve_config(plugin: Any) -> ExpressionGuardConfig:
    """获取插件配置。"""
    if isinstance(getattr(plugin, "config", None), ExpressionGuardConfig):
        return plugin.config
    return ExpressionGuardConfig()


def _get_registry(plugin: Any) -> TemplateRegistry:
    """获取绑定到插件实例的模板注册表。"""
    registry = getattr(plugin, "_expression_guard_registry", None)
    if isinstance(registry, TemplateRegistry):
        return registry

    config = _resolve_config(plugin)
    registry = TemplateRegistry(
        max_history=config.engine.max_history,
        window_seconds=config.detection.window_seconds,
        lcs_threshold=config.engine.lcs_threshold,
        min_fixed_words=config.engine.min_fixed_words,
        min_sentence_words=config.engine.min_sentence_words,
    )
    setattr(plugin, "_expression_guard_registry", registry)
    return registry


def _get_cooldown_map(plugin: Any) -> dict[str, float]:
    """获取拦截冷却时间映射。"""
    cooldown_map = getattr(plugin, "_expression_guard_cooldown_map", None)
    if isinstance(cooldown_map, dict):
        return cooldown_map
    cooldown_map = {}
    setattr(plugin, "_expression_guard_cooldown_map", cooldown_map)
    return cooldown_map


def _get_overused_cache(plugin: Any) -> dict[str, list[str]]:
    """获取过度使用模板缓存（用于 prompt 注入）。"""
    cache = getattr(plugin, "_expression_guard_overused_cache", None)
    if isinstance(cache, dict):
        return cache
    cache = {}
    setattr(plugin, "_expression_guard_overused_cache", cache)
    return cache


class ExpressionGuardSentHandler(BaseEventHandler):
    """监听 bot 发出的消息，执行过度使用检测。

    工作流程：
    1. 收到 ON_MESSAGE_SENT 事件
    2. 提取消息文本
    3. 对当前消息执行模板匹配（检测是否命中过度使用模板）
    4. 如果命中过度使用的模板且拦截启用，设置 continue_send = False
    5. 缓存过度使用信息，供 prompt 注入器在下次生成时使用

    注意：模板提取已移至 scheduler 定时任务，本处理器仅负责检测和拦截。
    """

    handler_name: str = "expression_guard_sent_handler"
    handler_description: str = "监听 bot 发送的消息，检测并拦截过度重复句式"
    weight: int = 8
    intercept_message: bool = True
    init_subscribe: list[EventType | str] = [EventType.ON_MESSAGE_SENT]

    async def execute(
        self, event_name: str, params: dict[str, Any]
    ) -> tuple[EventDecision, dict[str, Any]]:
        """处理消息发送事件。"""

        config = _resolve_config(self.plugin)
        if not config.plugin.enabled:
            return EventDecision.SUCCESS, params

        message = params.get("message")
        if not isinstance(message, Message):
            return EventDecision.SUCCESS, params

        # 只处理 bot 发出的文本消息
        text = (message.processed_plain_text or "").strip()
        if not text:
            return EventDecision.SUCCESS, params

        stream_id = str(message.stream_id or "").strip()
        now = time.time()

        # 获取模板注册表（仅用于匹配，不负责提取）
        registry = _get_registry(self.plugin)

        # 检测是否命中过度使用的模板
        should_block, overused = registry.check_and_record(
            text,
            max_hits_in_window=config.detection.max_hits_in_window,
            now=now,
        )

        if not overused:
            return EventDecision.SUCCESS, params

        # 有命中过度使用的模板
        overused_displays = [t.display for t in overused]
        logger.warning(
            f"检测到句式重复: stream={stream_id[:8] if stream_id else '?'}, "
            f"overused_templates={overused_displays}, text_preview={text[:60]}"
        )

        # 缓存过度使用信息供 prompt 注入器使用
        if config.prompt.inject_anti_repetition and stream_id:
            overused_cache = _get_overused_cache(self.plugin)
            overused_cache[stream_id] = overused_displays

        # 3. 检查是否需要拦截
        if not config.plugin.intercept_enabled:
            return EventDecision.SUCCESS, params

        # 检查冷却时间
        if stream_id:
            cooldown_map = _get_cooldown_map(self.plugin)
            last_intercept = cooldown_map.get(stream_id, 0.0)
            if (now - last_intercept) < config.detection.cooldown_seconds:
                logger.debug(
                    f"拦截冷却中，放行消息: stream={stream_id[:8]}, "
                    f"elapsed={now - last_intercept:.1f}s"
                )
                return EventDecision.SUCCESS, params
            cooldown_map[stream_id] = now

        # 4. 拦截消息
        params["continue_send"] = False
        logger.info(
            f"已拦截重复句式消息: stream={stream_id[:8] if stream_id else '?'}, "
            f"blocked_templates={overused_displays}"
        )

        return EventDecision.STOP, params


class ExpressionGuardPromptInjector(BaseEventHandler):
    """在 chatter 生成前注入反重复提示。

    当 ExpressionGuardSentHandler 检测到过度使用时，会缓存相关信息。
    本处理器在下一次 chatter step 时，通过临时事件监听器将反重复建议
    注入到 prompt 的 extra 区域，引导模型避免使用重复句式。
    """

    handler_name: str = "expression_guard_prompt_injector"
    handler_description: str = "在 chatter 生成前注入反重复提示"
    weight: int = 7
    intercept_message: bool = False
    init_subscribe: list[EventType | str] = [EventType.ON_CHATTER_STEP]

    async def execute(
        self, event_name: str, params: dict[str, Any]
    ) -> tuple[EventDecision, dict[str, Any]]:
        """处理 chatter step 事件。"""

        config = _resolve_config(self.plugin)
        if not config.plugin.enabled or not config.prompt.inject_anti_repetition:
            return EventDecision.SUCCESS, params

        stream_id = str(params.get("stream_id") or "").strip()
        if not stream_id:
            return EventDecision.SUCCESS, params

        # 检查是否有缓存的过度使用信息
        overused_cache = _get_overused_cache(self.plugin)
        overused_displays = overused_cache.pop(stream_id, None)
        if not overused_displays:
            # 即使没有缓存，也检查当前全局的过度使用模板
            registry = _get_registry(self.plugin)
            overused_templates = registry.get_overused_templates(
                max_hits_in_window=config.detection.max_hits_in_window,
            )
            if not overused_templates:
                return EventDecision.SUCCESS, params
            overused_displays = [t.display for t in overused_templates[:5]]

        # 构建反重复提示
        templates_text = "\n".join(f"  - {display}" for display in overused_displays[:5])
        reminder_text = config.prompt.reminder_template.replace("{templates}", templates_text)

        # 获取/创建 prompt 监听器 ID 映射
        listener_ids = getattr(self.plugin, "_expression_guard_prompt_listener_ids", None)
        if not isinstance(listener_ids, dict):
            listener_ids = {}
            setattr(self.plugin, "_expression_guard_prompt_listener_ids", listener_ids)

        # 替换旧的临时监听器
        previous_id = listener_ids.get(stream_id)
        if isinstance(previous_id, str) and previous_id:
            await unregister_temporary_handler(previous_id)

        # 创建临时 prompt 注入监听器
        async def _inject_anti_repetition(
            emitted_event_name: str,
            prompt_params: dict[str, Any],
        ) -> tuple[EventDecision, dict[str, Any]]:
            # 只注入到 default_chatter 的 user prompt
            if prompt_params.get("name") != "default_chatter_user_prompt":
                return EventDecision.PASS, prompt_params

            values = prompt_params.get("values")
            if not isinstance(values, dict):
                return EventDecision.PASS, prompt_params

            current_stream = str(values.get("stream_id") or "").strip()
            if current_stream != stream_id:
                return EventDecision.PASS, prompt_params

            # 注入反重复提示到 extra 字段
            existing_extra = str(values.get("extra") or "").strip()
            values["extra"] = (
                f"{existing_extra}\n\n{reminder_text}"
                if existing_extra
                else reminder_text
            )
            prompt_params["values"] = values
            listener_ids.pop(stream_id, None)
            logger.info(
                f"已注入反重复提示: stream={stream_id[:8]}, "
                f"template_count={len(overused_displays)}"
            )
            return EventDecision.SUCCESS, prompt_params

        listener_id = await create_temporary_handler(
            event_names=[PROMPT_BUILD_EVENT],
            handle_func=_inject_anti_repetition,
            priority=self.weight,
        )
        listener_ids[stream_id] = listener_id
        logger.debug(
            f"已创建反重复 prompt 监听器: stream={stream_id[:8]}, "
            f"listener_id={listener_id}, overused_count={len(overused_displays)}"
        )
        return EventDecision.SUCCESS, params


class ExpressionGuardStartupHandler(BaseEventHandler):
    """在 ON_START 事件触发时注册 scheduler 定时任务。

    ON_START 在 scheduler.start() 之后触发，此时调度器已就绪，
    可以安全地注册定时任务。
    """

    handler_name: str = "expression_guard_startup_handler"
    handler_description: str = "监听 ON_START 事件，注册定时提取和清理任务"
    weight: int = 0
    intercept_message: bool = False
    init_subscribe: list[EventType | str] = [EventType.ON_START]

    async def execute(
        self, event_name: str, params: dict[str, Any]
    ) -> tuple[EventDecision, dict[str, Any]]:
        """处理 ON_START 事件：注册定时任务并执行首次提取。"""

        plugin = self.plugin

        try:
            await plugin._register_schedules()
            logger.info("ON_START: expression_guard 定时任务注册成功")
        except Exception as exc:
            logger.error(f"ON_START: 注册 expression_guard 定时任务失败: {exc}", exc_info=True)

        # 启动时立即执行一次提取 + 持久化，确保数据不丢失
        try:
            await plugin._startup_once()
        except Exception as exc:
            logger.warning(f"ON_START: expression_guard 首次提取失败: {exc}")

        return EventDecision.SUCCESS, params


__all__ = [
    "ExpressionGuardSentHandler",
    "ExpressionGuardPromptInjector",
    "ExpressionGuardStartupHandler",
]
