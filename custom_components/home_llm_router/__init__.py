"""The Local LLM Conversation integration."""
from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Final

from homeassistant.components import conversation as ha_conversation
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import ATTR_ENTITY_ID, Platform, CONF_HOST, CONF_PORT, CONF_SSL, CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv, llm, device_registry as dr, entity_registry as er
from homeassistant.util.json import JsonObjectType
from types import MappingProxyType

import voluptuous as vol

from .const import (
    ALLOWED_SERVICE_CALL_ARGUMENTS,
    DOMAIN,
    HOME_LLM_API_ID,
    SERVICE_TOOL_NAME,
    SERVICE_TOOL_ALLOWED_SERVICES,
    SERVICE_TOOL_ALLOWED_DOMAINS,
    CONF_BACKEND_TYPE,
    CONF_ENTRY_TYPE,
    ENTRY_TYPE_ROUTER,
    CONF_INSTALLED_LLAMACPP_VERSION,
    CONF_SELECTED_LANGUAGE,
    CONF_API_KEY,
    CONF_API_PATH,
    CONF_CHAT_MODEL, CONF_DOWNLOADED_MODEL_QUANTIZATION, CONF_DOWNLOADED_MODEL_FILE, CONF_REQUEST_TIMEOUT, CONF_MAX_TOOL_CALL_ITERATIONS,
    CONF_ENABLE_STREAMING, CONF_USE_SERVER_SAMPLING_DEFAULTS,
    CONF_REFRESH_SYSTEM_PROMPT, CONF_REMEMBER_CONVERSATION, CONF_REMEMBER_NUM_INTERACTIONS, CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
    CONF_PROMPT, CONF_TEMPERATURE, CONF_TOP_K, CONF_TOP_P, CONF_MIN_P, CONF_TYPICAL_P, CONF_MAX_TOKENS,
    CONF_USE_IN_CONTEXT_LEARNING_EXAMPLES, CONF_IN_CONTEXT_EXAMPLES_FILE, CONF_NUM_IN_CONTEXT_EXAMPLES, CONF_EXTRA_ATTRIBUTES_TO_EXPOSE, 
    CONF_THINKING_PREFIX, CONF_THINKING_SUFFIX, CONF_TOOL_CALL_PREFIX, CONF_TOOL_CALL_SUFFIX,
    CONF_PROMPT_CACHING_ENABLED, CONF_PROMPT_CACHING_INTERVAL, CONF_CONTEXT_LENGTH,
    CONF_LLAMACPP_BATCH_SIZE, CONF_LLAMACPP_THREAD_COUNT, CONF_LLAMACPP_BATCH_THREAD_COUNT,
    CONF_LLAMACPP_ENABLE_FLASH_ATTENTION, CONF_USE_GBNF_GRAMMAR, CONF_GBNF_GRAMMAR_FILE,
    CONF_TEXT_GEN_WEBUI_PRESET, CONF_TEXT_GEN_WEBUI_CHAT_MODE, CONF_ENABLE_LEGACY_TOOL_CALLING,
    CONF_OLLAMA_JSON_MODE, CONF_OLLAMA_KEEP_ALIVE_MIN,
    DEFAULT_BACKEND_TYPE,
    BACKEND_TYPE_LLAMA_CPP,
    BACKEND_TYPE_TEXT_GEN_WEBUI,
    BACKEND_TYPE_GENERIC_OPENAI,
    BACKEND_TYPE_GENERIC_OPENAI_RESPONSES,
    BACKEND_TYPE_LLAMA_CPP_SERVER,
    BACKEND_TYPE_OLLAMA,
    BACKEND_TYPE_ANTHROPIC,
    BACKEND_TYPE_LLAMA_EXISTING_OLD,
    BACKEND_TYPE_LLAMA_HF_OLD,
)
from .entity import LocalLLMClient, LocalLLMConfigEntry
from .backends.llamacpp import LlamaCppClient
from .backends.generic_openai import GenericOpenAIAPIClient, GenericOpenAIResponsesAPIClient
from .backends.tailored_openai import TextGenerationWebuiClient, LlamaCppServerClient
from .backends.ollama import OllamaAPIClient
from .backends.anthropic import AnthropicAPIClient
from .utils import get_llama_cpp_python_version, download_model_from_hf, wrap_tool_result
from .router_agent import RouterConversationAgent

_LOGGER = logging.getLogger(__name__)

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS = (Platform.CONVERSATION,  Platform.AI_TASK)

BACKEND_TO_CLS: dict[str, type[LocalLLMClient]] = {
    BACKEND_TYPE_LLAMA_CPP: LlamaCppClient,
    BACKEND_TYPE_GENERIC_OPENAI: GenericOpenAIAPIClient,
    BACKEND_TYPE_GENERIC_OPENAI_RESPONSES: GenericOpenAIResponsesAPIClient,
    BACKEND_TYPE_TEXT_GEN_WEBUI: TextGenerationWebuiClient,
    BACKEND_TYPE_LLAMA_CPP_SERVER: LlamaCppServerClient,
    BACKEND_TYPE_OLLAMA: OllamaAPIClient,
    BACKEND_TYPE_ANTHROPIC: AnthropicAPIClient,
}

async def async_setup_entry(hass: HomeAssistant, entry: LocalLLMConfigEntry) -> bool:

    # make sure the API is registered
    if not any([x.id == HOME_LLM_API_ID for x in llm.async_get_apis(hass)]):
        llm.async_register_api(hass, HomeLLMAPI(hass))

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = entry

    # Router entry — no backend setup needed
    if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_ROUTER:
        await _async_ensure_router_agent(hass)
        return True

    # Backend entry — current flow
    def create_client(backend_type):
        _LOGGER.debug("Creating Local LLM client of type %s", backend_type)
        client_options = {**dict(entry.data), **dict(entry.options)}
        return BACKEND_TO_CLS[backend_type](hass, client_options)

    backend_type = entry.data.get(CONF_BACKEND_TYPE, DEFAULT_BACKEND_TYPE)
    entry.runtime_data = await hass.async_add_executor_job(create_client, backend_type)

    try:
        await entry.runtime_data.async_validate_startup(entry)
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except Exception:
        hass.data[DOMAIN].pop(entry.entry_id, None)
        raise

    entry.async_on_unload(entry.add_update_listener(_async_update_listener))

    await _async_ensure_router_agent(hass)

    # Register router_configure service (once)
    if "services_registered" not in hass.data.get(DOMAIN, {}):

        async def _handle_router_configure(service_call: ServiceCall) -> ServiceResponse:
            return await async_router_configure(hass, dict(service_call.data))

        hass.services.async_register(
            DOMAIN,
            "router_configure",
            _handle_router_configure,
            schema=vol.Schema(
                {
                    vol.Optional("embedding"): vol.Schema(
                        {
                            vol.Required("base_url"): str,
                            vol.Optional("api_key", default=""): str,
                            vol.Required("model"): str,
                            vol.Optional("dimensions", default=1024): int,
                        }
                    ),
                    vol.Optional("routes", default=list): [
                        vol.Schema(
                            {
                                vol.Required("name"): str,
                                vol.Optional("label"): str,
                                vol.Required("target"): str,
                                vol.Optional("threshold", default=0.70): float,
                                vol.Optional("priority", default=100): int,
                                vol.Optional("utterances", default=list): [str],
                            }
                        )
                    ],
                    vol.Optional("fallback"): vol.Any(str, None),
                    vol.Optional("complexity"): vol.Schema(
                        {
                            vol.Optional("enabled", default=False): bool,
                            vol.Optional("base_url", default=""): str,
                            vol.Optional("model", default="kev-latest"): str,
                            vol.Optional("timeout", default=10.0): float,
                            vol.Optional("threshold", default=0.5): float,
                            vol.Optional("simple_target", default=""): str,
                            vol.Optional("complex_target", default=""): str,
                            vol.Optional("instructions", default=""): str,
                        }
                    ),
                }
            ),
            supports_response=SupportsResponse.OPTIONAL,
        )
        hass.data.setdefault(DOMAIN, {})["services_registered"] = True
        _LOGGER.debug("Router configure service registered")

    return True


async def _async_ensure_router_agent(hass: HomeAssistant) -> None:
    """Create Router ConfigEntry + RouterConversationAgent if not present."""
    # Create Router ConfigEntry if none exists
    from homeassistant.config_entries import ConfigEntry, SOURCE_IMPORT

    has_router_entry = any(
        e.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_ROUTER
        for e in hass.config_entries.async_entries(DOMAIN)
    )
    if not has_router_entry:
        router_entry = ConfigEntry(
            version=3,
            minor_version=3,
            domain=DOMAIN,
            title="Router Configuration",
            data={CONF_ENTRY_TYPE: ENTRY_TYPE_ROUTER},
            options={},
            source=SOURCE_IMPORT,
        )
        await hass.config_entries.async_add(router_entry)
        _LOGGER.debug("Router ConfigEntry created")

    # Create Router ConversationAgent entity if not present
    if "router_agent" in hass.data.get(DOMAIN, {}):
        return
    router = RouterConversationAgent(hass)
    component = hass.data.get(ha_conversation.DATA_COMPONENT)
    if component is None:
        _LOGGER.warning("Router Agent: conversation component not ready, DATA_COMPONENT=%s", ha_conversation.DATA_COMPONENT)
        return
    await component.async_add_entities([router])
    hass.data.setdefault(DOMAIN, {})["router_agent"] = router
    _LOGGER.info(
        "Router Agent registered: entity_id=%s, hass.data[%s].entities=%d available backends",
        router.entity_id,
        ha_conversation.DATA_COMPONENT,
        len(list(component.entities)) if hasattr(component, 'entities') else -1,
    )


async def async_router_configure(
    hass: HomeAssistant, config_data: dict[str, Any]
) -> dict[str, Any]:
    """Handle router configuration from service call."""
    router: RouterConversationAgent | None = hass.data.get(DOMAIN, {}).get("router_agent")
    if not router:
        raise HomeAssistantError("Router Agent is not registered.")

    from .router_config import RouterConfigData

    new_config = RouterConfigData.from_dict(config_data)
    router.config_store._loaded = True
    await router.config_store.async_save(new_config)

    router._initialized = False
    await router.async_initialize()

    return {"status": "ok", "routes": len(new_config.routes)}


async def _async_update_listener(hass: HomeAssistant, entry: LocalLLMConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)

async def async_unload_entry(hass: HomeAssistant, entry: LocalLLMConfigEntry) -> bool:
    """Unload the integration."""
    # Router entry — no platform setup to unload
    if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_ROUTER:
        hass.data[DOMAIN].pop(entry.entry_id, None)
        return True

    if not await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        return False

    if entry.data[CONF_BACKEND_TYPE] == BACKEND_TYPE_LLAMA_CPP:
        # clean up any disk cache resources
        def cleanup_cache_dir():
            model_name = entry.data.get(CONF_CHAT_MODEL) or entry.options.get(CONF_CHAT_MODEL)
            if not model_name:
                return
            cache_dir = model_name.strip().replace(" ", "_").lower()
            full_path = os.path.join(hass.config.media_dirs.get("local", hass.config.path("media")), "kv_cache", cache_dir)
            shutil.rmtree(full_path, ignore_errors=True)

        await hass.async_add_executor_job(cleanup_cache_dir)
    hass.data[DOMAIN].pop(entry.entry_id)
    return True


async def async_migrate_entry(hass: HomeAssistant, config_entry: LocalLLMConfigEntry):
    """Migrate old entry."""
    # Router entries don't need migration
    if config_entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_ROUTER:
        return True

    _LOGGER.debug("Migrating from version %s", config_entry.version)

    # 1 -> 2: This was a breaking change so force users to re-create entries
    if config_entry.version == 1:
        _LOGGER.error("Cannot upgrade models that were created prior to v0.3. Please delete and re-create them.")
        return False

    # Migrate the config_entry to be an entry + sub-entry
    if config_entry.version == 2:
        ENTRY_DATA_KEYS = [CONF_BACKEND_TYPE]
        ENTRY_OPTIONS_KEYS = [CONF_SELECTED_LANGUAGE, CONF_HOST, CONF_PORT, CONF_SSL, CONF_API_KEY, CONF_API_PATH]
        SUBENTRY_KEYS = [
            CONF_CHAT_MODEL, CONF_DOWNLOADED_MODEL_QUANTIZATION, CONF_DOWNLOADED_MODEL_FILE, CONF_REQUEST_TIMEOUT, CONF_MAX_TOOL_CALL_ITERATIONS,
            CONF_ENABLE_STREAMING,
            CONF_REFRESH_SYSTEM_PROMPT, CONF_REMEMBER_CONVERSATION, CONF_REMEMBER_NUM_INTERACTIONS, CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
            CONF_LLM_HASS_API, CONF_PROMPT, CONF_TEMPERATURE, CONF_TOP_K, CONF_TOP_P, CONF_MIN_P, CONF_TYPICAL_P, CONF_MAX_TOKENS,
            CONF_USE_IN_CONTEXT_LEARNING_EXAMPLES, CONF_IN_CONTEXT_EXAMPLES_FILE, CONF_NUM_IN_CONTEXT_EXAMPLES, CONF_EXTRA_ATTRIBUTES_TO_EXPOSE, 
            CONF_THINKING_PREFIX, CONF_THINKING_SUFFIX, CONF_TOOL_CALL_PREFIX, CONF_TOOL_CALL_SUFFIX,
            CONF_PROMPT_CACHING_ENABLED, CONF_PROMPT_CACHING_INTERVAL, CONF_CONTEXT_LENGTH,
            CONF_LLAMACPP_BATCH_SIZE, CONF_LLAMACPP_THREAD_COUNT, CONF_LLAMACPP_BATCH_THREAD_COUNT,
            CONF_LLAMACPP_ENABLE_FLASH_ATTENTION, CONF_USE_GBNF_GRAMMAR, CONF_GBNF_GRAMMAR_FILE,
            CONF_TEXT_GEN_WEBUI_PRESET, CONF_TEXT_GEN_WEBUI_CHAT_MODE, CONF_ENABLE_LEGACY_TOOL_CALLING,
            CONF_OLLAMA_JSON_MODE, CONF_OLLAMA_KEEP_ALIVE_MIN
        ]

        # Build entry data/options & subentry data from existing options and model info
        source_data = {**config_entry.data}
        source_data.update(config_entry.options)

        entry_data = { k: v for k, v in source_data.items() if k in ENTRY_DATA_KEYS }
        entry_options = { k: v for k, v in source_data.items() if k in ENTRY_OPTIONS_KEYS }
        subentry_data = { k: v for k, v in source_data.items() if k in SUBENTRY_KEYS }

        backend = config_entry.data[CONF_BACKEND_TYPE]
        if backend == BACKEND_TYPE_LLAMA_EXISTING_OLD or backend == BACKEND_TYPE_LLAMA_HF_OLD:
            backend = BACKEND_TYPE_LLAMA_CPP
            entry_data[CONF_BACKEND_TYPE] = BACKEND_TYPE_LLAMA_CPP
            entry_options[CONF_INSTALLED_LLAMACPP_VERSION] = await hass.async_add_executor_job(get_llama_cpp_python_version)
        else:
            # ensure all remote backends have a path set
            entry_options[CONF_API_PATH] = entry_options.get(CONF_API_PATH, "")
        
        entry_title = BACKEND_TO_CLS[backend].get_name(entry_options)

        subentry = ConfigSubentry(
            data=MappingProxyType(subentry_data),
            subentry_type="conversation",
            title=config_entry.title.split("'")[-2],
            unique_id=None,
        )

        # create sub-entry
        hass.config_entries.async_add_subentry(config_entry, subentry)

        # update the parent entry
        hass.config_entries.async_update_entry(config_entry, title=entry_title, data=entry_data, options=entry_options, version=3)

        _LOGGER.debug("Migration to subentries complete")
    
    if config_entry.version == 3 and config_entry.minor_version == 0:
        # add the downloaded model file to options if missing
        if config_entry.data.get(CONF_BACKEND_TYPE) == BACKEND_TYPE_LLAMA_CPP:
            for subentry in config_entry.subentries.values():
                if subentry.data.get(CONF_DOWNLOADED_MODEL_FILE) is None:
                    model_name = subentry.data[CONF_CHAT_MODEL]
                    quantization_type = subentry.data[CONF_DOWNLOADED_MODEL_QUANTIZATION]
                    storage_folder = os.path.join(hass.config.media_dirs.get("local", hass.config.path("media")), "models")

                    new_options = dict(subentry.data)
                    file_name = await hass.async_add_executor_job(download_model_from_hf, model_name, quantization_type, storage_folder, True)
                    new_options[CONF_DOWNLOADED_MODEL_FILE] = file_name

                    hass.config_entries.async_update_subentry(
                        config_entry, subentry, data=MappingProxyType(new_options)
                    )

        hass.config_entries.async_update_entry(config_entry, minor_version=1)
        
        _LOGGER.debug("Migration to add downloaded model file complete") 

    if config_entry.version == 3 and config_entry.minor_version == 1:
        # convert selected APIs from single value to list
        api_to_convert = config_entry.options.get(CONF_LLM_HASS_API)
        new_options = dict(config_entry.options)
        if api_to_convert is not None:
            new_options[CONF_LLM_HASS_API] = [api_to_convert]
        else:
            new_options[CONF_LLM_HASS_API] = []

        hass.config_entries.async_update_entry(
            config_entry, options=MappingProxyType(new_options)
        )
        hass.config_entries.async_update_entry(config_entry, minor_version=2)

    if config_entry.version == 3 and config_entry.minor_version == 2:
        # don't auto enable server default sampling when upgrading because the user might depend on the current settings
        new_options = dict(config_entry.options)
        if CONF_USE_SERVER_SAMPLING_DEFAULTS not in new_options:
            new_options[CONF_USE_SERVER_SAMPLING_DEFAULTS] = False
            hass.config_entries.async_update_entry(
                config_entry, options=MappingProxyType(new_options)
            )

        hass.config_entries.async_update_entry(config_entry, minor_version=3)

    return True

class HassServiceTool(llm.Tool):
    """Tool to get the current time."""

    name: Final[str] = SERVICE_TOOL_NAME
    description: Final[str] = "Executes a Home Assistant service"

    # Optional. A voluptuous schema of the input parameters.
    parameters = vol.Schema({
        vol.Required('service'): str,
        vol.Required('target_device'): str,
        vol.Optional('rgb_color'): str,
        vol.Optional('brightness'): float,
        vol.Optional('temperature'): float,
        vol.Optional('humidity'): float,
        vol.Optional('fan_mode'): str,
        vol.Optional('hvac_mode'): str,
        vol.Optional('preset_mode'): str,
        vol.Optional('duration'): str,
        vol.Optional('item'): str,
    })

    ALLOWED_SERVICES: Final[list[str]] = SERVICE_TOOL_ALLOWED_SERVICES
    ALLOWED_DOMAINS: Final[list[str]] = SERVICE_TOOL_ALLOWED_DOMAINS

    integration: Final[str] = DOMAIN

    async def async_call(
        self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context: llm.LLMContext
    ) -> llm.ToolResult:
        """Call the tool."""
        try:
            domain, service = tuple(tool_input.tool_args["service"].split("."))
        except ValueError:
            return wrap_tool_result({ "result": "unknown service" })

        target_device = tool_input.tool_args["target_device"]

        if domain not in self.ALLOWED_DOMAINS or service not in self.ALLOWED_SERVICES:
            return wrap_tool_result({ "result": "unknown service" })

        if domain == "script" and service not in ["reload", "turn_on", "turn_off", "toggle"]:
            return wrap_tool_result({ "result": "unknown service" })

        service_data = {ATTR_ENTITY_ID: target_device}
        for attr in ALLOWED_SERVICE_CALL_ARGUMENTS:
            if attr in tool_input.tool_args.keys():
                service_data[attr] = tool_input.tool_args[attr]
        try:
            await hass.services.async_call(
                domain,
                service,
                service_data=service_data,
                blocking=True,
            )
        except Exception:
            _LOGGER.exception("Failed to execute service for model")
            return wrap_tool_result({ "result": "failed" })

        return wrap_tool_result({ "result": "success" })

class HomeLLMAPI(llm.API):
    """
    An API that allows calling Home Assistant services to maintain compatibility
    with the older (v3 and older) Home LLM models
    """

    def __init__(self, hass: HomeAssistant) -> None:
        """Init the class."""
        super().__init__(
            hass=hass,
            id=HOME_LLM_API_ID,
            name="Home Assistant Services",
        )

    async def async_get_api_instance(self, llm_context: llm.LLMContext) -> llm.APIInstance:
        """Return the instance of the API."""
        return llm.APIInstance(
            api=self,
            api_prompt="Call services in Home Assistant by passing the service name and the device to control. Designed for Home-LLM Models (v1-v3)",
            llm_context=llm_context,
            tools=[HassServiceTool()],
        )
