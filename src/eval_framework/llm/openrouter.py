import os
from typing import Any, Callable, Sequence, Optional

from openai import OpenAI
from openai.types.chat import ChatCompletionAssistantMessageParam, ChatCompletionUserMessageParam

from eval_framework.llm.base import BaseLLM
from eval_framework.shared.types import RawCompletion, RawLoglikelihood
from eval_framework.tasks.base import Sample
from template_formatting.formatter import BaseFormatter, Message



class OpenRouterModel(BaseLLM):
    """
    LLM wrapper for OpenRouter API providing text/chat completions.
    """
    
    LLM_NAME: str | None = None
    DEFAULT_FORMATTER: Callable[[], BaseFormatter] | None = None

    def __init__(
        self,
        or_model_name: str | None = None,
        formatter: BaseFormatter | None = None,
        temperature: float | None = None,
        api_key: str | None = os.getenv("OPENROUTER_API_KEY"),
        base_url: str = "https://openrouter.ai/api/v1",
        **kwargs: Any,
    ) -> None:
        """
        Initialize the OpenRouterModel.

        Args:
            or_model_name: OpenRouter model name (e.g., "openai/gpt-4-turbo", "anthropic/claude-3-opus")
            formatter: Optional message formatter
            temperature: Sampling temperature (from 0.0 to 2.0)
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env variable)
            base_url: OpenRouter API base URL
            **kwargs: Additional arguments to pass to the OpenAI client
        """
        self._model_name = or_model_name or self.LLM_NAME
        assert self._model_name is not None, "A model name must be specified."
        
        self._formatter = formatter or (self.DEFAULT_FORMATTER() if self.DEFAULT_FORMATTER is not None else None)
        self._temperature = temperature if temperature is not None else 0.0
        assert 0.0 <= self._temperature <= 2.0, "Temperature must be between 0.0 and 2.0"

        # Initialize the OpenAI client with OpenRouter's base URL
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            **kwargs
        )

    def generate_from_messages(
        self,
        messages: list[Sequence[Message]],
        stop_sequences: list[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[RawCompletion]:
        """
        Generate completions for a batch of messages using OpenRouter API.
        """
        if temperature is None:
            temperature = self._temperature

        completions = []
        print("Messages:", messages)
        for message_list in messages:
            # Convert messages to the format expected by the API
            formatted_messages = []
            for msg in message_list:
                #print(msg.role, msg.role.value=="user")
                oai_msg = ChatCompletionUserMessageParam(role=msg.role.value, content=msg.content)
                formatted_messages.append(oai_msg)
                #if msg.role.value  == "user":
                #    formatted_messages.append(ChatCompletionUserMessageParam(role="user", content=msg.content))
                #elif msg.role.value  == "assistant":
                #    formatted_messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=msg.content))
                # Add other role types if needed

            print("###########")
            #print("###########")
            #print("formatted_messages")
            #print(messages)
            print(formatted_messages[-100:])

            try:
                response = self._client.chat.completions.create(
                    model=self._model_name,
                    messages=formatted_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop_sequences,
                    # logprobs=True,
                )
                
                #print("Resp:", response)
                print("Resp:", response.choices[0].message.content)
                completion_text = response.choices[0].message.content or ""


                #completions.append(RawCompletion(completion=completion_text))
                completions.append(RawCompletion(
                    prompt=str(formatted_messages),
                    prompt_sequence_positions= len(str(formatted_messages)),#-1,#prompt_token_count#len(toeknizer(prompt)),
                    completion=completion_text,
                    completion_sequence_positions= len(completion_text),#-1#completion_token_count,
                ))
                
            except Exception as e:
                # Re-raise any exceptions to be handled by the framework
                raise RuntimeError(f"Error generating completion with OpenRouter model {self._model_name}: {str(e)}") from e

        return completions

    def logprobs(self, samples: list[Sample]) -> list[RawLoglikelihood]:
        """
        Get log probabilities for a batch of samples.
        Note: OpenRouter's API may not support logprobs for all models.
        """
        raise NotImplementedError("logprobs not yet implemented for OpenRouter models")

    def _model_log_probs(self, prompt: str, num_choice_tokens: int) -> float:
        """
        Used by logprobs
        use the openrouter param logprobs=True,
        https://openrouter.ai/models?fmt=cards&q=lla&supported_parameters=top_p%2Clogprobs
        """
        raise NotImplementedError("logprobs not yet implemented for OpenRouter models")


# Example model classes for common OpenRouter models
class OpenRouter_GPT4(OpenRouterModel):
    """OpenRouter wrapper for GPT-4 models"""
    LLM_NAME = "openai/gpt-4-turbo"

class OpenRouter_Claude3Opus(OpenRouterModel):
    """OpenRouter wrapper for Claude 3 Opus"""
    LLM_NAME = "anthropic/claude-3-opus"


class OpenRouter_Claude3Sonnet(OpenRouterModel):
    """OpenRouter wrapper for Claude 3 Sonnet"""
    LLM_NAME = "anthropic/claude-3-sonnet"


class OpenRouter_Llama3_70B(OpenRouterModel):
    """OpenRouter wrapper for Meta Llama 3 70B"""
    LLM_NAME = "meta-llama/llama-3-70b-instruct"