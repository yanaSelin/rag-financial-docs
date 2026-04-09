"""DeepEval LLM judge backed by the project's Azure OpenAI client.

Wraps LLMClient._chat so deepeval metrics use the same endpoint and
deployment as the rest of the pipeline — no separate credentials needed.
"""

import logging
import os
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


class AzureJudge(DeepEvalBaseLLM):
    """DeepEval judge model wrapping the project's AzureChatOpenAI instance.

    Args:
        llm_client: Initialised LLMClient from src/llm.py.
    """

    def __init__(self, llm_client: Any) -> None:
        self._llm = llm_client.chat
        self._name = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "azure-gpt")

    def get_model_name(self) -> str:
        return self._name

    def load_model(self) -> Any:
        return self._llm

    def generate(self, prompt: str, schema: Any = None) -> tuple[Any, int]:
        """Generate a response, with optional structured output.

        When schema is provided, uses LangChain's with_structured_output so the
        LLM returns a validated Pydantic object directly — deepeval accepts both
        a Pydantic instance and a JSON string from this method.
        """
        if schema is not None:
            try:
                structured = self._llm.with_structured_output(schema)
                result = structured.invoke([HumanMessage(content=prompt)])
                return result, 0
            except Exception as exc:
                logger.debug("Structured output failed, falling back to text: %s", exc)

        response = self._llm.invoke([HumanMessage(content=prompt)])
        return str(response.content), 0

    async def a_generate(self, prompt: str, schema: Any = None) -> tuple[Any, int]:
        return self.generate(prompt, schema)
