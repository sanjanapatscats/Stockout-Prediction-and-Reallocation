"""LLM access. OpenAiClient is the real one; MockLlmClient exists only for offline testing."""
import json

from utils.loadEnv import requireOpenAiKey


class OpenAiClient:
    """Thin wrapper over the OpenAI chat API that returns JSON text and tracks token usage."""

    def __init__(self, model):
        from openai import OpenAI

        requireOpenAiKey()  # loads utils/.env, then OpenAI() reads OPENAI_API_KEY
        self.client = OpenAI()
        self.model = model
        self.promptTokens = 0
        self.completionTokens = 0
        self.nCalls = 0

    def complete(self, systemPrompt, userPrompt, context=None):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": systemPrompt},
                {"role": "user", "content": userPrompt},
            ],
        )
        self.nCalls += 1
        self.promptTokens += response.usage.prompt_tokens
        self.completionTokens += response.usage.completion_tokens
        return response.choices[0].message.content

    def usageSummary(self):
        return {"model": self.model, "nCalls": self.nCalls,
                "promptTokens": self.promptTokens, "completionTokens": self.completionTokens}


class MockLlmClient:
    """TEST ONLY. Labels from simple rank rules; it is not an LLM and knows nothing about groceries."""

    def __init__(self):
        self.nCalls = 0

    def complete(self, systemPrompt, userPrompt, context=None):
        self.nCalls += 1
        categories = [{"id": row["id"], "archetype": self.guessArchetype(row),
                       "confidence": 0.5} for row in context["rows"]]
        return json.dumps({"categories": categories})

    @staticmethod
    def guessArchetype(row):
        if row["morningRank"] >= 70 and row["stapleRank"] >= 50:
            return "dairy"
        if row["tempRank"] >= 75:
            return "fruitsAndVegetables"
        if row["stapleRank"] >= 60:
            return "fruitsAndVegetables"
        if row["stapleRank"] <= 25:
            return "seafood"
        return "meat" if row["eveningRank"] >= 50 else "poultry"

    def usageSummary(self):
        return {"model": "mock (no real LLM used)", "nCalls": self.nCalls,
                "promptTokens": 0, "completionTokens": 0}


def getLlmClient(useMock, model):
    return MockLlmClient() if useMock else OpenAiClient(model)
