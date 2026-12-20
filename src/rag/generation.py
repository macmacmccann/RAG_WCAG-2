import json
import os

from dotenv import load_dotenv

from .models import RetrievalResult

load_dotenv()


class GenerationError(RuntimeError):
    pass


class OpenAiCompatibleGenerator:
    """Minimal LLM generator for OpenAI-compatible chat completions APIs."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_config(cls, config: dict[str, object]) -> "OpenAiCompatibleGenerator":
        api_key_env = str(config.get("api_key_env") or "OPENAI_API_KEY")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise GenerationError(f"Missing API key. Set {api_key_env} in your environment or .env file.")
        return cls(
            api_key=api_key,
            base_url=str(config.get("base_url") or "https://api.openai.com/v1"),
            model=str(config.get("model") or "gpt-4o-mini"),
            timeout=float(config.get("timeout") or 60.0),
        )

    def generate(self, question: str, results: list[RetrievalResult]) -> str:
        prompt = render_answer_prompt(question, results)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You answer questions using the supplied context."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }
        return self._post(payload)

    def _post(self, payload: dict[str, object]) -> str:
        import urllib.error
        import urllib.request

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=url,
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise GenerationError(f"LLM API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise GenerationError(f"LLM API request failed: {exc}") from exc

        try:
            return str(body["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(f"Unexpected LLM API response: {body}") from exc


def build_generator(config: dict[str, object]):
    provider = str(config.get("provider") or "disabled").lower()
    if provider in {"disabled", "none", ""}:
        return None
    if provider == "openai_compatible":
        return OpenAiCompatibleGenerator.from_config(config)
    raise GenerationError(f"Unsupported generation provider: {provider}")


def render_answer_prompt(question: str, results: list[RetrievalResult]) -> str:
    context = "\n\n".join(
        f"[Source {i}] {item.chunk.document_id}\n{item.chunk.content}"
        for i, item in enumerate(results, start=1)
    )
    return (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
    )
