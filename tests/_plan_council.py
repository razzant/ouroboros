"""Shared gated chat transport for plan council tests."""

import threading


class _Council:
    """The seats' chat transport under the REAL review substrate: a seat answers its reply only once its gate
    opens, so its producer writes its own retained outcome and settles through custody, as in production."""

    def __init__(self, replies):
        self.replies, self.calls = dict(replies), []
        self.workers = []
        self.gates = {model: threading.Event() for model in replies}

    def __call__(self):  # LLMClient()
        return self

    def chat(self, **kwargs):
        model = kwargs["model"]
        self.calls.append(model)
        self.workers.append(threading.current_thread())
        assert self.gates[model].wait(30), f"{model} was never released"
        return {"content": self.replies[model]}, {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01,
                                                  "resolved_model": model}

    def release(self, *models):
        for model in models or tuple(self.gates):
            self.gates[model].set()
