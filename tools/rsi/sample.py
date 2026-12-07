# Samples answers to tasks: "hf" runs a Hugging Face checkpoint with transformers on the local GPU (batched, for small
# models and tests); "openai" calls an OpenAI-compatible chat endpoint (abla-grad serve, or a server on rented GPUs).
# Temperature 0 is greedy. Returns, per prompt, a list of n answers.
import json
import urllib.request


class HfSampler:
    def __init__(self, checkpoint, template_kwargs=None, max_new_tokens=512, batch=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16).cuda().eval()
        self.kwargs = template_kwargs or {}
        self.max_new_tokens = max_new_tokens
        self.batch = batch

    def prompt_text(self, messages):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **self.kwargs)

    def sample(self, prompts, n=1, temperature=0.0):
        texts = [self.prompt_text([{"role": "user", "content": p}]) for p in prompts for _ in range(n)]
        out = []
        for i in range(0, len(texts), self.batch):
            enc = self.tok(texts[i : i + self.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None, top_p=0.95 if temperature > 0 else None,
                                          pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return [out[j * n : (j + 1) * n] for j in range(len(prompts))]

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()


class OpenAiSampler:
    def __init__(self, url, model="default", max_new_tokens=512):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.max_new_tokens = max_new_tokens

    def sample(self, prompts, n=1, temperature=0.0):
        out = []
        for p in prompts:
            answers = []
            for _ in range(n):
                body = {"model": self.model, "messages": [{"role": "user", "content": p}], "temperature": temperature,
                        "max_tokens": self.max_new_tokens}
                req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    answers.append(json.load(r)["choices"][0]["message"]["content"] or "")
            out.append(answers)
        return out

    def close(self):
        pass
