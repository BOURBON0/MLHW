"""Prompt formatting and small data helpers shared by SFT, RL and the evaluator.

Course default template (works with any tokenizer, including the 4096-vocabulary course tokenizer that has no chat
tokens):

    <s>Question: {prompt}\\nAnswer: {response}</s>

The prompt tokens are masked in the SFT loss; generation starts after "Answer:" and stops at </s>.
`template="chat"` uses the tokenizer's own chat template instead (models that already ship one).
"""
import gzip
import json
import lzma


def read_jsonl(path):
    """Iterate examples from .jsonl / .jsonl.xz / .jsonl.gz."""
    op = lzma.open if path.endswith(".xz") else gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def prompt_ids(tok, prompt, template="course"):
    if template == "chat":
        return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    ids = tok("Question: " + prompt + "\nAnswer:", add_special_tokens=False)["input_ids"]
    return ([tok.bos_token_id] if tok.bos_token_id is not None else []) + ids


def response_ids(tok, response, template="course", add_eos=True):
    if template == "chat":
        ids = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": response}])
        return ids[len(tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True)):]
    ids = tok(" " + response.strip(), add_special_tokens=False)["input_ids"]
    return ids + ([tok.eos_token_id] if add_eos and tok.eos_token_id is not None else [])


def build_example(tok, ex, template="course", max_len=512):
    """input_ids / labels (prompt masked with -100) for one SFT example; None when longer than max_len."""
    p, r = prompt_ids(tok, ex["prompt"], template), response_ids(tok, ex["response"], template)
    if len(p) + len(r) > max_len:
        return None
    return dict(input_ids=p + r, labels=[-100] * len(p) + r, prompt_len=len(p))


def decode_new(tok, sequences, prompt_lens):
    """Generated continuations (new tokens only), cut at a new 'Question:' if the model ignores </s>."""
    outs = []
    for seq, n in zip(sequences, prompt_lens):
        text = tok.decode(seq[n:], skip_special_tokens=True)
        for marker in ("\nQuestion:", "Question:"):
            cut = text.find(marker, 20)
            if cut > 0:
                text = text[:cut]
        outs.append(text.strip())
    return outs
