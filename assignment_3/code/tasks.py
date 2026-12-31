"""Verifiable story-writing tasks built on TinyStories, shared by SFT (Assignment 2) and RL (Assignment 3).

Every example carries a natural-language prompt and machine-checkable constraints, so the same code verifies
SFT outputs and computes RL rewards:

  keywords  the story must contain each given word (whole word, case-insensitive)
  character the story must mention a character by name
  opening   the story must start with a given sentence
  length    the story must have a number of sentences within [min_sentences, max_sentences]
  avoid     the story must never use a given word
  continue  continue a given opening: at least `min_words` new words
  combo     character + two keywords + a sentence range at once

`check` returns one flag per constraint plus `format_ok` (non-empty, ends a sentence, 10-400 words, not degenerate);
`reward` is the fraction of satisfied constraints, halved when the output is malformed.
"""
import re

TASKS = ["keywords", "character", "opening", "length", "avoid", "continue", "combo"]
WORD = re.compile(r"[A-Za-z']+")
SENT_SPLIT = re.compile(r'(?<=[.!?])["\')\]]*\s+')


def words(text):
    return WORD.findall(text)


def sentences(text):
    return [s for s in SENT_SPLIT.split(text.strip()) if s and words(s)]


def norm(text):
    return " ".join(text.split()).casefold()


def has_word(text, w):
    return re.search(r"(?<![A-Za-z])" + re.escape(w) + "(?![A-Za-z])", text, re.I) is not None


def make_prompt(ex):
    """Natural-language prompt of an example from its task and constraints (the data files store it too)."""
    c, task = ex["constraints"], ex["task"]
    if task == "keywords":
        ws = c["keywords"]
        quoted = ", ".join('"' + w + '"' for w in ws[:-1]) + ' and "' + ws[-1] + '"'
        return f"Write a short story for young children that includes the words {quoted}."
    if task == "character":
        return f"Write a short story for young children about a character named {c['character']}."
    if task == "opening":
        return 'Write a short story for young children that starts with this sentence: "' + c["opening"] + '"'
    if task == "length":
        return f"Write a short story for young children in {c['min_sentences']} to {c['max_sentences']} sentences."
    if task == "avoid":
        return 'Write a short story for young children that never uses the word "' + c["avoid"] + '".'
    if task == "continue":
        return f"Continue this story for young children: {c['prefix']}"
    if task == "combo":
        return (f"Write a short story for young children about a character named {c['character']} that includes the words "
                + '"' + c["keywords"][0] + '" and "' + c["keywords"][1] + '"'
                + f", in {c['min_sentences']} to {c['max_sentences']} sentences.")
    raise ValueError(task)


def format_flags(resp):
    w = words(resp)
    grams = list(zip(w, w[1:], w[2:], w[3:]))
    dup = 1 - len(set(grams)) / max(1, len(grams))
    return dict(nonempty=bool(w), ends_sentence=bool(resp.strip()) and resp.strip()[-1] in ".!?\"')]",
                length_ok=10 <= len(w) <= 400, not_degenerate=dup < 0.5)


def check(ex, resp):
    """Per-constraint flags (True = satisfied) for one example and one model output."""
    c, task, out = ex["constraints"], ex["task"], {}
    if task in ("keywords", "combo"):
        for w in c["keywords"]:
            out[f"has:{w}"] = has_word(resp, w)
    if task in ("character", "combo"):
        out[f"has:{c['character']}"] = has_word(resp, c["character"])
    if task == "opening":
        out["starts_with"] = norm(resp).startswith(norm(c["opening"]))
    if task in ("length", "combo"):
        n = len(sentences(resp))
        out["sentence_range"] = c["min_sentences"] <= n <= c["max_sentences"]
    if task == "avoid":
        out[f"avoids:{c['avoid']}"] = not has_word(resp, c["avoid"])
    if task == "continue":
        body = resp.strip()
        if norm(body).startswith(norm(c["prefix"])):
            body = body[len(c["prefix"]):]
        out["min_words"] = len(words(body)) >= c["min_words"]
    out["format_ok"] = all(format_flags(resp).values())
    return out


def reward(ex, resp):
    """Course default reward for RL: fraction of constraints satisfied, halved if the output is malformed."""
    flags = check(ex, resp)
    cons = [v for k, v in flags.items() if k != "format_ok"]
    r = sum(cons) / max(1, len(cons))
    return r if flags["format_ok"] else 0.5 * r


def passed(ex, resp):
    """All constraints satisfied and well-formed."""
    return all(check(ex, resp).values())
