"""Reward functions for RL — the natural place to experiment.

Each function takes one example (with its machine-checkable constraints) and one model response, and returns a
float (the course default keeps it in [0, 1]). `dense` is the default used by the course evaluation.
"""
from tasks import check, passed


def dense(ex, resp, *, stopped=None):
    """Fraction of constraints satisfied, halved when the output is malformed (tasks.reward)."""
    flags = check(ex, resp)
    cons = [v for k, v in flags.items() if k != "format_ok"]
    r = sum(cons) / max(1, len(cons))
    return r if flags["format_ok"] else 0.5 * r


def binary(ex, resp, *, stopped=None):
    """1.0 only when every constraint holds and the output is well-formed."""
    return 1.0 if passed(ex, resp) else 0.0


def dense_with_stop(ex, resp, stopped=True):
    """`dense`, but a response that ran out of tokens without </s> is penalised (pass `stopped` from the sampler)."""
    return dense(ex, resp) * (0.5 if not stopped else 1.0)


def strict(ex, resp, *, stopped=None):
    """0 unless the output is well-formed (no repetition loops, ends a sentence, right length); then the fraction of
    satisfied constraints. A stronger guard against reward hacking than `dense`."""
    flags = check(ex, resp)
    if not flags["format_ok"]:
        return 0.0
    cons = [v for k, v in flags.items() if k != "format_ok"]
    return sum(cons) / max(1, len(cons))


def strict_stop(ex, resp, *, stopped):
    """Explicit EOS metadata is mandatory; format and stop gate partial credit."""
    if not isinstance(stopped, bool):
        raise TypeError("stopped must be an actual bool from the generated token IDs")
    return strict(ex, resp) if stopped else 0.0


REWARDS = {"dense": dense, "binary": binary, "strict": strict, "strict_stop": strict_stop}
