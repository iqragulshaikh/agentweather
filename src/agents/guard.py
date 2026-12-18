"""Numeric guard for LLM text: every decimal number and every percentage written in the
text must come from the facts the model was given (within rounding). A wrong unit or an
invented figure makes the output invalid, so the next model or the template is used."""
import re


def _numbers(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)


def numbers_ok(text, facts):
    allowed = []
    _numbers(facts, allowed)
    for tok in re.findall(r"\d+\.\d+|\d+(?=\s*%)", text):
        digits = len(tok.split(".")[1]) if "." in tok else 0
        v = float(tok)
        if not any(abs(v - f) <= 0.5 * 10 ** -digits + 0.01 * abs(f) for f in allowed):
            return False
    return True
