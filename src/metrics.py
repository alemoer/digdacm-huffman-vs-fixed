"""Character Error Rate (CER) and error propagation length (propLen) metrics."""
from rapidfuzz.distance import Levenshtein


def metrics(txText, rxText):
    """Compute [CER, propLen] between transmitted and received strings.

    Parameters
    ----------
    txText : str
        Original transmitted text.
    rxText : str
        Decoded received text (may differ in length or contain '\\x00' pad chars).

    Returns
    -------
    list
        [CER, propLen], where:
        - CER (float): Levenshtein edit distance divided by len(txText).
        - propLen (int): Number of wrong characters in txText (substitutions
          and deletions of original characters; inserted characters are excluded).
    """
    n_orig = len(txText)
    if n_orig == 0:
        return [0.0 if len(rxText) == 0 else float("inf"), 0]

    edit_dist = Levenshtein.distance(txText, rxText)
    cer = edit_dist / n_orig

    # Each 'replace' or 'delete' editop targets a distinct source index in txText.
    ops = Levenshtein.editops(txText, rxText)
    wrong_orig_positions = {op.src_pos for op in ops if op.tag in ("replace", "delete")}
    prop_len = len(wrong_orig_positions)

    return [cer, prop_len]


if __name__ == "__main__":
    tx = "Alice was beginning to get very tired."

    # 1. Identical text -> CER = 0.0, propLen = 0
    cer, prop = metrics(tx, tx)
    assert cer == 0.0 and prop == 0, (cer, prop)

    # 2. Single substitution -> propLen == 1
    rx_one = "Alice was begnning to get very tired."
    cer, prop = metrics(tx, rx_one)
    assert prop == 1, f"Expected propLen=1 for single substitution, got {prop}"
    assert abs(cer - (1 / len(tx))) < 1e-12

    # 3. Pure insertion ("abc" -> "abXc") -> CER = 1/3, propLen = 0 (inserted chars excluded)
    cer_ins, prop_ins = metrics("abc", "abXc")
    assert abs(cer_ins - (1 / 3)) < 1e-12 and prop_ins == 0, (cer_ins, prop_ins)

    # 4. Frame padded with PAD_CHAR ('\x00') or truncated (length mismatch)
    rx_pad = "Alice" + ("\x00" * 27) + "tired."
    cer_pad, prop_pad = metrics(tx, rx_pad)
    assert 0.0 < cer_pad <= 1.0
    assert prop_pad == 27

    # 5. Completely empty received stream (all characters deleted)
    cer_empty, prop_empty = metrics(tx, "")
    assert cer_empty == 1.0 and prop_empty == len(tx)

    print("All metrics tests passed.")