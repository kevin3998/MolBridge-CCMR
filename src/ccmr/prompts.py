"""Compile the two answer orders for a frozen CCMR target."""

MARKER = "<|molbridge_packet|>"
SYSTEM = "You are evaluating a molecular structure as a candidate for a scientific objective."
ANSWERS = ("The molecule is relatively suitable for the objective.",
           "The molecule is relatively unsuitable for the objective.")


def compiled_inputs(tokenizer, scenario):
    context, objective = (scenario.get(key, "") for key in ("context", "objective"))
    if not all(isinstance(v, str) and v.strip() and MARKER not in v for v in (context, objective)):
        raise ValueError("Supply nonempty context and objective strings")
    plans = []
    for positive_first in (True, False):
        options = ANSWERS if positive_first else ANSWERS[::-1]
        text = (f"Scientific context: {context}\nObjective: {objective}\n"
                f"Candidate molecular structure:\n{MARKER}\n"
                "Using the supplied structure and scientific context, choose the better-supported statement.\n"
                f"A. {options[0]}\nB. {options[1]}\nAnswer with A or B only.")
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        before, after = rendered.split(MARKER)
        left = tokenizer.encode(before, add_special_tokens=False)
        right = tokenizer.encode(after, add_special_tokens=False)
        choices = []
        for letter in ("A", "B"):
            tokens = tokenizer.encode(after + letter, add_special_tokens=False)
            if tokens[:-1] != right:
                raise ValueError("Answer token is not a single next token")
            choices.append(tokens[-1])
        if choices[0] == choices[1]:
            raise ValueError("Answer token IDs are identical")
        plans.append((left, right, choices if positive_first else choices[::-1]))
    return plans
