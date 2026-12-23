"""Optional local natural-language front end. No ranking features or labels here."""
import argparse
import json
import re
from pathlib import Path

from .properties import decode, validate

SYSTEM = """You are a semantic parser, translating screening requests in any language. Return one line per requested molecular preference. Use exactly one of these literal statements on each line.
FSI strong
FSI weak
lithium strong
lithium weak
ionization high
ionization low
electron_affinity high
electron_affinity low
THF favorable
THF unfavorable
FSI means bis(fluorosulfonyl)imide anion binding. Lithium means lithium cation binding. Strong means high binding affinity or more negative binding energy. Ionization means gas-phase vertical ionization energy. Easy electron loss, little energy needed or readily oxidized means ionization low. Difficult electron loss means ionization high. Electron affinity is vertical electron affinity, with higher values favoring electron uptake. THF means neutral solvation in tetrahydrofuran. More negative transfer energy is favorable.
Use just the named property and comparison word. When a specific molecular threshold in eV is given, append the number to THAT line in positive affinity/stabilization convention (negate binding or transfer energy). No number for relative preferences. Ignore composition, background, temperature and voltage. Never infer a lithium requirement from electrolyte composition. Distinguish conjunction from alternatives. If ANY requested molecular preference is unsupported, ambiguous, conflicting, or joined by logical OR, or if no preference is given, output only UNSUPPORTED. No prose or bullets."""
ROUTE = """Classify and normalize one additive search in the default cell. Use the request's language to understand it, then reply in English. Unless stated otherwise use this setting: {context}
Use exactly one of the following outputs:
PROPERTY (only explicit requests about FSI binding, lithium ion binding, gas ionization, gas electron affinity or THF solvation).
A single saved key if and only if the functional intent matches it, with no other goals or changed conditions. Accept translated paraphrases, implicit capacity retention and synonyms.
FREE followed on the same line by a concise self-contained English functional objective including any change in operating conditions. Preserve every new intent. Never replace a new goal by a saved one.
MIXED followed by the functional goal in English, then | then only explicitly requested properties in English when both a functional aim and one or more of the five named molecular properties are requested.
Saved intents:
{goals}
No explanations or JSON. A cell material is not a requested molecular preference."""


def validate_request(request):
    if not isinstance(request, dict) or not {"goal", "code"}.issubset(request):
        raise ValueError("Expected a JSON object containing goal and code")
    goal, code = request["goal"], request["code"]
    if goal is not None and (not isinstance(goal, str) or not goal.strip()):
        raise ValueError("Empty molecular objective")
    if not isinstance(code, dict) or (not goal and not code):
        raise ValueError("Specify a function or explicit property constraints")
    if code:
        validate(code)
    return request


EXTRA_FUNCTION = """Extract a requested function that is NOT a direction of FSI binding, lithium cation binding, ionization energy, electron affinity or THF solvation. Ignore context, materials used, setup, and broad motivation. If the requested properties fully describe the selection, write only NONE. No inference. Examples:
We seek electrolyte solvents. Find molecules with high electron affinity. -> NONE
For Li metal cells find weak lithium cation binding and high ionization energy. -> NONE
Find molecules with good THF solvation that prevent swelling. -> prevent swelling
Find additives that slow corrosion. -> slow corrosion
Reply with NONE or a verbatim span copied from the user's text."""
EXTRA_PROPERTIES = """Extract ONLY molecular preferences explicitly requested for binding to lithium or FSI, vertical ionization energy, electron affinity or transfer to THF. Do not infer any property from context or electrochemical functions. If none explicitly requested, output NONE. Otherwise give the requested property and its requested direction in one English sentence."""


def resolve(text, settings, chat):
    """Parse the explicit clauses independently of the broad intent classifier."""
    if not text.strip() or re.search(r"\bor\b|或者|或是|二选一", text, re.I):
        raise ValueError("Expected one nonempty goal or conjunction")
    raw = chat(SYSTEM, text, 40)
    try:
        code = decode(raw)
    except ValueError:
        if raw.strip() != 'UNSUPPORTED':
            raise
        code = {}
    prompt = ROUTE.format(context=settings["contexts"][0],
                          goals="\n".join(k + " = " + v for k, v in settings["goals"].items()))
    classification = chat(prompt, text, 150)
    head = re.split(r"[\s:|=]+", classification)[0]
    if head not in settings["goals"] and head not in {"FREE", "MIXED", "PROPERTY"}:
        raise ValueError(f"Unrecognized intent: {classification}")
    goal = settings["goals"].get(head)
    if goal:
        # Only a complete match to a saved intent permits canonicalization.
        # Never turn inferred proxies for a known function into hard constraints.
        route, code = head, {}
    else:
        goal = (classification.split("|")[0][len(head):].strip(": ")
                if head in ("FREE", "MIXED") else text) or text
        if code:
            extra = chat(EXTRA_FUNCTION, text, 150).strip()
            if extra.upper() == "NONE" or not extra:
                goal = None
            elif extra.strip(". ") in text:
                try:
                    repeated = decode(chat(SYSTEM, extra, 40)) == code
                except ValueError:
                    repeated = False
                goal = None if repeated else extra
            elif head == "PROPERTY":
                goal = None
            elif head != "MIXED":
                raise ValueError("Ambiguous additional function. Supply a structured request.")
        else:
            props = chat(EXTRA_PROPERTIES, text, 150)
            if not props.upper().startswith("NONE"):
                raw = chat(SYSTEM, props, 40)
                code = decode(raw)
            if head == "PROPERTY":
                goal = None
            if head == "MIXED" and not code:
                raise ValueError("Missing explicit property in mixed request")
        route = "PROPERTY" if not goal else ("MIXED" if code else "FREE")
    return validate_request(dict(text=text, route=route, goal=goal, code=code,
                                 classification=classification, property_text=raw))


class Interpreter:
    def __init__(self, root):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.settings = json.loads((root / "configs/ccmr_goals.json").read_text())
        path = root / "assets/models/Qwen3-14B"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda:0"}
        ).eval()

    def chat(self, system, request, limit):
        import torch
        t = self.tokenizer
        prompt = t.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": request}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        batch = t([prompt], return_tensors="pt").to("cuda")
        start = batch.input_ids.shape[1]
        if start > 4096:
            raise ValueError("Input exceeds 4096 tokens")
        with torch.inference_mode():
            out = self.model.generate(**batch, max_new_tokens=limit, do_sample=False, temperature=None,
                                      top_k=None, top_p=None, pad_token_id=t.pad_token_id)
        return t.decode(out[0, start:], skip_special_tokens=True).strip()

    def parse(self, text):
        return resolve(text, self.settings, self.chat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = Interpreter(Path.cwd()).parse(args.text)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
