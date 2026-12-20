"""Dose-free positive-goal matching for the final MolBridge priority step."""
from dataclasses import replace
import torch
import torch.nn.functional as F
from ..material_system.text_context import CANDIDATE_START, render_context
from .hierarchical_reactivity import Stage3TextReadoutBuilder

GOAL = "The electrolyte supports reversible lithium plating and stripping."
QUERY = "Assess the supplied electrolyte system in relation to reversible lithium plating and stripping.\n"
SYSTEM = "Read the supplied material-system context and assess its relation to the stated goal."

def context_without_dose(context):
    return replace(context, conditions=tuple(r for r in context.conditions if r[0] != "candidate_dosage"))

def matching_text(context, state):
    if state not in ("present", "absent", "reference"):
        raise ValueError("unknown additive state")
    context = context_without_dose(context)
    lines = [s for s in render_context(context).splitlines()
             if not s.startswith(("Candidate role:", "Candidate molecular structure packet"))]
    endings = {
        "present": "Electrolyte additive: present. The following packet specifies its molecular structure.",
        "absent": "Electrolyte additive: absent. No electrolyte additive is added.",
        "reference": "Desired electrolyte system: " + GOAL,
    }
    return "\n".join(lines + [endings[state]]) + "\n"

class GoalMatchingInputBuilder(Stage3TextReadoutBuilder):
    """Reuse formal fixed positions; declare candidate state and omit additive dose."""
    def build_match(self, packet, context, state="present"):
        context = context_without_dose(context)
        value = super().build(packet, context, QUERY)
        text = matching_text(context, state)
        ids = [self.im_start_id] + self._ids("system\n" + SYSTEM + "\n") + [self.im_end_id]
        ids += self._ids("\n") + [self.im_start_id] + self._ids("user\n" + text)
        if len(ids) > CANDIDATE_START:
            raise ValueError("matching prefix exceeds candidate boundary")
        prefix = self._embed(ids, packet)
        value.inputs_embeds[:, :CANDIDATE_START] = 0
        value.attention_mask[:, :CANDIDATE_START] = 0
        value.inputs_embeds[:, :len(ids)] = prefix
        value.attention_mask[:, :len(ids)] = 1
        if state != "present":
            value.inputs_embeds[:, CANDIDATE_START:CANDIDATE_START+16] = 0
            value.attention_mask[:, CANDIDATE_START:CANDIDATE_START+16] = 0
        return value

def match_score(hidden, target):
    hidden, target = hidden.double(), target.double()
    if not torch.isfinite(hidden).all() or not torch.isfinite(target).all():
        raise ValueError("non-finite matching representation")
    if (hidden.norm(dim=-1) == 0).any() or target.norm() == 0:
        raise ValueError("zero matching representation")
    return F.normalize(hidden, dim=-1) @ F.normalize(target, dim=-1)
