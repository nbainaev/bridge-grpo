"""Algorithm reference and faithful experiment entry points.

The full update equations are retained in studies/terminal-tilt-single-base/train.py and
studies/terminal-tilt-multi-base/train.py. Those files are the executable experiment records;
this module centralizes their public method taxonomy without silently changing
their estimators or update schedules.
"""
PUBLISHED_CORE_ADAPTERS = {
    "dpok": "DPOK policy-gradient kernel adapted to the common 2D bridge corrector",
    "flow_grpo": "Flow-GRPO objective adapted to the common 2D bridge corrector",
    "ram_local": "RAM Appendix C.6 local estimator adapted to forward-time control coordinates",
}
RESEARCH_VARIANTS = {
    "grpo": "Group-relative policy optimization with leave-one-out baseline",
    "ea_grpo": "Exploratory-advantage GRPO; biased surrogate, no full importance correction",
    "ea_anneal": "EA prefix, taper, then exact GRPO phase (Bridge14)",
}
DIAGNOSTICS = {"am": "Adjoint Matching with privileged differentiable smooth reward", "nocorr": "GRPO without the TSBM corrector"}
