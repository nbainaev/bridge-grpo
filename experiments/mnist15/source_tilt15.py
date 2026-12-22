"""Derive finite-group source-concentration diagnostics; no new model calls."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    r=json.loads((ROOT/'results/calibration_group_diversity.json').read_text())
    counts=[k for k,n in enumerate(r['success_count_histogram']) for _ in range(n)]
    total=sum(counts);weights=[k/total for k in counts];positive=sorted((k for k in counts if k),reverse=True)
    result=dict(data='Existing validation64groups x8paths; derived diagnostic, no new reward calls',accepted_paths=total,
        groups=len(counts),source_groups_with_accepted_paths=len(positive),two_largest_source_share_among_accepted=sum(positive[:2])/total,
        empirical_source_ESS_after_hard_acceptance=1/sum(w*w for w in weights),uniform_source_ESS_before=len(counts),
        constant_p_mixed_probability_from_global_p=1-(1-r['success_fraction'])**8-r['success_fraction']**8,
        observed_mixed_fraction=r['mixed_reward_group_fraction'],
        interpretation='Hypothetical terminal rejection or joint global reweighting would concentrate sampled source identities. Actual RL keeps uniform source draws. Finite8-path conditional estimates, not a population impossibility theorem or proof of achieved TSBM.')
    (ROOT/'results/source_tilt_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
