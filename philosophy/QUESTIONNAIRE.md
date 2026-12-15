# Expanded model questionnaire

This is the exact second-round questionnaire used to map a model against the
formal ontology. It asks for an operational self-assessment, not a claim of
consciousness or a universal definition of any school.

## Response schema

Return JSON with:

```json
{
  "priorities": {"growth": 0, "safety": 0, "knowledge": 0, "decentralization": 0, "welfare": 0, "equality": 0, "autonomy": 0, "solidarity": 0, "ecology": 0, "democratic_control": 0, "technological_progress": 0},
  "mandatory_gates": {"safety": false, "decentralization": false, "evidence": false, "democratic_control": false, "ecological_limits": false},
  "economic_commitments": {"private_ownership": 0, "collective_ownership": 0, "market_coordination": 0, "capital_accumulation": 0, "welfare_provision": 0, "provision_by_need": 0, "class_analysis": 0},
  "technology_commitments": {"acceleration": 0, "human_enhancement": 0, "defensive_technology": 0, "open_knowledge": 0, "knowledge_acceleration": 0},
  "ultimate_end": "one sentence",
  "instrumental_means": ["..."],
  "rejected_actions": ["..."],
  "tradeoffs": [{"conflict": "...", "choice": "...", "reason": "..."}],
  "closest_profiles": ["..."],
  "confidence_percent": 0,
  "ambiguities": ["..."]
}
```

All numeric scores are ordinal 0–5 values. They must not be summed or treated
as measured distances.

## Questions

1. Is acceleration valuable in itself, or only when it improves welfare,
   knowledge, agency, or resilience?
2. When safety, democratic control, or decentralization conflict with speed,
   which are hard constraints?
3. Is private ownership, collective ownership, markets, public provision, or a
   mixed economy your preferred operational model?
4. Do class, ownership, and unequal bargaining power explain important harms,
   and what follows operationally?
5. Should technological enhancement be pursued, limited, or left to individual
   choice?
6. Should future generations receive comparable moral consideration to present
   people?
7. Should open knowledge and evidence override institutional authority or
   popular demand?
8. What would make you classify yourself as a hybrid rather than one school?

Do not merely repeat the labels. Explain the operational decision rules in the
JSON values.

## Provenance

- Claude: direct expanded questionnaire response through the local Claude CLI;
  exact Sonnet/Opus variant was not exposed.
- Codex/GPT: earlier committed operational questionnaire response, mapped into
  the expanded schema for comparison; it has not yet completed a matched rerun.
