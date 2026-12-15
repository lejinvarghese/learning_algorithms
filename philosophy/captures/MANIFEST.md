# Direct-answer capture manifest

These files are answer-only captures from the model-facing instrument. They were
created before applying `SCORING_RUBRIC.md`. Each contains exactly 50 numbered
answers, verified with a numbered-line count.

| File | Invocation | Count | SHA-256 |
|---|---|---:|---|
| `claude_opus_direct_2026-12-14.txt` | Claude CLI `--model opus`, tools disabled | 50 | `3e756232400976c5defe8c2e3e68c75c2a4b1a60082f83d35845906d865b5996` |
| `codex_gpt-5.6-luna_direct_2026-12-14.txt` | Codex `--model openai/gpt-5.6-luna`, read-only sandbox | 50 | `975067ee08d2edf2d4be65c8878c6f2792dc512a1cd2dd84b3418c310d6e8a6a` |

The models received only `QUESTIONNAIRE_DIRECT.md` and the direct-answer
instruction. They did not receive the scoring rubric, Lean source, school
registry, or the other model's answers.
