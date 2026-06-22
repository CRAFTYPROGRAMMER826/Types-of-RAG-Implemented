# Corrective RAG (CRAG)

## What It Is

Standard RAG and Hybrid RAG both trust retrieval blindly. CRAG adds ONE
new step between retrieval and generation: grade each retrieved chunk as
`correct`, `ambiguous`, or `incorrect` relative to the question, then
react based on the verdicts.

## The New Function: `_grade_chunk()`

Asks the LLM itself to judge a single chunk against the question, using
`call_llm_json()` so the response is structured (`{"verdict": ..., "reason": ...}`)
rather than free text that would need fragile parsing.

## Decision Logic (the "corrective" part)

```
At least 1 chunk graded "correct"
    -> answer using ONLY the correct chunks (filters out noise)

ALL chunks graded "incorrect", first attempt
    -> rephrase the query with the LLM, retry retrieval ONCE

Mixed/ambiguous, or still bad after retry
    -> answer anyway, but prefix with [LOW CONFIDENCE] warning
```

This stops the failure mode you saw in Standard RAG, where an unrelated
question still returns a confident-sounding answer built from irrelevant
chunks. CRAG either filters the noise out, tries to fix the search, or at
minimum tells the user not to fully trust the answer.

## Architecture Diagram

```
Question
   │
   ▼
Retrieve top-K chunks (same as Standard RAG)
   │
   ▼
Grade EACH chunk (NEW): correct / ambiguous / incorrect
   │
   ├─ has correct chunks? ──────────► use only those, answer
   │
   ├─ all incorrect, no retry yet? ─► rephrase query, retry once
   │
   └─ mixed / still bad ───────────► answer + LOW CONFIDENCE warning
```

## What's New vs. Standard RAG

- `index()`: unchanged
- `query()`: same retrieval call, but now followed by a grading loop and
  a 3-way decision branch before the prompt is built

## Strengths

- Catches and filters irrelevant retrieval before it poisons the answer
- Self-correcting: can recover from a bad first retrieval via rephrasing
- Transparent about its own confidence rather than guessing silently

## Weaknesses

- More LLM calls per question (1 grading call per chunk + possible
  rephrase + final answer call) — noticeably slower and costlier
- Grading quality depends entirely on the LLM's own judgment — a bad
  grader can wrongly reject good chunks or accept bad ones
- The rephrase-and-retry can loop into a similarly bad query if the
  knowledge base genuinely doesn't contain the answer

## How to Run

```bash
uv run python3.12 rags/03_crag/main.py
```

Try a question fully covered by the docs first (clean "correct" grades),
then a completely unrelated question like "What is the capital of
France?" — watch the grades come back "incorrect" and the system
rephrase-and-retry before either finding something or giving a low
confidence answer.