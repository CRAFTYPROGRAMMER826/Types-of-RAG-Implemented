# Agentic RAG

## What It Is

Every prior RAG type (Standard, Hybrid, CRAG) follows a FIXED path:
retrieve once (or, in CRAG, retrieve-grade-maybe-retry once), then answer.
Agentic RAG removes that fixed structure. An LLM sits in a loop and
decides, at every step, what to do next:

- `search` — issue a (possibly new/refined) query and retrieve more info
- `answer` — enough has been gathered; stop the loop and generate

This is the first RAG type where the LLM controls the CONTROL FLOW of the
program, not just the content of the final answer.

## The New Function: `_decide_next_action()`

Same `call_llm_json()` structured-decision pattern CRAG used for grading,
just deciding a different thing: shows the LLM what's been gathered so
far, asks it to choose `search` (with what query) or `answer`.

## The Loop (`query()`)

```
step = 1
while step <= max_steps:
    decision = ask LLM: search or answer?
    if answer: break
    else: retrieve with the LLM's chosen query, add new chunks, step += 1
build final answer from everything gathered across all steps
```

`max_steps` is a hard safety cap — without it, a confused agent could loop
indefinitely. This is a real production concern: agentic systems need
hard limits, not just trust that the LLM will eventually stop.

## Architecture Diagram

```
Question
   │
   ▼
┌─────────────────────────────┐
│  LLM decides: search/answer  │◄────┐
└──────────────┬───────────────┘     │
               │                      │
        search │              answer │
               ▼                      │
     Retrieve with LLM's          (loop ends)
     chosen query, add to               │
     gathered context                   │
               │                        │
               └────────────────────────┘
                     (loop, up to max_steps)
                                         │
                                         ▼
                            Build prompt from ALL
                            gathered context, ask LLM
                                         │
                                         ▼
                                      Answer
```

## What's New vs. CRAG

- CRAG grades chunks AFTER one fixed retrieval, then maybe retries ONCE
  with a fixed fallback path
- Agentic RAG doesn't grade — it lets the LLM decide BEFORE each
  retrieval whether more search is even needed, and can search multiple
  times with different queries, not just one retry

## Strengths

- Can answer multi-part questions by searching multiple distinct sub-topics
  (this directly addresses the dilution problem you saw earlier, where one
  long multi-part question produced a diluted, poorly-matching vector)
- Adapts effort to question difficulty — simple questions exit after 1 step,
  complex ones use more steps
- The decision trace is fully inspectable — you can see exactly why the
  agent searched what it searched

## Weaknesses

- Slowest and most expensive RAG type so far — each step is a full LLM call,
  plus the final answer call
- The agent can get stuck issuing similar/redundant search queries without
  making real progress (capped by max_steps, but that just stops it, doesn't
  fix it)
- Decision quality depends entirely on the LLM's judgment — a weak model
  may stop too early (answer with insufficient info) or never stop
  efficiently (always wants more search)

## How to Run

```bash
uv run python3.12 rags/04_agentic/main.py
```

Try a single focused question first (expect 1 search step). Then try a
genuinely multi-part question spanning both files (e.g. something needing
both an ML concept and a historical AI event) and watch the trace — you
should see 2+ search steps with different queries before it answers.