# Design

Status: full benchmark completed with live local models. All 150 episodes are saved in `results/runs/`.

## Purpose

Evaluate local LLM agents and pipelines with the same tasks, tools, scorers and
recordings. The project is entirely local and uses synthetic data.

## Architecture

```mermaid
flowchart LR
    Y[YAML suites] --> R[Runner]
    R --> A[Single-call or ReAct agent]
    A --> S[Recording session]
    S -->|record / cache miss| O[Local Ollama]
    S -->|replay| C[Cassette]
    A --> T[Tools in a temporary sandbox]
    R --> E[Scorers]
    E --> P[Episode checkpoints]
    P --> M[CSV, Markdown and PNG reports]
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Validate YAML, merge defaults, resolve document fixtures |
| `backends.py` | Backend protocol, registry and loopback-only Ollama client |
| `recording.py` | Record, cache and replay chat and embedding requests |
| `tools.py` | Calculator, key-value lookup, temporary files, keyword and semantic search |
| `agents.py` | Single-call baseline, prompted ReAct, native ReAct and agent registry |
| `scorers.py` | Deterministic scorers and optional local LLM judge |
| `runner.py` | Execute episodes, checkpoint results and verify replay |
| `metrics.py`, `report.py` | Aggregate metrics, reliability statistics and charts |
| `adapters.py` | Import datasets from existing projects |
| `benchmark.py`, `cli.py` | Expand benchmark matrices and expose commands |

## Task interface

A suite contains a unique `name`, optional `defaults` and a list of `tasks`.
Each task has an `id`, a `prompt` (or `input`), optional `tools`, `fixtures`,
`limits` and one or more `scorers`. All enabled scorers must pass.

```yaml
name: example
tasks:
  - id: price
    prompt: "Look up price.apple. Reply with only the number."
    tools: [kv_get]
    fixtures:
      kv: {price.apple: 3}
    expected_tools:
      - name: kv_get
        arguments: {key: price.apple}
    scorers:
      - {kind: numeric, expected: 3, abs_tol: 0.01}
```

Unknown fields, duplicate YAML keys and unsupported JSON Schema keywords fail
at load time. The JSON validator supports object, array, scalar and null types,
required and additional properties, items, enums, constants, numeric and length
bounds, patterns and anyOf/oneOf/allOf. This covers the bundled tasks without
adding another dependency.

`expected_tools` measures tool-call accuracy without determining task success.
Use a `tool_calls` scorer when the calls themselves are the required outcome.
`selection_only: true` ends the episode after the model proposes its calls.

## Agent styles

| Name | Behavior |
|---|---|
| `single` | One model step with no tool access; on selection-only tasks, propose calls as JSON |
| `single_native` | Like `single`, but use native tools on selection-only tasks |
| `react` | Loop using JSON tool actions written in the response text |
| `react_native` | Loop using Ollama's native `tools` API |

The baseline shows how much the model can solve without retrieving stored
information. It is therefore expected to do poorly on tasks whose data exists
only in tool fixtures. On self-contained extraction tasks, all three main agent
styles receive the same information.

Both ReAct variants ask for short actions rather than long written reasoning,
to reduce CPU time. Tasks without tools use the same prompt in both ReAct
variants, but ReAct can still repair malformed structured output. None of the
styles uses constrained decoding for normal answers, so the comparison isolates
the tool protocol.

Agents and pipelines can be registered in Python with `register_agent`.
Additional tools and backends use `register_tool` and `register_backend`.

## Tool runtime

Each episode creates a fresh temporary directory. File access rejects absolute
paths, parent traversal and symbolic links that leave that directory. The
calculator parses a restricted arithmetic syntax tree. No shell or network tool
is exposed to the model.

Synchronous tools run in a forked child process so a timeout can terminate
them; this implementation targets Linux. Calls beyond the tool-call limit stop
the episode, and tool output is truncated to protect the context window.
Semantic search runs its embedding requests in the parent so they can be
recorded; Ollama's request timeout applies to those requests.

This runtime limits what a model can ask the built-in tools to do. It is not an
OS-level security boundary for untrusted custom Python extensions.

## Recording, caching and replay

- **record** (default): make live calls and save every response with the episode.
- **cache**: reuse a stored response for the same configuration, episode, call
  index and request. Failed responses are not cached.
- **replay**: construct no live backend. Compare each request with the recording
  in order, including retries, embeddings and judge calls. A missing, changed or
  unused call fails the run.

Replay also checks suite fingerprints and compares the resulting scores, answers
and tool traces with the recorded outcome. Changing a task requires a new
recording. Replay preserves the original model latency, which is not a new
performance measurement.

Episodes are written atomically. `--resume` continues an interrupted run without
repeating completed episodes. Existing output directories are otherwise rejected.

## Metrics

| Metric | Definition |
|---|---|
| Success rate | Completed episodes passing every enabled scorer / all episodes |
| Steps | Agent steps, excluding transport retries, embeddings and judging |
| Tool accuracy | One-to-one matches with expected calls / max(expected count, actual count), averaged over tasks defining expected calls |
| Invalid tool calls | Unknown tools and arguments that fail validation |
| Tool errors | Execution errors, timeouts and exceeded call limits |
| Tokens | Ollama-reported prompt and generated tokens, including retries, embeddings and judging |
| Latency | Nearest-rank p50 and p95 of summed model-call time per episode |
| Retry cost | Calls, tokens and latency for transport retries and responses following invalid actions or invalid output |
| Refusal accuracy | Successful refusals / episodes whose refusal scorer expects a refusal |
| False refusal rate | Refusals / episodes whose refusal scorer explicitly expects an answer |

For reliability, each task is compared across trials. A task is flaky if it both
passes and fails. Reports include population variance of success, the fraction
of outputs equal to the most common output, and standard deviation of the
aggregate success rate across trials.

## Benchmark plan

Four bundled suites contain 16 tasks:

| Suite | Tasks | Content |
|---|---:|---|
| tool_use | 4 | Key-value lookup, file reading, document search, file writing |
| planning | 4 | Dependent lookups, arithmetic, route comparison, meeting constraints |
| structured_output | 4 | Flat fields, nullable fields, corrected values, arrays |
| refusal | 2 + 2 | Two unanswerable questions and two answerable controls |

The main comparison runs both Qwen2.5 7B Instruct Q4_K_M and Llama 3.1 8B
Instruct Q4_K_M with `single`, `react` and `react_native` on all 16 tasks:
2 × 3 × 16 = **96 episodes**, temperature 0, seed 42.

The reliability study uses native ReAct:

- Both models, one task from each suite, three trials at temperature 0 with a
  fixed seed: **24 episodes**.
- The same tasks and models, three trials at temperature 0.7 with seeds 42, 43
  and 44: **24 episodes**.
- Qwen, two tasks, three trials at temperature 0 with different seeds, checking
  whether changing the seed affects greedy decoding: **6 episodes**.

Total: **150 episodes**. Main and reliability runs are independent. The benchmark
launcher uses cache mode only so an interrupted episode can resume; each run and
trial has its own cache scope. The published run recorded zero cache hits. Runs are grouped by model to reduce loading overhead. Qwen Q8, LLM
judging and imported datasets are optional additions outside this budget.

The published `results/runs/` directory preserves the full recordings. Separate
pilot cassettes are stored in `fixtures/recordings/`.

### Completed run and review

The full run took place on 2026-12-30. It made 254 model calls, generated 3,821
tokens, and used 5,251 seconds (87.5 minutes) of CPU model time, or about 97
minutes of wall-clock time. 108 episodes passed and 42 failed.

All 42 failures were reviewed manually; see
[results/failure_review.csv](../results/failure_review.csv). They were model
mistakes or expected failures of the no-tool baseline. No task, prompt, agent, or
scorer was changed after the run. `scripts/replay_recordings.py --published`
replays all published episodes and compares the regenerated aggregate CSVs with
the published ones.

The `truncated` field marks an episode if any of its agent calls reached the
token limit, even when its final answer ended normally.

### Pilot

The pilot ran both models with all three main agent styles and covered all four
suites. The final set of 16 recorded episodes took 599 seconds of CPU model time.
In the initial pilot, Llama once wrote a valid tool action followed by invented
tool results, and the harness treated the whole response as a final answer. The
prompted parser now executes the initial action and discards the invented
continuation. Llama's prompted episodes were then recorded again.

Extrapolating from the recorded episodes gives roughly 95 to 120 minutes for the
full run. The estimate is coarse because the pilot covered few tasks. All 16
recordings are stored in `fixtures/recordings/` for offline replay in CI.

## Alternatives and trade-offs

- **PyYAML and argparse** instead of Typer: no additional CLI dependency.
- **Local JSON files** instead of a database: checkpoints are easy to inspect,
  commit and replay in CI.
- **Small synthetic suites** instead of a broad benchmark: feasible on CPU, but
  one task changes a 16-task success rate by 6.25 percentage points. Three
  reliability trials only reveal substantial instability.
- **Deterministic scorers** as the primary measure: cheaper and less subjective.
  The optional local judge is recorded too, but can share the evaluated model's
  biases.

## Importing existing projects

`structured-output-bench` defines its cases in Python. Its adapter imports those
modules only from an explicitly supplied, trusted checkout and converts
extraction and tool-selection cases.

`ontology-graph-rag` is imported from JSON Lines data only. Questions become
document-search tasks. The main dataset is generated by that project under
`data/generated/`; held-out questions use the same documents.

Imported evaluations are separate adapters over the datasets. They do not
reproduce the original projects' retrieval pipelines, so their scores are not
directly comparable with the original benchmark results.
