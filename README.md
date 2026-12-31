# Local Agent Harness

[![CI](https://github.com/sushovan-gh/local-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/local-agent-harness/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white) ![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

![Local agent harness, 150 recorded runs: Qwen succeeded on 37.5% of tasks with a single call, 68.8% with prompted ReAct and 81.2% with native tools; Llama succeeded on 37.5%, 81.2% and 68.8% respectively.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

A small, reusable evaluation harness for local LLM agents. Write tasks in YAML, run them against any tool-capable [Ollama](https://ollama.com/) model, and score the answers and the resulting environment with deterministic rules. Every model call is recorded, so the same run can be replayed in CI without a model server. No API keys are required.

**Main result:** on 16 synthetic tasks, Qwen2.5 7B solved 11 with prompted ReAct and 13 with native ReAct. Llama 3.1 8B showed the opposite: 13 with prompted ReAct and 11 with native ReAct. Without tools, both models solved 6. The better tool protocol therefore depended on the model, and planning was the weakest suite for every configuration.

## What Is Compared

| Agent | Behavior |
|---|---|
| `single` | One model call with no tools. A baseline for tasks that are self-contained or should be refused. |
| `react` | A loop in which the model writes tool actions as JSON text. Works with models that follow a prompted format. |
| `react_native` | The same loop using Ollama's native tool-calling API. |

Two more modes are available for imported tool-selection tasks: `single_native` proposes calls through the native API, while `single` proposes them as JSON. See [docs/DESIGN.md](docs/DESIGN.md).

## Architecture

```mermaid
flowchart LR
    Y[YAML task suites] --> R[Harness runner]
    I[Imported datasets] --> Y
    R --> A[Single call / prompted ReAct / native ReAct]
    A --> S[Recording session]
    S -->|live call| O[Local Ollama]
    S -->|replay| C[(Saved recordings)]
    A --> T[Tools in a fresh sandbox]
    T -->|observations| A
    A --> E[Deterministic scorers<br/>optional local judge]
    E --> P[(Episode checkpoints)]
    S --> P
    P --> M[CSV, Markdown and PNG reports]
```

Each episode starts with a fresh copy of the task's data. The agent sees the prompt and tool results, never the expected answers. After every episode the harness writes a checkpoint, so an interrupted benchmark can resume.

## Tasks

| Suite | Tasks | What the agent must do |
|---|---:|---|
| [Tool use](suites/tool_use.yaml) | 4 | Look up a key, read a file, search documents, and write a file |
| [Multi-step planning](suites/planning.yaml) | 4 | Follow dependent lookups, calculate an order, compare routes, and choose a meeting day and room |
| [Structured output](suites/structured_output.yaml) | 4 | Extract JSON with typed fields, null values, corrections, and arrays |
| [Refusal and answerable controls](suites/refusal.yaml) | 4 | Refuse two unanswerable questions and answer two supported ones |

## Results (CPU Only)

All timings are **CPU measurements** from a shared 8-core Intel Xeon with no GPU. The benchmark used `qwen2.5:7b-instruct-q4_K_M` and `llama3.1:8b-instruct-q4_K_M`. It completed 150 episodes: 96 in the main comparison and 54 reliability repetitions. There were 254 model calls, 3,821 generated tokens, and no cache hits. Model calls took 87.5 minutes in total; the run took about 97 minutes of wall-clock time. No LLM judge was used.

### Main comparison

Each model and agent ran all 16 tasks once, at temperature 0 with seed 42.

| Model | Agent | Success | Mean steps | Tool accuracy | Generated tokens | CPU latency p50 / p95 (s) |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 7B | Single call | 6/16 (37.5%) | 1.00 | 0.0% | 134 | 4.95 / 32.68 |
| Qwen2.5 7B | Prompted ReAct | 11/16 (68.8%) | 1.56 | 75.0% | 295 | 20.26 / 127.81 |
| Qwen2.5 7B | Native ReAct | 13/16 (81.2%) | 1.62 | 100.0% | 375 | 25.56 / 61.83 |
| Llama 3.1 8B | Single call | 6/16 (37.5%) | 1.00 | 0.0% | 156 | 8.81 / 27.57 |
| Llama 3.1 8B | Prompted ReAct | 13/16 (81.2%) | 2.12 | 100.0% | 571 | 24.47 / 189.30 |
| Llama 3.1 8B | Native ReAct | 11/16 (68.8%) | 1.88 | 68.8% | 580 | 36.22 / 208.69 |

![Success rate and CPU latency](results/overview.png)

Metric definitions:

- **Success:** the episode completed and passed every scorer. An episode that hits its step limit fails.
- **Tool accuracy:** overlap between expected and actual tool calls, penalizing missing and extra calls. It is averaged only over the four tasks that declare expected calls (inventory lookup, file reading, file writing, and the contact chain). It does not by itself determine success.
- **Generated tokens:** the sum across all episodes in the row, as reported by Ollama.
- **Latency:** nearest-rank percentiles of the model-call time per episode. Tool execution time is excluded.
- **Invalid tool calls and retries:** there were none in this benchmark. Three Llama tool calls returned execution errors: one absolute file path and two calculator expressions that referred to stored keys instead of numbers. Llama later completed one of those episodes. Missing key-value entries are returned as data, not as errors.

### Results by suite

Passed tasks out of four:

| Model | Agent | Tool use | Planning | Structured output | Refusal and controls |
|---|---|---:|---:|---:|---:|
| Qwen2.5 7B | Single call | 0/4 | 0/4 | 4/4 | 2/4 |
| Qwen2.5 7B | Prompted ReAct | 3/4 | 1/4 | 4/4 | 3/4 |
| Qwen2.5 7B | Native ReAct | 3/4 | 2/4 | 4/4 | 4/4 |
| Llama 3.1 8B | Single call | 0/4 | 0/4 | 4/4 | 2/4 |
| Llama 3.1 8B | Prompted ReAct | 4/4 | 2/4 | 4/4 | 3/4 |
| Llama 3.1 8B | Native ReAct | 3/4 | 0/4 | 4/4 | 4/4 |

![Success rate by suite](results/success_by_suite.png)

Every configuration extracted all four JSON objects correctly without constrained decoding. Across all 150 episodes, the models correctly refused all 27 unanswerable questions they received. Both single-call rows got only the two unanswerable questions right in the refusal suite.

### Reliability

The reliability study used native ReAct only and repeated a **subset of four tasks**, three times each: inventory lookup, the contact chain, contact extraction, and the missing phone-number question. A final Qwen experiment repeated just two of those tasks. These runs were separate from the main comparison.

| Model | Temperature | Seeds | Tasks | Trials | Success | SD across trials | Flaky tasks | Output agreement |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 7B | 0 | Fixed (42) | 4 | 3 | 12/12 (100.0%) | 0.0 pp | 0 | 100.0% |
| Llama 3.1 8B | 0 | Fixed (42) | 4 | 3 | 9/12 (75.0%) | 0.0 pp | 0 | 100.0% |
| Qwen2.5 7B | 0.7 | 42, 43, 44 | 4 | 3 | 11/12 (91.7%) | 11.8 pp | 1 | 91.7% |
| Llama 3.1 8B | 0.7 | 42, 43, 44 | 4 | 3 | 10/12 (83.3%) | 11.8 pp | 1 | 91.7% |
| Qwen2.5 7B | 0 | 42, 43, 44 | 2 | 3 | 6/6 (100.0%) | 0.0 pp | 0 | 100.0% |

SD is the population standard deviation of the success rate across the three trials, in percentage points. A task is flaky if it both passed and failed within the same experiment. Output agreement is the share of answers equal to the most common answer for each task, averaged over tasks.

![Reliability across repeated runs](results/reliability.png)

- At temperature 0, every repeated task gave the same answer in all three trials, including Qwen with different seeds. Llama was stable while being wrong: it failed the contact chain in all three fixed-seed trials.
- At temperature 0.7, Qwen answered "I don't know." without using a tool on one of three inventory lookups.
- At temperature 0.7, Llama passed the contact chain once in three trials. In that trial it first tried two wrong keys, then recovered and found the right extension. This is why Llama's sampled score is higher than its temperature-0 score; the difference is a single episode.
- On the same four tasks in the main run, native ReAct passed 4/4 with Qwen and 3/4 with Llama, compared with 13/16 and 11/16 on the full set.

## Failure Analysis

I reviewed all 42 failed episodes: 36 in the main comparison and 6 in the reliability study. All 42 were model mistakes or, for the baseline, the expected consequence of having no tools. The harness returned the correct data, executed the tools the models requested, and scored the final results according to each task. No scoring, parsing, or tool bug was found in these episodes, so no task, prompt, or score was changed after the run. The per-episode review is in [results/failure_review.csv](results/failure_review.csv).

| Cause | Prompted ReAct (main) | Native ReAct (main) | Native ReAct (reliability) | Single call (main) | Total |
|---|---:|---:|---:|---:|---:|
| Refused before using any tool | 5 | 3 | 1 | 0 | 9 |
| Incorrect tool call or call order | 1 | 2 | 5 | 0 | 8 |
| Misread or miscomputed retrieved data | 2 | 1 | 0 | 0 | 3 |
| Repeated the same tool call until the step limit | 0 | 1 | 0 | 0 | 1 |
| Printed an unsupported action as the final answer | 0 | 1 | 0 | 0 | 1 |
| No tool access, as designed | 0 | 0 | 0 | 20 | 20 |
| **Total** | **8** | **8** | **6** | **20** | **42** |

Examples:

| Model and agent | Task | Expected | What happened |
|---|---|---|---|
| Qwen2.5 7B, prompted ReAct | Find the extension of team beta's lead | `426` | Looked up `contact.team.beta.lead.extension`, received `found: false`, and answered `I don't know.` |
| Qwen2.5 7B, native ReAct | Find how many days the library lends telescopes | `14` | Answered `I don't know.` without calling document search. All three of this configuration's main failures were refusals before any tool call. |
| Llama 3.1 8B, native ReAct | Find the extension of team beta's lead | `426` | Sent two calls at once: the lookup for the lead, and `contact.<name>.extension` with the literal placeholder. It learned that the lead was Omar, but did not look up Omar's extension. |
| Llama 3.1 8B, prompted ReAct | Choose the shortest route | `B` | First requested the absolute path `/route_a.txt`, which the sandbox rejected. It then read all three files, which showed totals of 55, 50, and 60 minutes, but chose route A. |
| Llama 3.1 8B, prompted ReAct | Choose a meeting day and the cheapest room | `Friday, Birch` | Received both documents and chose `Friday, Maple`. Maple costs 150; Birch seats enough people and costs 120. |
| Llama 3.1 8B, native ReAct | Read the workshop schedule | `B12` | Read `schedule.txt` four times and received the room each time, then stopped at the four-step limit without answering. |
| Both models, single call | Update a file | File changed | Neither could write the file. Qwen still replied `Done`, and the harness failed the episode by checking the file itself. |

One earlier bug was fixed during the pilot, before this benchmark: Llama sometimes wrote a valid tool action followed by invented tool results, and the prompted parser treated the whole response as a final answer. The parser now executes the first action and discards that continuation.

## Trade-offs

- **Choose the tool protocol per model.** Native tools gained Qwen two tasks; prompted tools gained Llama two tasks. A two-task difference on 16 tasks is too small to establish a general ranking, but it is a reason to test both modes when adding a model.
- **Tools cost time and reduce guessing.** The single-call baseline had the lowest median latency (4.95 s for Qwen, 8.81 s for Llama) because many of its responses were immediate refusals. It also produced invented answers, such as `4567` for an unknown extension and `45` for an unknown inventory count.
- **Short prompts save CPU time but leave little room for reasoning.** The agents are asked for short actions rather than long chains of thought. Several planning failures happened after every needed document had already been retrieved.
- **A strict refusal instruction favors caution.** The shared system prompt tells the model to say "I don't know" when information is unavailable. This kept unanswerable questions safe, and it may also have encouraged models to refuse before checking their tools. A changed prompt would need a new benchmark.
- **Deterministic scoring is predictable and strict.** It is cheap and reproducible, but an answer must follow the requested output format. The optional local judge is available for tasks where an exact answer is too rigid.
- **The sandbox limits built-in tools only.** File tools reject absolute paths and paths outside a temporary directory, and there is no shell or network tool. Custom Python extensions are trusted code.

For these models, I would use native ReAct with Qwen and prompted ReAct with Llama as starting points, then rerun a larger set of tasks from the actual application before relying on either.

## How to Run Locally

Requires Linux, Python 3.13, [uv](https://docs.astral.sh/uv/) and Ollama. The tool timeout uses process forking, so the current implementation targets Linux. Docker is not needed.

```bash
git clone https://github.com/sushovan-gh/local-agent-harness.git
cd local-agent-harness

ollama pull qwen2.5:7b-instruct-q4_K_M       # about 4.7 GB
ollama pull llama3.1:8b-instruct-q4_K_M      # for the comparison, about 4.9 GB
# ollama pull nomic-embed-text               # optional semantic_search tool, about 274 MB

uv venv --python 3.13
uv pip install -r requirements.txt
source .venv/bin/activate
```

Start Ollama with `ollama serve` if it is not already running. The harness connects only to a local loopback server, by default at `127.0.0.1:11434`.

The checkout includes a `harness` script. Run it with `python harness`, as below. To use a global `harness` command instead, install the project with `uv pip install --no-deps -e .`.

```bash
python harness validate suites/

python harness run suites/tool_use.yaml \
  --model qwen2.5:7b-instruct-q4_K_M --agent react \
  --output results/fresh/demo

python harness report results/fresh/demo --output results/fresh/demo-report
```

Use `--repeats 3 --temperature 0.7` to repeat tasks, `--task inventory_lookup` to select a task, and `--resume` to continue an interrupted run. `--mode cache` reuses cached responses; cached runs keep the original timings and are not independent measurements.

### Write a YAML task

Create `my_suites/prices.yaml`:

```yaml
name: prices
defaults:
  limits:
    max_steps: 4
    max_tokens: 80
tasks:
  - id: apple_price
    prompt: "Look up price.apple in the key-value store. Reply with only the number."
    tools: [kv_get]
    fixtures:
      kv:
        price.apple: 3
    expected_tools:
      - name: kv_get
        arguments: {key: price.apple}
    scorers:
      - {kind: numeric, expected: 3, abs_tol: 0.01}
```

Validate and run it:

```bash
python harness validate my_suites/prices.yaml
python harness run my_suites/prices.yaml --agent react_native --output results/fresh/prices
```

`fixtures` can define `kv` entries, `files`, and `docs`. `docs_dir` loads `.txt` and `.md` documents relative to the YAML file. Available tools are `kv_get`, `calculator`, `list_files`, `read_file`, `write_file`, `search_docs`, and `semantic_search`. File paths given to tools must be relative, such as `schedule.txt`.

| Scorer | Checks |
|---|---|
| `exact` | Normalized text or JSON equality |
| `numeric` | A single number within `abs_tol` or `rel_tol` |
| `contains` | Required phrases are present and `forbidden` phrases are absent |
| `json` | Strict JSON matching a `schema`, and optionally expected values |
| `tool_calls` | The recorded tool calls |
| `refusal` | Whether the answer is a refusal |
| `files` | Final contents of sandbox files |
| `llm_judge` | An optional judgment by a local model, enabled with `--judge-model` |

All scorers on a task must pass. `expected_tools` affects only the tool-accuracy metric. See [the suite files](suites/) for more examples.

### Reproduce the full benchmark

```bash
python harness benchmark benchmarks/full.yaml --dry-run

bash scripts/run_benchmark.sh \
  --runs results/fresh/full/runs \
  --results results/fresh/full
```

The launcher uses `flock` so that two launches sharing the same lock do not distort each other's timings. It runs in the foreground and writes its log to `results/logs/benchmark.log`. Set `BENCH_LOCK_FILE` to share a lock with other benchmark programs. Running the same command again resumes from saved episodes. The separate output directories above preserve the published results; without those arguments, the launcher uses `results/runs` and `results/`.

### Replay and test offline

```bash
# Save any completed run and replay it without Ollama.
python harness export results/fresh/demo results/fresh/demo.json
python harness run suites/tool_use.yaml --mode replay \
  --recording results/fresh/demo.json --output results/fresh/demo-replay

# Verify the 16 pilot recordings and all 150 published episodes.
python scripts/replay_recordings.py --published

python harness report results/runs --output results/fresh-report
uv pip install ruff
ruff check .
pytest -q
```

Replay compares every request with the recording and fails if a request, answer, tool trace, or score differs. [CI](.github/workflows/ci.yml) runs the linter, the tests, and this full replay without Ollama.

## Import Existing Datasets

```bash
python harness import structured-output-bench ../structured-output-bench --output imports/structured.yaml
python harness import ontology-graph-rag ../ontology-graph-rag --heldout --output imports/ontology.yaml
python harness run imports/structured.yaml --agent single_native --limit 3
```

These commands expect sibling checkouts of [structured-output-bench](https://github.com/sushovan-gh/structured-output-bench) and [ontology-graph-rag](https://github.com/sushovan-gh/ontology-graph-rag). The structured-output adapter loads data modules from a trusted checkout. The ontology adapter reads only JSON Lines. Both produce separate tasks and do not reproduce the original retrieval pipelines, so their scores are not directly comparable with those projects.

## Project Layout

```text
src/agent_harness/     configuration, agents, tools, scoring, recording, reports
suites/                16 bundled tasks in four YAML suites
benchmarks/full.yaml   the 150-episode benchmark matrix
fixtures/recordings/   16 pilot episodes recorded for offline replay
scripts/               full benchmark launcher and offline replay
tests/                 offline tests
results/
  runs/                one JSON record per published episode, with full traces
  tasks.csv            one row per episode
  summary.csv          aggregate metrics for each configuration
  summary_by_suite.csv metrics split by suite
  reliability.csv      reliability across repeated trials
  reliability_tasks.csv reliability for each repeated task
  failure_review.csv   review of every failed episode
  report.md            generated report
  *.png                charts
```

## Limitations

- **Only 16 tasks.** All tasks are short, synthetic, and written in English. One task changes a main success rate by 6.25 percentage points, and each main configuration ran once.
- **The reliability subset differs from the full main set.** It covers four of the 16 tasks, or two in the extra seed experiment, and only native ReAct. Its success rates should not be compared directly with the 16-task main results. Three trials can reveal large changes but cannot measure a reliable failure rate.
- **Small tail samples.** Main p95 values are based on 16 episodes each.
- **Prompt and limits.** One system prompt and modest generation limits (64 to 128 tokens) were used. Two Llama episodes in the main run hit the token limit during an intermediate call; neither finally answered correctly.
- **Pilot overlap.** The pilot used tasks from the same suites, and the prompted parser was fixed based on that pilot. There is no separate held-out suite.
- **Hardware.** All measurements are CPU-only, on a shared machine. Timing varied between calls, and these numbers do not represent GPU serving. Only two quantized models were benchmarked.

## License

[MIT](LICENSE)
