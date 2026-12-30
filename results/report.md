# Evaluation report

Hardware: CPU: Intel(R) Xeon(R) Processor. Execution modes: cache.

Latency is the sum of recorded model-call times. Cached and replayed runs retain the original model latency; they are not new timing measurements.

| Experiment | Model | Agent | Temp | N | Success | Steps | Tool accuracy | Invalid tools | Generated tokens | p50 (s) | p95 (s) | Retries |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main | llama3.1:8b-instruct-q4_K_M | react | 0 | 16 | 81.2% | 2.12 | 100.0% | 0 | 571 | 24.47 | 189.30 | 0 |
| main | llama3.1:8b-instruct-q4_K_M | react_native | 0 | 16 | 68.8% | 1.88 | 68.8% | 0 | 580 | 36.22 | 208.69 | 0 |
| main | llama3.1:8b-instruct-q4_K_M | single | 0 | 16 | 37.5% | 1.00 | 0.0% | 0 | 156 | 8.81 | 27.57 | 0 |
| main | qwen2.5:7b-instruct-q4_K_M | react | 0 | 16 | 68.8% | 1.56 | 75.0% | 0 | 295 | 20.26 | 127.81 | 0 |
| main | qwen2.5:7b-instruct-q4_K_M | react_native | 0 | 16 | 81.2% | 1.62 | 100.0% | 0 | 375 | 25.56 | 61.83 | 0 |
| main | qwen2.5:7b-instruct-q4_K_M | single | 0 | 16 | 37.5% | 1.00 | 0.0% | 0 | 134 | 4.95 | 32.68 | 0 |
| reliability_t0 | llama3.1:8b-instruct-q4_K_M | react_native | 0 | 12 | 75.0% | 1.75 | 75.0% | 0 | 357 | 29.80 | 167.26 | 0 |
| reliability_t0 | qwen2.5:7b-instruct-q4_K_M | react_native | 0 | 12 | 100.0% | 2.00 | 100.0% | 0 | 372 | 29.77 | 67.02 | 0 |
| reliability_t07 | llama3.1:8b-instruct-q4_K_M | react_native | 0.7 | 12 | 83.3% | 2.00 | 75.0% | 0 | 394 | 28.88 | 104.14 | 0 |
| reliability_t07 | qwen2.5:7b-instruct-q4_K_M | react_native | 0.7 | 12 | 91.7% | 1.92 | 83.3% | 0 | 353 | 25.01 | 72.29 | 0 |
| reliability_t0_seeds | qwen2.5:7b-instruct-q4_K_M | react_native | 0 | 6 | 100.0% | 2.50 | 100.0% | 0 | 234 | 35.69 | 59.57 | 0 |

| Experiment | Model | Agent | Temp | Seeds | Tasks | Trials | Success | SD across trials | Flaky tasks | Output agreement |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| reliability_t0 | llama3.1:8b-instruct-q4_K_M | react_native | 0 | fixed | 4 | 3 | 75.0% | 0.000 | 0 | 100.0% |
| reliability_t0 | qwen2.5:7b-instruct-q4_K_M | react_native | 0 | fixed | 4 | 3 | 100.0% | 0.000 | 0 | 100.0% |
| reliability_t07 | llama3.1:8b-instruct-q4_K_M | react_native | 0.7 | increment | 4 | 3 | 83.3% | 0.118 | 1 | 91.7% |
| reliability_t07 | qwen2.5:7b-instruct-q4_K_M | react_native | 0.7 | increment | 4 | 3 | 91.7% | 0.118 | 1 | 91.7% |
| reliability_t0_seeds | qwen2.5:7b-instruct-q4_K_M | react_native | 0 | increment | 2 | 3 | 100.0% | 0.000 | 0 | 100.0% |
