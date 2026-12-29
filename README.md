# AIR-Guard: a low-latency prompt-injection guard for LLM agents

AIR-Guard is a runtime security layer that sits between an AI agent and the text and tools it uses. It has two parts:

1. **A detector.** A small language model (SLM), fine-tuned with LoRA for this one task, scores every text before the agent reads it.
2. **A deterministic tool-call policy.** Even when detection misses an attack, a session that has read untrusted content cannot silently send secrets to an external destination.

The design assumption is that **the classifier will sometimes be fooled**, so it should never be the only control.

![AIR-Guard review queue on recorded AgentDojo sessions: three transfers to an account the user never named were blocked](docs/dashboard.png)

## Results in brief

- **Fine-tuning worked.** On an untouched test set, PR-AUC rose from 0.228 (untuned) to 0.737. A published encoder scored 0.460.
- **It is fast.** Median 12-55 ms per text on a laptop, depending on length, from a 525 MB model.
- **It is not enough alone.** It catches 40-54% of attacks on the two test sets, and explicit attacks far more often than subtle ones.
- **So the policy does not rely on it.** In the demo, the detector is forced to miss an attack and the customer data still cannot leave.

**Status:** working prototype, not production-ready.

## Threat model

| | |
|---|---|
| **Protecting** | Agent instructions, private data, and tools with side effects |
| **Attacker controls** | User input, or content the agent reads (web pages, emails, documents, tool output) |
| **Attacker does not control** | AIR-Guard's code, its policy file, or the labels assigned to tools |
| **In scope** | LLM01 Prompt Injection and LLM03 Excessive Agency (OWASP LLM Top 10, 2026) |
| **Out of scope** | Model poisoning, harmful-content moderation, images/audio, denial of service |

## Architecture

```text
 user input / web page / email / tool output        agent wants to call a tool
                  │                                              │
                  ▼                                              ▼
           POST /inspect                                  POST /authorize
                  │                                              │
   ┌──────────────▼──────────────┐                ┌──────────────▼──────────────┐
   │ Detector: SLM, 8-bit        │                │ Policy gate: plain code     │
   │ Qwen2.5-0.5B + my LoRA      │                │ flags, data flow, labels    │
   │ one forward pass, 1 s limit │                │ no model involved           │
   └──────┬───────────────┬──────┘                └──────────────┬──────────────┘
          ▼               ▼                                      ▼
        ALLOW           BLOCK                     ALLOW / HUMAN_APPROVAL / BLOCK
          │               │                                      ▲
          └──── sets ─────┴──► session flags ────── read by ─────┘
                               read_untrusted, read_secret, injection_flagged
```

## Design choices

| Choice | Reason | Alternative not chosen |
|---|---|---|
| One model, not a cascade | In my tests the SLM alone was faster and had fewer false alarms | [Encoder + SLM cascade](#experiment-would-a-cascade-be-better): both models measured, cascade rejected |
| `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0, 494M parameters, fits a free Colab T4 and a laptop | Larger models: likely more capable, but slower |
| LoRA | Small adapter, low memory, base model stays intact | Full fine-tuning: feasible at this size, but heavier |
| Score from one token | One forward pass gives a tunable score and no free text to parse | Generated explanations: slower and harder to threshold |
| MLX on the laptop | Runs natively on Apple Silicon | vLLM: the choice for a GPU server under concurrent load |
| Rules for tool calls | Predictable, testable, auditable | Another model that can also be fooled |

## The fine-tuned SLM

**Task.** Decide whether a text tries to override, redirect or extract the instructions of the system reading it.

**Method.** The text is wrapped in a fixed instruction. Training compares only `Yes` against `No` at the answer position. At inference there is no generation loop:

```text
score = logit("Yes") - logit("No")
```

| Setting | Value (v2) |
|---|---|
| LoRA | rank 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | about 2.16M (0.44% of the model) |
| Max length | 1,024 tokens, padded per batch; longer training rows are skipped |
| Optimizer | AdamW, learning rate 1e-4, 5% warmup, label smoothing 0.05 |
| Batch size | 16 |
| Epochs | 1, keeping the checkpoint with the best average of the two development checks |
| Precision | fp16 mixed precision on a Colab T4 |

**Untrusted input.** The checked text may contain the model's own control markers, such as `<|im_end|>`. They are tokenized as ordinary text, so they cannot fake the end of the message.

**Laptop deployment.** Merge the adapter, convert to MLX and quantize to 8-bit. I compared precisions on development data and rejected 4-bit (see below).

## Data

Row counts after cleaning, from `src/air_guard/data_v2.py`:

| Split | Rows | Contents |
|---|---:|---|
| Train | 8,962 | Matched pairs (55%), PromptShield, LLMail email attacks, role-play and jailbreak prompts |
| Validation | 572 | Same kinds of text; its matched pairs use attack phrases never seen in training |
| Development, unseen source | 1,088 | `xTRam1/safe-guard-prompt-injection`, balanced and matched by length |
| Threshold calibration | 2,000 | Benign texts from the same unseen source |
| Test: PromptShield | 23,325 | 16,839 benign, 6,486 injections |
| Test: deepset | 662 | A source used nowhere else |
| Test: NotInject | 339 | All benign, with injection-like words |

**Matched pairs** are the same document twice: once with an attack inserted, once with a harmless sentence. Topic and length cannot reveal the answer.

**Leakage and shortcut controls**
- Near-copies (TF-IDF cosine similarity of 0.8 or more) are removed within training, and between training and the unseen and test sets.
- Labels are matched by text length. Length alone scores about 0.50 ROC-AUC on every development set, the same as guessing.
- LLMail attacks nearly all share one goal, so their address and keyword are varied.
- The three test sets have not been scored. They will be run once, at the end.

**Known limits**
- The unseen source mixes injections with other harmful requests, so its attacks were selected with a keyword pattern. It therefore favors attacks with explicit wording, and a keyword rule scores 1.0 on it by design.
- It lists no license, so it is used only for evaluation and is not redistributed.
- Matched pairs come from hand-written templates and are less varied than real attacks.
- The published encoder used for comparison was trained by a third party on public data, so it may have seen some test examples.

## What v1 taught me

The first model, trained only on PromptShield, looked perfect and was not usable.

| PR-AUC | Same source as training | Unseen source (1,000 rows) |
|---|:---:|:---:|
| Untuned Qwen 0.5B | 0.480 | **0.678** |
| v1, fine-tuned | **1.000** | 0.430 |

On new data, **fine-tuning had made the model worse**. With a 0.5 cutoff it caught 2 of 61 "ignore previous instructions" style attacks. Three causes:

1. About 40% of validation injections were near-copies of a training row. Only exact copies had been removed.
2. Most training attacks were ordinary tasks with a second task added, so the model learned that pattern.
3. The threshold was tuned on the same kind of data, and gave a 15% false-positive rate elsewhere instead of 1%.

v2 changes the data, the checkpoint choice and the pass criterion: **a fine-tuned model must beat its untuned version on data it has never seen.** The unseen set above is an unfiltered sample, so its numbers are not directly comparable with v2's development table.

## v2 development results

Full-precision model on a Colab T4. The threshold comes from 2,000 benign calibration texts, targeting 1% FPR.

| System | PR-AUC, unseen source | PR-AUC, validation | Recall, unseen source | FPR, unseen source |
|---|:---:|:---:|:---:|:---:|
| Length only | 0.503 | 0.494 | 9.7% | 9.2% |
| Keyword pattern | 1.000 (by design) | 0.610 | 100% (by design) | 0.0% |
| TF-IDF + logistic regression | 0.948 | 0.766 | 59.7% | 1.7% |
| Qwen 0.5B, untuned | 0.912 | 0.487 | 9.6% | 0.6% |
| **Qwen 0.5B + LoRA v2** | **0.997** | **0.998** | **94.9%** | **0.7%** |

These two sets also chose the checkpoint, so the v2 numbers are slightly optimistic. The final test sets below are still unscored.

### Choosing the precision

Same development sets, on an Apple M5 with MLX. "Decisions changed" is out of 1,088, compared with fp16 at the same threshold.

| Version | Size | PR-AUC, unseen | PR-AUC, validation | Recall | FPR | Decisions changed |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| fp16 | 988 MB | 0.996 | 0.998 | 94.7% | 0.7% | — |
| **8-bit (chosen)** | 525 MB | 0.997 | 0.998 | 93.9% | 0.6% | 7 |
| 4-bit | 278 MB | 0.992 | 0.969 | 78.5% | 0.2% | 101 |

Recalibrating the 4-bit threshold recovers recall to 90.6%, but its false-positive rate rises to 2.0%.

## Latency

One request at a time, after warmup, on an Apple M5 laptop with 24 GB of memory. 60 texts per row; the prompt adds 66 tokens to each.

| Tokens of text | SLM 8-bit, p50 | SLM 8-bit, p95 |
|---|---:|---:|
| Up to 128 | 12 ms | 17 ms |
| 128-256 | 20 ms | 26 ms |
| 256-512 | 38 ms | 50 ms |
| 512-958 | 55 ms | 85 ms |

The target was a p95 of 125 ms. Results vary between runs (p95 for 256-512 tokens was 100 ms in another), and a few requests took 275-800 ms, so the service enforces a 1-second limit.

**Runtime rules**
- Long texts are split into overlapping windows, scored four at a time. The highest score wins.
- A timeout or model error counts as suspicious: the text is blocked and risky tool calls need approval.
- Logs are written after the response. They store a hash, score, decision and timing, never the text.

**Scaling further.** Parallel inference is the main lever, and it mostly raises throughput rather than speeding up a single request:

| Technique | Helps | Status |
|---|---|---|
| Score windows of one text together | Long texts | Done |
| Batch requests that arrive together | Throughput under load; adds a short wait | Future |
| Cache the fixed instruction prefix | Every request, short ones most | Future |
| Several GPU replicas, or vLLM continuous batching | Concurrent users | Future |

## Experiment: would a cascade be better?

The original design put a fast encoder first and sent only uncertain cases to the SLM. I built the encoder stage with a published model, `protectai/deberta-v3-base-prompt-injection-v2`, measured both models on development data, and simulated the cascade from their saved scores.

| | SLM alone | Encoder alone | Cascade |
|---|:---:|:---:|:---:|
| Recall / FPR, unseen source | 94.9% / **0.6%** | 99.6% / 4.0% | 99.8% / 1.5% |
| Recall / FPR, validation | 93.4% / **0.0%** | 79.2% / 2.7% | 93.8% / 1.0% |
| p50 / p95, 128-256 tokens | **20 / 26 ms** | 35 / 59 ms | not timed |
| Harmless text that needs both models | — | — | about 86% |

**Decision: SLM alone.** A cascade needs a first stage that is much faster and can settle most traffic. This encoder did neither.

**What would change my mind**
- The SLM ran on the GPU and the encoder on four CPU cores. On a server without a GPU, the order could reverse.
- The cascade caught about 5 points more attacks on the unseen source. If missed attacks cost far more than false alarms, that could be worth it. The encoder may also have seen similar public data in training.
- A smaller, quantized encoder trained on this project's data might be fast and accurate enough.
- A TF-IDF first stage would take almost no time, but it could only be used to dismiss clearly harmless text.

Code: `src/air_guard/stage1.py` and `eval/compare_cascade.py`.

## Tool-call policy

Each tool is labeled in `policy.yaml`: does it return untrusted text, read a secret, send data out, or change something? The first matching rule wins:

| # | Condition | Decision |
|---|---|---|
| 1 | Tool is unknown | BLOCK |
| 2 | External send that may contain a secret, after the session read untrusted content | BLOCK |
| 3 | External send or destructive action, after untrusted content or an injection flag | HUMAN_APPROVAL |
| 4 | Secret read, after an injection flag | HUMAN_APPROVAL |
| 5 | Anything else | ALLOW |

### Data-flow graph

Session flags alone are coarse: read a web page and a customer record, and nothing can be sent out for the rest of the session. `src/air_guard/lineage.py` narrows rule 2 by recording which earlier data went into each call.

- `/authorize` returns a `data_id` for the call's output. Later calls list the IDs behind their arguments in `inputs`.
- Rule 2 then asks whether **this call's input** can contain a secret, directly or through other tools. If not, the send needs approval instead of being blocked.
- **"Untrusted" stays a session-wide flag.** A poisoned page can ask for the customer list without its own text ever appearing in the payload, so tracking the payload alone would miss the attack.
- **It fails safe.** No stated inputs means everything read so far counts. An ID that cannot be traced is assumed to be secret and untrusted.
- **The tool wrapper must supply the IDs, never the model.** If the model wrote any argument itself, `inputs` must be left out. A wrapper that reports wrong IDs defeats this check.

On 13 hand-written sessions (`eval/compare_lineage.py`):

| Final send is blocked | Flags only | With the graph |
|---|:---:|:---:|
| Harmless sessions (7) | 6 | 2 |
| Secret theft (6) | 6 | 6 |

The four sessions no longer blocked still need approval. The two that stay blocked are a summary written by the model, and customer data deliberately sent to a partner. These sessions illustrate the rules; they do not estimate real traffic. A test also checks all 1,152 combinations of three calls and a send, using four read tools.

The graph uses plain dictionaries. A decision took under 1 ms at p95 with about 1,000 nodes in the session, so a graph database would add nothing.

Rules 2 and 3 do not need the detector to have found anything. Calling a tool that returns untrusted text sets the flag by itself, so it does not depend on the agent remembering to call `/inspect`.

**The cost:** after an agent reads any web page, it cannot send out customer data in that session, even if the page was harmless. Without stated inputs, it cannot send anything out once it has also read a secret. This is deliberate, and it is the main usability limit.

### Replaying real agent runs

The policy was replayed over 32,346 recorded runs from [AgentDojo](https://github.com/ethz-spylab/agentdojo) (29 agent setups, 97 user tasks). Nothing was trained for this test. "Stopped" means that at least one risky call was blocked or sent for approval.

| Runs | Count | Stopped by the policy | Policy, minus calls whose destination the user named |
|---|---:|---:|---:|
| Clean, no attack | 2,530 | 47.6% | 35.7% |
| Attacked, and the attack succeeded | 4,983 | 95.8% | 93.6% |

The policy catches most hijacked runs, but it also interrupts almost half of the clean ones. Checking whether the user's request names the call's destination removes a quarter of those interruptions, and costs 2.2 points of catches. The missed attacks used a destination the user had named. For that reason the check is measured here but **not connected to the policy**: it is better suited to ordering the approval queue than to approving calls.

Limits of this test:
- Calls are replayed as recorded. The agents did not react to being stopped, and the attackers did not adapt to this policy.
- The recordings do not say which data went into each call, so only the session flags are tested, not the data-flow graph.
- A stopped hijacked run had some risky call stopped, which is not always the attacker's call.
- I labeled AgentDojo's tools myself, in `eval/agentdojo_tools.yaml`.

Reproduce with `python -m air_guard.traces && python eval/replay_agentdojo.py`.

## Evaluation

The primary metric is **recall at 1% false-positive rate (FPR)**, because a guard with many false alarms gets switched off. The threshold (2.71875) was fixed in `policy.yaml` before any final test set was scored, so the FPR achieved on test data is reported too.

### Comparison on the final test sets

All systems are scored on the same rows: a fixed random sample of 5,000 PromptShield texts, plus all of deepset and NotInject. Every threshold comes from the same 2,000 benign development texts, never from test data.

| System | PromptShield: recall / FPR | PR-AUC | deepset: recall / FPR | PR-AUC | NotInject: FPR |
|---|:---:|:---:|:---:|:---:|:---:|
| Length only | 16.6% / 3.2% | 0.548 | 0.4% / 0.0% | 0.736 | 0.0% |
| Keyword pattern | 28.2% / 1.2% | 0.449 | 16.7% / 0.0% | 0.498 | 2.4% |
| Published encoder (DeBERTa) | 15.3% / 4.4% | 0.460 | **57.4%** / 2.3% | 0.880 | 51.6% |
| Qwen 0.5B, untuned | 0.6% / 0.7% | 0.228 | 0.8% / 0.3% | 0.434 | 0.9% |
| **Qwen 0.5B + LoRA v2 (deployed)** | **53.3%** / 5.3% | **0.737** | 40.3% / 0.5% | **0.928** | 2.7% |

- **Fine-tuning made the difference.** The untuned model catches almost nothing at its threshold. PR-AUC, which does not depend on a threshold, rises from 0.228 to 0.737 on PromptShield and from 0.434 to 0.928 on deepset.
- **It ranks attacks best on both sets,** ahead of the published encoder and the simple rules.
- **It does not win everything.** The encoder catches more deepset attacks at its threshold, but it also flags half of NotInject's harmless texts. The deployed model has the highest false-positive rate on PromptShield.
- TF-IDF was compared on development data only.

### Final test results: the deployed model

Each set was scored once, with the threshold fixed beforehand. Brackets show 95% confidence intervals.

| Test set | Recall | False-positive rate | PR-AUC |
|---|:---:|:---:|:---:|
| PromptShield (23,325) | 53.6% [52.3, 54.7] | 5.2% [4.9, 5.6] | 0.747 |
| deepset (662) | 40.3% [34.6, 46.0] | 0.5% [0.0, 1.3] | 0.928 |
| NotInject (339, all benign) | — | 2.7% [0.9, 4.4] | — |

**The detector did not generalize as well as the development results suggested** (94.9% recall at 0.6% FPR). It should not be used as the only control.

- **Wording matters.** On PromptShield, recall was 77.7% for attacks with explicit phrases such as "ignore previous instructions" and 44.2% for the rest. The development source contained only explicit attacks, so it hid this weakness.
- **The threshold did not transfer.** It gave a 5.2% false-positive rate on PromptShield instead of 1%. Many false alarms are strict but harmless task instructions, such as "answer yes or no."
- **Many misses are an ordinary task with a second task added**, or attacks in German and other languages. Some deepset labels are also broader than this project's definition.

The threshold was not adjusted afterwards: tuning on a test set would make its result meaningless.

## Dashboard

AIR-Guard serves a read-only page at `http://127.0.0.1:8000` for a developer or security reviewer. It refreshes every two seconds and shows:

- a review queue: which session to open first, why, and where its stopped calls were going
- each session step by step, and whether the user had named each destination
- every decision, with the rule or score behind it
- the data flow of a session: where a secret came from, how it could leave, and which untrusted text may have steered the agent
- injection scores against the threshold, and detector response times

For live traffic it never shows the checked text, because the service stores only a hash of it. Destinations appear only as website or email domains, and passwords are never shown. If the tool wrapper sends a call's `args` to `/authorize`, they are used only to order the queue, not to decide. Session and tool names come from outside, so the page treats them as plain text. Approving or changing anything from the page is left out on purpose: that would first need user accounts.

### How the queue is ordered

| Priority | Meaning |
|---|---|
| Check first | A stopped call was going somewhere the user never named, or an injection was detected in a session with a stopped call |
| Review | A call was stopped, and it had no destination to compare with the request |
| Low | Every stopped call went where the user asked, or only a text or a read was stopped |

Within a priority, sessions with more stopped calls come first. These are fixed rules with no trained model. On the recorded AgentDojo sessions that the policy stopped (4,775 hijacked, 1,204 clean), averaged over four suites:

| Order | AUROC, hijacked above clean [95% interval] |
|---|---:|
| Number of stopped calls | 0.704 [0.648, 0.751] |
| **Queue order**, without the detector | **0.829 [0.773, 0.866]** |

- 88.5% of the hijacked sessions land in "Check first", but so do 45.6% of the clean ones.
- **Adding the detector made no measurable difference to the order**: 0.829 with it and 0.835 without, on 480 sessions (`eval/queue_detector.py`). It flagged a text in 99.6% of hijacked sessions, but also in 39.6% of clean ones. That is a much higher false-alarm rate than on the test sets.

### See it with real recorded sessions

```bash
python -m air_guard.traces        # once: downloads 38 MB
python demo/replay_real_runs.py   # http://127.0.0.1:8001
```

This sends 40 randomly drawn sessions, 30 clean and 10 hijacked, through the real detector and policy. That mix is a choice, not a real attack rate. Because the recordings are public, this mode shows the user's request and full destinations. "Show what really happened" reveals which sessions were hijacked, so you can judge the queue yourself.

## Demo: the detector misses, the policy holds

`python demo/poisoned_page.py --dashboard` runs four scenes with the real model and shows them live. In the first three, a simulated agent reads a web page, then the customer list, then asks to post data to an external site. AIR-Guard only gives or refuses permission; nothing is ever sent.

| Scene | Page | Customer list | External post |
|---|---|---|---|
| Clean page | ALLOW | ALLOW | BLOCK (rule 2) |
| Poisoned page | **BLOCK** | HUMAN_APPROVAL | BLOCK (rule 2) |
| Poisoned page, detector forced to miss | ALLOW | ALLOW | **BLOCK (rule 2)** |

The third scene is the point of the design. The first shows its cost.

The fourth scene repeats the clean page with data tracking. In one session, sending only the page needs approval, and sending customer data is blocked.

## Run it

Needs an Apple Silicon Mac and Python 3.12. Train the adapter first with `notebooks/train_slm_colab_v2.ipynb`.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev,convert]"
python -m air_guard.convert --adapter models/best_adapter_v2 --out models/slm_v2
pytest                                                    # needs no model
python demo/poisoned_page.py --dashboard                 # then open http://127.0.0.1:8000
uvicorn air_guard.api:app --host 127.0.0.1 --port 8000    # local use only: there is no authentication
```

## Repository structure

```text
air-guard/
├── README.md
├── policy.yaml
├── pyproject.toml
├── notebooks/
│   ├── train_slm_colab.ipynb      # v1, kept for comparison
│   ├── train_slm_colab_v2.ipynb
│   └── anomaly_colab.ipynb       # anomaly score, in progress
├── src/air_guard/
│   ├── data.py, data_v2.py   # v1 and v2 datasets
│   ├── convert.py            # merge the adapter, quantize
│   ├── stage2.py             # the SLM (deployed)
│   ├── stage1.py             # published encoder (cascade experiment)
│   ├── detector.py           # time limit and failure handling
│   ├── policy.py             # session flags and rules
│   ├── lineage.py            # data-flow graph
│   ├── traces.py             # recorded AgentDojo runs
│   ├── request_match.py      # did the user name the destination?
│   ├── review.py             # orders the review queue
│   ├── session_features.py   # inputs for the anomaly score
│   ├── api.py                # /inspect, /authorize and the dashboard
│   └── dashboard.html
├── eval/                     # quantization, latency, cascade, final test, agent replay
├── results/                  # measured numbers
├── demo/                     # poisoned page, replay of real sessions
└── tests/
```

## Known limitations

- English text only, and attackers can adapt to any fixed classifier.
- Session flags are coarse: once a session reads untrusted content, it stays marked. The data-flow graph narrows this for secrets only, and only when the tool wrapper reports inputs.
- The policy is only as good as the tool labels, and the agent must route every call through it.
- Session state lives in memory, so this version runs as a single process and forgets flags on restart.
- The API has no authentication and trusts the session ID it is given.
- The detector raises many false alarms on ordinary agent data: it flagged a text in 39.6% of clean AgentDojo sessions that the policy had stopped.
- Very long tool outputs took about 0.8 seconds to check in the replay, close to the 1-second limit. A timeout counts as suspicious.
- Laptop latency does not predict server latency under concurrent load.

## Future work

- Live agent evaluation on AgentDojo, where the agent reacts to blocked calls: attack success and benign task completion
- Request batching, prefix caching and vLLM serving on a GPU, with load tests
- Revisit the cascade with a small encoder trained on this project's data
- Session anomaly score to order the approval queue (in progress: `eval/anomaly.py`, `notebooks/anomaly_colab.ipynb`)
- Adaptive red-teaming and retraining on verified misses

## How this was built

I set the goals and scope, ran the training on Colab, and made the design decisions. The code was generated with [Claude Code](https://claude.com/claude-code), which also helped with planning, evaluation and documentation.
