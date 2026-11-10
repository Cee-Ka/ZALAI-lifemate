---
title: "Zalo AI Competition 2026 — Track 1: LifeMate"
source_file: "[Slide_v3]-Zalo-AI-Track1.pdf"
source_pages: 40
format: "Agent-readable Markdown transcription"
language: "English / Vietnamese (as in source)"
source_type: "Presentation slides"
extraction_policy: "Preserve source facts and numbers; linearize diagrams, tables and charts; distinguish examples from requirements."
---

# Zalo AI Competition 2026 — Track 1: LifeMate

> **Purpose:** This is a structured Markdown transcription of the **40-page slide deck**, optimized for retrieval by a coding/research agent. It includes slide numbers, tables, tool/schema examples, chart data, figure descriptions, and pseudocode. It is **not** an independently verified competition rulebook.
>
> **Navigation:** `Slide NN` references refer to the original PDF page/slide number. Dates and "pending" statuses are **as stated on the source slides** (2026), not independently rechecked against a live competition notice. Empty section-divider slides are acknowledged but not expanded.
>
> **Evidence hierarchy:** (1) source slide / contest official docs, (2) Markdown transcription, (3) any agent inferences. Do not treat examples of one team's baseline implementation as compulsory competition requirements.

## Table of contents

1. [Quick reference: rules and task](#quick-reference)
2. [Problem — slides 3–7](#problem-slides-37)
3. [Data — slides 8–15](#data-slides-815)
4. [Evaluation — slides 16–21](#evaluation-slides-1621)
5. [Baseline — slides 22–35](#baseline-slides-2235)
6. [Docker — slides 36–38](#docker-slides-3638)
7. [Q&A and closing — slides 39–40](#qa-and-closing-slides-3940)
8. [Cross-slide notes / possible inconsistencies](#cross-slide-notes)

---

<a id="quick-reference"></a>
## Quick reference: rules and task

**This section is a retrieval index summarizing explicit statements from the deck; the detailed transcription follows.**

| Topic | Deck statement | Slides |
|---|---|---|
| Task | Convert a spoken request + context/history/installed apps into an ordered sequence of tool calls, an ask-back call, or no calls, with final state hash. | 4–6 |
| Training | 1,545 labeled examples; audio, transcripts, gold calls; 45 apps, 146 tools. | 9 |
| Public test | 634 audio-only/unlabeled samples; 35 apps, 11 unseen in training; 45% of requests involve an unseen app. | 9, 15 |
| Private test | Released Nov 20, 2026; final ranking uses the private test with frozen Docker. | 9, 21 |
| Data boundary | **Never read `<id>/state.json`; never clone sample app state.** Use `zaic_tools.ToolEnv` to read/alter data. | 10, 13 |
| Tool operations | One `ToolEnv` per sample; every `.call()` counts, including rejected calls. Validate before calls. History is already applied. | 11, 13 |
| Scoring | Wrong final `state_hash` → 0 for that sample; otherwise one-to-one exact tool/argument matching (fuzzy text exception), call-level F1; empty gold special case. | 17–19 |
| Model capacity | **Total pipeline ≤6B parameters; LLM <5B**, as presented. | 20 |
| Context | **≤16,384 tokens** for LLM. | 20 |
| Runtime | **≤30 seconds/sample**; crash or timeout → 0. | 20 |
| Inference | Offline, no APIs, models/data released before Oct 26; fixed seeds, greedy decoding. | 20 |
| Test-set ethics | Synthetic data for development allowed; **never label public/private test sets**. | 20, 34 |
| Deadline | Frozen image/code due Nov 16, 2026, 23:59; private test Nov 20 09:00; private results Nov 23 23:59 (as shown). | 21 |
| Packaging | Offline Docker image includes code, ASR, LLM, runtime. `predict.sh` writes `/result/submission.jsonl`. | 37–38 |
| Tool library | Import `zaic_tools` from `/data`, never from a copy bundled into the Docker image. | 37 |

**Interpretation boundary:** Gipformer, Qwen3.5-4B, the 3-adapter vote, LoRA training recipes, and the reported public scores are descriptions of a **baseline / team approach**, not requirements for all competing teams (slides 23–35).

---

<a id="problem-slides-37"></a>
# 1. Problem — slides 3–7

## Slide 01 — Cover

- Title: **Zalo AI Competition — Track 1**
- Year: **2026**
- Names: **Dương Trường Bình — TA; Tô Phát Đạt — TA; Trần Đại Nhân — TA**.
- Branding: **AI VIET NAM** (`@aivietnam.edu.vn` appears on slides).

## Slide 02 — Outline

1. Problem
2. Data
3. Evaluation
4. Baseline
5. Docker
6. Question

## Slide 03 — Problem section divider

## Slide 04 — What LifeMate does

**Source headline:** “LifeMate turns one spoken request into calls on the user's apps.”

| Input | Agent behavior | Output |
|---|---|---|
| Spoken request | Hears the request | Ordered tool calls |
| User context | Calls one tool at a time | **Or** a question back |
| Installed apps | Reads every tool result | **Or** an empty list |
| Earlier turns | — | Plus the state hash |

**Central statement:** “Scored on what it does, never on what it says.”

## Slide 05 — Three dependent calls (bank transfer)

**Sample:** `train_0030`

**Spoken request:** “Ơi, chuyển giúp tôi một triệu hai cho chủ nhà Phạm Hùng nhé.”

| Step | Call as presented | Return |
|---:|---|---|
| 1 | `banking.get_balance()` | `acc_01`, balance `12,500,000` |
| 2 | `banking.list_beneficiaries()` | `ben_01`, Chủ nhà Phạm Hùng |
| 3 | `banking.transfer(acc_01, ben_01, 1200000)` | `ok`; new balance `11,300,000` |

- These IDs **are not in the spoken request**. Each read yields data necessary for the next call.
- This table uses slide shorthand/positional notation for readability; the actual tool catalog determines the required argument structure.
- Submission shape, transcribed as **non-executable pseudocode** because the slide truncates the calls and hash:

```text
{"id": "train_0030", "tool_calls": [<3 actual calls>], "state_hash": "95e9f608…"}
```

**Note:** `<3 actual calls>` is a placeholder, **not valid JSON**. The slide displays `"tool_calls": [ 3 calls ]` and a truncated hash; it does **not** give an executable full submission example.

## Slide 06 — Three permitted response behaviors

**Source headline:** “A correct answer can be to act, to ask back, or to do nothing.”

| Case | Count | Share | User request | Intended behavior |
|---|---:|---:|---|---|
| **Act** | 1,217 | 78.8% | “Tắt hết đèn tầng 2 dùm chị, phòng nào đang bật máy lạnh thì để nguyên nha.” | Read the house first; preserve the light in any room where AC is on. |
| **Ask back** | 217 | 14.0% | “Ờ à, gọi cho Lan nhé.” | Two contacts are named Lan → ask which Lan. |
| **Do nothing** | 111 | 7.2% | “Chị ơi, giúp tôi đặt phòng khách sạn ở Đà Lạt với nhé.” | No hotel app installed → output empty call list. |

## Slide 07 — Four task difficulties

1. **Noisy natural speech:** three accents, filler words, real/synthetic voices. Example: “Sếp Dũng” can be heard as “xếp rũ”.
2. **Several dependent steps:** write tools need IDs that only read tools return; read → obtain ID → write.
3. **Knowing when not to act:** ask rather than guess (e.g. `sys.ask_missing_info`) or do nothing (`[]`).
4. **New apps + small model:** 11 of 35 public apps absent from training; under 6B model parameters and 30s/sample.

---

<a id="data-slides-815"></a>
# 2. Data — slides 8–15

## Slide 08 — Data section divider

## Slide 09 — Dataset splits and release

**Source headline:** “Only the training split has labels, and the test splits bring new apps.”

| Property | Train | Public test | Private test |
|---|---|---|---|
| Size | **1,545 samples** | **634 samples** | Not specified on slide |
| Input/labels | Audio, transcripts, gold calls | Audio only; no labels | Same format; no labels |
| Apps/tools | **45 apps, 146 tools** | **35 apps**, 11 new apps | Not specified |
| Timing | Available during training | Public round | Release **Nov 20, 2026** |
| Role | Supervised training | Public score guidance | **Final ranking** using frozen Docker image |

**Source statement:** “Public scores are a guide. Only the private test, run with our frozen Docker image, ranks teams.”

## Slide 10 — Dataset tree and protected app state

The following is a normalized version of the **schematic** file tree on the slide:

```text
<split>/
  <split>.jsonl                 # sample IDs, audio, context, history
                                # TRAIN also includes transcript and label
  <split>_tools_catalog.json    # app/tool definitions and argument schemas
  <split>_environment/
    <id>/
      state.json                # NEVER read directly
  audio/
    <id>/
      <id>.wav                  # latest/current spoken request
      <id>_u1.wav ...          # earlier user turns
  zaic_tools/                   # ToolEnv access to app data
```

| Artifact | Description |
|---|---|
| `<split>.jsonl` | ID, audio, context, history; train additionally transcript and label. |
| Tools catalog | Every app and tool with argument schema. The tree names `<split>_tools_catalog.json`, while the table calls it `tools_catalog.json`. |
| `state.json` | Per-sample app data; **must not read directly**. |
| `zaic_tools` | `ToolEnv`: the allowed way to inspect and mutate sample app data. |

**Hard boundary from slide:** “Never open `state.json`. Read and change app data only through ToolEnv.”

## Slide 11 — Time and conversation history

**Source headline:** “Times follow the context clock, and references point to earlier turns.”

### Example A — Relative-time resolution (`train_0042`)

User: “Đặt báo thức 6 rưỡi sáng mai với gọi cho Minh giúp tôi nhé.”

| Expression | Context-derived interpretation |
|---|---|
| `now` | Mon Nov 16, 2026, 12:00 |
| “6 rưỡi sáng mai” | Tue Nov 17, 2026, 06:30 `+07:00` |

```text
alarm.create(time="2026-11-17T06:30:00+07:00")
```

This illustrates **one** of the requested actions, not necessarily the whole sequence.

### Example B — Coreference to earlier turns (`train_0443`)

- Earlier request: “Phòng khách tối quá, xem giúp anh mấy thiết bị trong đó đang thế nào.”
- Earlier agent read: `light_living` is off.
- Current request: “Vậy bật cái đèn đó lên.”
- Resolved operation:

```text
smart_home.light_set(device_id="light_living", power="on")
```

**Critical:** History is **already applied** to sample state. **Never replay** prior operations. In test, earlier user turns are **audio only**.

## Slide 12 — Tool schema + competition extensions

**Source headline:** “Tools are JSON Schema plus three competition extensions.”

Example schema fragment from slide (shown as a readable JSON object):

```json
{
  "name": "banking.transfer",
  "kind": "write",
  "parameters": {
    "properties": {
      "from_account_id": {
        "type": "string",
        "x-ref": "banking.accounts"
      },
      "beneficiary_id": {
        "type": "string",
        "x-ref": "banking.beneficiaries"
      },
      "amount": {
        "type": "integer",
        "exclusiveMinimum": 0
      },
      "note": {
        "type": "string",
        "x-match": "fuzzy"
      }
    },
    "required": ["from_account_id", "beneficiary_id", "amount"]
  }
}
```

| Keyword | Meaning |
|---|---|
| `x-ref` | ID must come from a read; appears in **65 of 147 tools**. |
| `x-one-of` | One group of alternatives must be provided, e.g. `contact_id` or phone number. |
| `x-match` | Free-text matching; scored by token F1; outside the state hash. |
| `kind` | **62 read**, **84 write**, **1 meta**; only writes change app state. |

**Warning:** Invented IDs can be rejected or can target the wrong record.

**Source fidelity note:** Slide 09 says **146 tools in train**; slide 12 refers to **147 tools** across its schema statistics. The scopes may differ; do not silently equate them.

## Slide 13 — `ToolEnv` behavior and APIs

**Source headline:** “ToolEnv is the only window into app data, and every call it runs counts.”

```python
# Example from the slide; simplified for explanation.
env = ToolEnv("public_test", "public_0001", root=".")

env.validate("smart_home.light_set", {"power": "off"})
# ok: false; missing required argument: device_id

env.call("smart_home.get_status", {})  # read

env.call(
    "smart_home.light_set",
    {"device_id": "light_kitchen", "power": "off"}
)  # write

env.get_tool_calls()   # every actual call, in order
env.get_state_hash()   # final state
```

Rules highlighted:

1. One `ToolEnv` for each sample.
2. Every `.call()` counts, **even if rejected**.
3. Previous history is already applied.
4. Do **not** read `state.json` or clone the environment.

**Practical rule explicitly given:** Validate **before every call**; a rejected call damages precision.

## Slide 14 — Typical tool-call distributions

Summary metrics:

| Metric | Value |
|---|---:|
| Mean calls/sample | **2.29** |
| Samples with history | **66%** |
| Mean audio length | **7.2 seconds** |
| Mean words/request | **22** |

### Histogram: number of calls per sample

| Calls | Number of samples |
|---:|---:|
| 0 | 111 |
| 1 | 369 |
| 2 | 428 |
| 3 | 359 |
| 4 | 161 |
| 5 | 107 |
| 6 | 10 |
| **Total** | **1,545** |

### Shape of call list (% of samples)

| Call-list shape | Share |
|---|---:|
| Read, then write | **51.5%** |
| Write only | 19.2% |
| Read, then ask | 10.2% |
| Read only | 8.0% |
| Empty list | 7.2% |
| Ask only | 3.9% |

## Slide 15 — Unseen public apps

**Source headline:** “Almost half of the public set reaches apps the model never trained on.”

| Category | Number of apps | Examples / names shown |
|---|---:|---|
| Only train | **21** | `door_lock`, `lottery`, `medication`, `robot_vacuum`, and 17 more. |
| Train + public | **24** | `contacts`, `calendar`, `banking`, `smart_home`, and 20 more. |
| Only public | **11** | `ecommerce`, `event_tickets`, `grocery`, `habit_tracker`, `pantry`, `parking`, `public_transit`, `recipes`, `stocks`, `train_bus_tickets`, `translator`. |

**Key number:** **45%** of public requests call an app never seen during training.

---

<a id="evaluation-slides-1621"></a>
# 3. Evaluation — slides 16–21

## Slide 16 — Evaluation section divider

## Slide 17 — Official score calculation as shown

**Source headline:** “A wrong final state scores zero, a right one is scored by call F1.”

Scoring decision order:

1. **Gold call list empty?** Score is **1 only when submitted list is also empty**, otherwise **0**.
2. Otherwise, compare **final state hash**. **Mismatch → sample score 0.**
3. If no tool call is matched → **0**. Otherwise compute F1 of matched calls.

Where:

- `M` = number of **matched calls** (one-to-one).
- `U` = **unmatched submitted calls**, including rejected ones.
- `G` = total number of **gold calls**.

```text
Precision P = M / (M + U)
Recall    R = M / G
Call F1     = 2 * P * R / (P + R)
```

The leaderboard displays the **mean sample score × 100**.

**Important:** The empty-gold special case is evaluated separately, as presented. Edge cases with zero denominators are not fully specified in the slide beyond the special case and unmatched-call rule.

## Slide 18 — Tool matching criteria

**Source headline:** “A call counts only if the tool and every argument agree.”

| Argument/field | Gold | Submitted | Evaluation |
|---|---|---|---|
| Tool name | `sms.send` | `sms.send` | Exact |
| `contact_id` | `c_03` | `c_03` | Exact |
| `content` | `anh ơi em tới trễ 15 phút` | `em đến trễ 15 phút nhé anh` | Close / fuzzy text match |

Five rules:

1. Exact same tool name.
2. Exact IDs, amounts, timestamps.
3. Free-text arguments need only be sufficiently close.
4. Each gold call matches at most once.
5. Asking the user for clarification is also a call.

**Caveats:**

- Changing `contact_id` to `c_05` causes mismatch and also alters state.
- **Order is not directly checked for call matching**, but call execution order **does affect the final state**, thus the score.

## Slide 19 — Wrong state is more costly than extra/missing reads

Gold for `train_0030`:

```text
get_balance
list_beneficiaries
transfer(acc_01, ben_01, 1200000)
```

| Variant | Submitted | Hash | M | U | P | R | Score |
|---|---|---|---:|---:|---:|---:|---:|
| A | All 3 gold calls | Match | 3 | 0 | 1.00 | 1.00 | **1.00** |
| B | Skip `get_balance` | Match | 2 | 0 | 1.00 | 0.67 | **0.80** |
| C | A + unnecessary `contacts.search` | Match | 3 | 1 | 0.75 | 1.00 | **0.86** |
| D | A + one schema-rejected `transfer` | Match | 3 | 1 | 0.75 | 1.00 | **0.86** |
| E | Transfer wrong amount: `1,000,000` | Differs | — | — | — | — | **0** |
| F | Empty call list | Differs | 0 | 0 | — | 0 | **0** |

**Source rule:** Rejected calls still count as extra calls; validate first.

## Slide 20 — Model, latency, decoding and data restrictions

**Source headline:** “The final system must stay under 6B parameters and 30 s per sample.”

| Constraint | Value / slide description |
|---|---|
| Model size | **<6B total parameters** across ASR, LLM, etc.; **LLM <5B**. |
| Context | **≤16,384 tokens** LLM context. |
| Latency | **≤30 seconds/sample**; timeout or crash scores zero. |
| Network | **Offline inference**; no external APIs. |
| Model/data availability | Models/data released **before Oct 26, 2026** (as stated). |
| Synthetic data | Allowed for development **only**; **never label test sets**. |
| GPU | Slide displays **A30** as scoring GPU; also notes Docker guide says **one RTX 5090**. |
| Reproducibility | Fixed seeds and **greedy decoding**. |
| Non-deterministic reruns | If rerun differs, official score is the **mean of five runs**. |

## Slide 21 — 2026 competition timeline

**Source headline:** “The Docker image is frozen four days before the private test appears.”

| Date (2026) | Milestone | Conditions |
|---|---|---|
| **Oct 26** | Public round opens | **5 submissions/day**. |
| **Nov 16 at 23:59** | Docker image and code due | **Max 2 uploads**. Solution frozen. |
| **Nov 20 at 09:00** | Private test released | Frozen image must already be final. |
| **Nov 23 at 23:59** | Private results due | Docker rerun. |
| **Dec 2** | Top 2 announced | After code review. |

**Timing caveat:** These are the future deadlines/release dates printed on the deck (relative to Nov 10, 2026), not live-confirmed schedule updates. Check current organizer announcements before submitting.

---

<a id="baseline-slides-2235"></a>
# 4. Baseline — slides 22–35

> **Scope warning:** This section describes the slide author's implementation/experiments. It is not an official mandated architecture.

## Slide 22 — Baseline section divider

## Slide 23 — End-to-end baseline pipeline

**Source headline:** “Gipformer hears, three LoRA adapters vote, and one ToolEnv runs each call.”

The diagram's flow, linearized:

```text
Audio (latest request + history)
  -> ASR: Gipformer [RNN-T; 68M parameters; WER 15.2% -> 7.7%]
  -> Transcript (ASR text)
  -> LLM: Qwen3.5-4B [3 LoRA adapters; vote on next call]
       ^ context + history + available tool schemas
       ^ tool results fed back after each call
  -> Single ToolEnv [validate first, then execute ONE call]
  -> Repeat next-call reasoning as needed
  -> Output: ordered calls + state_hash, or ask-back
```

### Example (`train_0169`)

- Audio meant: “... ví mà **không đủ** thì trừ vào tài khoản ngân hàng”.
- ASR misheard: “**không được**” instead of “**không đủ**”.
- Agent still ran:

```text
1. list_bills()
2. get_balance()
3. pay(source="bank")
```

- The caption says the agent read the bill and wallet balance, then paid from bank.

## Slide 24 — Tuning ASR and agent: validation on 200 train samples

**Source headline:** “Tuning both stages adds about 30 points over the untuned cascade.”

| Setup | Validation score |
|---|---:|
| Base model + reference transcript | **40.0** |
| Base model + weekday table | **45.1** |
| Tuned agent + ASR v3 | **71.9** |
| Tuned agent + reference transcript | **82.3** |

Additional chart callouts:

- **17.7 points** lost by the agent even when speech is perfectly recognized (`100 - 82.3`).
- **10.4 points** additional loss from ASR errors (`82.3 - 71.9`).
- End-to-end audio LLM was **not tried**; slide states no Vietnamese model below 5B capable of tool calling.

## Slide 25 — ASR model size / WER comparison

**Source headline:** “A tuned 68M Gipformer beats ASR models ten times its size.”

| ASR | Parameters | WER shown |
|---|---:|---:|
| Whisper large v3 turbo | 809M | 27.7% |
| PhoWhisper medium | 764M | 24.9% |
| Gipformer (base) | 68M | 15.2% |
| Gipformer v2 (ours) | 68M | 8.7% |
| Gipformer v3 (ours) | 68M | **7.7%** |

- WER improved from **15.2%** to **7.7%** after tuning.
- End-to-end validation: **70.9 with v2**, **71.9 with v3**.

## Slide 26 — ASR improvement recipe and ablations

**Source headline:** “Every ASR gain came from labels and data, a wider beam changed nothing.”

Approaches:

1. **Number transcription labels by semantic value:** `2.500.000` should be read as “hai triệu rưỡi”; **all 368 number examples retained**.
2. **Data augmentation:** speed factor **0.9–1.1**, background noise, SpecAugment.
3. **TTS sentences:** **1,202** with new names/numbers, using cloned **TRAIN voices**.

| Validation audio metric | v3 | v3 + TTS |
|---|---:|---:|
| WER — current turn | **7.74** | 8.13 |
| WER — all turns | 7.84 | **7.82** |
| Phrases heard, out of 221 | 155 | **159** |
| Damaged arguments, out of 115 | 15 | **14** |

- Final ASR planned on **all 5,036 clips**.
- Use TTS **only if end-to-end validation prefers it**.

## Slide 27 — Prompt composition and prompt fixes

**Source headline:** “The prompt was missing weekdays and app names, not rules.”

| Prompt segment | Content | Addition in E1P |
|---|---|---|
| Rules | How to act / ask / stop | Recovery hints |
| Tool schemas | Every installed tool; **72% of prompt tokens** | — |
| Context | Time, place, user profile | Weekday table; app names |
| History | Previous requests, tool calls, results | — |
| Request | ASR transcript, lowercased | — |

Results:

- Untuned base model with weekday table: **45.1**, up from **40.0**.
- **12/13** public “thứ X tuần sau” dates now follow train conventions, up from **8/13**.
- Expression “bên ví” now maps to `ewallet`.
- Every wording/rule uses **TRAIN app** examples only.

## Slide 28 — Agent guardrails and execution loop

**Source headline:** “Guards stop bad calls before they reach the single ToolEnv.”

The slide's illustrative pseudocode, normalized for readability:

```python
messages = [rules, history, request]

for turn in range(10):
    # Each adapter proposes a next call; pick by voting.
    call = vote([m(messages) for m in loras])

    if call is None:
        break

    # Guard functions are conceptual; implement according to catalog + ToolEnv.
    err = (
        validate(call)       # schema + x-ref ID validation
        or repeated(call)    # prevent identical repeated calls
        or retry_cap(call)   # block repeated unproductive reads
    )
    if err:
        messages += [call, err]
        continue

    result = env.call(call)  # the SINGLE ToolEnv
    messages += [call, result]

return env.get_tool_calls(), env.get_state_hash()
```

Three guard categories:

1. **Validate first:** schema and `x-ref` IDs; send validation errors back to the LLM to recover before execution.
2. **No repeats:** identical calls never run twice.
3. **Retry cap:** a read that returns empty twice gets blocked (example flight-search sequence shortened from **10 calls to 2**).

## Slide 29 — Training data formation, replay, recovery, loss masking

**Source headline:** “Training rows replay gold calls, and the loss falls only on decisions.”

### Data construction pipeline (diagram → text)

```text
TRAIN sample [1,545 tasks; includes validation]
    -> Replay gold calls in ToolEnv
       (gold actions produce actual tool results)
    -> Assemble chat trajectory
       (same message template used at inference)
    -> Training variants:
         A. Gold transcript: 1,545 rows
         B. ASR transcript: 1,545 rows; base Gipformer
         C. Recovery: 92 x 2 rows; retain failed search + recovery step
```

### Figure example: `train_0001` (ASR copy with recovery turn)

Original diagram flow, with loss assignment:

| Stage | Content example | Training loss weight |
|---|---|---:|
| Prompt | `system + tool schemas` (about **5k tokens**) | **0** |
| User request | `"nhắn xếp dũng ..."` | **0** |
| Model action | `calendar + weather calls (3 turns)` | **1** for call decisions |
| Injected mistaken action | `search("xếp dũng")` | **0** (do not train the failure) |
| Tool result | `contacts: []` | **0** |
| Corrective model action | `search("dũng")` | **1** |
| Tool result | `c_08 Sếp Dũng` | **0** |
| Next model action | `sms.send(c_08, content=...)` | **1** for IDs/call; **0.3** for free text |
| Tool result | Response | **0** |
| Model decision | `stop` | **1** |

Legend of figure:

- **No loss:** prompt, context and tool results.
- **Weight 1:** calls, tool names, argument IDs, and `stop`.
- **Weight 0.3:** free text with `x-match: fuzzy`.
- **No loss:** injected failed call (but following corrective behavior is trained).

Additional figure notes:

- Approximately **1.5% of a training row's tokens** receive loss.
- Free text is only **~5% of trained tokens** but accounts for **41–66% of held-out loss** (as stated in this figure).
- Recovery rows teach the step **after** a failed search, not the original mistake.

## Slide 30 — Free-text loss weighting and training ablations

**Source headline:** “Free text carried most of the loss, so we weighted it down.”

### Chart: free-text share of trained tokens vs. held-out loss

| Dataset/eval condition | Share of trained tokens attributable to free text | Share of held-out loss attributable to free text |
|---|---:|---:|
| Unseen tasks, reference transcript | **6%** | **66%** |
| Unseen tasks, ASR text | **6%** | **48%** |
| Validation, ASR v2 | **4%** | **42%** |

### Training recipe comparison

| Recipe check | Validation |
|---|---:|
| 1 epoch | 63.2 |
| **2 epochs (kept)** | **70.9** |
| 3 epochs | 66.8 |
| 21% fewer tasks | **−6.2** (change) |

- **Loss weight 0.3** for free-text spans.
- **Loss weight 1** for all other trained decision spans.
- **LoRA rank r16** on **bf16 base**, served using **vLLM**.

## Slide 31 — Step-by-step voting, one environment

**Source headline:** “Voting on each next call keeps one ToolEnv and adds 1.8 points.”

### Rejected architecture (left diagram)

```text
LoRA p1    -> ToolEnv #1 -> hash h1 -\
LoRA e1    -> ToolEnv #2 -> hash h1 --> pick h1
LoRA synth -> ToolEnv #3 -> hash h2 -/
```

- **Problem:** Three independent `ToolEnv` instances for **one sample**, with two runs discarded.
- Slide quotes kit README: **“one ToolEnv per sample, created once, every call counts.”**

### Chosen architecture (right diagram)

```text
At each reasoning step:
  LoRA p1      -> pay(bank)   -\
  LoRA e1      -> pay(bank)   ---> majority (tie -> p1) -> execute ONCE in ToolEnv
  LoRA synth   -> pay(ewallet)-/
                                   |
                                   v
                  result is returned to ALL THREE adapters
                                   |
                              next turn (repeat)
```

- Majority vote is on **each next tool call**, not on final states/hashes.
- One **shared `ToolEnv`**, one executed call per vote.
- Tie breaker goes to **p1**.
- Validation numbers shown: **70.91** best single adapter → **72.71** with voting (**+1.80** points).

## Slide 32 — Public leaderboard development

**Source headline:** “The big public gains came from the ASR text and the base model.”

### Public score progression (waterfall diagram)

| Marker | Value on slide |
|---|---:|
| Initial `S1, Gipformer` public score | **30.77** |
| Reported improvement: lowercased/changed ASR text | **+8.0** |
| Reported improvement: ASR v2 + SFT | **+8.6** |
| Reported improvement: Qwen3.5-4B base model | **+9.8** |
| Final plotted public score | **58.02** |

**Numerical caution:** The displayed intermediate gains (+8.0, +8.6, +9.8) do **not** sum exactly from 30.77 to 58.02. Both endpoint score and gain labels are transcribed verbatim; do not derive exact intermediate leaderboard scores from the waterfall without verification.

### Tried but not kept / pending

| Experiment | Public score/status in slide |
|---|---|
| Synthetic apps | **56.69** |
| p1 prompt and loss | **57.65** |
| Full dataset + final ASR | **pending** (at presentation time) |
| Three-adapter step vote | **pending** (at presentation time) |

- Public test score is stated to sit about **13 points below validation**.
- Only **rule-compliant** runs are shown.

## Slide 33 — Where the baseline loses points

**Source headline:** “The agent loses the most points, and unseen apps cost about 9 more.”

### Score decomposition (waterfall diagram)

| Stage | Score | Loss from preceding stage |
|---|---:|---:|
| Perfect | **100.0** | — |
| Validation, reference transcript | **82.3** | −17.7 (agent errors) |
| Validation, ASR | **70.9** | −11.4 (ASR errors) |
| Expected public | **66.6** | −4.3 |
| Observed public | **~58** | −8.6 |

### Types of agent error, using reference transcript

| Error category | Points lost |
|---|---:|
| Conditions / arithmetic | **5.1** |
| Relative dates | **2.0** |
| Entities | **2.0** |
| Ask vs. act | **1.5** |

- The slide states ASR costs **about 11 points** and each ASR gain carried over to public.
- The public gap associated with unseen apps is presented as **~9 points** in the headline/chart framing; do not interpret this as an independently isolated causal effect.

## Slide 34 — Transfer from validation to public

**Source headline:** “Validation predicts public for ASR and model changes, not agent tweaks.”

| Change | Validation change | Public change | Carried over? |
|---|---:|---:|---|
| Lowercase ASR text | **+7.6** | **+8.0** | Fully |
| Qwen3-4B → Qwen3.5-4B | **+11.2** | **+9.8** | Mostly |
| Synthetic apps | **−1.8** | **−1.3** | Same sign |
| p1 prompt/recovery/weighted loss | **−1.4** | **−0.4** | Weakly |
| Grounding rules for IDs | **+1.2 on held-out apps** | **0.0** | No |

**Recommendations on slide:**

- Trust **validation** for ASR and base model changes.
- Use **held-out apps** to assess agent behavior and unseen-app generalization.
- Use **public scores without labels only for diagnosis**, **never for training**.

## Slide 35 — Proposed next experiments (not completed results)

**Source headline:** “Next: reason where decisions fail, and train on data like unseen apps.”

1. **Short verified notes:** a **27B teacher** writes one line of reasoning before writes; numbers verified by code.
2. **Several ASR hypotheses:** send v3 and base transcripts to the LLM so it can select names.
3. **Unseen app data:** synthesize apps that follow TRAIN conventions; assess on held-out apps.
4. **Cross-fit ASR noise:** generate training transcripts from an ASR model that never trained on that audio.
5. **Thinking with a budget:** maximum **256 reasoning tokens/turn** if latency permits.
6. **Not worthwhile here:** RL with GRPO and end-to-end audio LLMs.

**Classification:** These are future-work proposals, **not** reported experimental successes.

---

<a id="docker-slides-3638"></a>
# 5. Docker — slides 36–38

## Slide 36 — Docker section divider

## Slide 37 — Offline Docker image and scoring execution

**Source headline:** “One offline image holds the code, both models and the runtime.”

| Image component | Contents in illustrated baseline |
|---|---|
| Code | `predict.sh`, agent loop, ASR, prompts. |
| ASR | Tuned Gipformer, ONNX, all TRAIN audio. |
| LLM | Qwen3.5-4B and 3 LoRA adapters. |
| Runtime | vLLM, sherpa-onnx, CUDA **13.2 or lower**. |
| Notebook | `predict_notebook.ipynb` for timing. |
| Review | `training_code` and its README. |

Scoring command structure shown on slide, reflowed:

```bash
docker run --gpus '"device=0"' \
  -v private:/data:ro \
  -v out:/result \
  image bash /code/predict.sh
```

- No network during scoring.
- Required output path: **`/result/submission.jsonl`**.
- “Each line adds time in ms per sample” (slide caption regarding timing output / notebook context).
- **Import `zaic_tools` from `/data`, never from a copy inside the image.**

**Schematic note:** `private`, `out`, and `image` are placeholder mount/image names in the displayed command; use organizer-provided runtime paths and the actual Docker tag.

## Slide 38 — Pre-upload checklist (Nov 16, 2026)

**Source headline:** “Six things must be ready before the November 16 upload.”

1. **`predict.sh`** — read `/data`, write `/result/submission.jsonl`.
2. **`predict_notebook.ipynb`** — seed, model load, read, predict; demonstrate same score.
3. **Models inside the image** — no downloads at runtime.
4. **`training_code` and README** — models, agent loop, data, synthetic data.
5. **Seeds and greedy decoding** — rerun should match submitted score.
6. **Upload process** — `docker save`, `gzip`, `md5sum`, Drive link; maximum **2 uploads**.

---

<a id="qa-and-closing-slides-3940"></a>
# 6. Q&A and closing — slides 39–40

## Slide 39 — Q&A

- “Q&A ?”

## Slide 40 — Closing

- “Thank You!”

---

<a id="cross-slide-notes"></a>
# 7. Cross-slide notes / possible inconsistencies

These points **flag source ambiguities without silently correcting the slides**:

1. **Tool count:** Slide 09 lists **146 tools** in training (45 apps); slide 12 discusses **147 tools** in extension statistics (62 read + 84 write + 1 meta). These may have different scopes; verify against the dataset catalogs before relying on a single total.
2. **GPU:** Slide 20 shows **A30** as scoring GPU but also says the Docker guide specifies **one RTX 5090**. Follow the **official competition runtime guide** for actual resource sizing.
3. **Public waterfall arithmetic:** Slide 32 labels +8.0, +8.6, +9.8 after 30.77 yet ends at 58.02; the deltas do not exactly total that endpoint. Treat the labels as approximate/descriptive, not exact recomputation inputs.
4. **Baseline variants / score contexts:** Slides 24–26 and 31–33 report different validation numbers (e.g., 70.9, 71.9, 72.71) for **different ASR versions, model setups, or ensemble procedures**. Do not compare them without preserving their experimental conditions.
5. **Dates/status:** Source is a 2026 slide deck; labels such as **"pending"** on slides 32 and 35 describe the presentation's then-current state, not necessarily final results.
6. **Illustrative pseudocode:** Slide 28's guard/voting loop and slide 37's Docker command are **schematic**, not a copy-paste-complete production implementation.
7. **Not present in the slides:** Full official contest policy text, exact output JSON schemas for all tools, full tool catalogs, private sample count, and a finished/validated Docker artifact. Retrieve those from the official materials rather than inventing them.

## Agent retrieval cues

- **What problem am I solving?** Slides **04–07**.
- **Which input files and fields exist?** Slides **09–13**.
- **How to resolve relative times and references?** Slide **11**.
- **How to validate arguments and IDs?** Slides **12–13, 18, 28**.
- **How do I maximize the exact metric?** Slides **17–19**, plus runtime constraints **20–21**.
- **What are seen/unseen app distributions?** Slides **14–15**.
- **How is the baseline built and trained?** Slides **23–31**.
- **Which experiments helped or hurt?** Slides **24–26, 30–34**.
- **What research ideas were proposed?** Slide **35**.
- **How do I package and submit?** Slides **37–38**.

**End of source transcription.**
