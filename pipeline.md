# LifeMate: Baseline và hai nhánh cải tiến

Tài liệu dành cho agent triển khai. Ưu tiên pipeline nhỏ, offline, deterministic, tổng hệ thống dưới 6B tham số và tối ưu state correctness. Không triển khai đồng thời mọi nhánh: xây baseline trước, A/B test từng nhánh, chỉ ghép khi cả hai đều thắng baseline trên grouped dev.

## 0. Ràng buộc dùng chung

- Mỗi mẫu dùng đúng một `ToolEnv`; không clone môi trường hoặc thử write ở inference.
- Một SLM agent; một structured action mỗi lượt; constrained JSON; greedy/temperature 0.
- Chỉ dùng các interface được phép: `validate`, `call`, `get_tool_calls`, `get_state_hash`.
- Mọi call đã thực hiện trên env phải xuất hiện trong submission.
- Thứ tự xử lý action: parse → type coercion → argument-level normalization → temporal/entity grounding → schema validation → pre-execution guard → execute.
- Temporal grounding theo `context.timezone`; không hard-code múi giờ.
- Không bịa tool, ID hoặc entity; thiếu bằng chứng cho write thì hỏi hoặc dừng an toàn.
- Global timer bao phủ ASR + LLM + ToolEnv + finalize.
- Mọi đường kết thúc đều cố gắng đi qua Unified Finalizer:

```text
tool_calls = env.get_tool_calls()
state_hash = env.get_state_hash()
→ ghi một dòng JSONL
```

- Train/dev phải grouped theo conversation gốc và scenario/template gần trùng; không train/tune trên public/private test.
- Đánh giá: official score, StateMatchRate, Tool-F1, error slices, latency p50/p95/p99/max, replay determinism.

---

## 1. Baseline: ASR 1-best + Single SLM Agent

### 1.1. Inference

```text
Input
├─ Audio
├─ User Context
├─ Installed Apps + Tool Schemas
└─ Conversation History
  ↓
Khởi tạo đúng một ToolEnv
  ↓
ASR 1-best
├─ PhoWhisper-medium/large
└─ Giữ raw_transcript; không rewrite toàn câu bằng LLM
  ↓
Context Builder
├─ raw_transcript
├─ context và history cần thiết
├─ tool schemas liên quan
└─ observations trước đó
  ↓
Single SLM Agent (Qwen 3B/4B đã SFT)
├─ Một structured action mỗi lượt
└─ Không yêu cầu CoT dài
  ↓
Action Parser + Constrained JSON
  ↓
Type Coercion → Argument Normalization
  ↓
Temporal/Entity Grounding → Schema Validation
  ↓
Pre-execution Guard
├─ Thiếu thông tin → sys.ask_missing_info
├─ Đủ bằng chứng → env.validate/call
├─ OOS/không hợp lệ → không write
└─ Không fuzzy-chọn entity để tự gán ID
  ↓
Observation
├─ Cần action tiếp theo → quay lại agent
├─ Recovery được → dùng observation để sửa hành động
└─ Hoàn thành/không thể tiếp tục/timeout → dừng
  ↓
Unified Finalizer → submission.jsonl
```

Action tối giản:

```json
{"action":"call_tool","name":"tool_name","arguments":{}}
{"action":"ask_missing_info","arguments":{"message":"..."}}
{"action":"finish"}
```

`sys.ask_missing_info` phải được thực hiện qua ToolEnv theo interface cuộc thi nếu nó là một gold tool call; không chỉ sinh câu hỏi rồi bỏ qua call.

### 1.2. Training

```text
Public training data
  ↓
Grouped train/dev split
  ↓
OOF ASR: ASR fold model → noisy transcript cho held-out fold
  ↓
Ghép noisy transcript với gold trajectory tương ứng
  ↓
SFT dataset
├─ Gold transcript + gold trajectory
├─ OOF noisy transcript + gold trajectory
├─ Missing-info, OOS, ambiguity
├─ Conditional, change-of-mind, history
└─ Recovery trước execute
  ↓
Full-trajectory SFT; loss chỉ trên assistant tokens
  ↓
Grouped dev evaluation → freeze baseline checkpoint
```

### 1.3. Nguồn hỗ trợ

- **PhoWhisper** — ASR tiếng Việt đa phương ngữ; nguồn cho lựa chọn ASR, không phải bằng chứng về agent score. https://arxiv.org/abs/2404.14075
- **TinyAgent: Function Calling at the Edge (EMNLP 2024)** — hỗ trợ SLM chuyên biệt cho function calling, dữ liệu chất lượng và tool retrieval. https://aclanthology.org/2024.emnlp-demo.9/
- **ToolSandbox (Findings of NAACL 2025)** — nguồn cho stateful evaluation, error taxonomy, insufficient information, state dependency và minefield tests. https://aclanthology.org/2025.findings-naacl.65/
- **XGrammar** — nguồn kỹ thuật cho constrained structured generation; không tự nó chứng minh tăng task score. https://arxiv.org/abs/2411.15100

---

## 2. Nhánh A: N-best ASR + Critical Alternatives + Semantic Consensus

Mục tiêu: không loại bỏ quá sớm các giả thuyết ASR có thể làm thay đổi tool arguments hoặc write. Chỉ thay speech/input processing; agent và finalizer giữ nguyên.

### 2.1. Inference

```text
Audio
  ↓
ASR Decoder
├─ 1-best transcript
├─ Top-N hypotheses; bắt đầu N = 3
└─ confidence/scores nếu có
  ↓
Hypothesis Analyzer: tìm vùng khác biệt
  ↓
Critical Difference Detector
├─ Person/entity, app/tool
├─ Number/quantity
├─ Date/time/duration/location
└─ Negation/cancellation và thông tin làm đổi write
  ↓
Compact ASR Evidence
├─ raw_1best
└─ critical_alternatives; không nhét toàn bộ N-best vào mọi prompt
  ↓
Single SLM Agent
  ↓
Semantic Consensus + Context Grounding
├─ Các hypotheses cùng ngữ nghĩa/tool arguments → tiếp tục
├─ Context/observation xác nhận một phương án → chọn phương án đó
├─ Khác biệt không ảnh hưởng state → dùng 1-best
└─ Khác biệt làm đổi write nhưng thiếu bằng chứng → hỏi
  ↓
Baseline Guard → ToolEnv → Observation Loop → Unified Finalizer
```

Ví dụ input agent:

```json
{
  "transcript":"Tạo lịch gặp anh Nam lúc ba giờ chiều mai",
  "critical_alternatives":[
    {"field":"person","candidates":["Nam","Năm"]},
    {"field":"time","candidates":["ba giờ","hai giờ"]}
  ]
}
```

Không thực thi nhiều write để thử các hypotheses.

### 2.2. Training

```text
OOF ASR 1-best + Top-N
  ↓
Tạo compact ASR evidence cho từng training sample
  ↓
Giữ gold trajectory khi các hypotheses vẫn cùng ý định
  ↓
Thêm cases: cùng hành động, khác entity, khác số/time,
khác negation, context giải ambiguity, thiếu bằng chứng phải hỏi
  ↓
Fine-tune từ baseline SFT checkpoint
  ↓
A/B test trên cùng grouped dev
```

Thí nghiệm:

```text
A0 = 1-best baseline
A1 = Top-3 N-best thô
A2 = 1-best + critical alternatives
A3 = 1-best + critical alternatives + semantic consensus
```

Chỉ giữ nếu official score tăng, lỗi entity/time/number/negation giảm, hỏi thừa không tăng đáng kể và p95 latency vẫn đạt ngân sách.

### 2.3. Nguồn hỗ trợ

- **N-Best ASR Transformer (ACL-IJCNLP 2021)** — nối nhiều ASR hypotheses để cải thiện SLU, đặc biệt trong low-data regime. https://aclanthology.org/2021.acl-short.14/
- **Towards ASR Robust SLU Through In-Context Learning With Word Confusion Networks (ICASSP 2024)** — giữ ambiguity từ ASR lattice/WCN thay vì chỉ dùng top hypothesis. https://arxiv.org/abs/2401.02921
- **Deciding Whether to Ask Clarifying Questions in Large-Scale Spoken Language Understanding (ASRU 2021)** — hỗ trợ clarification có chọn lọc từ ASR/intent/hypothesis ambiguity và context. https://arxiv.org/abs/2109.12451

Các paper hỗ trợ ý tưởng bảo toàn ASR uncertainty; chưa chứng minh mức tăng điểm trên LifeMate. Phải ablation với official scorer.

---

## 3. Nhánh B: Execution-Verified DPO theo State và Tool Calls

Mục tiêu: sau SFT, dạy model phân biệt trajectory đúng state với trajectory sai state/call thừa/hỏi sai lúc. Chỉ thay post-training; inference không thêm model hay rollout.

### 3.1. Training

```text
Frozen Baseline SFT Checkpoint
  ↓
Rollout trên training environment; bắt đầu K = 2–4/scenario
  ↓
Execution Verification
├─ State hash đúng/sai
├─ Tool name và arguments
├─ Missing/extra calls và wrong writes
└─ Ask/act/recovery có đúng không
  ↓
Preference Pair Construction
├─ Chosen: đúng state, đủ call, không write sai, ít call thừa
└─ Rejected: cùng input nhưng có lỗi rõ nguyên nhân
  ↓
Conservative DPO từ baseline SFT
  ↓
So DPO với đúng SFT checkpoint trên cùng grouped dev,
cùng ASR input và cùng decoding
  ↓
Giữ nếu thắng; ngược lại quay về SFT
```

Ưu tiên chosen: state đúng → không write sai → đủ call → không call thừa → trajectory ngắn/sạch.

Các cặp ưu tiên:

| Tình huống | Chosen | Rejected |
|---|---|---|
| Thiếu entity | Hỏi | Chọn entity đầu tiên |
| OOS | Không bịa tool/call | Dùng tool gần giống để cố thực hiện |
| Đổi ý | Chỉ thực hiện ý định cuối | Thực hiện cả ý định đã hủy |
| Đã hoàn thành | Dừng | Lặp write hoặc read thừa |
| Tool error | Recovery từ observation | Tiếp tục plan cũ/bịa ID |

Không rollout/chọn hành động bằng environment ở inference. Inference giữ nguyên:

```text
ASR → Context Builder → DPO-tuned SLM → Guard
→ ToolEnv → Observation Loop → Unified Finalizer
```

### 3.2. Nguồn hỗ trợ

- **DiaTool-DPO (SIGDIAL 2025)** — xây cặp trajectory đúng/sai và DPO cho multi-turn tool agents, đặc biệt information gathering và tool-call rejection. https://aclanthology.org/2025.sigdial-1.32/
- **Making Language Models Better Tool Learners with Execution Feedback / TRICE (NAACL 2024)** — execution feedback giúp học khi nào và cách dùng tool. https://aclanthology.org/2024.naacl-long.195/
- **ToolRL: Reward Is All Tool Learning Needs (NeurIPS 2025)** — nghiên cứu reward design cho tool selection/application; chỉ dùng làm tham chiếu nếu DPO có tín hiệu tốt và cân nhắc RL sau. https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html
- **Distilling LLM Agent into Small Models with Retrieval and Code Tools (NeurIPS 2025)** — tham chiếu nếu dùng teacher tạo trajectories; teacher output vẫn phải execution-filter trước khi train. https://proceedings.neurips.cc/paper_files/paper/2025/hash/99263f9bf46874e2b8b7f104b5063864-Abstract-Conference.html

Kết quả trên các benchmark của paper không được ngoại suy thành mức tăng điểm LifeMate.

---

## 4. Pipeline tổ hợp có điều kiện

Chỉ thực hiện nếu A và B độc lập đều thắng baseline.

### Training

```text
Grouped Split
→ OOF ASR 1-best + Top-N
→ Compact Critical Alternatives
→ N-best-aware Full-trajectory SFT
→ Freeze SFT
→ Training Rollouts
→ State/Tool-call Verification
→ Preference Pairs
→ Conservative DPO
→ Model Selection trên Grouped Dev
```

### Inference

```text
Audio
→ ASR 1-best + Top-N
→ Critical Difference Detector
→ Compact ASR Evidence
→ Context Builder
→ DPO-tuned Single SLM Agent
→ Structured Action
→ Coercion/Normalization/Grounding/Validation
→ Semantic Consensus + Pre-execution Guard
→ ToolEnv
→ Observation Loop
→ Unified Finalizer
→ submission.jsonl
```

## 5. Thứ tự triển khai bắt buộc

```text
1. Baseline end-to-end + SFT → freeze checkpoint và dev results.
2. Nhánh A → A/B test độc lập → giữ hoặc loại.
3. Nhánh B → A/B test từ cùng baseline SFT → giữ hoặc loại.
4. Nếu A và B đều thắng → test tổ hợp; không mặc định tổ hợp tốt hơn.
5. Freeze model → replay determinism → benchmark A30 → chạy full submission.
```

Không chọn end-to-end SpeechLM, multi-agent inference hoặc CodeAct tự do làm pipeline chính. VoiceAgentBench báo cáo cascade ASR–LLM vượt SpeechLM end-to-end trên các thiết lập agentic được đánh giá, đặc biệt parameter filling và đa ngôn ngữ: https://arxiv.org/abs/2510.07978
