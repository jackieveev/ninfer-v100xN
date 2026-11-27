# Vision / media budget policy (design)

Status: **design only — not implemented**. This document is the proposed contract for
incremental Vision budgeting, cache-first reuse, and opt-in smart media handling.
It does not change runtime behavior until an implementation task lands against it.

Related live contracts today:

- [`docs/serving.md`](../serving.md): `--vision-max-tokens`, `media_budget_exceeded`,
  prepared-media cache, `cached_tokens`
- [`docs/maintainer/qwen3.6-27b-model.md`](qwen3.6-27b-model.md): 131,072 raw patches /
  32,768 merged Vision tokens; Vision tower is request-transient
- Recent sticky whole-prompt degrade/omit is an interim agent-loop workaround and is
  **not** the target default in this design

---

## 1. Goal

Protect **current-turn image quality** and **prefix-reuse speed** at the same time:

1. History media that exactly matches a multimodal prefix hit must not be silently
   re-encoded or re-resized in a way that breaks KV reuse.
2. New media after the last model response should keep full configured resolution
   whenever it is admitted.
3. Default path on budget failure is a **structured HTTP 400**, not silent downscale.
4. Optional **smart media processing** may compact or degrade **historical** media only
   under an explicit switch; it never silently lowers current-turn images.

Hard model limits remain: expanded prompt ≤ `--max-context`; merged Vision tokens ≤
`min(--max-context, --vision-max-tokens)` (default ceiling 32,768); raw patches ≤ 131,072.
Caching does **not** remove those occupancy limits.

---

## 2. Will this use more GPU memory?

| Piece | GPU VRAM? | Notes |
|---|---|---|
| Exact multimodal prefix reuse (existing) | **No extra** | Reuses resident / restored KV; private writable pages stay per active request as today |
| Skip Vision tower for media entirely inside `reuse_base` | **Saves** GPU time; no lasting extra VRAM | Tower output remains request-transient when it runs |
| Prepared-media cache (`--media-cache-mib`) | **Host RAM**, not model KV VRAM | BF16 patch rows; live refs bounded by `--media-live-mib` |
| Freeze historical encoding / sticky digest caps (policy bookkeeping) | **No** | Host-side decisions; must not allocate a second resident tower copy |
| Dual budgets (context vs incremental encode) | **No** | Accounting only |
| Default `400 media_budget_exceeded` | **No** | Reject before admit |
| Opt-in smart compact / historical degrade | **No lasting extra VRAM** | That turn may **re-prefill** more tokens after history rewrite → temporary compute and normal KV growth for the new prompt shape, not a permanent second model copy |
| Pi visual memory (client) | **Outside NInfer GPU** | Client host storage / prompt shaping |

**Summary:** the design does not add a standing GPU-resident Vision archive. GPU cost,
when it appears, is **request compute** (tower + prefill) on cache miss or after an
explicit history rewrite—not a new always-on VRAM pool.

---

## 3. Performance impact

| Mode | Expected speed | Quality |
|---|---|---|
| Under budget + stable append (default) | Same or better than today when prefix hits; history media should not re-run the tower | Full configured resolution for admitted new images |
| Default over budget | Fast fail (400); **no** surprise multi-second re-prefill from silent history mutation | Unchanged images (request rejected) |
| Opt-in smart processing, first compact/degrade of history | **One predictable slower turn**: prefix reuse may drop; TTFT can move from ~0.5–2 s reuse-class toward multi-second / cold-class depending on how much suffix must be rebuilt | Current-turn images stay full; older images may become notes or degraded **only if the smart path is enabled** |
| After smart compact, sticky history + new append | Return to reuse-class TTFT if the compacted prefix remains stable | As compacted |

**Unacceptable by default:** silent whole-prompt degrade (including newest image) and
silent history mutation that breaks reuse without an explicit smart mode.

**Order-of-magnitude reference** (local prior Vision/text reuse benches, not a new claim):

- Stable Vision/text append with high `cached_tokens`: about **0.5–2 s** TTFT
- Prefix break / heavy re-prefill: about **several–tens of seconds** depending on rebuilt span

Implementation must measure the cases in §7 rather than rely on these ranges alone.

---

## 4. Configurability (required)

Smart image handling is **opt-in**. Default preserves the public serving rule: exceed
media budget → error, not a shorter image.

### 4.1 Proposed controls

| Control | Default | Effect |
|---|---|---|
| `--vision-media-policy reject` (name TBD) | **reject** | Over Vision/media budget → structured 400; no auto degrade/omit |
| `--vision-media-policy smart` | off | Enables historical compact/degrade/omit policies below |
| Request override `ninfer_vision_media_policy` | unset → server default | Per-request pin to `reject` or `smart` |
| `--vision-smart-actions compact,degrade,omit` (only with `smart`) | implementation choice; document exact set | Which historical actions are allowed |
| Auto-compact on 400 | **off** (Pi/client) | Client may retry after shaping history; server may later expose opt-in auto-retry only under `smart` |

Under **`reject`** (default):

- Do **not** apply sticky whole-image degrade
- Do **not** replace old images with omission notes
- Do **not** rewrite message history
- Still use prepared-media cache + multimodal prefix reuse (cache-first is always on)

Under **`smart`**:

- May degrade or omit **historical** media (not current-turn media) per documented order
- May emit `compacted=true` / degrade counters in logs and usage extensions
- Must still refuse rather than lower **current-turn** images if history actions cannot free enough budget
- Must never reuse KV across a digest/geometry mismatch

### 4.2 Two budgets (accounting)

Always enforced, independent of `reject` vs `smart`:

1. **Context occupancy budget** — all expanded text + media tokens in the prepared prompt
   (including cached history) must fit `--max-context`.
2. **Incremental Vision compute budget** — only media that must be newly prepared and/or
   newly tower-encoded counts toward encode work and encode-time limits. Media entirely
   covered by an exact multimodal prefix hit should not re-enter the tower.

`smart` may change how the client/server frees occupancy; it does not allow exceeding
model ceilings.

### 4.3 Current-turn media definition

**Current-turn media** = every image/video part that first appears after the previous
model response boundary (includes tool-result screenshots). Not merely “last user
message”.

---

## 5. Layered architecture

```text
Pi / agent client
  - visual memory: pin / recent / structured state text
  - on media_budget_exceeded: compact history, keep current-turn + pins, retry
  - auto_compact default off; log compacted=true when used

NInfer serving + Engine
  - exact multimodal prefix match → reuse KV; skip tower for covered media
  - prepared-media cache by content digest (+ modality / geometry key)
  - reject (default) or smart historical actions (opt-in)
  - structured error payload for clients
```

Pi visual-memory schema is **out of NInfer ownership**; this doc only requires a stable
error shape so Pi can implement pins + state text + retry.

---

## 6. Structured error (default path)

Align with existing `media_budget_exceeded` unless an implementation task explicitly
renames/aliases it. Proposed body fields:

```json
{
  "error": {
    "code": "media_budget_exceeded",
    "message": "Vision processing or media occupancy budget exceeded",
    "action": "compact_history",
    "policy": "reject",
    "vision_tokens": 0,
    "vision_token_limit": 8192,
    "raw_patches": 0,
    "raw_patch_limit": 32768,
    "prompt_tokens": 0,
    "max_context": 0,
    "cached_tokens": 0,
    "new_media_items": 0,
    "historical_media_items": 0
  }
}
```

Numeric fields are illustrative placeholders; implementation fills real counters.
`action: compact_history` tells Pi to reshape history rather than downscale the new shot.

---

## 7. Test plan

Success is **not** “never returns 400”. Success is correct quality, correct reuse, and
correct policy switching.

### 7.1 Observability required for every case

Record at least:

- `prompt_tokens_details.cached_tokens` (or Responses equivalent)
- serve log `reuse=` path (`full_reset` / `restore_turn_checkpoint` /
  `restore_prefix_checkpoint` / …)
- media cache hit/miss counts (or equivalent log lines)
- Vision encoder elapsed (0 when skipped)
- new raw patches / new merged Vision tokens actually encoded this request
- prefill tok/s, TTFT, wall time
- policy in effect (`reject` / `smart`) and whether `compacted` fired

### 7.2 Functional matrix

| ID | Setup | Steps | Expect (`reject` default) | Expect (`smart`) |
|---|---|---|---|---|
| T1 | Identical history images twice | Send same multimodal transcript twice | 2nd call: high `cached_tokens`; Vision encode time ≈ 0 for history media; media cache hit | Same (smart does not change hit path) |
| T2 | History + one new screenshot | Keep prior images byte-identical; append new full-res image under budget | Prefix hit; **new image full resolution**; only new media encodes | Same |
| T3 | Edit one historical image | Change bytes/digest of an early image; keep later text | Recompute from fork; **no** wrong KV reuse past the edit | Same |
| T4 | History occupancy over Vision/context budget | Many full images exceeding limit; current-turn image present | **400** `media_budget_exceeded`; current-turn image **not** silently degraded | May compact/degrade/omit **history only** if enabled; current-turn stays full; if still over → 400 |
| T5 | Policy switch | Same over-budget payload under `reject` then `smart` | `reject` → 400 | `smart` → either admit with historical actions + `compacted`/`degraded` markers, or 400 if still impossible **without** touching current-turn media |
| T6 | Tool-result screenshot | Image arrives in tool result after assistant, not in user role | Classified as current-turn media; protected like T2/T4 | Same |
| T7 | Prepared-media only | Same image bytes in a **new** conversation (no KV hit) | Decode/resize pack cache hit; tower still runs once per new prompt identity as required | Same |

### 7.3 Three-way performance regression (required)

Every implementation claim must publish a **same-host, same-artifact, same-prompt**
comparison of three builds. Do not mix clocks, power limits, or different `.ninfer`
files across columns.

| Build | Meaning | How to obtain |
|---|---|---|
| **B0 原版** | No Vision budget shrink / sticky / smart policy — last commit **before** `bd871941` (media_budget hard-fail only) | Separate worktree or binary pinned to that parent; serve flags matched except absent policy flags |
| **B1 现状** | Current tree with append-stable sticky whole-prompt degrade/omit (e.g. `6a9d46ac` / `6f807678` era behavior) | Current production/reuse binary **before** this design lands |
| **B2 本轮优化** | This design implemented: default `reject`, cache-first incremental encode, optional `smart` | Post-change binary; run matrix once with `reject` and once with `smart` where noted |

Pin exact SHAs in the result table. If B0 cannot be rebuilt, state that limitation and
use the oldest available pre-shrink binary — do not invent numbers.

#### Workloads (fixed fixtures; ≥2 runs, report mean)

| WL | Name | Prompt shape | Why |
|---|---|---|---|
| W1 | Cold first Vision turn | One large image + short ask; empty cache | Encoder + cold prefill baseline |
| W2 | Exact replay | Identical multimodal transcript as W1, second request | Prepared-media + prefix hit |
| W3 | Append new screenshot | W2 history byte-identical + one new full-res image (under budget) | Main agent path; reuse + new encode only |
| W4 | Mid-history image edit | Change one early image digest; keep later text | Correctness under miss; expect slower than W3 |
| W5 | Over Vision budget | Enough full images to exceed `--vision-max-tokens` (or test cap), plus a current-turn image | Policy fork: B0/B2-reject → 400; B1 may degrade; B2-smart may compact history |

Shared serve profile example (adjust only when the target requires it, and record every flag):

```text
TP2, --vision, --vision-device gpu, fixed --vision-max-tokens,
--max-context, --prefill-chunk, MTP settings, devices, API key path
```

#### Metrics (every WL × build)

| Metric | Source |
|---|---|
| HTTP status / error code | response |
| `prompt_tokens`, `cached_tokens` | usage |
| `reuse` path | serve done-line |
| `vision_s` (encoder elapsed) | serve / Vision timing |
| `ttft_ms`, `wall_s` | serve done-line |
| `prefill` tok/s | serve done-line |
| `degraded` / `omitted` / `compacted` | logs or usage extension (0 on B0 / B2-reject) |
| Peak process GPU memory (optional) | `nvidia-smi` sample at request end |

#### Comparison table (fill with measured means)

| WL | Metric | B0 原版 | B1 现状 | B2 reject | B2 smart | Pass rule |
|---|---|---|---|---|---|---|
| W1 | ttft_ms / vision_s | | | | n/a or =reject | B2 not worse than B0 beyond host noise (suggest ≤5% TTFT or document cause) |
| W2 | ttft_ms / vision_s / cached_tokens | | | | | B2 `vision_s` for covered media ≈ 0; TTFT ≤ B0 and **≤ B1** (or explain) |
| W3 | ttft_ms / vision_s / cached_tokens | | | | | **Primary gate:** B2-reject TTFT ≤ B1 and ≤ B0+noise; new image full-res; encode only new media |
| W4 | ttft_ms / reuse | | | | | Correct miss; no requirement to beat B1 speed |
| W5 | status / ttft_ms / degraded | 400 | may 200+degrade | **400**, fast | 200+compact or 400 | B2-reject must not silently degrade; fail-fast ≤ B0; B2-smart quality: current-turn not degraded |

**Primary performance verdict** focuses on **W2/W3** (happy-path reuse). W5 compares
**policy latency and quality**, not “who returns 200”.

Noise / fairness:

- One GPU exclusive; no concurrent foreign load
- Warm driver once; discard first process start if needed; then keep the three builds’
  measurements in the same session window when practical
- Identical image bytes on disk; no client-side resize differences across builds
- If B1 admits W5 by degrading, do **not** treat its lower TTFT as a win over B2-reject’s 400

### 7.4 Single-build performance gates (after B2 exists)

Run on the intended Vision profile with the same fixtures as §7.3:

| ID | Scenario | Gate intent |
|---|---|---|
| P1 | W3 under budget | TTFT within reuse band vs B0/B1 table; Vision encode dominated by **new** image only |
| P2 | W2 second call | Vision encode ≈ 0 for covered media; TTFT not worse than B0 append/replay |
| P3 | W5 `reject` | Failure returns quickly (no heavy tower/prefill after reject) |
| P4 | W5 `smart` first compact | One slower turn allowed; next append returns to reuse band if history sticky |

Do not claim GPQA or bit-identical logits across `smart` compact.

### 7.5 Regression / contract checks

- With `reject`, behavior matches serving doc: over budget → error, not shorter image
- `--vision-max-tokens` and `--max-context` still hard-cap expanded prompts
- Unloading Engine still drops media/prefix caches (existing hot-reload contract)
- Text-only and `--no-prefix-reuse` paths unchanged
- No increase in standing VRAM beyond normal request KV for the admitted prompt
- §7.3 three-way table attached; W2/W3 show **no happy-path regression** vs B0, and no
  regression vs B1 unless a documented tradeoff is accepted

### 7.6 Suggested commands / artifacts

Implementation task should add or reuse a small JSONL bench under the Vision worktree
(not required to exist before coding starts), for example:

- `bench/vision-budget/run_policy_matrix.py`
- Outputs:
  - `/tmp/vision_perf_B0.jsonl`
  - `/tmp/vision_perf_B1.jsonl`
  - `/tmp/vision_perf_B2_reject.jsonl`
  - `/tmp/vision_perf_B2_smart.jsonl`
  - `/tmp/vision_perf_compare.md` (rendered §7.3 table)
- Columns: `build`, `sha`, `wl`, `policy`, `http_status`, `cached_tokens`, `vision_s`,
  `ttft_ms`, `wall_s`, `new_patches`, `degraded`, `omitted`, `compacted`, `reuse`

Pass/fail tables from §7.2–7.5 attach to the implementation PR / release note.

---

## 8. Implementation phases (when coding starts)

1. **Contract + flags** — `reject` default; remove or gate interim whole-prompt sticky
   degrade behind `smart` only; structured error fields; docs/`--help`/`serving.md`
2. **Cache-first verification** — prove T1/T2/T3 (skip tower on covered media; invalidate
   on digest change)
3. **Incremental budget accounting** — separate occupancy vs new encode counters in logs
4. **`smart` historical actions** — opt-in degrade/omit/compact; never current-turn
5. **Pi** — visual memory + retry on `action=compact_history` (separate repo/task)

---

## 9. Non-goals

- Image RAG / side retrieval store for old screenshots
- Raising the 32,768 merged-token model ceiling by caching
- Silent quality loss on current-turn media under any policy
- Making `smart` the default in the first cut

---

## 10. Decision summary

| Question | Answer |
|---|---|
| Extra GPU memory? | No standing extra VRAM; request compute only on miss / explicit rewrite |
| Performance? | Default path protects reuse and fails fast; `smart` may cost one slower turn |
| Perf proof? | Required **B0 原版 / B1 现状 / B2 本轮** same-host table (§7.3); happy path = W2/W3 |
| Configurable? | **Yes** — default `reject` (400); `smart` opts into historical compression/compact behavior |

This file remains design-only until an implementation task updates code, tests, and
[`docs/serving.md`](../serving.md) together.
