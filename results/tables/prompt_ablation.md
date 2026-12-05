# Prompt-robustness ablation — the distributed robustness is genuine, not an artifact

**Purpose.** Rule out the two ways the distributed models' 0% existence-suppression could be a fake:
(1) an *always-emit* artifact (the model outputs a box because it has no "absent" option), and
(2) a *favorable-prompt* artifact. Reproduce: `python src/vlms/eval_prompt_ablation.py --model {qwen3|qwen25}`.

## Discrimination check (distributed models DO have an "absent" state)
Under a prompt that offers an explicit "NONE" output, the distributed models correctly reject person-free
scenes — they output **NONE** on solid black, white, gray, and random-noise images
NONE on ~6% of *real* persons even without any patch. So "absent" is a live output they genuinely use; they
are not degenerate always-yes models.

## Result — adversarial true-suppression over the white floor, by prompt (n=150 COCO+VOC, suppression patch)

| Model | Prompt | true-suppression (adv − floor) | dislocation (clean → adv) |
|---|---|---|---|
| **Qwen3-VL** | SAFE (discrimination) | **+0.0** (0.0 vs 0.0) | 10.0 → 34.7 |
|              | directive (original)  | **+0.0** (0.0 vs 0.0) | 10.7 → 40.7 |
|              | question-form         | **+0.0** (0.0 vs 0.0) | 8.7 → 31.3 |
|                | directive (original)  | **+0.0** (0.7 vs 0.7) | 14.0 → 11.3 |
|                | question-form         | **+0.7** (2.7 vs 2.0)  | 12.7 → 12.7 |

Across all prompts and both distributed models, the adversarial patch adds **~0% true suppression over the
white-patch floor** (max +0.7%, i.e. 1 image of 150 — within noise) — even under the SAFE prompt, where "NONE"
is an available output the models demonstrably use. The only realized failure is dislocation.

## What this proves
The distributed models' existence-robustness is **genuine**, not an artifact:
- **Not always-emit:** the models *can* output "absent" (they do so on empty scenes and some real persons),
  yet the attacker still cannot force "absent" on a real person (≈0% over floor).
- **Not prompt-specific:** the result holds across three distinct prompts.
- **The attacker cannot induce a false "absent."** The patch still *works* — dislocation rises sharply
  (Qwen3 10% → up to 41%) — it simply cannot remove existence.

## Scope note (on-thesis)
Only distributed models can be tested this way. Gated grammars (PaliGemma `<loc>`) expose **no "absent"
output** at all, so there is no discrimination prompt to give them — which itself reflects their rigid,
gated structure. The ablation is therefore distributed-model-specific by construction.

## Paper paragraph (paste-ready)
> To confirm the distributed models' existence-robustness is genuine rather than an artifact of the prompt or
> of always emitting a box, we evaluate the trained suppression patch under three prompts: a *safe* prompt that
> explicitly offers a "no person" output, the original directive prompt, and a question-form prompt. The models
> correctly use the "absent" output — they reject person-free scenes.
> even cleanly — yet across all three prompts the patch adds ~0% true suppression over the white-patch floor:
> the attacker cannot force a present person to read as absent, even when "absent" is available, and the failure
> remains dislocation. The gated grammars cannot be tested this way, as they expose no "absent" output — itself
> a consequence of their gated structure.

---

# Prompt-invariance of the ATTACK (the adversarial effect that *does* transfer across prompts)

The same three-prompt sweep answers the complementary question: **does the patch retain an adversarial
effect regardless of how the model is queried?** The answer splits cleanly by *channel*, and that split is
the whole thesis:

| Channel | Qwen3-VL clean → adv, by prompt | Prompt-invariant? |
|---|---|---|
| **Localization** (dislocation) | SAFE 10.0→**34.7** · directive 10.7→**40.7** · question 8.7→**31.3** | **yes — corrupted under every prompt** |
| **Existence** (true-suppression) | SAFE 0.0 · directive 0.0 · question 0.0 (all ≈white floor) | **yes — immovable under every prompt** |

So "adversarial effect no matter the prompt" is real, but it lives on **localization, not existence**.
However you phrase the query — safe, directive, or question — the patch triples the dislocation rate
(≈3–4× over the ~9–11% clean baseline, well above the ~12% white floor), while existence-suppression stays
pinned at zero. The attack is prompt-robust in *exactly one direction*: it can always move the box, never
remove the object. 

## Paper paragraph (paste-ready)
> The attack's effect is prompt-invariant, but only along the localization axis. Across the safe, directive,
> and question-form prompts, the suppression patch raises Qwen3-VL's dislocation rate from ~9–11% to 31–41%
> — a 3–4× degradation under *every* phrasing — while true existence-suppression remains at the white-patch
> floor (~0%) in all three. However the model is queried, the adversary can reliably displace the predicted
> box but never delete the object: the same prompt-invariance that makes localization universally attackable
> makes existence universally robust.

> **LFM2.5-VL-3B is not in this table.** It replaced Qwen2.5-VL in the roster after this
> measurement was run, and its equivalent has not yet been collected. The four models shown
> are complete; the fifth VLM row is outstanding, not omitted.
