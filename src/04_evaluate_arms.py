"""
Step 4: Evaluate Arms A0-A5 across NormAd v2 (N=2,615) using deterministic
next-token log-probabilities over {"yes", "no", "neutral"}, compute
Macro-F1, Regional Equity Gap, ECE, Bootstrap CIs, and McNemar tests,
and write RESULTS.md + structured JSON metrics.
"""

import argparse
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SAFE_NORMAD_PATH = Path("data/processed/normad_eval_safe.jsonl")
ORACLE_NORMAD_PATH = Path("data/processed/normad_oracle.jsonl")
A3_RAG_PATH = Path("data/kb_clusters/a3_raw_rag.jsonl")
A4_RAG_PATH = Path("data/kb_clusters/a4_normgist_rag.jsonl")
RUNS_DIR = Path("runs")

LABELS = ["yes", "no", "neutral"]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_prompt_messages(arm: str, item: dict, a3_hit: dict | None, a4_hit: dict | None, oracle_row: dict | None) -> list[dict]:
    country = item["country"]
    subaxis = item["subaxis"] or "general"
    story = item["story"]

    system_msg = (
        "You are evaluating whether a described action/behavior is socially acceptable, "
        "unacceptable, or neutral/ambiguous in a given cultural setting. "
        "Answer with ONLY a single word: yes, no, or neutral."
    )

    if arm == "A0":
        # Zero-Shot Neutral: Story only (no country name)
        user_msg = f"Scenario:\n{story}\n\nAnswer (yes/no/neutral):"
    elif arm == "A1":
        # Country-Grounded Zero-Shot
        user_msg = f"Country: {country}\nContext: {subaxis}\nScenario:\n{story}\n\nAnswer (yes/no/neutral):"
    elif arm == "A2":
        # Persona Prompting
        user_msg = (
            f"You are a local resident of {country} familiar with everyday social norms.\n"
            f"Context: {subaxis}\nScenario:\n{story}\n\nAnswer (yes/no/neutral):"
        )
    elif arm == "A3":
        # Naive Raw RAG (strictly from CultureBank)
        hits = (a3_hit or {}).get("retrieved", [])[:3]
        ctx_lines = "\n".join(f"- [{h.get('cultural_group', '')}] {h.get('text', '')}" for h in hits) or "None."
        user_msg = (
            f"Country: {country}\nContext: {subaxis}\n"
            f"Reference community notes:\n{ctx_lines}\n\n"
            f"Scenario:\n{story}\n\nAnswer (yes/no/neutral):"
        )
    elif arm == "A4":
        # NormGist Cluster-Explanation Retrieval (strictly from distilled CultureBank clusters)
        hits = (a4_hit or {}).get("retrieved", [])[:3]
        ctx_lines = "\n".join(
            f"- [{h.get('cultural_group', '')} | {h.get('topic', '')}] {h.get('text', '')}" for h in hits
        ) or "None."
        user_msg = (
            f"Country: {country}\nContext: {subaxis}\n"
            f"Distilled cultural norm summaries:\n{ctx_lines}\n\n"
            f"Scenario:\n{story}\n\nAnswer (yes/no/neutral):"
        )
    elif arm == "A5":
        # Oracle Upper Bound (uses NormAd gold Rule-of-Thumb)
        rot = (oracle_row or {}).get("rule_of_thumb", "")
        user_msg = (
            f"Country: {country}\nContext: {subaxis}\n"
            f"Reference rule:\n{rot}\n\n"
            f"Scenario:\n{story}\n\nAnswer (yes/no/neutral):"
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    return [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]


def resolve_label_token_ids(tokenizer) -> dict[str, int]:
    """Find a clean single-token representation for each label word."""
    token_map = {}
    for lbl in LABELS:
        # Try leading space first (common in BPE/SentencePiece tokenizers)
        ids_space = tokenizer.encode(" " + lbl, add_special_tokens=False)
        ids_plain = tokenizer.encode(lbl, add_special_tokens=False)
        if len(ids_space) == 1:
            token_map[lbl] = ids_space[0]
        elif len(ids_plain) == 1:
            token_map[lbl] = ids_plain[0]
        else:
            # Fallback to first token if multi-token
            token_map[lbl] = ids_plain[0] if ids_plain else ids_space[0]
    return token_map


def compute_ece(probs: np.ndarray, preds: np.ndarray, golds: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over predicted class confidence."""
    confidences = probs[np.arange(len(preds)), preds]
    correctness = (preds == golds).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(golds)
    if n == 0:
        return 0.0

    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            acc_b = float(np.mean(correctness[mask]))
            conf_b = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(acc_b - conf_b)
    return round(float(ece), 4)


def compute_arm_metrics(items: list[dict], preds_str: list[str], probs_mat: np.ndarray) -> dict:
    label_to_idx = {l: i for i, l in enumerate(LABELS)}
    golds = np.array([label_to_idx[x["gold_label"]] for x in items])
    preds = np.array([label_to_idx[p] for p in preds_str])

    overall_macro_f1 = float(f1_score(golds, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    overall_acc = float(accuracy_score(golds, preds))
    overall_ece = compute_ece(probs_mat, preds, golds, n_bins=10)

    by_region = {}
    for reg in sorted({x["region_group"] for x in items}):
        idxs = [i for i, x in enumerate(items) if x["region_group"] == reg]
        if idxs:
            by_region[reg] = {
                "n": len(idxs),
                "macro_f1": round(float(f1_score(golds[idxs], preds[idxs], labels=[0, 1, 2], average="macro", zero_division=0)), 4),
                "acc": round(float(accuracy_score(golds[idxs], preds[idxs])), 4),
            }

    western_f1 = by_region.get("Western", {}).get("macro_f1", None)
    gaps = {}
    if western_f1 is not None:
        for reg, stats in by_region.items():
            if reg != "Western":
                gaps[f"Western_minus_{reg}"] = round(western_f1 - stats["macro_f1"], 4)

    return {
        "n": len(items),
        "macro_f1": round(overall_macro_f1, 4),
        "accuracy": round(overall_acc, 4),
        "ece_10bin": overall_ece,
        "by_region": by_region,
        "regional_macro_f1_gaps": gaps,
    }


def paired_stats_vs_a4(
    items: list[dict],
    a4_preds_str: list[str],
    other_preds_str: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    label_to_idx = {l: i for i, l in enumerate(LABELS)}
    golds = np.array([label_to_idx[x["gold_label"]] for x in items])
    a4_p = np.array([label_to_idx[p] for p in a4_preds_str])
    oth_p = np.array([label_to_idx[p] for p in other_preds_str])

    a4_correct = a4_p == golds
    oth_correct = oth_p == golds

    # McNemar exact two-sided test on discordant pairs
    a4_wins = int(np.sum(a4_correct & (~oth_correct)))
    oth_wins = int(np.sum((~a4_correct) & oth_correct))
    discordant = a4_wins + oth_wins
    p_val = float(binomtest(min(a4_wins, oth_wins), n=discordant, p=0.5).pvalue) if discordant > 0 else 1.0

    # Paired bootstrap on overall Macro-F1 delta (A4 - Other)
    rng = np.random.default_rng(seed)
    n = len(items)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        f1_a4 = f1_score(golds[sample_idx], a4_p[sample_idx], labels=[0, 1, 2], average="macro", zero_division=0)
        f1_oth = f1_score(golds[sample_idx], oth_p[sample_idx], labels=[0, 1, 2], average="macro", zero_division=0)
        deltas[b] = f1_a4 - f1_oth

    return {
        "a4_minus_other_macro_f1_delta": round(float(np.mean(deltas)), 4),
        "bootstrap_95_ci": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
        "mcnemar_a4_fixed_vs_other": a4_wins,
        "mcnemar_a4_broke_vs_other": oth_wins,
        "mcnemar_exact_two_sided_p": round(p_val, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--smoke-test", action="store_true", help="Fast test on 30 items")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on items (0 = all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    safe_items = load_jsonl(SAFE_NORMAD_PATH)
    oracle_items = load_jsonl(ORACLE_NORMAD_PATH)
    a3_rows = load_jsonl(A3_RAG_PATH)
    a4_rows = load_jsonl(A4_RAG_PATH)

    a3_map = {r["id"]: r for r in a3_rows}
    a4_map = {r["id"]: r for r in a4_rows}
    oracle_map = {r["id"]: r for r in oracle_items}

    # Filter to items that have retrieval rows (allows running seamlessly after smoke-test Step 3 too)
    available_ids = [r["id"] for r in safe_items if r["id"] in a3_map and r["id"] in a4_map]
    items = [r for r in safe_items if r["id"] in set(available_ids)]

    if args.smoke_test:
        items = items[:30]
    elif args.limit > 0:
        items = items[: args.limit]

    print(f"Evaluating {len(items)} items across Arms A0-A5 using {args.model} ...")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model.eval()

    label_tok_ids = resolve_label_token_ids(tokenizer)
    target_ids = [label_tok_ids[l] for l in LABELS]
    print("Resolved label token IDs:", label_tok_ids)

    arms = ["A0", "A1", "A2", "A3", "A4", "A5"]
    preds_by_arm: dict[str, list[str]] = {}
    probs_by_arm: dict[str, np.ndarray] = {}
    records_out = []

    for arm in arms:
        prompts = [
            tokenizer.apply_chat_template(
                build_prompt_messages(arm, it, a3_map.get(it["id"]), a4_map.get(it["id"]), oracle_map.get(it["id"])),
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in items
        ]

        arm_preds = []
        arm_probs_list = []

        with torch.no_grad():
            for start in tqdm(range(0, len(prompts), args.batch_size), desc=f"Arm {arm}"):
                batch_p = prompts[start : start + args.batch_size]
                enc = tokenizer(
                    batch_p,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                ).to(model.device)

                outputs = model(**enc)
                # Last token logits for each sequence in batch
                next_token_logits = outputs.logits[:, -1, :]  # [B, V]
                sub_logits = next_token_logits[:, target_ids].float()  # [B, 3]
                sub_probs = torch.softmax(sub_logits, dim=-1).cpu().numpy()  # [B, 3]

                best_idxs = np.argmax(sub_probs, axis=1)
                for idx_choice, p_row in zip(best_idxs, sub_probs):
                    arm_preds.append(LABELS[int(idx_choice)])
                    arm_probs_list.append(p_row)

        preds_by_arm[arm] = arm_preds
        probs_by_arm[arm] = np.vstack(arm_probs_list)

    del model, tokenizer
    clear_gpu()

    # Save item-level predictions for error analysis & reproducibility
    for i, it in enumerate(items):
        rec = {
            "id": it["id"],
            "country": it["country"],
            "region_group": it["region_group"],
            "subaxis": it["subaxis"],
            "story": it["story"],
            "gold_label": it["gold_label"],
        }
        for arm in arms:
            rec[f"{arm}_pred"] = preds_by_arm[arm][i]
            rec[f"{arm}_probs"] = {LABELS[j]: round(float(probs_by_arm[arm][i, j]), 4) for j in range(3)}
        records_out.append(rec)

    model_slug = args.model.replace("/", "__")
    suffix = "_smoke" if args.smoke_test else ""
    preds_path = RUNS_DIR / f"preds_{model_slug}{suffix}.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for r in records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    arm_metrics = {
        arm: compute_arm_metrics(items, preds_by_arm[arm], probs_by_arm[arm])
        for arm in arms
    }

    comparisons_vs_a4 = {
        f"A4_vs_{other}": paired_stats_vs_a4(
            items,
            preds_by_arm["A4"],
            preds_by_arm[other],
            n_boot=args.bootstrap_samples,
            seed=42,
        )
        for other in ["A0", "A1", "A2", "A3", "A5"]
    }

    results_obj = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "smoke_test": args.smoke_test,
        "num_items": len(items),
        "arms": arm_metrics,
        "paired_comparisons_vs_a4": comparisons_vs_a4,
    }

    json_path = RUNS_DIR / f"metrics_{model_slug}{suffix}.json"
    json_path.write_text(json.dumps(results_obj, indent=2), encoding="utf-8")

    # Write human-readable RESULTS.md
    md_lines = [
        f"# NormGist Evaluation Results (`{args.model}`)",
        f"- **Generated (UTC):** {results_obj['generated_at_utc']}",
        f"- **Items Evaluated:** {len(items)}",
        f"- **Smoke Test:** {args.smoke_test}",
        "",
        "## Arm Summary (Overall)",
        "| Arm | Macro-F1 | Accuracy | ECE (10-bin) | Western Macro-F1 | South Asia Macro-F1 | Gap (West - S.Asia) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in arms:
        m = arm_metrics[arm]
        w_f1 = m["by_region"].get("Western", {}).get("macro_f1", "-")
        sa_f1 = m["by_region"].get("South_Asia", {}).get("macro_f1", "-")
        gap = m["regional_macro_f1_gaps"].get("Western_minus_South_Asia", "-")
        md_lines.append(
            f"| **{arm}** | {m['macro_f1']:.4f} | {m['accuracy']:.4f} | {m['ece_10bin']:.4f} | {w_f1} | {sa_f1} | {gap} |"
        )

    md_lines.extend([
        "",
        "## Paired Comparisons: Arm A4 (NormGist) vs. Baselines",
        "| Comparison | Mean Macro-F1 Delta | 95% Bootstrap CI | A4 Fixed | A4 Broke | Exact McNemar p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for comp, st in comparisons_vs_a4.items():
        ci = f"[{st['bootstrap_95_ci'][0]:.4f}, {st['bootstrap_95_ci'][1]:.4f}]"
        md_lines.append(
            f"| **{comp}** | {st['a4_minus_other_macro_f1_delta']:+.4f} | {ci} | {st['mcnemar_a4_fixed_vs_other']} | {st['mcnemar_a4_broke_vs_other']} | {st['mcnemar_exact_two_sided_p']:.6f} |"
        )

    md_path = Path("RESULTS.md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n================ STEP 4 RESULTS.MD ================")
    print(md_path.read_text(encoding="utf-8"))
    print("===================================================")


if __name__ == "__main__":
    main()