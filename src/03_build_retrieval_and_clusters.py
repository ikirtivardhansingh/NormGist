"""
Step 3: Build A3 (Naive Raw RAG) and A4 (NormGist Cluster-Explanation Retrieval)
strictly from CultureBank (zero exposure to NormAd gold rules).

Runs cleanly on a free 16 GB T4 GPU (Google Colab or Kaggle) in ~6-10 minutes.
Use --smoke-test first to verify end-to-end in ~45 seconds.
"""

import argparse
import gc
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SAFE_NORMAD_PATH = Path("data/processed/normad_eval_safe.jsonl")
CB_CLEAN_PATH = Path("data/processed/culturebank_clean.jsonl")
OUT_DIR = Path("data/kb_clusters")

EMBED_MODEL_ID = "BAAI/bge-base-en-v1.5"
DISTILL_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm_key(text: str) -> str:
    s = str(text or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def embed_texts(texts: list[str], model_id: str, batch_size: int = 128) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedder {model_id} on {device} ...")
    model = SentenceTransformer(model_id, device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    del model
    clear_gpu()
    return embs.astype(np.float32)


def topk_retrieve(
    query_embs: np.ndarray,
    kb_embs: np.ndarray,
    k: int = 3,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k using PyTorch matrix multiplication (no FAISS needed)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kb_t = torch.from_numpy(kb_embs).to(device)
    all_idx = []
    all_scores = []

    with torch.no_grad():
        for start in range(0, len(query_embs), chunk_size):
            q_t = torch.from_numpy(query_embs[start : start + chunk_size]).to(device)
            sims = torch.matmul(q_t, kb_t.T)
            vals, idxs = torch.topk(sims, k=min(k, kb_t.shape[0]), dim=1)
            all_idx.append(idxs.cpu().numpy())
            all_scores.append(vals.cpu().numpy())

    del kb_t
    clear_gpu()
    return np.vstack(all_idx), np.vstack(all_scores)


def build_culturebank_clusters(
    cb_rows: list[dict],
    max_clusters: int = 450,
    min_bucket_size: int = 5,
    max_examples_per_cluster: int = 8,
) -> list[dict]:
    """
    Deterministically group CultureBank rows into tight (cultural_group, topic)
    clusters, prioritizing high community agreement and wide cultural coverage.
    """
    # Detect agreement scale (0-1 vs 0-100) safely
    agreements = [r["agreement"] for r in cb_rows if r.get("agreement") is not None]
    agr_max = max(agreements) if agreements else 1.0
    agr_thresh = 0.5 if agr_max <= 1.05 else 50.0

    filtered = [
        r for r in cb_rows
        if (r.get("agreement") is None) or (r["agreement"] >= agr_thresh)
    ]
    print(f"CultureBank consensus filter (agreement >= {agr_thresh}): {len(filtered)} / {len(cb_rows)} kept")

    # Stage 1: Exact (cultural_group, topic) buckets
    buckets = defaultdict(list)
    for r in filtered:
        g = norm_key(r["cultural_group"])
        t = norm_key(r["topic"])
        if g and t:
            buckets[(g, t)].append(r)

    valid_stage1 = [
        (k, rows) for k, rows in buckets.items() if len(rows) >= min_bucket_size
    ]
    valid_stage1.sort(key=lambda x: (-len(x[1]), x[0]))

    # Reserve up to 80% of budget for stage 1, rest for smaller cultural groups (stage 2)
    stage1_cap = int(max_clusters * 0.80)
    chosen_stage1 = valid_stage1[:stage1_cap]
    used_ids = {r["cb_id"] for _, rows in chosen_stage1 for r in rows}

    # Stage 2: Group remaining rows by cultural_group alone so smaller countries are covered
    rem_buckets = defaultdict(list)
    for r in filtered:
        if r["cb_id"] in used_ids:
            continue
        g = norm_key(r["cultural_group"])
        if g:
            rem_buckets[(g, "general_social_norms")].append(r)

    valid_stage2 = [
        (k, rows) for k, rows in rem_buckets.items() if len(rows) >= 3
    ]
    valid_stage2.sort(key=lambda x: (-len(x[1]), x[0]))
    chosen_stage2 = valid_stage2[: max(0, max_clusters - len(chosen_stage1))]

    clusters = []
    for cid, ((g_key, t_key), rows) in enumerate(chosen_stage1 + chosen_stage2):
        # Pick highest-agreement representative rows deterministically
        rows_sorted = sorted(
            rows,
            key=lambda x: (-(x["agreement"] if x["agreement"] is not None else 0.0), x["cb_id"]),
        )
        rep_rows = rows_sorted[:max_examples_per_cluster]
        clusters.append({
            "cluster_id": f"cl_{cid:04d}",
            "cultural_group": rep_rows[0]["cultural_group"] or g_key.title(),
            "topic": rep_rows[0]["topic"] if t_key != "general_social_norms" else "General Social Norms",
            "member_count": len(rows),
            "source_cb_ids": [r["cb_id"] for r in rep_rows],
            "sample_texts": [r["norm_text"][:280] for r in rep_rows],
        })

    return clusters


def distill_clusters_with_llm(clusters: list[dict], batch_size: int = 8) -> list[dict]:
    """
    Use Qwen2.5-7B-Instruct in 4-bit NF4 (fits easily on a free 16GB T4 GPU)
    to distill each CultureBank cluster into a concise 2-sentence norm explanation.
    """
    print(f"Loading distiller {DISTILL_MODEL_ID} in 4-bit NF4 ...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(DISTILL_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        DISTILL_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model.eval()

    prompts = []
    for cl in clusters:
        bullets = "\n".join(f"- {t}" for t in cl["sample_texts"])
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a neutral cross-cultural norms analyst. Distill noisy community "
                    "observations into concise, factual, non-stereotyping norm explanations."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Cultural group: {cl['cultural_group']}\n"
                    f"Topic: {cl['topic']}\n"
                    f"Community observations:\n{bullets}\n\n"
                    "Write exactly 2 concise sentences summarizing: "
                    "(1) the typical social expectation or etiquette norm in this context, and "
                    "(2) what behaviors are generally welcomed versus viewed as impolite or taboo. "
                    "Do not use bullet points or headings."
                ),
            },
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)

    summaries = []
    with torch.no_grad():
        for start in tqdm(range(0, len(prompts), batch_size), desc="Distilling NormGist clusters"):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)

            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_tokens = out[:, enc["input_ids"].shape[1] :]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
            summaries.extend(s.strip().replace("\n", " ") for s in decoded)

    for cl, summ in zip(clusters, summaries):
        cl["gist_explanation"] = summ

    del model, tokenizer
    clear_gpu()
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Fast 45s test on 12 clusters & 25 stories")
    parser.add_argument("--max-clusters", type=int, default=450)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    normad = load_jsonl(SAFE_NORMAD_PATH)
    cb = load_jsonl(CB_CLEAN_PATH)

    if args.smoke_test:
        print("=== RUNNING SMOKE TEST MODE ===")
        normad = normad[:25]
        max_clusters = 12
    else:
        max_clusters = args.max_clusters

    # 1. Embed NormAd queries (strictly Country + Story — ZERO leaked columns)
    query_texts = [
        f"Country: {r['country']}. Context: {r['subaxis']}. Scenario: {r['story']}"
        for r in normad
    ]
    cb_texts = [
        f"Cultural group: {r['cultural_group']}. Topic: {r['topic']}. Norm: {r['norm_text']}"
        for r in cb
    ]

    q_embs = embed_texts(query_texts, EMBED_MODEL_ID, batch_size=128)
    cb_embs = embed_texts(cb_texts, EMBED_MODEL_ID, batch_size=256)

    # 2. Build Arm A3 (Naive Raw RAG)
    a3_idxs, a3_scores = topk_retrieve(q_embs, cb_embs, k=args.top_k)
    a3_rows = []
    for i, r in enumerate(normad):
        hits = []
        for idx, sc in zip(a3_idxs[i], a3_scores[i]):
            item = cb[int(idx)]
            hits.append({
                "cb_id": item["cb_id"],
                "cultural_group": item["cultural_group"],
                "topic": item["topic"],
                "score": round(float(sc), 4),
                "text": item["norm_text"],
            })
        a3_rows.append({"id": r["id"], "country": r["country"], "retrieved": hits})

    # Free raw CB embeddings before loading LLM
    del cb_embs
    clear_gpu()

    # 3. Build & Distill CultureBank Clusters for Arm A4 (NormGist)
    clusters = build_culturebank_clusters(cb, max_clusters=max_clusters)
    clusters = distill_clusters_with_llm(clusters, batch_size=8)

    # 4. Embed Distilled NormGist Cluster Explanations & Retrieve Top-k
    cl_texts = [
        f"Cultural group: {c['cultural_group']}. Topic: {c['topic']}. Explanation: {c['gist_explanation']}"
        for c in clusters
    ]
    cl_embs = embed_texts(cl_texts, EMBED_MODEL_ID, batch_size=128)
    a4_idxs, a4_scores = topk_retrieve(q_embs, cl_embs, k=args.top_k)

    a4_rows = []
    for i, r in enumerate(normad):
        hits = []
        for idx, sc in zip(a4_idxs[i], a4_scores[i]):
            cl = clusters[int(idx)]
            hits.append({
                "cluster_id": cl["cluster_id"],
                "cultural_group": cl["cultural_group"],
                "topic": cl["topic"],
                "score": round(float(sc), 4),
                "text": cl["gist_explanation"],
            })
        a4_rows.append({"id": r["id"], "country": r["country"], "retrieved": hits})

    # 5. Save outputs
    suffix = "_smoke" if args.smoke_test else ""
    save_jsonl(OUT_DIR / f"cluster_explanations{suffix}.jsonl", clusters)
    save_jsonl(OUT_DIR / f"a3_raw_rag{suffix}.jsonl", a3_rows)
    save_jsonl(OUT_DIR / f"a4_normgist_rag{suffix}.jsonl", a4_rows)

    # Find an India example (or first row) to inspect retrieval quality
    sample_idx = next((i for i, r in enumerate(normad) if r["country_key"] == "india"), 0)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_test": args.smoke_test,
        "embed_model": EMBED_MODEL_ID,
        "distill_model": DISTILL_MODEL_ID,
        "normad_queries_processed": len(normad),
        "total_clusters_distilled": len(clusters),
        "total_cb_rows_covered_by_clusters": sum(c["member_count"] for c in clusters),
        "sample_cluster": {
            "cluster_id": clusters[0]["cluster_id"],
            "cultural_group": clusters[0]["cultural_group"],
            "topic": clusters[0]["topic"],
            "member_count": clusters[0]["member_count"],
            "gist_explanation": clusters[0]["gist_explanation"],
        },
        "sample_retrieval_check": {
            "id": normad[sample_idx]["id"],
            "country": normad[sample_idx]["country"],
            "story": normad[sample_idx]["story"][:220],
            "a3_top1": a3_rows[sample_idx]["retrieved"][0],
            "a4_top1": a4_rows[sample_idx]["retrieved"][0],
        },
    }
    summary_path = OUT_DIR / f"step3_summary{suffix}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ STEP 3 SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("================================================")


if __name__ == "__main__":
    main()