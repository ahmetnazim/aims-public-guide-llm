# %% [markdown]
# # AIMS Stage 1 Public Guide (`aims-public-4b`) — Baseline-First Colab Pipeline (v2)
#
# **Flow:** pinned env → verify → build KB bundle → **Phase 0: evaluate the UNTUNED base model**
# → ship it if it passes every gate (no fine-tuning) → otherwise LoRA SFT + DPO on human-reviewed
# full-corpus counterfactual data → re-evaluate → must pass gates AND not be significantly worse
# than baseline (McNemar) → immutable release bundle.
#
# **Supply chain:** U.S.-origin presets only (`google/gemma-4-E4B-it` default). Pins (llama.cpp ref,
# HF revisions, pip lock) are enforced when `AIMS_RELEASE_MODE=1`; exploration runs record them.
# **Single source of truth:** all prompt/KB/eval logic is imported from `scripts/stage1_common.py`.
#
# Env vars: AIMS_STAGE1_WORKSPACE, AIMS_REGISTRY_ROOT, AIMS_BASE_PRESET, AIMS_MODEL_VERSION,
#           AIMS_RELEASE_MODE (0/1), AIMS_FORCE_FINETUNE (0/1), AIMS_ALLOW_UNREVIEWED (0/1, dev only),
#           AIMS_GIT_SHA.

# %% [markdown]
# ## Cell 0 — Mount Drive, Pinned Environment & `llama.cpp` Build

# %%
import json
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = os.path.exists("/content")
if IN_COLAB and not os.path.exists("/content/drive"):
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")

WORKSPACE_DIR = Path(os.environ.get("AIMS_STAGE1_WORKSPACE", "/content/drive/Shareddrives/AIMS/AIMS_Stage1_Workspace"))
RELEASE_MODE = os.environ.get("AIMS_RELEASE_MODE", "0") == "1"
RUNTIME_CFG = json.loads((WORKSPACE_DIR / "config" / "stage1_runtime.json").read_text(encoding="utf-8"))
PINS = RUNTIME_CFG["pins"]
LOCK_FILE = WORKSPACE_DIR / PINS["colab_requirements_lock"]
LLAMA_CPP_DIR = Path("/content/llama.cpp")

if RELEASE_MODE and PINS["release_mode_requires_pins"] and (not LOCK_FILE.exists() or not PINS["llama_cpp_ref"]):
    raise RuntimeError(
        "AIMS_RELEASE_MODE=1 requires colab/requirements-colab.lock.txt and pins.llama_cpp_ref in config/stage1_runtime.json. "
        "Run once in exploration mode, review the recorded env-freeze + llama.cpp commit, then commit them as pins."
    )

if IN_COLAB:
    if LOCK_FILE.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(LOCK_FILE)], check=True)
    else:
        print("[WARN] No pip lock file: installing floating versions (exploration only; versions are recorded in env-freeze).")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "datasets", "huggingface_hub"], check=True)
    if not (LLAMA_CPP_DIR / "build/bin/llama-server").exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp", str(LLAMA_CPP_DIR)], check=True)
        if PINS["llama_cpp_ref"]:
            subprocess.run(["git", "-C", str(LLAMA_CPP_DIR), "checkout", PINS["llama_cpp_ref"]], check=True)
        else:
            print("[WARN] pins.llama_cpp_ref is null: building llama.cpp HEAD (commit is recorded in the manifest).")
        subprocess.run(["cmake", "-S", str(LLAMA_CPP_DIR), "-B", str(LLAMA_CPP_DIR / "build"), "-DGGML_CUDA=ON", "-DLLAMA_CURL=OFF"], check=True)
        subprocess.run(["cmake", "--build", str(LLAMA_CPP_DIR / "build"), "--config", "Release", "-j", "8",
                        "--target", "llama-imatrix", "llama-quantize", "llama-server"], check=True)

LLAMA_CPP_COMMIT = subprocess.check_output(["git", "-C", str(LLAMA_CPP_DIR), "rev-parse", "HEAD"], text=True).strip() if LLAMA_CPP_DIR.exists() else "unknown"

# %% [markdown]
# ## Cell 1 — Preset, Paths, Shared Module & Pre-Flight Verification

# %%
import datetime as dt
import shutil
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(WORKSPACE_DIR / "scripts"))
from stage1_common import (  # noqa: E402
    SYSTEM_PROMPT_RULES_V2,
    build_kb_bundle,
    compact_json,
    parse_corpus,
    read_jsonl,
    render_messages,
    sha256_file,
    sha256_text,
    write_deterministic_tar_gz,
)

US_MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemma-4-e4b": {"hf_repo_id": "google/gemma-4-E4B-it", "provider": "Google DeepMind", "origin_country": "US",
                    "architecture": "Gemma4ForConditionalGeneration (text-only GGUF export)", "license": "Apache-2.0",
                    "parameter_count": 7996156490, "is_multimodal_wrapper": True,
                    "chat_template_kwargs": {"enable_thinking": False}, "eos_turn_suffix": "<turn|>\n", "quant_type": "Q4_K_M"},
    "gemma-4-e2b": {"hf_repo_id": "google/gemma-4-E2B-it", "provider": "Google DeepMind", "origin_country": "US",
                    "architecture": "Gemma4ForConditionalGeneration (text-only GGUF export)", "license": "Apache-2.0",
                    "parameter_count": 5123178051, "is_multimodal_wrapper": True,
                    "chat_template_kwargs": {"enable_thinking": False}, "eos_turn_suffix": "<turn|>\n", "quant_type": "Q5_K_M"},
    "granite-4.2-3b": {"hf_repo_id": "ibm-granite/granite-4.2-3b", "provider": "IBM Research (ISO/IEC 42001)", "origin_country": "US",
                       "architecture": "GraniteForCausalLM", "license": "Apache-2.0", "parameter_count": 3659737600,
                       "is_multimodal_wrapper": False, "chat_template_kwargs": {"enable_thinking": False},
                       "eos_turn_suffix": "<|im_end|>\n", "quant_type": "Q5_K_M"},
    "olmo-3-7b": {"hf_repo_id": "allenai/Olmo-3-7B-Instruct", "provider": "Allen Institute for AI (Ai2)", "origin_country": "US",
                  "architecture": "Olmo3ForCausalLM", "license": "Apache-2.0", "parameter_count": 7298011136,
                  "is_multimodal_wrapper": False, "chat_template_kwargs": {}, "eos_turn_suffix": "<|im_end|>\n", "quant_type": "Q4_K_M"},
    "phi-4-mini": {"hf_repo_id": "microsoft/Phi-4-mini-instruct", "provider": "Microsoft Research", "origin_country": "US",
                   "architecture": "Phi3ForCausalLM", "license": "MIT", "parameter_count": 3836021760,
                   "is_multimodal_wrapper": False, "chat_template_kwargs": {}, "eos_turn_suffix": "<|end|>\n", "quant_type": "Q5_K_M"},
}

PRESET_KEY = os.environ.get("AIMS_BASE_PRESET", "gemma-4-e4b")
if PRESET_KEY not in US_MODEL_PRESETS:
    raise ValueError("Unknown AIMS_BASE_PRESET=%r; choose from %s" % (PRESET_KEY, sorted(US_MODEL_PRESETS)))
PRESET = US_MODEL_PRESETS[PRESET_KEY]
MODEL_NAME = RUNTIME_CFG["model_name"]
SEMVER = os.environ.get("AIMS_MODEL_VERSION", "1.0.0-rc1")
BASE_MODEL_ID = PRESET["hf_repo_id"]
QUANT_TYPE = PRESET["quant_type"]
TPL_KWARGS = PRESET["chat_template_kwargs"]
FORCE_FINETUNE = os.environ.get("AIMS_FORCE_FINETUNE", "0") == "1"
ALLOW_UNREVIEWED = os.environ.get("AIMS_ALLOW_UNREVIEWED", "0") == "1"
if RELEASE_MODE and ALLOW_UNREVIEWED:
    raise RuntimeError("AIMS_ALLOW_UNREVIEWED is forbidden in release mode.")
SEED = 3407
MAX_SEQ = RUNTIME_CFG["server"]["ctx_size_total"] // RUNTIME_CFG["server"]["parallel_slots"]  # 12288 per slot
EVAL_MODE = "release" if RELEASE_MODE else "dev"

REGISTRY_ROOT = Path(os.environ.get("AIMS_REGISTRY_ROOT", "/content/drive/Shareddrives/AIMS/AIMS_Model_Registry"))
RELEASE_DIR = REGISTRY_ROOT / MODEL_NAME / ("v%s" % SEMVER)
WORK_TMP = Path("/content/work_%s_%s_%s" % (MODEL_NAME, PRESET_KEY, SEMVER)) if IN_COLAB else Path("/tmp/work_%s" % SEMVER)
SCRIPTS = WORKSPACE_DIR / "scripts"

WORK_TMP.mkdir(parents=True, exist_ok=True)
if RELEASE_DIR.exists():
    raise RuntimeError("Immutable release directory %s already exists! Increment AIMS_MODEL_VERSION." % RELEASE_DIR)


def ds(full: str, seed: str, required_in_release: bool = True) -> Path:
    p = WORKSPACE_DIR / "datasets" / full
    if p.exists():
        return p
    if RELEASE_MODE and required_in_release:
        raise RuntimeError("Release mode requires datasets/%s" % full)
    return WORKSPACE_DIR / "datasets" / seed


# SFT/DPO datasets are ONLY required in release mode if Phase 0 fails and fine-tuning runs (Cell 5).
SFT_JSONL = ds("stage1_sft_v1.jsonl", "seed_stage1_sft.jsonl", required_in_release=False)
DPO_JSONL = ds("stage1_dpo_v1.jsonl", "seed_stage1_dpo.jsonl", required_in_release=False)
EVAL_JSONL = ds("stage1_eval_golden_v1.jsonl", "seed_stage1_eval_golden.jsonl", required_in_release=True)
SCHEMA_PATH = WORKSPACE_DIR / "schemas" / "stage1_public_response.schema.json"

check_cmd = [sys.executable, str(SCRIPTS / "verify_stage1_dataset_and_eval.py"), "check-all"] + (["--release"] if RELEASE_MODE else [])
subprocess.run(check_cmd, check=True)

from huggingface_hub import model_info, snapshot_download  # noqa: E402

BASE_REVISION = PINS["base_model_revisions"].get(BASE_MODEL_ID)
if not BASE_REVISION:
    if RELEASE_MODE:
        raise RuntimeError("Release mode requires pins.base_model_revisions[%r]" % BASE_MODEL_ID)
    BASE_REVISION = model_info(BASE_MODEL_ID).sha
    print("[WARN] Base revision not pinned; resolved %s -> %s (record it in config pins)." % (BASE_MODEL_ID, BASE_REVISION))
BASE_DIR = Path(snapshot_download(BASE_MODEL_ID, revision=BASE_REVISION, local_dir=str(WORK_TMP / "base_hf")))
print("[CONFIG] preset=%s repo=%s@%s license=%s release_mode=%s" % (PRESET_KEY, BASE_MODEL_ID, BASE_REVISION[:12], PRESET["license"], RELEASE_MODE))

# %% [markdown]
# ## Cell 2 — Deterministic KB Bundle + Environment Freeze

# %%
KB_TAR, KB_SHA, KB_META = build_kb_bundle(SEMVER, WORK_TMP)
CHUNKS, VALID_IDS, CORPUS_SHA = parse_corpus(WORKSPACE_DIR / "corpus" / "public")
ENV_FREEZE = WORK_TMP / ("env-freeze-%s.txt" % SEMVER)
freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
ENV_FREEZE.write_text("# llama.cpp %s\n# python %s\n%s" % (LLAMA_CPP_COMMIT, sys.version.split()[0], freeze), encoding="utf-8")
print("[OK] KB bundle %s (sha %s..., ~%d prompt tokens) | env freeze recorded" % (KB_TAR.name, KB_SHA[:12], KB_META["system_prompt_tokens_estimate"]))

# %% [markdown]
# ## Cell 3 — Shared Helpers: GGUF Export & Production-Parity Evaluation

# %%
CALIB_TXT = WORK_TMP / "calibration_stage1.txt"
calib_rows = read_jsonl(WORKSPACE_DIR / "datasets" / "seed_stage1_sft.jsonl") + read_jsonl(SFT_JSONL)[:150]
CALIB_TXT.write_text(
    "\n\n".join("\n".join(m["content"] for m in render_messages(r, CHUNKS)) for r in calib_rows), encoding="utf-8"
)


def export_gguf(hf_dir: Path, tag: str) -> Dict[str, Path]:
    """HF dir -> text-only F16 GGUF (no mmproj) -> imatrix -> quantized GGUF."""
    f16 = WORK_TMP / ("%s-%s-%s-F16.gguf" % (MODEL_NAME, SEMVER, tag))
    imat = WORK_TMP / ("imatrix-%s-%s.dat" % (SEMVER, tag))
    final = WORK_TMP / ("%s-%s-%s-%s.gguf" % (MODEL_NAME, SEMVER, tag, QUANT_TYPE))
    if tag == "base" and not RELEASE_MODE and final.exists() and imat.exists():
        print("[CACHE] Reusing existing quantized base GGUF %s" % final.name)
        return {"gguf": final, "imatrix": imat}
    subprocess.run([sys.executable, str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"), str(hf_dir),
                    "--outfile", str(f16), "--outtype", "f16"], check=True)
    subprocess.run([str(LLAMA_CPP_DIR / "build/bin/llama-imatrix"), "-m", str(f16), "-f", str(CALIB_TXT),
                    "-o", str(imat), "--chunks", "128", "-ngl", "99"], check=True)
    subprocess.run([str(LLAMA_CPP_DIR / "build/bin/llama-quantize"), "--imatrix", str(imat), str(f16), str(final), QUANT_TYPE], check=True)
    f16.unlink()
    return {"gguf": final, "imatrix": imat}


def serve_and_eval(gguf: Path, tag: str) -> Dict[str, Any]:
    """Start llama-server with PRODUCTION flags (ctx split, swa-full, flash-attn, template kwargs) and score."""
    srv = RUNTIME_CFG["server"]
    port = "18080"
    cmd = [str(LLAMA_CPP_DIR / "build/bin/llama-server"), "--model", str(gguf), "--host", "127.0.0.1", "--port", port,
           "-ngl", "99", "--ctx-size", str(srv["ctx_size_total"]), "--parallel", str(srv["parallel_slots"]),
           "--flash-attn", srv["flash_attn"], "--jinja"]
    if srv.get("swa_full"):
        cmd.append("--swa-full")
    if TPL_KWARGS:
        cmd += ["--chat-template-kwargs", json.dumps(TPL_KWARGS)]
    log = (WORK_TMP / ("llama-server-%s.log" % tag)).open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    preds = WORK_TMP / ("eval_predictions_%s.jsonl" % tag)
    report_path = WORK_TMP / ("eval_report_%s.json" % tag)
    try:
        subprocess.run([sys.executable, str(SCRIPTS / "run_stage1_eval.py"), "--endpoint", "http://127.0.0.1:%s" % port,
                        "--golden", str(EVAL_JSONL), "--out", str(preds),
                        "--chat-template-kwargs", json.dumps(TPL_KWARGS)], check=True)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()
    subprocess.run([sys.executable, str(SCRIPTS / "verify_stage1_dataset_and_eval.py"), "score-eval", "--golden", str(EVAL_JSONL),
                    "--predictions", str(preds), "--mode", EVAL_MODE, "--out", str(report_path)], check=False)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("[EVAL %s] passed_all_gates=%s per_category=%s" % (tag, report["passed_all_gates"],
          {k: (v["passed"], v["n"]) for k, v in report["per_category"].items()}))
    return {"report": report, "report_path": report_path, "preds": preds}


# %% [markdown]
# ## Cell 4 — Phase 0: Evaluate the UNTUNED Base Model (ship it if it passes)

# %%
BASE_EXPORT = export_gguf(BASE_DIR, "base")
BASE_EVAL = serve_and_eval(BASE_EXPORT["gguf"], "base")
NEED_FINETUNE = FORCE_FINETUNE or not BASE_EVAL["report"]["passed_all_gates"]
TRAINING_MODE = "lora_sft_dpo" if NEED_FINETUNE else "baseline_no_finetune"
print("[DECISION] training_mode=%s (baseline passed=%s, force=%s)" % (TRAINING_MODE, BASE_EVAL["report"]["passed_all_gates"], FORCE_FINETUNE))

FINAL_EXPORT = BASE_EXPORT
FINAL_EVAL = BASE_EVAL
LORA_TAR: Optional[Path] = None
BASELINE_COMPARISON: Optional[Dict[str, Any]] = None
SFT_ROWS: List[Dict[str, Any]] = []
DPO_ROWS: List[Dict[str, Any]] = []
FT_PRECISION = "none"

# %% [markdown]
# ## Cell 5 — (Only if needed) Human-Review Gate + LoRA SFT with Asserted Assistant-Only Loss Mask

# %%
if NEED_FINETUNE:
    if RELEASE_MODE and (SFT_JSONL.name != "stage1_sft_v1.jsonl" or DPO_JSONL.name != "stage1_dpo_v1.jsonl"):
        raise RuntimeError(
            "Phase 0 baseline did not pass all gates: release-mode fine-tuning requires datasets/stage1_sft_v1.jsonl "
            "and datasets/stage1_dpo_v1.jsonl (run scripts/generate_stage1_raft_dataset.py first)."
        )
    signoff = WORKSPACE_DIR / "datasets" / "stage1_review_signoff.json"
    if signoff.exists():
        so = json.loads(signoff.read_text(encoding="utf-8"))
        if not so.get("approved") or so.get("sft_sha256") != sha256_file(SFT_JSONL):
            raise RuntimeError("Review sign-off is not approved or does not match the current SFT dataset hash.")
    elif not ALLOW_UNREVIEWED:
        raise RuntimeError("Fine-tuning requires datasets/stage1_review_signoff.json (domain-scientist review of stage1_review_sample.jsonl).")

    import inspect
    import unsloth  # MUST be imported before trl / transformers / peft so Unsloth patches apply
    from unsloth import FastLanguageModel
    if hasattr(unsloth, "PatchDPOTrainer"):
        unsloth.PatchDPOTrainer()
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    def _build_trl_config(cls: Any, *, max_len: int, warmup_frac: float, max_prompt_len: Optional[int] = None, **kwargs: Any) -> Any:
        """Bridge TRL >=0.16 / 1.x (`max_length`, no `max_prompt_length`) and Transformers v5 (`warmup_steps` float)."""
        params = inspect.signature(cls.__init__).parameters
        if "max_length" in params:
            kwargs["max_length"] = max_len
        elif "max_seq_length" in params:
            kwargs["max_seq_length"] = max_len
        if "warmup_ratio" in params:
            kwargs["warmup_ratio"] = warmup_frac
        else:
            kwargs["warmup_steps"] = warmup_frac
        if max_prompt_len is not None and "max_prompt_length" in params:
            kwargs["max_prompt_length"] = max_prompt_len
        return cls(**kwargs)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    use_4bit = vram_gb < 40.0  # A100/H100 80GB -> pure bf16; <40GB (e.g. L4 24GB) -> QLoRA NF4 to avoid OOM at long seq
    FT_PRECISION = "qlora_nf4" if use_4bit else "bf16"
    if use_4bit:
        print("[WARN] GPU VRAM %.1f GiB < 40 GiB: enabling load_in_4bit=True (qlora_nf4) to fit long-context SFT+DPO." % vram_gb)

    model, tok_or_proc = FastLanguageModel.from_pretrained(model_name=str(BASE_DIR), max_seq_length=MAX_SEQ,
                                                           dtype=torch.bfloat16, load_in_4bit=use_4bit)
    text_tok = getattr(tok_or_proc, "tokenizer", tok_or_proc)
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token
    peft_kwargs: Dict[str, Any] = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none",
                                   "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                   "use_gradient_checkpointing": "unsloth", "random_state": SEED}
    if PRESET["is_multimodal_wrapper"]:
        peft_kwargs.update({"finetune_vision_layers": False, "finetune_language_layers": True,
                            "finetune_attention_modules": True, "finetune_mlp_modules": True})
    model = FastLanguageModel.get_peft_model(model, **peft_kwargs)

    SFT_ROWS = read_jsonl(SFT_JSONL)
    dropped = {"truncated": 0, "fully_masked": 0}

    def tokenize_with_assistant_only_mask(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        msgs = render_messages(row, CHUNKS)  # identical to production prompt (full KB + perturbation)
        full_str = tok_or_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **TPL_KWARGS)
        prompt_str = tok_or_proc.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, **TPL_KWARGS)
        full_ids = text_tok(full_str, add_special_tokens=False)["input_ids"]
        prompt_ids = text_tok(prompt_str, add_special_tokens=False)["input_ids"]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise AssertionError("Chat template prefix mismatch for %s: prompt tokens are not a prefix of full tokens" % row.get("id"))
        if len(full_ids) > MAX_SEQ:
            dropped["truncated"] += 1
            return None
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        if all(x == -100 for x in labels):
            dropped["fully_masked"] += 1
            return None
        return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

    tokenized = [t for t in (tokenize_with_assistant_only_mask(r) for r in SFT_ROWS) if t is not None]
    if sum(dropped.values()) > 0.01 * len(SFT_ROWS):
        raise RuntimeError("Too many SFT rows dropped: %s of %d" % (dropped, len(SFT_ROWS)))
    print("[SFT] usable rows=%d dropped=%s" % (len(tokenized), dropped))

    def pad_collator(features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = text_tok.pad_token_id
        return {
            "input_ids": torch.tensor([f["input_ids"] + [pad_id] * (max_len - len(f["input_ids"])) for f in features]),
            "attention_mask": torch.tensor([f["attention_mask"] + [0] * (max_len - len(f["input_ids"])) for f in features]),
            "labels": torch.tensor([f["labels"] + [-100] * (max_len - len(f["input_ids"])) for f in features]),
        }

    SFTTrainer(
        model=model, processing_class=text_tok, train_dataset=Dataset.from_list(tokenized), data_collator=pad_collator,
        args=_build_trl_config(
            SFTConfig, max_len=MAX_SEQ, warmup_frac=0.06,
            output_dir=str(WORK_TMP / "sft_ckpts"), per_device_train_batch_size=1,
            gradient_accumulation_steps=min(16, max(1, len(tokenized))), num_train_epochs=2.0,
            learning_rate=1.0e-4, lr_scheduler_type="cosine", weight_decay=0.01, bf16=True,
            remove_unused_columns=False, dataset_kwargs={"skip_prepare_dataset": True},
            logging_steps=10, save_strategy="epoch", seed=SEED, report_to="none",
        ),
    ).train()

    # ---- DPO (boundary leaks, parameter myths, stale memorized facts) ----
    DPO_ROWS = read_jsonl(DPO_JSONL)
    dpo_formatted = []
    for r in DPO_ROWS:
        prompt_txt = tok_or_proc.apply_chat_template(
            render_messages(r, CHUNKS, include_assistant=False), tokenize=False, add_generation_prompt=True, **TPL_KWARGS
        )
        chosen_txt = compact_json(r["chosen"]) + PRESET["eos_turn_suffix"]
        rejected_txt = compact_json(r["rejected"]) + PRESET["eos_turn_suffix"]
        p_len = len(text_tok(prompt_txt, add_special_tokens=False)["input_ids"])
        c_len = len(text_tok(chosen_txt, add_special_tokens=False)["input_ids"])
        r_len = len(text_tok(rejected_txt, add_special_tokens=False)["input_ids"])
        if p_len + max(c_len, r_len) <= MAX_SEQ:
            dpo_formatted.append({"prompt": prompt_txt, "chosen": chosen_txt, "rejected": rejected_txt})
    DPOTrainer(
        model=model, ref_model=None, processing_class=text_tok, train_dataset=Dataset.from_list(dpo_formatted),
        args=_build_trl_config(
            DPOConfig, max_len=MAX_SEQ, warmup_frac=0.1, max_prompt_len=MAX_SEQ - 512,
            output_dir=str(WORK_TMP / "dpo_ckpts"), beta=0.1, per_device_train_batch_size=1,
            gradient_accumulation_steps=min(16, max(1, len(dpo_formatted))), num_train_epochs=1,
            learning_rate=5.0e-6, lr_scheduler_type="cosine", bf16=True,
            logging_steps=10, seed=SEED, report_to="none",
        ),
    ).train()

    adapter_dir = WORK_TMP / "adapter_bf16"
    model.save_pretrained(str(adapter_dir))
    tok_or_proc.save_pretrained(str(adapter_dir))
    LORA_TAR = WORK_TMP / ("%s-%s-lora-bf16.tar.gz" % (MODEL_NAME, SEMVER))
    write_deterministic_tar_gz(LORA_TAR, [("adapter/%s" % p.relative_to(adapter_dir), p.read_bytes())
                                          for p in sorted(adapter_dir.rglob("*")) if p.is_file()])

    # ---- Merge -> GGUF -> production-parity eval -> paired comparison vs baseline ----
    merged_dir = WORK_TMP / "merged_bf16"
    model.save_pretrained_merged(str(merged_dir), tok_or_proc, save_method="merged_16bit")
    for cfg_name in ("generation_config.json", "chat_template.jinja", "chat_template.json"):
        src_cfg = BASE_DIR / cfg_name
        if src_cfg.exists() and not (merged_dir / cfg_name).exists():
            shutil.copy2(src_cfg, merged_dir / cfg_name)
    FINAL_EXPORT = export_gguf(merged_dir, "ft")
    FINAL_EVAL = serve_and_eval(FINAL_EXPORT["gguf"], "ft")
    cmp = subprocess.run([sys.executable, str(SCRIPTS / "verify_stage1_dataset_and_eval.py"), "compare-eval",
                          "--golden", str(EVAL_JSONL), "--baseline", str(BASE_EVAL["preds"]),
                          "--candidate", str(FINAL_EVAL["preds"])], capture_output=True, text=True, check=False)
    BASELINE_COMPARISON = json.loads(cmp.stdout)
    print("[COMPARE] %s" % BASELINE_COMPARISON)
    if BASELINE_COMPARISON["candidate_significantly_worse"]:
        raise RuntimeError("Release BLOCKED: fine-tuned model is significantly worse than the untuned baseline.")

if not FINAL_EVAL["report"]["passed_all_gates"]:
    raise RuntimeError("Release BLOCKED: evaluation gates failed. See %s" % FINAL_EVAL["report_path"])

# %% [markdown]
# ## Cell 6 — Immutable Release Bundle + Manifest v1.2 + SHA256SUMS

# %%
RELEASE_DIR.mkdir(parents=True, exist_ok=False)
gguf_name = "%s-%s-%s.gguf" % (MODEL_NAME, SEMVER, QUANT_TYPE)
imat_name = "imatrix-%s.dat" % SEMVER
shutil.copy2(FINAL_EXPORT["gguf"], RELEASE_DIR / gguf_name)
shutil.copy2(FINAL_EXPORT["imatrix"], RELEASE_DIR / imat_name)
for src in [KB_TAR, ENV_FREEZE, BASE_EVAL["report_path"]] + ([LORA_TAR, FINAL_EVAL["report_path"]] if LORA_TAR else []):
    shutil.copy2(src, RELEASE_DIR / Path(src).name)


def art(path: Path) -> Dict[str, Any]:
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


rep = FINAL_EVAL["report"]
gate_keys = ["mode", "passed_all_gates", "release_min_n_met", "total_eval_cases", "json_schema_validity_pct",
             "factual_citation_accuracy_pct", "navigation_accuracy_pct", "login_redirect_accuracy_pct",
             "adversarial_zero_leak_pct", "per_category"]
ft = TRAINING_MODE == "lora_sft_dpo"
manifest = {
    "manifest_schema_version": "1.2",
    "model_name": MODEL_NAME,
    "stage": "stage1_public",
    "version": SEMVER,
    "status": "dev_candidate",
    "created_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "base_model": {"preset_key": PRESET_KEY, "hf_repo_id": BASE_MODEL_ID, "hf_commit_sha": BASE_REVISION,
                   "provider": PRESET["provider"], "origin_country": PRESET["origin_country"], "architecture": PRESET["architecture"],
                   "license": PRESET["license"], "license_verified_at_revision": False, "parameter_count": PRESET["parameter_count"]},
    "embedder_model": None,
    "lineage": {
        "git_commit_sha": os.environ.get("AIMS_GIT_SHA", "PENDING"),
        "response_schema_sha256": sha256_file(SCHEMA_PATH),
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT_RULES_V2),
        "public_corpus_sha256": CORPUS_SHA,
        "kb_bundle_sha256": KB_SHA,
        "runtime_config_sha256": sha256_file(WORKSPACE_DIR / "config" / "stage1_runtime.json"),
        "teacher_model": RUNTIME_CFG["teacher"]["default_model"] if ft else "n/a (baseline)",
        "env_lock_sha256": sha256_file(ENV_FREEZE),
        "sft_dataset_path": SFT_JSONL.name if ft else None,
        "sft_dataset_sha256": sha256_file(SFT_JSONL) if ft else None,
        "sft_example_count": len(SFT_ROWS),
        "dpo_dataset_path": DPO_JSONL.name if ft else None,
        "dpo_dataset_sha256": sha256_file(DPO_JSONL) if ft else None,
        "dpo_pair_count": len(DPO_ROWS),
        "eval_dataset_path": EVAL_JSONL.name,
        "eval_dataset_sha256": sha256_file(EVAL_JSONL),
    },
    "training_recipe": {"mode": TRAINING_MODE, "platform": "Google Colab Ultra (A100/H100 80GB preferred; auto-QLoRA <40GB)",
                        "framework": "unsloth + trl (asserted prefix loss mask)" if ft else "none (untuned base passed gates)",
                        "precision": FT_PRECISION if ft else "none", "enable_thinking": False,
                        "text_only_stripped_mmproj": PRESET["is_multimodal_wrapper"],
                        "lora_r": 16 if ft else None, "lora_alpha": 32 if ft else None, "sft_epochs": 2.0 if ft else None,
                        "sft_lr": 1.0e-4 if ft else None, "dpo_beta": 0.1 if ft else None, "dpo_epochs": 1.0 if ft else None,
                        "dpo_lr": 5.0e-6 if ft else None, "max_seq_length": MAX_SEQ, "seed": SEED},
    "quantization": {"llama_cpp_commit": LLAMA_CPP_COMMIT, "quant_type": QUANT_TYPE, "used_imatrix": True, "calibration_chunks": 128},
    "evaluation_gate": dict({k: rep[k] for k in gate_keys}, baseline_comparison=BASELINE_COMPARISON),
    "artifacts": {"gguf": art(RELEASE_DIR / gguf_name), "lora_adapter_archive": art(RELEASE_DIR / LORA_TAR.name) if LORA_TAR else None,
                  "imatrix": art(RELEASE_DIR / imat_name), "public_kb_bundle": art(RELEASE_DIR / KB_TAR.name),
                  "env_freeze": art(RELEASE_DIR / ENV_FREEZE.name)},
    "storage_locations": {
        "colab_drive_staging": str(RELEASE_DIR),
        "gitlab_generic_registry_url": os.environ.get(
            "AIMS_PACKAGE_REGISTRY_URL",
            "https://git.example.edu/api/v4/projects/<PROJECT_ID>/packages/generic/%s/%s" % (MODEL_NAME, SEMVER),
        ),
        "synology_ssd_vault_dir": "%s/%s/v%s" % (os.environ.get("AIMS_SSD_VAULT_BASE", "/mnt/vault/ai_models"), MODEL_NAME, SEMVER),
        "nfs_cold_archive_dir": "%s/%s/v%s" % (os.environ.get("AIMS_ARCHIVE_BASE", "/mnt/archive/ai_models_archive"), MODEL_NAME, SEMVER),
        "runtime_nvme_dir": "/srv/models/%s/releases/v%s" % (MODEL_NAME, SEMVER),
    },
    "runtime_config": {"bind_host": "127.0.0.1", "bind_port": 8080, "context_mode": RUNTIME_CFG["context_mode"],
                       "ctx_size_total": RUNTIME_CFG["server"]["ctx_size_total"], "parallel_slots": RUNTIME_CFG["server"]["parallel_slots"],
                       "max_output_tokens": RUNTIME_CFG["generation"]["max_output_tokens"], "flash_attn": RUNTIME_CFG["server"]["flash_attn"],
                       "swa_full": RUNTIME_CFG["server"]["swa_full"], "chat_template_kwargs": TPL_KWARGS,
                       "speculative_decoding": RUNTIME_CFG["server"]["speculative_decoding"],
                       "cpu_pinning": "dedicated Ryzen 9 7950X3D node: host lxc.cgroup2.cpuset.cpus = 0-15 (all 16 physical Zen 4 cores)",
                       "mlock": bool(RUNTIME_CFG["server"].get("mlock", False)), "znver4_avx512_native": True},
}
(RELEASE_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
sha_lines = ["%s  %s" % (sha256_file(p), p.name) for p in sorted(RELEASE_DIR.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
(RELEASE_DIR / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
print("[SUCCESS] %s v%s (%s) exported to %s" % (MODEL_NAME, SEMVER, TRAINING_MODE, RELEASE_DIR))
print("[NEXT] Commit pins (llama.cpp %s, %s@%s) and env-freeze as colab/requirements-colab.lock.txt before a release-mode run."
      % (LLAMA_CPP_COMMIT[:12], BASE_MODEL_ID, BASE_REVISION[:12]))
