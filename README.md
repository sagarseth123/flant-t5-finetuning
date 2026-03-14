# FLAN-T5 — Full Fine-tuning Guide and Reference

This document provides an in-depth, educational guide to fine-tuning FLAN-T5 (a T5 model instruction-tuned variant) for the task of converting Natural Language Queries (NLQs) into Elasticsearch DSL JSON queries. It covers dataset structure, detailed preprocessing, tokenizer specifics, T5 / FLAN-T5 model architecture, fine-tuning workflows, training methods and hyperparameters, evaluation strategies, and practical tips for successful full fine-tuning.

This README is intended for learners who want to deeply understand the components and the engineering choices involved when fine-tuning encoder-decoder Transformer models like FLAN-T5.

--

Table of contents

- Project overview
- Repository layout
- Prerequisites
- Dataset format and examples
- Data preprocessing (detailed)
- Tokenizer (T5 / SentencePiece specifics)
- Model architecture (T5 and FLAN-T5 concepts)
- Fine-tuning architecture and pipeline
- Training methods and hyperparameters
- Inference, generation, and postprocessing
- Evaluation methodology
- Tips, common pitfalls, and best practices
- Advanced topics: parameter-efficient fine-tuning (LoRA, adapters)
- Reproducibility, monitoring, and checkpointing
- Appendix: dataset & prompt examples


Project overview
----------------
The goal is to fine-tune a FLAN-T5 family model so it can translate natural language queries into valid Elasticsearch DSL JSON queries. FLAN-T5 is T5 (Text-to-Text Transfer Transformer) further instruction-tuned — it tends to follow explicit instruction prompts better than vanilla T5.

The core components you will work with:
- A dataset of (NLQ, target_query, mapping_context, domain) examples.
- A tokenizer and model from Hugging Face (T5/FLAN-T5 family).
- A preprocessing pipeline to normalize and prepare data.
- Training code implementing loss, optimization, scheduler, and evaluation.
- Inference code to convert model outputs to validated JSON queries.


Repository layout
-----------------
A minimal view of important files/folders used in this project:

- `dataset/` — contains JSON files like `train_pairs.json`, `test_pairs.json` (each entry holds NLQ, query, mapping and domain metadata).
- `app.ipynb` — exploratory notebook.
- `README.md` — this document.
- Training and utility scripts: (e.g., `train.py`, `data_tool.py`) — implement the flow described below.


Prerequisites
-------------
- Python 3.8+ (3.10/3.11 recommended)
- PyTorch compatible with your CUDA version (or CPU-only)
- Transformers library (Hugging Face)
- Datasets (Hugging Face) and tokenizer/sentencepiece
- Optional: accelerate / bitsandbytes / deepspeed for large model training

Install essentials (example):
- transformers, datasets, evaluate, sentencepiece, torch, tqdm, numpy, pandas


Dataset format and examples
---------------------------
Expected dataset is a JSON array where each element is a dictionary with at least these fields:

- `domain`: a string indicating the domain or index (e.g., "products", "users").
- `NLQ` (or `nlq`): the natural language query string.
- `query`: the target Elasticsearch DSL JSON object (as a JSON object in the source file).
- `mapping` (optional): index mapping / schema context used to constrain generation.

A minimal example entry:

{
  "domain": "products",
  "NLQ": "Find active products under $100",
  "query": {"query": {"bool": {"filter": [{"term": {"status": "active"}}, {"range": {"price": {"lt": 100}}}]}}},
  "mapping": {"properties": {"price": {"type": "float"}, "status": {"type": "keyword"}}}
}

Notes on fields:
- `query` should be a valid JSON object in the dataset so we can serialize it into a canonical string for training.
- `mapping` is optional but extremely useful for context-aware prompting.


Data preprocessing (detailed)
-----------------------------
Preprocessing is critical to ensure the model learns a stable mapping from NLQ -> DSL JSON. Steps below are specific and include reasoning behind the choices.

1. Load raw JSON
   - Use Python's `json` module to read the dataset.
   - Validate each item has required fields and log or discard malformed entries.

2. Canonicalize the target JSON
   - Serialize the `query` field to a compact, stable string representation using `json.dumps(obj, separators=(",", ":"), sort_keys=True)` when appropriate.
   - Canonicalization reduces variance (whitespace, ordering) and helps the model learn a consistent output format.

3. Construct mapping context
   - If `mapping` exists, serialize compactly and optionally truncate long mappings.
   - You can include only relevant fields (e.g., types and keywords), removing indices or other heavy metadata.

4. Normalize NLQ text
   - Lowercasing is optional; many instruction-tuned models are case-sensitive for named entities — experiment before forcing lowercasing.
   - Remove extra whitespace, normalize punctuation, expand common contractions if helpful.
   - Replace special characters that could break tokenization heavily (e.g., control characters).
   - If NLQs contain entities (dates, currencies) consider normalizing those to placeholders (e.g., <DATE>, <PRICE>) and map back at inference time.

5. Shorten or chunk long contexts
   - T5 has a practical input length limit (commonly 512 tokens for base/large models). If your combined prompt (mapping + NLQ) exceeds the model context, either truncate mapping or use a sliding window approach for mapping fields.

6. Create training pairs / labels
   - Inputs: formatted prompt string containing instruction + (optional) mapping + NLQ.
   - Targets: canonicalized JSON string.

7. Tokenization and Dataset object
   - Use the tokenizer's `batch_encode_plus` / `__call__` for inputs and targets.
   - Set `padding='longest'` or use dynamic padding in the DataLoader collate function.
   - Set `truncation=True` and `max_length` for inputs and outputs. For outputs, prefer a generous `max_length` but avoid excessive lengths that waste compute.

8. Create DataLoader
   - Use Hugging Face `datasets.Dataset` or custom PyTorch Dataset.
   - For large models, enable caching tokenized data to avoid re-tokenization.

Preprocessing example (pseudo):

- Read file
- For each item:
  - prompt = create_prompt(nlq, domain, mapping)
  - target = json.dumps(item['query'], separators=(",", ":"))
  - Append to a list
- Convert list -> datasets.Dataset
- dataset = dataset.map(tokenize_fn, batched=True)


Tokenizer (T5 / SentencePiece specifics)
----------------------------------------
T5 and FLAN-T5 use SentencePiece tokenizers (a subword tokenizer) and are provided as `T5Tokenizer` in the Transformers library. Key points:

- Tokenizer model: SentencePiece model (.model) learned during pretraining. It splits text into subword pieces which balance vocabulary size and OOV handling.
- Special tokens: T5 uses `<pad>`, `<eos>` (often `</s>`), and `<unk>`. When fine-tuning, prefer using the same tokenizer as the pretrained model without modification.
- Shared embeddings: T5 shares input and output embeddings.
- Maximum sequence length: depends on model variant and memory. Common default is 512 tokens; large models can sometimes handle more with model parallelism.
- Tokenizer quirks:
  - Token counts differ from character counts because of subword segmentation.
  - JSON and punctuation are tokenized; compact JSON without spaces will tokenize more tightly than pretty-printed JSON.

Tips:
- Avoid changing tokenizer vocabs unless you add domain-specific tokens (like <DATE>). If you do, remember to resize model embeddings: model.resize_token_embeddings(len(tokenizer)).
- Use tokenizer settings: `padding='longest'` for batching, `truncation=True`, and specify `max_length`.


Model architecture — T5 and FLAN-T5 concepts
-------------------------------------------
T5 is a sequence-to-sequence Transformer with an encoder and a decoder. FLAN-T5 is T5 that has been instruction-finetuned (fine-tuned on many instruction-following datasets) and often exhibits stronger prompting abilities.

Key components and concepts:
- Encoder: Processes the input text to produce contextual token representations.
- Decoder: Autoregressively produces target tokens, attending to encoder outputs.
- Attention: Multi-head self-attention in encoder & decoder; cross-attention in decoder.
- Feed-forward (FFN): Position-wise MLP after attention layers.
- LayerNorm: Applied in T5 (T5 uses pre-layernorm variant) — stable training.
- Relative position bias: T5 uses relative position biases in attention which differs from absolute positional embeddings.

Model sizes (examples):
- `flan-t5-small` (~60M parameters)
- `flan-t5-base` (~220M)
- `flan-t5-large` (~770M)
- `flan-t5-xl` (~3B)
- `flan-t5-xxl` (~11B)

Larger models generally yield better generation quality but require more GPU memory and engineering effort (model parallelism, mixed precision, gradient checkpointing).

Why sequence-to-sequence for NLQ->DSL?
- The target is structured text (JSON) where autoregressive generation helps capture token dependencies.
- Decoder cross-attention to the mapping context helps the model ground outputs in the index schema.


Fine-tuning architecture and pipeline
------------------------------------
This section describes the software architecture for fine-tuning and the responsibilities of each component.

Core components:
1. Dataset loader / preprocessor
   - Reads JSON files, creates prompt/target pairs, tokenizes, and produces PyTorch tensors.
2. Collator
   - Pads batches to max length and returns input IDs, attention masks, and label IDs where padding tokens are ignored in loss.
3. Model loader
   - Loads FLAN-T5 via `T5ForConditionalGeneration.from_pretrained` or `AutoModelForSeq2SeqLM`.
   - Optionally applies `torch_dtype=torch.float16` and `device_map='auto'` for efficient multi-GPU.
4. Optimizer & scheduler
   - AdamW optimizer with weight decay.
   - Scheduler often uses a linear warmup + linear decay (or cosine).
5. Training loop
   - Forward pass -> compute cross-entropy loss (labels shifted inside model) -> backward -> gradient clipping -> optimizer.step -> scheduler.step.
6. Mixed precision and acceleration
   - Use `torch.cuda.amp` for mixed precision or Hugging Face `accelerate` for distributed setups.
7. Checkpointing and logging
   - Save model checkpoints, tokenizer, config, and optimizer state. Log metrics with tensorboard or wandb.

Data flow (high level):
- raw JSON -> preprocess -> prompt/target pairs -> tokenization -> dataset -> dataloader -> model -> loss -> optimizer

Label handling:
- When providing labels to T5 models in Transformers, set `labels` to the tokenized target ids; the model will internally shift labels for decoder inputs.
- Make sure padding tokens in labels are set to `-100` to avoid contribution to loss.


Training methods and hyperparameters
------------------------------------
Common hyperparameters and recommended ranges for fine-tuning FLAN-T5:

- Learning rate:
  - small/base: 1e-4 -- 5e-4
  - large/xl: 5e-5 -- 2e-4
  - Use lower LR for larger models. Consider discriminative learning rates when freezing or partially training.

- Batch size:
  - GPU memory limited. Use gradient accumulation to achieve effective batch sizes.
  - Try effective batch sizes of 64/128 for base models, lower for larger models.

- Optimizer: AdamW with betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01

- Scheduler:
  - Warmup steps: 1000-5000 (or a fraction like 0.01 of total steps)
  - Linear decay is simple and effective.

- Gradient clipping: 1.0

- Mixed precision: Enable fp16 using `torch.cuda.amp` (or `accelerate`) for memory & speed improvements.

- Epochs:
  - Often 2-5 epochs suffice for instruction-tuned models with moderate datasets — monitor validation.

- Loss:
  - Cross-entropy over decoder tokens.
  - Optionally use label-smoothing (small values like 0.1) or sequence-level fine-tuning (RL) if appropriate.

- Early stopping & checkpointing:
  - Save the best checkpoint by validation loss or a task-specific metric (e.g., exact JSON match rate).

Example training loop details (conceptual):
- For each batch:
  - inputs = batch["input_ids"], attention_mask
  - labels = batch["labels"] (pad tokens replaced with -100)
  - outputs = model(input_ids=inputs, attention_mask=..., labels=labels)
  - loss = outputs.loss
  - loss.backward()
  - optimizer.step(); scheduler.step(); optimizer.zero_grad()


Inference, generation, and postprocessing
----------------------------------------
After fine-tuning, you will generate DSL JSON using the model's `.generate()` method. Key generation parameters and postprocessing steps:

Generation parameters:
- `num_beams`: 1 (sampling) or 2-6 (beam search). Beams improve exact match consistency but may be over-conservative.
- `temperature`: 0.0-1.0. Lower values (close to 0) make output deterministic when combined with beam search.
- `do_sample`: Set to `False` for deterministic beam search, `True` for diverse sampling.
- `max_length`: safe upper bound for output length.
- `early_stopping`: True to stop beams early when EOS token is produced.

Postprocessing steps:
1. Strip extraneous text
   - Instruction-tuned models sometimes prepend or append commentary. Extract the JSON string from the output using heuristics (first '{' to matching '}' or regex capturing).
2. Validate JSON
   - Try `json.loads(candidate)` and handle `JSONDecodeError`.
   - If invalid, attempt simple fixes: add missing brackets, balance quotes, remove trailing commas. For production, prefer a stricter validation or a fallback heuristic that triggers a second-generation with stricter decoding.
3. Canonicalize JSON before comparison
   - Use `json.dumps(obj, separators=(",", ":"), sort_keys=True)` for stable comparison.

Robustness tips:
- If the model often outputs invalid JSON, consider constrained decoding (e.g., vocabulary subset, or use a specialized constrained generation library) or change the output format to a simpler linearized format that's easier to parse reliably.


Evaluation methodology
----------------------
For a task that produces structured queries, typical language metrics (BLEU) are not ideal. Recommended evaluation approach:

1. Exact match on canonicalized JSON
   - Parse model output into JSON; compare parsed object with ground-truth JSON by structural equality.
   - This gives a strict measure of functional correctness.

2. Execution-level testing (if possible)
   - Execute the generated DSL against a test Elasticsearch index and compare retrieved document sets with a reference query.
   - This evaluates semantic equivalence that may not be captured by exact JSON match (e.g., different but equivalent boolean expressions).

3. Partial matching and field-level checks
   - Score whether required filters/clauses appear (e.g., presence of `term` filter for `status: active`).

4. Robustness metrics
   - Fraction of syntactically valid JSON outputs.
   - Average edit distance to the canonical target (as a softer metric).

Logging and visualization:
- Track validation exact match, syntax-valid rate, and loss curves. Use confusion-style diagnostics for common errors (missing fields, wrong operators, wrong field names).


Tips, common pitfalls, and best practices
---------------------------------------
- Prompt design matters: include schema/mapping when possible to ground generation.
- Use canonicalized JSON targets to reduce output variance.
- Mixed precision speeds up training and reduces memory usage, but watch out for numerical instabilities.
- If your outputs are often invalid JSON, either constrain decoding or change representation (e.g., linearized token-level templates that are easier to parse).
- Monitor overfitting: structure outputs are easy for models to memorize; ensure a held-out validation set.
- If compute is limited, start from smaller FLAN-T5 variants and scale up as needed.


Advanced topics: parameter-efficient fine-tuning
----------------------------------------------
Full fine-tuning updates all model parameters. Parameter-efficient fine-tuning (PEFT) methods update a small fraction and are valuable for large models.

Popular PEFT options:
- LoRA (Low-Rank Adaptation): Injects trainable low-rank matrices into attention projections.
- Adapters: Small bottleneck MLP modules inserted into transformer layers.
- Prefix-tuning: Trainable prefix key/values prepended to attention.

When to use PEFT:
- When you have limited GPU memory or want many task-specific adapters and keep a single shared base model.

High-level differences vs full fine-tuning:
- PEFT keeps base parameters frozen; only small extra parameters are learned.
- Storage is much smaller per task; switching between tasks is cheap.


Reproducibility, monitoring, and checkpointing
---------------------------------------------
- Set random seeds across `numpy`, `random`, and `torch` (and `torch.cuda` if necessary).
- Save training config and model/hyperparameter metadata with checkpoints.
- Use a consistent Hugging Face `transformers` and `datasets` version; note that tokenization differences across versions are possible.
- Use experiment tracking (Weights & Biases, TensorBoard) to visualize loss/metrics.
- Save the best model by validation metric and keep periodic checkpoints for resuming.


Appendix: prompts, preprocessing and small examples
--------------------------------------------------
Prompt templates (examples used in code):

- Basic:
  - "Convert this natural language query to Elasticsearch DSL: {NLQ}"

- Domain-aware:
  - "Domain: {domain}\nNatural Language Query: {NLQ}\nConvert this to Elasticsearch DSL query:"

- Context-aware (mapping included):
  - A multi-line instruction containing the mapping schema, the NLQ, and an explicit constraint: "Strictly use the fields defined in the mapping context." This helps the model avoid inventing fields.

Example preprocessing snippet (conceptual):

- Input prompt constructed as one string: instruction + optional mapping + NLQ
- Output target: compact JSON string e.g. `{"query":{"term":{"status":"active"}}}`

Postprocessing example heuristics:
- Extract substring from first '{' to last '}' and attempt `json.loads`.
- If `json.loads` fails, attempt simple repairs: remove trailing commas, convert single quotes to double quotes (careful), or re-run generation with `do_sample=False, temperature=0.0`.


Concluding notes
----------------
Fine-tuning FLAN-T5 for structured-output tasks (like NLQ->DSL) blends language-modeling craft (prompt design, canonicalization) with engineering (data pipelines, tokenization, numerical stability). Use small experiments to evaluate prompt formats and target representations before scaling to expensive models.

If you want, I can also:
- Provide a ready-to-run `train.py` or `finetune.py` based on Hugging Face Trainer or a custom training loop.
- Create a config file example (YAML/JSON) with recommended hyperparameters.
- Add example scripts for evaluation and inference that perform JSON parsing & validation.



