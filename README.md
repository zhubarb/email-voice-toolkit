# Email Voice

Turn your own Gmail Takeout into a LoRA adapter for Qwen3 and evaluate whether the drafts sound like you. The toolkit stages replies, new threads and unanswered follow-ups, exports LLaMA-Factory data, and builds a local blind review. The [experiment brief](docs/experiment-brief.md) records the Sesen AI pilot in aggregate.

The command-line data tools require Python 3.10 or later and use the standard library. Training and generation use a separately installed LLaMA-Factory and PyTorch environment with a compatible GPU. The tested bases were Qwen3-8B and Qwen3-14B in BF16. Budget for the weights, activations and runtime on your own device. [LLaMA-Factory installation](https://llamafactory.readthedocs.io/en/latest/getting_started/installation.html) · [Qwen3-8B files](https://huggingface.co/Qwen/Qwen3-8B/tree/main) · [Qwen3-14B files](https://huggingface.co/Qwen/Qwen3-14B/tree/main)

Keep mailbox exports, labels, training files, draft reviews, and trained adapters in private storage. The examples below use an ignored `private/` directory. Mail staging, packaging and review work locally. Annotation uses a JSONL interchange and can be done by hand, with a local model, or with a hosted provider you choose. Packet masking is heuristic. Inspect packets for confidential material before sharing them. Exported inputs mask links and common credential lines, and the export holds targets with detected access links or credentials. Otherwise it keeps sent text for learning the author's voice. The private files and trained adapters may retain contact details or sensitive text.

## 1. Stage your own sent emails

Install the package in your Python environment with `python -m pip install -e .`. Export the **Mail** product in Google Takeout with both sent and incoming messages available. Use the completed MBOX, ZIP, or TAR.GZ files. Supply every part of a split archive. [Google Takeout instructions](https://support.google.com/accounts/answer/3024190)

```sh
email-voice stage-takeout \
  --source /path/to/Takeout.zip \
  --address alex@example.test \
  --since 2025-01-01 --before 2026-01-01 \
  --out private/staged
```

The UTC date range applies to sent messages and includes the first day. Incoming parents can be older. Add `--address` for sending aliases and `--self-address` for other mailboxes you own. The importer indexes headers to disk and decodes only selected messages and their parents. It records counts and source checksums in `stage_report.json`.

Inspect `private/staged/candidates.jsonl` and keep cases that represent the mail you want to draft. Replies require a matched earlier incoming message. Quote-only sent replies are skipped. A follow-up with an earlier outgoing parent is a candidate for a chaser. Check that you were actually waiting for a reply.

## 2. Attach drafting intents

Put one selected candidate ID per line in `private/selected.txt` and create annotation packets.

```sh
email-voice make-packets \
  --candidates private/staged/candidates.jsonl \
  --selection private/selected.txt \
  --out private/annotation
```

The packet directory contains masked `packets.jsonl` and an `annotation-prompt.txt` suitable for any annotator. Use `--all` to prepare packets for all staged candidates, then review them locally before sharing. Send only the packets you reviewed to an approved provider, or annotate locally. Work in batches and merge the responses by ID into `private/annotations.jsonl`. Supply exactly one response for each packet. These are synthetic examples of the response format.

```jsonl
{"id":"a1-example","status":"use","intent":"Confirm Thursday works for the workshop.","evidence":["Thursday works for me."]}
{"id":"a2-example","status":"use","intent":"Ask whether the updated proposal has been reviewed.","previous_sent_context":"The sender previously shared the updated proposal."}
{"id":"a3-example","status":"hold","reason":"Only sends an attachment with no drafting context."}
```

Evidence is optional and checked against the masked sent note when supplied. Confirm the main action, conditions and commitments by reading the actual email. Use `previous_sent_context` only for a confirmed unanswered chaser.

## 3. Export and train

Point `--model` at a local, revision-pinned Qwen3-8B or Qwen3-14B snapshot. The export retains the sent body as target text, adds the original subject for openers, and strips older quoted history from incoming replies. Each chaser has null incoming and a short previous-sent summary. Related threads and detected templates stay in one split. Fresh splits assign whole groups in seeded random order, so fractions are approximate. Longer template detection uses similar word sequences. Shorter template detection groups exact matches after normalizing standalone greetings and digits. Keep the export report and the three split files together. [LLaMA-Factory Alpaca format](https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html#supervised-fine-tuning-datasets)

```sh
email-voice export-sft \
  --candidates private/staged/candidates.jsonl \
  --packets private/annotation \
  --annotations private/annotations.jsonl \
  --model /path/to/pinned-qwen3-8b \
  --out private/sft

llamafactory-cli train "$(pwd)/private/sft/qwen3-lora.json"
```

The example config starts with rank-8 LoRA, an effective batch size of eight on one GPU, a 4,096-token cutoff, and three epochs. Run a short fit check and review token lengths first. The trainer masks prompt tokens in its loss, validates and saves once per epoch, and leaves the test split outside its dataset registry. Validation uses a single dataset and the config has a fixed epoch budget. The prompt format uses the `qwen3` template with thinking disabled in both training and generation. Prompt parity was verified on both base sizes using LLaMA-Factory 0.9.6.dev0.

Read the logged loss points with `email-voice losses --state private/sft/checkpoints/trainer_state.json`. Training loss averages the updates in its logging interval. Validation loss scores held-out examples using the checkpoint weights.

Use an 8B adapter with its original 8B snapshot and train a fresh adapter for 14B. Export a separate bundle with `--model /path/to/pinned-qwen3-14b --out private/sft-14b --pin-splits private/sft/export-report.json`, then train using `private/sft-14b/qwen3-lora.json`. [Qwen3 model family](https://qwenlm.github.io/blog/qwen3/)

Use `--pin-splits private/sft/export-report.json` when adding mail to an existing experiment. This keeps validation and test membership, order and text fixed. Eligible new cases train the adapter. New cases related to a pinned validation or test thread or template are withheld. A missing or changed evaluation case, or any group that connects previously separate splits, stops the export. Export into a new directory and keep the earlier snapshot for comparison.

## 4. Compare drafts blind

Generate each variant from the same frozen prompts and decoding settings. Choose a count that fits your development split.

```sh
email-voice freeze-review --bundle private/sft --out private/sample --count 12

email-voice generate \
  --samples private/sample/samples.json \
  --model /path/to/pinned-qwen3-8b --out private/base-drafts

email-voice generate \
  --samples private/sample/samples.json \
  --model /path/to/pinned-qwen3-8b \
  --adapter private/sft/checkpoints/checkpoint-N --out private/tuned-drafts

email-voice review \
  --bundle private/sft --samples private/sample/samples.json \
  --run private/base-drafts --run private/tuned-drafts --out private/ballot
```

Open `private/ballot/review.html` in a browser. Rate voice and sendability separately. Mark factual or intent errors as their own outcome. The sent email appears after the drafts for that case are rated. Export the ratings and decode them with the private answer key. Scoring reports the count per arm and requires a completed ballot by default. Use `--allow-partial` to check progress.

```sh
email-voice score --key private/ballot/review-key.json --ratings /path/to/ratings.json
```

Use validation to select the model and checkpoint. When the workflow is fixed, `freeze-review --split test --confirm-final-test` explicitly unlocks the test prompts. The final review can reveal the held-out sent emails after ratings.

A practical writing workflow uses a context-capable assistant to agree the intent, a local adapter to draft in your voice, and a factual check against the same brief and thread. Blind sendability is the primary outcome in this pilot. Use validation loss as a diagnostic for choosing candidates.

## Local test

```sh
python -m unittest discover -s tests
```

The tests use an invented mailbox and invented drafts. Inference and training require your local model environment.
