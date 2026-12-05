Foundation Model on 10k Client Dataset — Method and Results

Author: Purva Sharma · Date: 5 Dec 2026

Logistic regression on pragmatiq embeddings separates future defaulters from the rest with ROC-AUC 0.785, and gradient-boosted trees reach PR-AUC 0.0400 (~9× the 0.0045 chance level). Only 42 customers default in the prediction window, so every interval below is wide and no claim here is strong.

1. What this does

A bank wants to know which customers will fall 90+ days past due in the next 12 months. Instead of hand-engineering features, this pipeline pretrains a PRAGMA-style foundation model on raw customer event histories, compresses each customer to a 192-number embedding, and tests whether those embeddings predict default.

Five stages:

Stage	Tool	Output
1. Intake	intake (fluxtra)	events.parquet, profiles.parquet
2. Tokenize	pragmatiq tokenize	token shards + tokenizer + LMDB index
3. Pretrain	pragmatiq pretrain	masked-LM model, no labels
4. Embed	pragmatiq embed	192 numbers per customer
5. Downstream	downstream_cut.py	labels + LR / GBDT / MLP results

pragmatiq is the open-source implementation of the PRAGMA paper (arXiv:2604.08649, Ostroukhov et al., Revolut Research + NVIDIA). No library code was modified. The work in this repository is the mapping, the leak analysis, the training configuration and the evaluation.

2. Environment
	
GPU server	gpu5.lab.siriusai.com (ip-10-104-4-192), 1× NVIDIA A10G, CUDA 13.2
Code	~/fm/pragmatiq, Python 3.12.16 venv built with uv
Laptop	C:\Users\purva.sharma\Desktop\Learning-Development-AI, Python 3.12.16
Raw data	12 client tables in data\10k_data, 10,000 customers, ~0.6 GB

Intake runs on the laptop (CPU); tokenize, pretrain and embed run on the GPU server; the downstream evaluation runs on the laptop. Only the two contract parquets cross between machines.

All long GPU jobs run inside tmux (tmux new -s train, detach with Ctrl+B then D). An earlier run was lost to a disconnect; checkpoints save only every 15 minutes.

3. Label leakage — found and fixed

The first end-to-end run produced a working model on leaky inputs. Both leaks were found by auditing the mapping against the task definition, not by any error message: nothing in the pipeline fails when the answer is already in the input.

Leak 1 — outcome tables used as event sources

collections_case, collections_case_snapshot, fraud_case and fraud_case_snapshot were active as event_stream / child_of_event tables. A collections case is a default, so the model could read the outcome directly from the customer's history. Only ~8,000 events, but landing on exactly the customers being predicted.

Fix: skip: true on all four. They are used only to understand the domain; labels come from product_snapshot.

Leak 2 — clock set after the end of the data

The first intake used --now 2028-10-13. The data ends 2028-09-30, so nothing was cut and the model saw the full three years — including the 12-month prediction window.

Fix: --now 2027-10-01, giving 24 months of history and a clean 12-month window.

Two further mapping corrections
Issue	Fix	Effect
product_snapshot had no snapshot_of, so each customer's card was diffed against their loan and every month looked like a change	snapshot_of: product_id, stop dropping product_id	9,255 rows correctly suppressed as unchanged
merchant dimension set to action: drop, so merchant category never reached the model	action: enrich into txn_event on merchant_id	4.05 → 9.6 tokens per event

is_fraud_flagged was also added to txn_event's drop list; alert_id was already dropped. No table uses latest_by (which would pull post-cut values through regardless of --now).

Before and after
	Leaky run	Clean run
Outcome tables	4 active	skipped
Clock	2028-10-13 (no cut)	2027-10-01
Events	29,867,531	21,667,798
Customers with events	9,585	9,382
Tokens	~121M	207,478,067
Tokens per event	4.05	9.6
4. Pipeline, as run
Intake (laptop)
powershell
python -m intake.cli --device cpu check data\10k_data --mapping work\mapping.yaml --now 2027-10-01 --out work\quality_cut.json
python -m intake.cli --device cpu run   data\10k_data --mapping work\mapping.yaml --now 2027-10-01 --out out\client10k_cut
python -m intake.cli report out\client10k_cut --mapping work\mapping.yaml

Result: 21,667,798 events, 10,000 profiles, 9,382 customers with events (618 profiles have no events before the cut). Elapsed 106 s.

Tokenize, pretrain, embed (GPU server, inside tmux)
bash
cd ~/fm/pragmatiq && source $HOME/.local/bin/env && source .venv/bin/activate
CUT=~/fm/data/client10k_cut ; TOKCUT=~/fm/data/tokenized_client10k_cut

pragmatiq validate $CUT
pragmatiq tokenize $CUT --out $TOKCUT --n-workers $(nproc)
pragmatiq pretrain $TOKCUT --name run_cut --model-size small --config ~/fm/pretrain_cut.yaml 2>&1 | tee ~/fm/train_cut.log
pragmatiq embed    $TOKCUT --run runs/run_cut --out ~/fm/embeddings_cut.parquet
Step	Result
validate	0 errors, 1 warning (stopped checking after 2M rows — expected)
tokenize	9,382 users, 7 shards, 114 keys, vocab 9,569 (313 BPE), 207,478,067 tokens, 4m12s
pretrain	1,250 steps, final loss 2.0175, mlm_acc 0.773, grad_norm 0.223, 284k tokens/s, 5.9 GB GPU
embed	9,382 × 192
Training configuration

pragmatiq has no --max-steps flag — steps come from total_tokens ÷ (token_budget × grad_accum_steps) at one epoch, which gave 768. To train longer, configs/pretrain.yaml was copied to pretrain_cut.yaml with the schedule overridden and the auto-config batch values preserved:

yaml
max_steps: 1250          # ≈1.6 epochs
warmup_steps: 63         # 5%
token_budget: 24576      # from auto-config (A10G)
grad_accum_steps: 11     # effective batch ≈ 270,336 tokens

Masking is the paper's three-mode scheme, unchanged: p_token 0.15, p_event 0.10, p_key 0.10, p_unk 0.10.

5. Downstream task — default within 12 months

Cut date 2027-10-01. The data spans 2025-10-01 to 2028-09-30, so this gives 24 months of history and a full 12-month prediction window. This date is a choice, not a specification — see Open questions.

Label. A customer is 1 if any product reaches days_delinquent ≥ 90 in product_snapshot between the cut and 2028-09-30.

Exclusion. Customers already 90+ days past due at or before the cut are removed, not labelled 0. The question is who will start defaulting; someone already three months behind is trivially predictable and would inflate the metrics while answering a different question.

	
Reach 90+ DPD in the window	51
Already 90+ DPD at or before the cut	135
In both groups	9
New defaulters (positives)	42
Customers with labels	9,450
Customers with embeddings	9,382
Task population (joined)	9,247 (0.45% positive)

Evaluation. 5-fold stratified cross-validation — a single train/test split would leave ~13 positives in test, too few to measure. Every customer is scored by a model that never saw them; the pooled out-of-fold scores give the metrics. 95% intervals come from 1,000 bootstrap resamples of the customers.

Results
Model	ROC-AUC	PR-AUC	Recall @ top 5%
Logistic regression	0.785 [0.726–0.845]	0.0145 [0.0090–0.0228]	0.190 [0.091–0.326]
GBDT (LightGBM)	0.759 [0.685–0.824]	0.0400 [0.0101–0.1048]	0.190 [0.086–0.316]
MLP (128 hidden)	0.610 [0.533–0.685]	0.0060 [0.0042–0.0093]	0.048 [0.000–0.122]

Chance PR-AUC is 0.0045; chance recall @ top 5% is 0.05.

How to read this
Logistic regression orders the population best (ROC-AUC 0.785), and flagging the riskiest 5% of customers catches 19% of future defaulters — roughly 4× random.
GBDT ranks the extreme tail best (PR-AUC 0.0400, ~9× chance), despite a slightly lower ROC-AUC. With 0.45% positives, PR-AUC is the harder and more relevant metric, but its interval is very wide.
MLP is weakest. With 42 positives and 192 inputs, a flexible model overfits. This says the labels are too thin to train it, not that MLPs are worse in general.
Do not over-claim. The intervals overlap, one cross-validation seed was used, and 42 positives is a small number.
6. Effect of the fixes

Two runs were made on this dataset. The first used the leaky mapping and clock and trained for 449 steps on ~121M tokens; the second is the clean run described above.

	Run 1 (leaky)	Run 2 (clean)
Outcome tables as events	yes	skipped
Clock	2028-10-13 (no cut)	2027-10-01
Merchant dimension	dropped	enriched into txn_event
Tokens / tokens per event	~121M / 4.05	207.5M / 9.6
Steps	449	1,250
Final loss	2.4409	2.0175
Masked-token accuracy	0.647	0.773
grad_norm	0.79	0.22

Loss is not comparable across the two runs, because each fitted its own tokenizer and the vocabularies differ. Accuracy is the more meaningful comparison, and it rose to 0.773 on a larger vocabulary (9,569 tokens), which makes each prediction harder rather than easier.

Run 1's results are not reported, because its embeddings contain the outcome and any metric from them is meaningless.

Several things changed at once between the two runs — the leak fixes, the snapshot subject fix, merchant enrichment and 2.8× more training steps — so no single change can be credited with the improvement without a further ablation. That ablation is listed under next steps.

Pretraining appears to plateau. Over the last ~300 steps of run 2 the loss oscillated between 1.90 and 2.07 rather than trending down, and grad_norm fell from 0.79 to 0.22. More steps on this dataset are unlikely to help much; richer inputs look like the better lever.

7. Reproducing

With the raw tables in data\10k_data and mapping.yaml in work\:

Laptop — check, then run with --now 2027-10-01, then report. Expect 21.7M events and 9,382 customers.
Laptop — scp events.parquet and profiles.parquet to gpu5.lab.siriusai.com:fm/data/client10k_cut/. scp only ever runs from the laptop; it fails from the server shell.
Server, inside tmux — validate, tokenize, pretrain with pretrain_cut.yaml, embed.
Laptop — scp embeddings_cut.parquet back into results\, then python downstream_cut.py.

downstream_cut.py --schema prints the columns it expects before running.

Do not commit parquet files, checkpoints or tokenized folders: company data and large binaries, excluded by .gitignore. Only code, the mapping, the reports and the logs belong here.

8. Open questions and next steps

For the mentor

Is default-within-12-months the assignment itself, or a reference task?
Is there a defined cut date? 2027-10-01 was chosen here.
Should the 135 already-delinquent customers be dropped? They were.
Is a fixed train/test split required, or is cross-validation acceptable?
Where does the final deliverable go?

Next steps

Ablate the two changes. Rerun with merchant enrichment but 768 steps, to separate data enrichment from training length.
Declare numeric fields. mapping.yaml has no numeric: lists, so amounts and balances are tokenized as categorical or BPE text rather than percentile buckets — the model cannot compare magnitudes. The intake report's "highest cardinality fields" section shows the treatment per field. Fixing this is the most promising remaining improvement.
Run pragmatiq probe for the FM-vs-raw-count baseline comparison, which answers whether the foundation model beats simply counting events.
Repeat cross-validation over several seeds to reduce noise in the results.
Run the pipeline-validation notebook against tokenized_client10k_cut (LATEST_TIMESTAMP = "2028-12-31").
9. Files
Path	What
work/mapping.yaml	Client mapping — the only client-specific file
downstream_cut.py	Labels + LR / GBDT / MLP evaluation
results/train_cut.log	Full training log and loss curve
results/pretrain_cut.yaml	Training configuration used
results/intake_report_cut.json	Row-by-row intake reconciliation
results/quality_cut.json	Readiness scoring
results/shard_manifest.json	Tokenizer output manifest
results/embeddings_cut.parquet	9,382 × 192 (not committed)
results/labels_cut.parquet	Per-customer labels (not committed)
results/oof_scores_cut.parquet	Out-of-fold scores, all 3 models (not committed)