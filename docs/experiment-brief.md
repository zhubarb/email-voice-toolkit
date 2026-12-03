# Experiment brief for Sesen AI

## Question

Can a local Qwen3 model learn an author's email voice from their own inbox exchanges? In the intended workflow, Codex or Claude would agree what the email needs to say and check the facts, while the local model writes the draft. These experiments evaluated local drafting before that factual-check step. The primary outcome was how often the author would send a draft unchanged.

## What ran

- The initial Qwen3-8B LoRA used 182 training emails and 38 business validation emails. The expanded export used 660 training emails, comprising 179 business emails and 481 from a personal Gmail Takeout. Three business chasers were set aside because their overlap with the final test was unresolved. The expanded runs kept the same 38 business validation emails and added 85 personal validation emails grouped by thread. The 49 final test cases remained sealed.
- The 10.82 GiB personal mailbox export contained 89,584 scanned messages. Local staging produced 1,013 candidates before curation. The selected annotations used short reconstructed intents. The training output was the actual sent body, with the subject retained for new threads.
- The expanded 8B and 14B runs used the same 660 training and 123 validation examples, rank-8 LoRA, BF16, a 4,096-token cutoff and an effective batch size of eight. Both used a Bosgame M5 with about 122 GiB of Linux-visible RAM and 109 GiB GPU-addressable shared memory. Peak GPU memory reserved by PyTorch was about 36.6 GiB for expanded 8B and 46.5 GiB for 14B. These are measurements for this run and configuration.
- The epoch and learning-rate schedules differed across runs. The expanded 8B experiment also changed the mix of mail and used a simpler prompt format for the personal examples. The loss differences describe the runs as configured.
- The experimental trainer reported business and personal validation separately. The public toolkit exports a single validation dataset and a fixed epoch budget. The historical adapter reviews used the same prompt within each comparison, with differences between the training and generation formatting. The toolkit now aligns the two formats. The tables retain the ratings from the original runs.

## Initial 8B run

Training and validation loss are next-token cross-entropy at the listed checkpoints. In this run, training-set loss was evaluated at the same fixed weights as validation loss.

| Epoch | Optimizer steps | Training-set loss | Business validation loss |
|---:|---:|---:|---:|
| 0 | 0 | 3.630 | 3.488 |
| 5 | 115 | 0.7025 | **1.449** |
| 10 | 230 | 0.0569 | 3.004 |
| 15 | 345 | 0.0088 | 4.058 |

One author rated the same 12 development prompts in two blind sessions. Untuned 8B and epoch 5 were in the first ballot. Epochs 10 and 15 were in the later ballot, after the author had seen the sent emails for those cases. The checkpoint labels were hidden within each ballot. These are descriptive results.

| Checkpoint | Send unchanged | Minor edits | Rewrite |
|---|---:|---:|---:|
| Untuned 8B | 3/12 | 3/12 | 6/12 |
| 8B epoch 5 | 6/12 | 5/12 | 1/12 |
| 8B epoch 10 | 3/12 | 8/12 | 1/12 |
| 8B epoch 15 | 6/12 | 5/12 | 1/12 |

Validation loss rose from **1.449 to 4.058** between epochs 5 and 15 while training-set loss fell. Both checkpoints still got six unchanged ratings and one rewrite. At epoch 10, unchanged ratings dipped but rewrites remained one. Cross-entropy measures how probable the model finds the original wording on gold prefixes. A different draft can preserve the intended message, sound like the author and earn the same rating.

## Expanded 8B run

| Epoch | Optimizer steps | Business validation loss | Personal validation loss |
|---:|---:|---:|---:|
| 0 | 0 | 3.488 | 4.484 |
| 1 | 83 | 1.331 | 1.874 |
| 2 | 166 | **1.257** | **1.768** |
| 3 | 249 | 1.278 | 1.782 |

The expanded 8B run logged batch losses during training and the table reports the fixed validation evaluations. The new blind ballot used six business and six personal development cases. It included two business cases from earlier reviews. Within each case the three checkpoints had matching prompts, seeds and decoding settings. On personal cases the original adapter received the newer input format. These development ratings informed checkpoint selection.

| Checkpoint | Send unchanged | Minor edits | Rewrite | Business unchanged | Personal unchanged |
|---|---:|---:|---:|---:|---:|
| Initial 8B epoch 5 | 4/12 | 8/12 | 0/12 | 2/6 | 2/6 |
| Expanded 8B epoch 2 | 7/12 | 4/12 | 1/12 | 4/6 | 3/6 |
| Expanded 8B epoch 3 | 7/12 | 4/12 | 1/12 | 5/6 | 2/6 |

The two expanded checkpoints each rated higher than the other on four cases and tied on four. Epoch 2 was the provisional 8B pick because it also had lower validation loss on both sets. The author flagged no factual or intent errors. A systematic grounding check remains a separate assessment. One epoch-3 draft reached the 512-token limit and was rated Rewrite.

## Expanded 14B run

| Epoch | Optimizer steps | Training loss | Business validation loss | Personal validation loss |
|---:|---:|---:|---:|---:|
| 0 | 0 | — | 2.956 | 3.911 |
| 1 | 83 | 1.929 | 1.255 | 1.804 |
| 2 | 166 | 1.593 | **1.204** | **1.705** |
| 3 | 249 | 1.280 | 1.255 | 1.755 |
| 4 | 332 | 0.900 | 1.483 | 1.988 |

Here training loss averages the updates during the epoch. Business and personal validation were measured at the epoch-end weights. The custom early-stopping run ended at epoch 4, two epochs after its best mean validation loss at epoch 2. Epoch 2 was selected for a three-way blind ballot against untuned 14B and the expanded 8B epoch-2 adapter on the same 12 prompts. **The 14B blind voice and sendability ratings are pending.**

![Epoch losses and blind sendability ratings](loss-and-sendability.png)

The left panel shows 14B training loss averaged during each epoch and validation loss measured at epoch end. The right panel shows one author's ratings on 12 prompts across two blind sessions.

## What the article can say

- Fine-tuning on your own mailbox is practical on a suitably equipped local machine. Replies, openers and chasers need different inputs. A chaser can have no incoming email and still have useful context from the previous sent note.
- In the expanded 8B ballot, the epoch-2 adapter earned four send-unchanged ratings on business cases and three on personal cases. The original adapter received two in each group. The experiment changed the amount, mix and prompt format of training data together.
- Validation loss helps detect overfitting to the token prediction objective. This pilot found that it can move differently from the number of emails the author would rewrite. Use both signals.
- The 14B run achieved lower measured validation loss on the shared splits. Whether its drafts sound more like the author remains a blind-review question. A claim about fewer unsupported facts would need a deliberately scored grounding comparison.

The repository includes the workflow and synthetic test data. The measurements above are aggregate results from private mail. Reproduction requires an independent mailbox export and new ratings.
