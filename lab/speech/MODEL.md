# Fonlume 2 ASR-39M, S1

**Research only.** This decoder adapter made more errors than either the original Whisper Tiny or the installed app on held-out readings. It is available locally for reproducing that failure. [Listen and run the comparison](README.md) or [inspect the corpus](DATA.md). The application remains unchanged.

## What was trained

The size label follows the [OpenAI Whisper Tiny card](https://github.com/openai/whisper/blob/main/model-card.md). The [MLX conversion](https://huggingface.co/mlx-community/whisper-tiny-mlx/tree/6caf9c55601caafbe6508a8b0d216bdf4783c4e8) stores 37,184,652 FP16 values in 167 tensors. We froze the encoder, original decoder, embeddings and output projection. The adapter adds 98,304 FP32 values, for 37,282,956 stored values in total. For each of four decoder blocks, the query and value projections of self-attention and audio cross-attention receive a rank-eight update. Each maps input x to the frozen linear output plus 2(xA)B with B initialized to zero.

The [Whisper paper](https://arxiv.org/abs/2212.04356) describes multilingual weak supervision. The [LoRA paper](https://arxiv.org/abs/2106.09685) motivates fitting a small additive update. The combination uses the local implementation in [model.py](model.py). The MLX weight card gives no separate license field. OpenAI releases the original [Whisper code and weights under MIT](https://github.com/openai/whisper#license). Preserve the [original notice](https://github.com/openai/whisper/blob/main/LICENSE). No third-party weights or new checkpoints are distributed here. Rebuild against the precise conversion in the [asset lock](assets.json).

On an Apple M4 Pro with 24 GiB and macOS 26.7, we trained for one pass on 512 readings per language, 3.992 hours total. Batch size four, Adam 0.0005, clip norm one, seed 137. The multilingual language, transcription and no-timestamps prefixes have zero loss. The objective averages cross-entropy on reference tokens and the end token across the batch. Targets convert the source text to lowercase, capitalize the initial character, prepend a space and append a period. These choices discard the source casing and train little punctuation variation. Each waveform receives the same 30-second padding in training and decoding.

The [two-item check](results/smoke.json) reduced loss from 0.84945 to 0.00754 over 16 updates. Swapping the two audio feature sequences at initialization gave 5.88279. Saving and reloading the adapter and Adam state reproduced the next step. The full study stopped at step 128 and resumed in a new process through 256. [Setup](results/setup.json) and [final tensor hashes](results/end.json) show that the original tensors stayed fixed. The 256 logged updates took 14.49 seconds for 48,613 target tokens, excluding downloads, process restarts, the smoke check, checkpoint writes and evaluation. Peak MLX allocation during training reached 794,815,510 bytes. The run incurred zero rental cost. Energy use was not measured.

## Selection and paired evaluation

The [protocol](../../research/speech-protocol.md) was fixed before optimization. Development used 24 readings per language. [Step 256](results/dev.json) beat step 128 in Portuguese (281 versus 299 edits in 900 words) and English (48 versus 49 in 535 words). The unadapted model made 231 and 37. Selection identified the less harmful trained checkpoint.

The selected [adapter record](results/chosen.json) points to `s1/256/adapter.safetensors` under the data root. It occupies 396,520 bytes with SHA-256 `48acb946c10e74f7a27537c8c07a7b94b48baedd037bd8f002680250b67bd884`. Use `--untuned` to bypass it. Both inference commands recheck the required files and work with no Hub login.

We evaluated both arms in a fresh process, alternating order after warming each on training speech. All 100 clips per language returned nonempty text. The same PCM went to the app batch executable, with the language fixed. Compare the [MLX results](results/holdout.json), [app results](results/app.json) and [independent recount](results/audit.json). WER counts word edits over total reference words. CER counts character edits, including spaces between normalized words. Normalize to NFC, case fold, then take Unicode word sequences. This splits apostrophes and hyphens, keeps accents and penalizes different spellings such as “theatre” and “theater”.

| Language | Recognizer | Word edits | WER | CER | p50 / p95 / p99 ms | RTF |
|---|---|---:|---:|---:|---:|---:|
| PT-BR | Tiny | 931/3,095 | 30.08% | 9.50% | 52 / 71 / 84 | 0.00355 |
| PT-BR | S1 | 1,102/3,095 | 35.61% | 10.84% | 68 / 89 / 101 | 0.00450 |
| PT-BR | Fast | 280/3,095 | 9.05% | 3.11% | 151 / 354 / 454 | 0.01185 |
| English | Tiny | 185/2,162 | 8.56% | 3.34% | 29 / 60 / 66 | 0.00428 |
| English | S1 | 235/2,162 | 10.87% | 3.80% | 34 / 74 / 97 | 0.00514 |
| English | Fast | 78/2,162 | 3.61% | 1.27% | 194 / 331 / 372 | 0.02787 |

Times are unpaced whole-file inference, distinct from the delay after releasing a key. RTF is compute seconds divided by audio seconds. MLX excludes disk reads. Fast includes interprocess communication and file access. Its build came from [app revision 0b32f60](https://github.com/davi-1337/nexo/tree/0b32f60b9504c65689aba95d3de3bf1e8f882dd0) with the executable hash recorded in the app results. Fast used Apple Speech on 86 Portuguese recordings and Small Q5_1 on the remaining 14 plus all English files. Model loading, after Python imports, took 49 ms for Tiny and 46 ms for S1. The second benefited from warm file caches. Peak RSS for the dual-model evaluation was 555,139,072 bytes.

## Failure analysis

S1 raised WER by 5.53 percentage points in Portuguese and 2.31 in English. Paired 95% bootstrap intervals over 10,000 draws of readers were +4.20 to +6.86 and +0.67 to +4.01 points respectively. Only four Portuguese readers and 20 English readers contributed. The intervals omit variability between training runs and future domains.

In Portuguese, 24 readings improved, 12 tied and 64 regressed. Compared with Tiny, S1 made 19 fewer deletions but 58 more insertions and 132 more substitutions. All four readers regressed. The worst reader went from 303 to 344 edits in 754 words. Five adapted outputs contained non-Latin letters where the original recognizer produced none. That check flags script drift without proving which language the model intended. In English, 20 readings improved, 46 tied and 34 regressed. The additional edits comprised two deletions, 17 insertions and 31 substitutions. File p95 rose by over 20% in both languages. These are literary readings with historical spellings. They do not measure spontaneous dictation, short commands, code-switching, silence handling, voice preservation or insertion quality.

Three examples illustrate both outcomes. The IDs refer to WAVs in the [quickstart](README.md).

* Portuguese `4067_3313_000054`. Reference excerpts “cuida bem na razão” and “que fácil é a verdade”. Tiny wrote “cuidabendo a razão” and retained “fácil”. S1 recovered “cuida bem na razão” but wrote “que faço é a verdade”. Fast got both right.
* English `6313-76958-0011`. The reference begins “These they spread out on the ground”. Tiny wrote “These lakes spread out”. S1 and Fast recovered the opening.
* English `5694-64029-0019`. The reference ends in “the Wilkerson Turnpike”. Tiny and Fast retained the name. S1 wrote “the workers and turnpied”.

## Development follow-up

The [S1b experiment](../../research/speech-ablation.md) kept the held-out data closed. We changed the contribution of the jointly learned matrices at inference, then trained two new adapters at a lower learning rate with the original examples. [Full counts and hashes](results/ablation.json) include both new adapters.

| Development condition | Portuguese edits / 900 | English edits / 535 |
|---|---:|---:|
| Frozen Tiny | 231 | 37 |
| S1 | 281 | 48 |
| Only S1 cross-attention enabled | 245 | 41 |
| Only S1 self-attention enabled | 294 | 41 |
| S1 at one quarter strength | 219 | 36 |
| Retrained at 0.0001 | 271 | 59 |
| Retrained cross-attention only at 0.0001 | 325 | 54 |

Quarter strength passed the exploratory criterion. The English margin was just one word. Its PT character edits fell from 463 to 430, and English stayed at 87. Jointly learned weights can interact, so turning off one part does not isolate the effect of training that part separately. The lower-rate runs demonstrate this distinction. The follow-up took 43.69 seconds with 801,746,674 peak MLX bytes. A new seed and independent voices are needed before recommending an alternative scale. The recorded S1 application decision stands.
