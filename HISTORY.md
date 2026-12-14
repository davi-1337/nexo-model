# Fonlume 2

![Fonlume 2](research/assets/fonlume.svg)

Two local experiments for dictation on Apple Silicon. The recognizer listens to short English and Brazilian Portuguese clips. The editor tries to keep what you meant after a false start. Both are small trainable additions to existing models. Each requires a pinned base model.

> A chamada começa às 14h15, quer dizer, 15h15 se o sinal voltar.

The preview returned “A chamada começa às 15h15 se o sinal voltar.” The condition survived. On another test, the raw editor turned “dezoito por cento” into “10%”. The review check rejects that change and keeps the original sentence.

[Run the previews](research/deployment-macos.md) · [Hugging Face collection](https://huggingface.co/collections/davia1337/fonlume-2-6b1f2370f5980c9eeda17cfa) · [Research report](research/README.md) · [Earlier DizFIO experiments](#dizfio)

## Replaying the published models

| Run | Strength | Limitation |
|---|---|---|
| [ASR, 696 paired inputs](research/asrbench.md) | On 32 noisy Portuguese readings the adapter reduced word errors from 72 to 67. | The clean Portuguese follow-up improved by one word in 3,195. One date lost its year. Both recognizers emitted text in seven of 36 non-speech trials. |
| [Editor, 108 pairs](lab/editbench/) | The raw model fixed 15 of 16 English messages. Verified copying reduced median time from 516 to 262 ms with 108 matching outputs. | Four clean messages changed. Review checks protected all 60 clean messages but dropped 11 exact fixes. |

These are controlled regressions on the released adapters. The speech comparison includes repeated voices, synthetic conditions and non-speech controls. The editing corpus contains short authored scenarios. Neither test measures how quickly people accept a draft.

## What changed on the same inputs?

| Experiment | Before | After | What the result means |
|---|---:|---:|---|
| [Cohere Transcribe 2 adapter](https://huggingface.co/davia1337/Fonlume-2-ASR-2B) | 98 Portuguese word errors | 97 of 3,095 words | Only “IX” versus “nove”. English stayed at 37 of 2,162. |
| [Nanbeige4.3-3B adapter](https://huggingface.co/davia1337/Fonlume-2-Edit-3B) | 37 exact drafts | 95 of 108 | Raw greedy generation on short authored scenarios. Four clean messages changed. |
| Extra review checks | 56 clean messages kept | 60 of 60 | Exact edits fell from 39 to 28 of 48. These checks followed error analysis. |
| Verified prompt copying | 533 ms | 291 ms | Median warm editing time on an M4 Pro. All 108 serial suggestions matched. |

This is a research preview. The English public [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset) test was harder. It yielded 28 exact edits of 190, with 167 of 184 clean messages preserved. The short-input evaluation copied 168 of the 374 prompts without decoding. A local timing starts after model loading and excludes recording and insertion. The [test protocol](research/evaluation-protocol.md) covers the matched conditions and failures.

## Try the editor

Use Apple Silicon with Python 3.12 and uv. The mixed-precision base takes 2.49 GB. Downloads are explicit. These commands run from the repository root after cloning.

```sh
git clone https://github.com/davi-1337/nexo-model
cd nexo-model
uv sync --locked
.venv/bin/python -m v2edit.nanbeige_base
.venv/bin/python fonlume.py fetch edit
echo 'Play it, um, once more.' | HF_HUB_OFFLINE=1 .venv/bin/python fonlume.py edit
```

The JSON suggestion reads “Play it once more.” Keep the process open for repeated messages. For audio, follow the [speech quickstart](research/deployment-macos.md#transcribe-speech). The [A100 trainers](lab/linux/cohere/README.md) and [three-pass editing schedule](lab/linux/nanbeige/README.md) are separate from inference.

The [public corpus](https://huggingface.co/datasets/davia1337/NexoCorpus) adds an opt-in `v3` configuration with 753 original synthetic training pairs and 108 validation pairs. The [full local recipe](research/corpus-card.md) builds 999 training pairs. The model downloads contain no foundation weights, private recordings or test inputs.

Davi Antonio de Oliveira, Independent Researcher, Brazil. OpenAI Codex (GPT-6) assisted with research, implementation, training, evaluation and writing. See [citation](CITATION.cff), [upstream credits](research/licensing.md) and [release revisions](research/release.json).

---

## DizFIO

The original experiments below remain available for reproduction.

I gave my dictation editor a sentence that needed no editing.

> Até agora li 30 capítulos.<br>
> *I've read 30 chapters so far.*

It gave me this.

> Ainda não li 30 capítulos.<br>
> *I haven't read 30 chapters yet.*

The number survived. My first check for wrong numbers passed.

This was a text test, so I couldn't blame the speech recognizer. I turned down the strength of the adapter I'd trained and ran the exact same input again.

| LoRA scale | What came back |
|---:|---|
| 10 | Ainda não li 30 capítulos. |
| 7.5 | Ainda não li 30 capítulos. |
| 5 | Ainda li 30 capítulos. |
| 2.5 | Até agora li 30 capítulos. |

So why not leave it at 2.5? On the same 30 English development examples, the average fraction of characters I'd have to edit went from 4.54% to 9.81%. I also caught the model greeting the person who was dictating.

**DizFIO** is the experimental editor for [Nexos](https://github.com/davi-1337/nexo). The name comes from *diz*, “say”, and *o fio da ideia*, the thread of a thought. The repository contains two attempts to follow that thread. One rewrites the message. The other has to point at the part it wants to change.

Neither has earned automatic insertion. The [original Nexo-1 adapter](https://huggingface.co/davia1337/Nexo-1/tree/ecd11cbf746f84e8aabf2300ff4047214c803f4f) stays available to reproduce the bug. I also released [DizFIO D on Hugging Face](https://huggingface.co/davia1337/DizFIO/tree/c822f6cb0f95de2dd76b9c5321e0188fd445808d) as a separate English research adapter.

On 374 public messages, D got 38 of 190 required edits right. It changed 48 of the 184 messages it should have left alone. Two nonempty messages came back empty. The [download and offline check](docs/d.md#research-packaging) let you reproduce the experiment on Apple Silicon. Keep the original transcript and review the draft.

## Try the smaller experiment

I tested this on an M4 Pro with 24 GiB of memory, macOS 26.7, Apple Command Line Tools, Swift 6.3.3 and uv. You need no microphone, account, speech model or sibling checkout. The first command after cloning downloads the locked Python dependencies. The remaining steps work offline.

```sh
git clone https://github.com/davi-1337/nexo-model
cd nexo-model
uv sync --locked
make dizfio
echo '"The invoice is $10, sorry, $12."' | .local/v2/portable/dizfio
make check-dizfio benchmark2
```

The result includes `"text":"The invoice is $12."`, a review decision and local processing time. Replace the sentence with a JSON string of your own. Use a disposable example since shell history can keep what you type. The tool writes its result to standard output.

![An invoice correction passes through span extraction, type checking, scoring and review](results/gate.svg)

The first gate has **134 learned coefficients**. I generate possible edits in Swift, label them by comparing the edited versions to the intended text and fit a logistic regression in Python. The compiled Swift editor sums a few weights and checks a threshold. It can run without Python once built. The second experiment adds 19 weights to help decide when to ask for review.

## What changed?

I moved from ten training templates about quantities to 38 families covering questions, corrections, unfinished thoughts and other things that went wrong in the first run. On the original example, both new language model adapters left the sentence alone. On a different example, one confidently deleted a correction and left a wooden box that was meant to be metal.

![Exact text matches on the same 90 synthetic development cases](results/matches.svg)

Look at the last row. I removed the learned decision entirely and let the editor apply every proposal that passed its structural checks. I got the same score. I repeated that comparison on 102 public test cases. The two versions both matched 80. Neither asked for clarification on the three ambiguous cases.

The extra review model caught two of six ambiguous messages on a fresh 93-case test. It missed the other four. [The experiments](docs/dizfio.md) cover the training curves, grouped uncertainty, what the controls ruled out and the remaining failures.

## What happens with audio?

In the [app replay](https://github.com/davi-1337/nexo/blob/main/docs/audio.md), a synthetic speaker says “The concert is on Wednesday. Actually, Saturday.” At 3.2 seconds Whisper heard “Act truly”. At 3.6 seconds the transcript read “The concert is on Wednesday. Actually, Saturday.” Nexo's native editor showed “The concert is on Saturday.” That run used the app's existing rules. The model comparisons above start with synthetic text.

## Reproduce the work

- [UtterMark](docs/uttermark.md) compares 14 configurations and a copy baseline on the same 102 public messages, with a separate German transfer study.
- [DizFIO C](docs/cleanup.md) learns when to apply English dictation edits. [DizFIO D](docs/d.md) learns to rewrite the message from the same licensed training split.
- [External tests](external/README.md) compare preservation and editing on public text, then examine speech recognition separately.
- [NexoCorpus and NexoBench](docs/data2.md) explain the scenario splits, negative examples, licensing, speech controls and scoring. [DizFIO collection](https://huggingface.co/collections/davia1337/dizfio-6b1ed6592fdae51d8aa2e0cb)
- [Training and evaluation](docs/dizfio.md) include the larger model runs, [measured scores](results/development.csv), [research log](docs/research.md) and [frozen protocol](docs/study2.md).
- [Original quickstart](README.v1.md) reproduces Nexo-1, its [model card](docs/model.md) and the [first pilot](docs/report.md). The [exchange contract](schema/golden.json) is independent of the corpus version.

Run `make test` for unit tests. If Swift is missing, check Command Line Tools. If a generated source hash differs, use the pinned toolchain and rebuild before scoring. The comparison refuses an unexpected hash. Experiment artifacts live in the ignored .local directory. Removing that directory discards local runs. No model is installed into Nexo by these commands.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE)
