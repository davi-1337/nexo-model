# Text corpus audit and decisions

**13 December 2026.** The [dataset card](corpus-card.md) gives the build, credits and file layout. The immediate risk is teaching an editor to erase a valid part of someone's message. The training recipe pairs local changes with explicit keep-as-is examples. The evidence here concerns dataset construction. The separate [experiment registry](experiment-registry.md) owns model selection and promotion.

## Why these transformations

[Passali et al., LREC 2022, Tables 4–6](https://aclanthology.org/2022.lrec-1.249.pdf) generated replacements, restarts and repetitions. A Switchboard-trained detector scored 85.42% on repetitions and only 19.6% on restarts in the authors' synthetic comparison. The shift across datasets makes it unsafe to extrapolate the much higher matched synthetic results. We kept restarts distinct from intentional emphasis and used independently specified fields for withdrawn values and replacements. The [authors' implementation](https://github.com/tatianapassali/artificial-disfluency-generation) is a methodological reference. No code, weights or data from it enter this corpus.

[Kumar, Gain and Ekbal, ACL 2026](https://aclanthology.org/2026.acl-long.2137.pdf) use disfluency tags to guide multilingual rewriting. They test 3B-parameter Llama and Qwen models on Indic languages. Transfer to conversational PT-BR is an open question. [Santos, CODI-CRAC 2026](https://aclanthology.org/2026.codi-1.5.pdf) found a length effect on model confidence in 344 Brazilian Portuguese interview turns with one Llama model. This motivates keeping uncertainty markers, conditional alternatives and pauses separate. It provides no reason to delete every instance of “acho que”.

[Teleki et al., March 2026 preprint](https://arxiv.org/abs/2509.20321v2) report over-deletion of fluent material and poorer transfer after fine-tuning. [Jiang et al., July 2026 preprint](https://arxiv.org/abs/2607.28175) refine a bounded context as audio arrives. These observations motivated the verbatim controls and the contrast between immediate and delayed corrections. [Wang et al., October 2026 preprint](https://arxiv.org/abs/2610.41292) distinguish canonical forms from semantic restructuring. [Mansoor et al., November 2026 preprint](https://arxiv.org/abs/2611.16919) separate acoustic loss, recognition, formatting and language drift. The present text corpus can exercise only the editing component.

[Lee et al., ACL 2022](https://aclanthology.org/2022.acl-long.577.pdf) document overlap and memorization in language-model corpora. Their long substring method has limited coverage for short messages. We paired a shorter substring check with whole-message similarity. The thresholds below are local engineering choices. No training here validates those thresholds statistically.

## What was rejected

The first automated sample of 1,008 training pairs contained unnatural translated phrases, isolated descriptions and sentences with grammatical errors. For example, one Portuguese source contained “Isso está se um problema menor”. Well-formed Unicode and a terminal period did not guarantee a useful reference. The revised build uses [a fixed set of 206 source IDs](../lab/corpus/approved.txt) selected after AI inspection, adds more authored technical and scope examples, and filters additional ambiguous names. The sample changes several variables. A direct performance attribution to one filter would require a separate controlled run. No human approval is implied by the filename.

The [original Portuguese interview material in CORAA v1.1](https://sites.google.com/view/tarsila-c4ai/coraa-versions) is marked CC BY-NC-ND 4.0. The source was excluded from training and augmentation. The official [Portuguese Common Voice release](https://mozilladatacollective.com/datasets/cmu5wui2w00e8nq07idithpm6) includes multiple regional varieties. We used only the collector text curated by SemFence. Its upstream synthetic Qwen and template rows were excluded. The corrected labels in English come from an author's reconstructions, with no claim that a recognizer produced them.

## Source ledger

The local manifest gives each first-failing rule and source checksum. Counts refer to raw records before deduplication, including alternate recordings of the same read prompt.

| Source | Started | Removed before the final prompt list | Outside selected list | Included |
| --- | ---: | ---: | ---: | ---: |
| SemFence train | 9,937 | 9,161 | 681 | 95 |
| FLEURS PT-BR train | 2,793 | 2,439 | 326 | 28 |
| FLEURS English train | 2,602 | 2,237 | 282 | 83 |

For SemFence, 6,011 records failed the collector-origin requirement. The remaining filters rejected 1,558 for length, 396 for shape, 257 for contact-like strings or possible proper names and 939 for register. FLEURS deduplicates by source sentence ID and excludes the union of development and test IDs in both languages. This removed 1,346 PT-BR and 1,126 English rows. Each parallel version retains the same group ID. Speech prompts must have 7–22 words and 30–150 characters. Derive one observation per selected target. Leave it unchanged, insert a hesitation, repeat the opening, or omit the final mark. Record the transformation. No source prompt becomes a development or test case.

The English editing source has 3,337 rows in 46 author-created personas. The historical validation split reserves all nine personas whose numbers are divisible by five. The public held-out evaluation uses 43 of the 46 personas. That leaves three absent from both reservations, p01, p06 and p16. This is a stronger separation of the strict training arm from the public held-out benchmark than a split by text alone. The nine historical validation personas also appear in that public benchmark. Do not treat results after such validation as a speaker-independent study.

| Barali partition | Raw | Mode | Length | Names or contacts | Language | Rewrite | Unsupported guess | New digits | Overlap | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict training | 173 | 35 | 50 | 20 | 18 | 4 | 6 | 0 | 0 | 40 |
| Optional training | 2,541 | 385 | 685 | 67 | 9 | 24 | 78 | 10 | 8 | 1,275 |
| Historical development | 623 | 107 | 148 | 20 | 7 | 4 | 12 | 2 | 0 | 323 |

Mode filters remove empty/noise rows, hallucination loops, cross-language preservation, structural formatting and speaker-grammar rewrites. Input bounds are 8–360 characters. Target bounds are 4–360. Language screening uses a fixed word list and script checks. The rewrite filter bounds the length ratio to 0.35–1.15 and requires at least 50/100 case-folded Indel similarity. Homophones and project names with insufficient context invite unsupported guesses. Newly introduced digit sequences are blocked in this source. The eight overlap rejections in the auxiliary pool include two exact, two substring and four near matches against reserved or already selected text. Even rejected historical validation examples enter the exclusion index. Their 623 IDs are recorded separately.

## How to add a family

1. Assign the family to a single split before writing variants. Put PT-BR, English and mixed renditions on the same line in [cards.txt](../lab/corpus/cards.txt). The six semicolon-delimited fields hold partition, family, category and the three renditions. Keep every person, shared scenario, translation and counterfactual with its family.
2. Mark the withdrawn and intended values as `{old|new}`. Both must produce a grammatical message with the same surrounding text. Use square brackets around English spans within a mixed rendition. Use `spoken=>written` for delayed, multiple, numeric, identifier and other explicit edits. Leave a copy example unmarked.
3. Keep negation, uncertainty, register and commands that are themselves dictated content. For a consequential unresolved reference, preserve the wording and mark the category `ambiguous`. For a repair, read the alternative in which the earlier value survives. It should be grammatical and wrong.
4. Rebuild under a new version if membership changes. Preserve the old hashes. Review originals and foils independently before using them for preference optimization. Machine-generated negatives alone lack human preference labels.

The generator rejects duplicate family keys and checks both proposed readings against held-out data before expansion. It chooses cues using SHA-256 with seed `1213-a`. In training, each simple correction runs in both directions, with one clean control and one pause variant. Development and test use one direction and a clean control. The 80 training families yield 753 examples. The 52 simple repair families account for 312 corrections across the three languages. The remaining training coverage includes 12 delayed corrections, three double corrections, 12 numeric renderings and nine identifier examples. Real spontaneous repair rates may differ substantially.

## Leakage audit

The exclusion index reads 66,846 public records. These include 62,111 [TaRSila-ASR](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR) references, 917 [AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench) oral/clean pairs, 374 [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) held-out pairs, 2,346 FLEURS development/test rows, 738 SemFence development/test rows, 326 prior local public development/benchmark rows including the 102 [UtterMark](https://github.com/davi-1337/uttermark) cases, and 34 UtterMark German rows. These sources supply exclusion strings only. No private challenge or app logs were read. The audit does not cover unpublished benchmarks or unknown pretraining corpora.

For comparison only, apply Unicode NFKD case folding, drop combining marks and collapse separators to single spaces. Reject a normalized exact match, an identical ten-word substring or normalized Indel similarity of at least 90/100 on either input or target. The index filters by a length bound before computing exact similarity. A separate test enumerates every pair of partitions without the length bound. It also checks groups, personas, normalized text and shared ten-word spans. No exported row triggered a benchmark match. No partitions shared a family, a specified persona or a normalized input or target. Shared words and correction patterns are expected.

| Compared partitions | Highest normalized Indel similarity |
| --- | ---: |
| Strict training / development | 69.05 |
| Strict training / test | 68.09 |
| Development / test | 70.97 |
| Strict training / historical development | 67.50 |
| Optional training / historical development | 86.08 |

Ten automated tests passed, including deliberately malformed hash and overlap controls. Reconstruction tests applied cue-linked edits without using the family generator and verified exact resulting wording apart from final punctuation. Hesitation, restart and punctuation targets preserve ordered input tokens and all digit sequences. Complete human semantic review remains open.

## Cheap control

A verbatim editor gets 20/36 development cases exactly right in each language. Mean character Levenshtein distance divided by reference length is 0.214992 for PT-BR, 0.182774 for English and 0.185433 for mixed speech. The historical English validation subset yields 158/323 exact copies and 0.153721 mean distance. These figures describe the reference distribution. They say nothing about audio quality or editing time.

A useful next test would record consenting speakers improvising from previously unseen fact cards, with independent transcripts and adjudication of owner, amount and uncertainty. Freeze the editor first. Compare real ASR and literal transcripts for those same recordings. Report valid changes, errors on clean messages, unresolved ambiguity and time to acceptance by language and speaker.
