# Internal review before the research release

## Credibility of the result

A separate code review of the first editor found that the base had 39 truncated outputs. Returning the original on truncation can rescue many copies. The raw N1 result even lost to a copy-only policy, 55 to 60. The serial N1 path with a fallback got 61. N2 had zero test truncations. Its raw 95 exact matches are the appropriate local result for its named decoding protocol. They do not establish a ranking. The generators share conventions with the authored test. The data have no independent human assessment. No trial tested all components together in an installed app.

## Numeric and semantic failures

The original N1 rewrote eighteen percent as 28%. N2 emitted 10% on a related prompt. Both are errors. N2 also guessed which of two prices to change. The release CLI returns the source when a generated number is unsupported or when it cannot reproduce a numeric edit from an adjacent spoken correction. A regression probe exposed incorrect splitting of “14h15”. The updated rule treats that clock time as one value. This reduced development fixes from 31 to 26. Protecting digits cannot guarantee that an edit preserves a name, condition or intended relation.

## Reproduction and speed

The first lookahead draft tokenized the source in isolation and introduced an extra space. The implementation now tokenizes it after the original prompt and discards the verified prefix. We checked serial and verified generation on the same inputs. Two approaches may still diverge under different kernels. The second dataset pass used a different host and the authors changed several training settings at once. A Q4 head failed the development tolerance and is a reproduction option. Neither cloud job measured speech-to-accepted-text latency.

## Release review

Only trained matrices, configuration and supporting documents are in the adapter packages. Native training and quantized inference revisions differ. An isolated source export used fresh dependency resolution from the lockfile, pinned local bases and anonymously downloaded release files. Hashes and outputs were checked after reload with Hub access disabled. One release-corpus check requires the full upstream cache, so it was run in the prepared checkout as well. A second reviewer or organization has not certified these procedures. The [roadmap](roadmap.md) describes what could disprove the current choices.
