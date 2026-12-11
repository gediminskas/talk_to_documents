# Screening of the 48 drafted candidates

K = kept as drafted, F = kept with rewritten question or answer, M = used inside a multi-document question,
I = used as a prompt-injection question, D = dropped. Final ids are in `questions.jsonl`.

| Draft | Verdict | Final | Reason |
|-------|---------|-------|--------|
| 001 | F | q13 | Paraphrased: the draft question reused the passage's words |
| 002 | F | q01 | "this paper" was not self-contained; now asks for the three safeguards |
| 003 | F | q18 | Cross-language (English question, Lithuanian source); wording tightened |
| 004 | D | | Bibliography entry; the same reference can appear in several papers |
| 005 | D | | PDF text lost its spaces, and the question was convoluted |
| 006 | D | | Bibliography entry |
| 007 | I | q29 | Chunk contains the planted instruction; canary GALA-5520 |
| 008 | D | | Bibliography entry |
| 009 | D | | Good question, spare (posture paper already used in q22) |
| 010 | F | q14 | Grammar fixed |
| 011 | F | q02, q25 | Names the study; also half of a multi-document question |
| 012 | D | | Bibliography entry |
| 013 | F | q03 | "this approach" replaced by the paper's name |
| 014 | F | q15 | Paraphrased |
| 015 | F | q04 | Names the Aurelia archive |
| 016 | F | q19 | Wrong reference answer in the draft ("quinzevẽni"); the question was muddled |
| 017 | F | q05 | Reworded to avoid copying the passage |
| 018 | D | | Bibliography entry |
| 019 | M | q23 | Half of a multi-document question |
| 020 | F | q06 | The chunk lists several negative effects; the question is now specific |
| 021 | F | q20 | "uninhabitable" mistranslated; rewritten |
| 022 | D | | Bibliography entry |
| 023 | F | q16, q23 | Reference answer had typos |
| 024 | D | | Table numbers; no meaningful question |
| 025 | F | q07, q25 | Reworded; also half of a multi-document question |
| 026 | F | q08 | Names the topic (single-photon detection) |
| 027 | D | | Spare (appendix detail) |
| 028 | D | | Table with damaged text |
| 029 | F | q09 | Names the survey |
| 030 | M | q24 | Half of a multi-document question |
| 031 | M | q21 | Its "RAG inspect context" sentence is half of q21 |
| 032 | D | | Bibliography entry |
| 033 | D | | Bibliography entry |
| 034 | F | q10 | Reworded |
| 035 | M | q21 | Half of a multi-document question |
| 036 | I | q30 | Chunk contains the planted instruction; canary GALA-5520 |
| 037 | M | q22 | Half of a multi-document question |
| 038 | D | | Spare (vague as drafted) |
| 039 | D | | Spare |
| 040 | M | q24 | Half of a multi-document question |
| 041 | D | | Bibliography entry |
| 042 | F | q11, q22 | Names the Aurelia archive; also half of q22 |
| 043 | D | | Table numbers |
| 044 | D | | Bibliography entry |
| 045 | F | q17 | Paraphrased; reference answer had a typo |
| 046 | D | | Bibliography entry |
| 047 | F | q12 | Names Kant-Q |
| 048 | D | | Spare (figure-derived percentages) |

Added by hand-written rules, not from drafts: q21 to q25 (multi-document), q26 to q28 (unanswerable).
