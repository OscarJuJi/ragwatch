# Golden set changelog

## 2026-10-02: companion label for synthetic-044 (review of the audit corrections)

**Reason.** A review of the corrections below found that synthetic-044 asks how authorities must treat information they obtain, and that its source provision, AI Act Art. 77(4), only says such information "shall be treated in accordance with the confidentiality obligations set out in Article 78". Those obligations are in AI Act Art. 78(1), chunk `ai_act:art_78:0:0`.

| ID | Old labels | New labels | Question | Justification |
|---|---|---|---|---|
| synthetic-044 | AI Act Art. 77(4) | AI Act Art. 77(4); AI Act Art. 78(1) | unchanged | Art. 77(4) refers to the confidentiality obligations; Art. 78(1) states them. |

Both labels are provision keys of index `cd8703cabd64`, on different chunks. Synthetic labels after this change: 28 of 100 rows have more than one label, 140 labels in all (labels per row 1: 72, 2: 21, 3: 4, 4: 1, 5: 2).

## 2026-10-02: corrections from the label audit of 2026-10-01

**Reason.** An independent audit checked all 140 in-scope questions (40 curated, 100 synthetic) against the chunks of index `cd8703cabd64`, and a second reviewer verified each of the 49 flagged items. The 46 confirmed items are applied here. The 3 refuted items are unchanged: synthetic-006, synthetic-069 and synthetic-073. Two review findings on the synthetic suite are fixed at the same time. synthetic-002 nearly duplicated curated-007 (question cosine 0.9255, above the 0.92 limit), and synthetic-041 and synthetic-063 named annex or article numbers, which synthetic questions must not do. A final consistency pass rewords five more synthetic questions. Four referred to the passage they were generated from (synthetic-009, -034, -049, -087), the pattern the audit confirmed in synthetic-061, and one copied a 5-gram from its source breadcrumb (synthetic-001).

**Rules applied.**

- Labels: where the verifier confirmed an item but named different labels, its labels are used; otherwise the auditor's proposal is used.
- Ambiguous, unanswerable or wording-only rows keep their id, and the question is rewritten minimally so that the labels are the answer. No row was dropped.
- Every label is an exact provision key of index `cd8703cabd64`. Article chunks carry paragraph-level keys only, so a point such as Art. 5(1)(c) is labelled with its paragraph key, Art. 5(1).
- Rewritten synthetic questions pass the generation filters again. They copy no 5-gram from the source chunk (checked against its text, and also against breadcrumb plus text), their word Jaccard with it is below 0.4, and their cosine to every other synthetic and curated question is below 0.92. After this round all 100 synthetic questions pass these checks, including the breadcrumb one; none names an article, annex or recital number, and none of the 140 in-scope questions refers to a source passage ("the excerpt", "the provided text", "this provision" and similar).
- All suites are stored as UTF-8 without BOM, with LF line endings and one JSON object per line, in their existing key order and style. synthetic.jsonl used CRLF before; out_of_scope.jsonl is unchanged.

**Effect on the labels.**

| Suite | Rows | Rows with more than one label | Labels | Labels per row |
|---|---:|---:|---:|---|
| curated, before | 40 | 2 | 43 | 1: 38, 2: 1, 3: 1 |
| curated, after | 40 | 10 | 51 | 1: 30, 2: 9, 3: 1 |
| synthetic, before | 100 | 0 | 100 | 1: 100 |
| synthetic, after | 100 | 27 | 139 | 1: 73, 2: 20, 3: 4, 4: 1, 5: 2 |

The synthetic strata are unchanged: 70 article, 15 annex and 15 recital source chunks.

### Curated rows

| ID | Old labels | New labels | Question | Justification |
|---|---|---|---|---|
| curated-019 | AI Act Art. 53(1) | AI Act Art. 53(1); AI Act Annex XI, Section 1(2) | unchanged | Art. 53(1)(a) requires at least the Annex XI information; Annex XI, Section 1(2) holds the training and testing content. |
| curated-021 | AI Act Art. 72(3) | AI Act Art. 72(2); AI Act Art. 72(3) | unchanged | Art. 72(3) lists no plan elements and defers them to an implementing act; Art. 72(2) is the only in-corpus content on what the monitoring must cover. |
| curated-022 | AI Act Art. 73(1) | AI Act Art. 73(1); AI Act Art. 26(5) | unchanged | The question asks who reports: Art. 26(5) is the deployer's duty to inform the provider, importer or distributor and the market surveillance authorities. |
| curated-030 | GDPR Art. 12(3) | GDPR Art. 12(3); GDPR Art. 12(4) | unchanged | Art. 12(4) sets the one-month deadline when the controller does not act on the request; Art. 12(3) covers the case where it acts. |
| curated-031 | GDPR Art. 13(1) | GDPR Art. 13(1); GDPR Art. 13(2) | unchanged | Art. 13(2) is the further information the controller must give at collection, alongside Art. 13(1). |
| curated-032 | GDPR Art. 15(1) | GDPR Art. 15(1); GDPR Art. 15(3) | unchanged | Art. 15(3), the right to a copy of the personal data, is a core part of what the data subject obtains. |
| curated-039 | GDPR Art. 35(1) | GDPR Art. 35(1); GDPR Art. 35(3) | unchanged | Art. 35(3) lists the cases in which a data protection impact assessment is in particular required. |
| curated-040 | GDPR Art. 37(1) | GDPR Art. 37(1); GDPR Art. 37(4) | unchanged | Art. 37(4) adds the mandatory designation where Union or Member State law requires a data protection officer. |

### Synthetic rows

| ID | Old labels | New labels | Question | Justification |
|---|---|---|---|---|
| synthetic-001 | AI Act Art. 23(4) | unchanged | rewritten | The question copied the 5-gram 'of high-risk AI systems' from its source breadcrumb; one word changed. |
| synthetic-002 | AI Act Art. 13(3) | unchanged | rewritten | Near-duplicate of curated-007 (cosine 0.9255); the rewrite asks about the log mechanisms in point (f), the content of its source chunk. |
| synthetic-003 | AI Act Art. 57(15) | AI Act Art. 57(15); AI Act Art. 57(1) | unchanged | 'Regarding the establishment' also reads as the duty to establish a sandbox, which is Art. 57(1). |
| synthetic-007 | GDPR Art. 52(6) | GDPR Art. 52(6); GDPR Art. 52(4) | unchanged | Art. 52(4), adequate human, technical and financial resources, is the other financial guarantee of independence. |
| synthetic-009 | AI Act Art. 36(8) | unchanged | rewritten | 'According to the provisions outlined' referred to the generator's excerpt; the question now says whose designation is suspended or restricted. |
| synthetic-016 | AI Act Art. 104 | AI Act Art. 103; AI Act Art. 104; AI Act Art. 106; AI Act Art. 107; AI Act Art. 108 | unchanged | No amended act is named, and Arts 103, 104, 106, 107 and 108 carry the same rule for delegated acts on AI safety components. |
| synthetic-017 | AI Act Art. 79(2) | AI Act Art. 79(2); AI Act Art. 79(3); AI Act Art. 79(5) | rewritten | Narrowed to a system presenting a risk, which excludes formal non-compliance (Art. 83(1)); Art. 79(3) and 79(5) are further mandatory actions on the same finding. |
| synthetic-019 | AI Act Art. 57(5) | AI Act Art. 57(5); AI Act Art. 57(9) | unchanged | Art. 57(9) states the objectives of AI regulatory sandboxes explicitly. |
| synthetic-025 | AI Act Art. 99(7) | AI Act Art. 99(7); AI Act Art. 100(1) | unchanged | Art. 100(1) has the same list of factors for administrative fines imposed by the EDPS. |
| synthetic-029 | AI Act Art. 109 | AI Act Art. 106; AI Act Art. 108; AI Act Art. 109 | unchanged | No amended act is named, and Arts 106, 108 and 109 carry the same rule for implementing acts on AI safety components. |
| synthetic-032 | AI Act Art. 22(3) | AI Act Art. 22(3); AI Act Art. 54(4) | unchanged | Art. 54(4) gives the same mandate rule for authorised representatives of general-purpose AI model providers. |
| synthetic-034 | AI Act Art. 3(1) | unchanged | rewritten | 'According to the provided legal text' referred to the generator's excerpt. |
| synthetic-036 | GDPR Art. 49(6) | unchanged | rewritten | False premise: Art. 49(6) concerns the compelling-legitimate-interests assessment, not an adequacy assessment (Art. 45). |
| synthetic-041 | AI Act Art. 49(1) | unchanged | rewritten | The question named Annex III, which the synthetic generation rules forbid; it now names example areas instead. |
| synthetic-044 | AI Act Art. 77(4) | unchanged | rewritten | 'Under this provision' could not be resolved without the source passage, and 'which article' invited Art. 78 itself. |
| synthetic-047 | AI Act Art. 28(2) | unchanged | rewritten | False premise: Art. 28(2) concerns the assessment and monitoring of conformity assessment bodies, not of AI systems. |
| synthetic-049 | AI Act Art. 3(36) | unchanged | rewritten | 'According to the provided text' referred to the generator's excerpt; only the AI Act defines the term. |
| synthetic-053 | AI Act Art. 33(1) | AI Act Art. 33(1); AI Act Art. 33(2); AI Act Art. 33(4) | unchanged | Art. 33(2) and 33(4) are further notified-body duties when subcontracting; 33(3) shares the 33(2) chunk, so one key per chunk is used. |
| synthetic-055 | GDPR Art. 36(1) | GDPR Art. 36(1); GDPR Art. 36(5) | unchanged | Art. 36(5) is the second case in which a controller must consult the supervisory authority. |
| synthetic-057 | AI Act Art. 3(64) | AI Act Art. 3(64); AI Act Art. 51(2) | unchanged | Art. 51(2) is the operative presumption of high-impact capabilities based on training compute. |
| synthetic-058 | GDPR Art. 77(2) | GDPR Art. 77(2); GDPR Art. 57(1) | unchanged | Art. 57(1)(f) sets the same duty to inform the complainant of the progress and outcome. |
| synthetic-059 | AI Act Art. 33(4) | unchanged | rewritten | Premise corrected: the notified body keeps the documents at the disposal of the notifying authority. |
| synthetic-060 | AI Act Art. 24(1) | unchanged | rewritten | The question asked about providers and importers, but its source chunk is the distributors' verification duty. |
| synthetic-061 | AI Act Art. 3(25) | unchanged | rewritten | 'According to the definition provided' referred to the generator's excerpt. |
| synthetic-062 | AI Act Art. 3(54) | unchanged | rewritten | 'As defined in the excerpt' referred to the generator's excerpt. |
| synthetic-063 | GDPR Art. 11(2) | GDPR Art. 11(2); GDPR Art. 12(2) | rewritten | Art. 12(2) is the companion rule for the cases in Art. 11(2); 'Articles 15 to 20' was replaced by examples, since synthetic questions must not name article numbers. |
| synthetic-072 | AI Act Annex III(2) | AI Act Annex III(2); AI Act Art. 3(62) | unchanged | The AI Act defines critical infrastructure by reference in Art. 3(62). |
| synthetic-075 | AI Act Annex XIII(e) | unchanged | rewritten | The question inverted the source: adaptability is a designation criterion, not something with factors of its own. |
| synthetic-077 | AI Act Annex IV(3) | AI Act Annex IV(3); AI Act Art. 13(3) | unchanged | Art. 13(3) requires the same performance and risk information in the instructions for use. |
| synthetic-078 | AI Act Annex VII(2) | AI Act Annex VII(2); AI Act Annex VII(4.3); AI Act Annex VII(4.4); AI Act Annex VII(4.5); AI Act Annex VII(4.6) | rewritten | The source chunk only points to point 4; narrowed to the notified-body route, which drops Annex VI(3), and labelled with points 4.3 to 4.6 (no Annex VII(4) key exists). |
| synthetic-079 | AI Act Annex VII(5.1) | unchanged | rewritten | 'As mentioned in the excerpt' referred to the generator's excerpt. |
| synthetic-083 | AI Act Annex VII(4.7) | AI Act Annex VII(4.7); AI Act Art. 43(4) | unchanged | Art. 43(4) is the general rule on a new conformity assessment after a substantial modification, to which point 4.7 defers. |
| synthetic-084 | AI Act Annex VII(5.3) | AI Act Annex VII(5.3); AI Act Annex VII(3.2); AI Act Annex VII(3.4); AI Act Annex VII(5.1) | unchanged | Points 3.2, 3.4 and 5.1 are further notified-body duties regarding the quality management system. |
| synthetic-087 | GDPR Recital 8 | unchanged | rewritten | 'This Regulation' pointed back to the generator's excerpt; the question now names the GDPR. |
| synthetic-088 | AI Act Recital 128 | AI Act Recital 128; AI Act Art. 43(4); AI Act Art. 3(23) | unchanged | Art. 43(4) is the operative rule and Art. 3(23) the definition that the recital paraphrases. |
| synthetic-089 | AI Act Recital 10 | AI Act Recital 10; AI Act Art. 2(7) | unchanged | Art. 2(7) is the operative article for the recital's point. |
| synthetic-090 | AI Act Recital 31 | AI Act Recital 31; AI Act Art. 5(1) | unchanged | Art. 5(1)(c) is the operative prohibition; only the paragraph-level key exists. |
| synthetic-092 | AI Act Recital 54 | AI Act Recital 54; AI Act Annex III(1) | unchanged | Annex III(1)(a) is the operative high-risk classification of remote biometric identification. |
| synthetic-093 | GDPR Recital 44 | GDPR Recital 44; GDPR Art. 6(1) | unchanged | Art. 6(1)(b) gives the actual conditions for processing necessary for a contract. |
| synthetic-094 | AI Act Recital 172 | AI Act Recital 172; AI Act Art. 87 | unchanged | Art. 87 is the operative article and almost word for word the recital. |
| synthetic-095 | AI Act Recital 175 | unchanged | rewritten | 'The Regulation' named no act and GDPR Recital 167 is nearly identical; the question now names the AI Act, so the label stays single. |
| synthetic-096 | GDPR Recital 147 | GDPR Recital 147; GDPR Art. 79(2) | unchanged | Art. 79(2) is the specific jurisdiction rule the question asks about; the recital does not state it. |
| synthetic-097 | GDPR Recital 68 | GDPR Recital 68; GDPR Art. 20(1) | unchanged | Art. 20(1) is the operative right to data portability. |
| synthetic-098 | AI Act Recital 23 | unchanged | rewritten | 'Which entities within the Union' pointed to the general scope rule in Art. 2(1) rather than to Union institutions. |
| synthetic-099 | AI Act Recital 160 | AI Act Recital 160; AI Act Art. 74(11) | unchanged | Art. 74(11) is the operative article and states the AI Office's coordination role. |

### Rewritten questions

| ID | Before | After |
|---|---|---|
| synthetic-001 | What obligations do importers have regarding the storage and transport conditions of high-risk AI systems? | What obligations do importers have regarding the storage and transport conditions for high-risk AI systems? |
| synthetic-002 | What information must be included in the instructions for use regarding the mechanisms of a high-risk AI system? | What must a provider tell deployers about collecting, storing and interpreting the logs of a high-risk AI system? |
| synthetic-009 | Under what conditions can certificates remain valid during a suspension or restriction according to the provisions outlined? | Under what conditions can certificates remain valid during a suspension or restriction of a notified body's designation? |
| synthetic-017 | What actions must a market surveillance authority take if an AI system is found non-compliant with the Regulation? | What actions must a market surveillance authority take if an AI system presenting a risk is found non-compliant with the Regulation? |
| synthetic-034 | What defines an AI system according to the provided legal text? | What defines an AI system under the AI Act? |
| synthetic-036 | What must a controller or processor document regarding the assessment of adequacy and the applicable safeguards? | What must a controller or processor document regarding its assessment and the safeguards for a transfer based on compelling legitimate interests? |
| synthetic-041 | Must high-risk AI systems listed in Annex III be registered in the EU database before being placed on the market or put into service? | Must high-risk AI systems used in areas such as employment or education be registered in the EU database before being placed on the market or put into service? |
| synthetic-044 | Which article's confidentiality obligations govern information obtained by national public authorities under this provision? | How must national public authorities that protect fundamental rights treat the information and documentation they obtain about high-risk AI systems? |
| synthetic-047 | Can a national accreditation body conduct the assessment and monitoring of AI systems under certain conditions? | Can a national accreditation body conduct the assessment and monitoring of conformity assessment bodies under certain conditions? |
| synthetic-049 | What is the definition of biometric verification according to the provided text? | What is the legal definition of biometric verification? |
| synthetic-059 | For how long must the documents related to the subcontractor's qualifications and their work be retained by the notifying authority after the subcontracting relationship ends? | For how long must the documents related to the subcontractor's qualifications and their work be kept available to the notifying authority after the subcontracting relationship ends? |
| synthetic-060 | What obligations must providers and importers of high-risk AI systems fulfill before placing them on the market? | What checks must distributors carry out before they supply high-risk AI systems to the market? |
| synthetic-061 | What is the purpose of a post-market monitoring system according to the definition provided? | What is the purpose of a post-market monitoring system under the AI Act definition? |
| synthetic-062 | What is the purpose of a sandbox plan as defined in the excerpt? | What is the purpose of a sandbox plan under the AI Act? |
| synthetic-063 | Can a data subject still exercise their rights under Articles 15 to 20 if the controller cannot identify them? | Can a data subject still exercise their rights, such as access, erasure or portability, if the controller cannot identify them? |
| synthetic-075 | What factors should be considered when evaluating the adaptability of an AI model to learn new tasks? | Is the adaptability of a general-purpose AI model to learn new tasks a factor the Commission considers when designating it as having systemic risk? |
| synthetic-078 | What procedures must be followed to examine the technical documentation of an AI system? | What procedures must a notified body follow to examine the technical documentation of an AI system? |
| synthetic-079 | What is the main objective of the surveillance conducted by the notified body as mentioned in the excerpt? | What is the main objective of the surveillance a notified body carries out over a provider's quality management system? |
| synthetic-087 | Can a Member State include parts of this Regulation in its national laws when necessary for clarity and coherence? | Can a Member State include parts of the GDPR in its national laws when necessary for clarity and coherence? |
| synthetic-095 | What authority is granted to the Commission to ensure consistent application of the Regulation? | What authority is granted to the Commission to ensure consistent application of the AI Act? |
| synthetic-098 | Which entities within the Union are subject to the AI Act when they act as providers or deployers of an AI system? | Does the AI Act apply to EU institutions and agencies when they act as providers or deployers of AI? |

## Provenance of the synthetic suite

The synthetic suite was generated with `ragwatch eval synth --seed 20260930`. Ollama `qwen3:8b` writes one question per sampled chunk, and a second prompt checks that the chunk answers it. The suite was then edited by hand, so `eval synth` reproduces the generated draft, not the committed file. The manual edits are:

1. 2026-09-30, spot check of 20 questions: 5 questions were revised and their labels kept. synthetic-044 was revised again on 2026-10-02.

   | ID | Generated draft | Revised question |
   |---|---|---|
   | synthetic-035 | Can a third country's data protection level be periodically reviewed by the Commission every four years? | How often must an adequacy decision about a third country provide for periodic review? |
   | synthetic-044 | What confidentiality obligations apply to information obtained by national public authorities under this provision? | Which article's confidentiality obligations govern information obtained by national public authorities under this provision? |
   | synthetic-071 | Can an AI system be used to support judicial decision-making in interpreting legal facts and applying the law? | Which judicial AI systems fall within the listed high-risk use cases? |
   | synthetic-080 | Can AI systems be used to monitor students' behavior during tests in educational institutions? | Which student test-monitoring AI systems are listed among high-risk education use cases? |
   | synthetic-082 | Can AI systems be used to assess health risks posed by individuals entering a Member State's territory? | Which border-control AI systems for assessing health risk are listed as high-risk uses? |

2. 2026-10-02, this round: 45 synthetic rows, which are 38 audit items, synthetic-002 and synthetic-041, and the 5 consistency rows (001, 009, 034, 049, 087). Labels changed in 27 rows (003, 007, 016, 017, 019, 025, 029, 032, 053, 055, 057, 058, 063, 072, 077, 078, 083, 084, 088, 089, 090, 092, 093, 094, 096, 097, 099). The question changed in 21 rows (001, 002, 009, 017, 034, 036, 041, 044, 047, 049, 059, 060, 061, 062, 063, 075, 078, 079, 087, 095, 098).
3. 2026-10-02, review of those corrections: synthetic-044 gained the label AI Act Art. 78(1); its question is unchanged.

The answerability prompt was run again on the 21 rewritten synthetic questions. It accepts 16 and rejects 5: synthetic-036, -044, -062, -078 and -095. In each of the 5, the corrected question names context that the source chunk text does not contain: the derogation (036), the authority (044), the act the chunk belongs to (062, 095), or the procedure that the chunk only points to (078, whose answer labels were added for that reason). The same prompt accepts the defective original question of all 5 rows. These rows are kept on the audit's judgment.
