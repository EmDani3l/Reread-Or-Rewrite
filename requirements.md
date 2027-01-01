# Reread or Rewrite

**Phase 3 complete · Preprocessing 1.0.0**

[Preprocessing reference](docs/preprocessing.md) covers the run API, validation,
warnings, versioning, consistency checks and benchmarks. Phase 4 adds descriptive
statistics using these prepared passages. The full scoring pipeline follows in Phase 7.

**Application requirements and development plan · Version 1**

Reread or Rewrite helps users compare the wording and writing style of two or more passages. A user can see how a revision changed sentence length, which phrases carried over, and where particular writing habits appear in the original text.

A **run** is one completed comparison, including the original passages and the results calculated at that time. A **draft** is an editable set of inputs that has yet to be compared.

Users can record how each passage was written. The application never infers authorship or AI use. Changing a name, category or note must leave every analysis result unchanged.

[User flow](#1-user-flow) · [Screens](#2-screens-and-actions) · [Analysis](#3-text-analysis) · [Architecture](#4-technical-design) · [Storage](#5-saved-data) · [Build order](#6-development-sequence) · [Acceptance checks](#7-acceptance-checks) · [Open decisions](#8-open-decisions-and-later-work)

## 1. User flow

```mermaid
flowchart TD
    L["Login page"] -->|Sign up| S["Create account"]
    S -->|Account created| L
    L -->|Log in| H["Home"]
    H -->|New comparison| P["Enter passages"]
    P -->|Compare| C["Analyse text"]
    C -->|Success| A["Save run"]
    A --> R["Results"]
    H -->|Runs| B["Completed runs"]
    B -->|View run| R
    R -.->|New run| H
    R -.->|Duplicate run| H
```

The solid arrows show the two ways to reach Results. The dotted arrows return the user to Home. **New run** opens a blank form. **Duplicate run** opens an editable copy.

For example, a student compares an original essay with a revised draft. Later, they reopen the run, duplicate it and add a third revision. After they select **Compare**, the history contains the original two-passage run and a second run with all three passages.

## 2. Screens and actions

### 2.1 Login and sign-up

- The landing page provides username and password fields, a **Show/Hide password** control, **Log in** and a **Sign up** link.
- Registration accepts a username, password and password confirmation. Explain any validation errors and return the user to Login after successful registration.
- Successful login opens Home. Failed login leaves the user on the form with an error and a way to try again.
- Show the signed-in username and provide navigation to **Home**, **Runs**, **Settings** and **Log out**. Logging out ends the session and returns the user to Login.

### 2.2 Home and passage entry

| Control | Behaviour |
| --- | --- |
| Run name | Optional. Use the creation date and time if left blank. |
| Number of passages | Start at two. Allow users to add or remove passages, keeping at least two. Preserve existing inputs and confirm before discarding a populated box. |
| Passage name | Optional. Use **Text 1**, **Text 2** and so on when blank. Keep the passage order visible even when names are identical. |
| Category | Optional. Default to **Unspecified**. Allow the same category on multiple passages. |
| Note | Optional free text describing the passage or how it was produced. |
| Passage text | Provide a separate text box and live word count for every passage. Preserve original spelling, punctuation and line breaks. |
| Clear | Confirm before discarding entered content, then reset to two empty boxes. |
| Compare | Validate all selected passages together, run the analysis and save the completed comparison. |

**Category choices** include Unspecified, Human written, AI generated, AI generated and paraphrased by a human, Human written and edited using AI, Mixed human and AI writing, and Other.

On wide screens, use two columns for two or four passages and three columns for three, five or six. Wrap additional passages into further rows. Stack the boxes on narrow screens. The layout examples leave the maximum passage count open.

**Validation and recovery**

- Flag each empty or whitespace-only box beside its input. Validate again on the server, preserve entered content and let the user correct the form.
- Indicate that a comparison is in progress and prevent repeated submissions while it runs.
- If analysis or saving fails, explain that the run was not saved, keep the inputs available for retry and leave no partial history entry.
- If only one metric cannot be calculated, show **N/A** with a reason and save the other results.

### 2.3 Results

- Show the run name, date and time. Display passages in input order with names and optional categories above their columns. Let users review the original texts and notes.
- Group results into general statistics, word use and punctuation, phrases and sentence patterns, and pairwise similarity. Explain each metric, its unit and how to interpret high or low values.
- Keep row headings and passage names identifiable when a wide table scrolls. Provide text or numbers for any differences also shown through colour.
- Let users change frequency units and inspect matching text without creating a run. Offer **New run**, **Duplicate run** and **Completed runs**.

### 2.4 Completed runs

List only the signed-in user’s runs. Show the run name, date and time, passage count, status and available actions. Start with the newest run, allow sorting in either date order and support searching by run name. For an empty history, provide a link to start a comparison.

| Action | Effect on saved data |
| --- | --- |
| View | Open the stored passages and results. Refreshing or revisiting the page must never repeat the analysis or add a history entry. |
| Rename | Change the run title while preserving its inputs, results and creation time. |
| Duplicate | Copy the passage count, order, texts, names, categories and notes into Home. Allow a new run name and edits. Save a separate run only after a successful comparison. |
| Delete | Ask for confirmation, then remove the selected run, its passages and its results. Keep any independent copies. |

Users can duplicate from either Results or Completed Runs. Leaving a duplicated draft without comparing it has no effect on history.

### 2.5 Settings

**Proposed first setting.** Let users choose their default frequency display for future visits. Start with raw counts. A temporary change on Results applies to that view and leaves the saved analysis unchanged.

## 3. Text analysis

The engine first analyses each passage separately. It then compares every distinct pair using the same counting rules. Preserve the original text and the positions of matches so users can inspect the evidence behind a count.

### 3.1 Passage measurements

| Area | What the user sees |
| --- | --- |
| Length | Word, character, sentence and paragraph counts, plus average word length in characters. |
| Sentence structure | Average sentence length in words and the variation in sentence length. Use standard deviation as the proposed measure of variation. |
| Vocabulary | Distinct words, distinct adjectives, and frequently used words with counts. |
| Word choice | Words shared by all passages, words found in only one passage, and counts in each passage for words shared by a subset. |
| Writing habits | Frequencies of selected word groups such as pronouns and connecting words. |
| Punctuation | Separate counts for full stops, commas, colons, semicolons, question marks, slashes, em dashes and parentheses. |

### 3.2 Raw counts and relative frequencies

Users can switch between **raw counts**, **per 10 words** and **per 25 words**. Apply the same unit to all passages for word, phrase, pattern and punctuation occurrences.

`Rate = occurrence count ÷ word count × selected unit`

| Passage | Words | Commas | Per 10 words | Per 25 words |
| --- | ---: | ---: | ---: | ---: |
| Original | 50 | 4 | 0.8 | 2 |
| Revision | 100 | 8 | 0.8 | 2 |

The revision has twice as many commas but uses them at the same rate. Keep the underlying counts and word totals visible, especially for short passages. Show **N/A** for a rate with a zero denominator. Keep totals, distinct counts, averages and similarity scores in their own units.

### 3.3 Phrases and sentence patterns

- **Predefined matches** count phrases such as “rather than” and patterns such as “It’s not X, it’s Y”, where the words in X and Y vary.
- **Automatic discovery** finds repeated sequences of consecutive words within a passage and identifies sequences shared across passages, including those that occur only once in each.
- Give each phrase or pattern one row, with a count for every passage. Show zero for an absent match. Selecting a positive count highlights the matching occurrences in the original passage.

### 3.4 Similarity between passages

For two passages, display one score per metric. For three or more, show a labelled matrix for each metric. Calculate each pair once. Mirror Jaccard and cosine across the diagonal. Show coverage from each row to each column. With three passages A, B and C, the pairs are A–B, A–C and B–C.

| Metric | Calculation | What a higher score means |
| --- | --- | --- |
| Vocabulary overlap | Jaccard similarity of the sets of distinct words. Divide the number shared by the number present in either passage. | More of the vocabulary is shared. |
| Word frequency similarity | Cosine similarity of word count vectors aligned to the same vocabulary. Include a zero for a word absent from one passage. | The passages use words in more similar proportions. |
| Phrase overlap | Jaccard similarity of distinct sequences of the same length, using the same sequence rules in both passages. | More exact word sequences are shared. |
| Phrase frequency similarity | Cosine similarity of raw counts at the same phrase length. | Shared sequences occur in more similar proportions. |
| Directional coverage | Divide shared distinct keys by the number of distinct keys in the source passage. | More source words or phrases are retained. |

Use wording and content for vocabulary. Use wording and normalised views for phrases. Report each configured length separately, defaulting to 2–5 words within the supported range of 2–10. Keep stop words and respect sentence, punctuation and exclusion boundaries. Count all eligible starts, including overlaps.

Display each score separately as a percentage. If a passage lacks the words or eligible phrases required by a metric, show **N/A** and explain why. Reserve **0%** for a valid comparison with no overlap. The scores describe wording and usage. They do not establish shared meaning, quality or authorship.

**Worked example.** “Cats chase mice” and “Cats chase birds” share two distinct words out of four, giving **50% vocabulary overlap**. If comparing two-word phrases, they share “cats chase” out of three distinct phrases, giving **33.3% phrase overlap**.

### 3.5 Numerical preprocessing and recognition

The application identifies numerical expressions independently of
the vocabulary comparison process.

Supported numerical categories include:

- Digit-based integers and decimals.
- Signed numbers, currencies and percentages.
- English cardinal numbers.
- Dates and clock times.
- Fractions and ratios.
- Ordinary numerical ranges.
- Mixed numerical expressions.
- Mixed numerical ranges.
- Ambiguous numerical constructions.

Recognised numerical expressions preserve the original text,
character positions and supported formatting information.

Complete numerical expressions are counted once. Their individual
components and endpoints remain available for detailed formatting
measurements.

Numerical content is excluded from both wording and content-word
similarity calculations while preserving original written word counts.

Numerical exclusions break exact phrase sequences.

External written range connectors remain eligible for linguistic
analysis.

The application records uncertain numerical interpretations separately
and avoids applying unsupported numerical assumptions.

Numerical recognition rules, processing priority, exclusions and known
limitations are documented in
[docs/number-recognition.md](docs/number-recognition.md).

Numerical formatting measurements are defined in
[docs/metrics.md](docs/metrics.md).

## 4. Technical design

Build one Django application with a separate Python analysis package. The package should accept plain text and return structured results so it can be tested from the terminal before the pages or database are ready.

### 4.1 Proposed tools

| Component | Tools | Responsibility |
| --- | --- | --- |
| Development | VS Code, Git, GitHub, Python virtual environment and pip | Edit code, track changes and isolate project dependencies. |
| Frontend | HTML, CSS, JavaScript and Django Templates | Render forms and tables, manage passage boxes, update live counts, change units and highlight matches. |
| Backend | Python and Django 5.2 LTS | Handle routes, forms, validation, sessions, ownership checks, analysis calls and page rendering. |
| Text processing | spaCy with the English `en_core_web_sm` pipeline | Split text into tokens and sentences, identify parts of speech and locate patterns. |
| Counts and statistics | Python `collections.Counter`, `statistics`, `re`, sets and `itertools` | Count occurrences, measure sentence lengths, match patterns and enumerate passage pairs. |
| Similarity | Python standard library and sparse frequency indexes | Calculate Jaccard, cosine and directional coverage for vocabulary and phrases. |
| Persistence | Django ORM and SQLite locally | Store accounts, runs, passages and result data across restarts. Consider PostgreSQL for a shared deployment. |
| Testing | Python `unittest` for analysis, pytest and pytest-django for planned web tests | Verify analysis functions, page behaviour, database operations and account isolation. |

### 4.2 From submission to saved results

1. **Submit.** The browser sends the ordered passages and their metadata to Django. Django checks the session and validates the form.
2. **Analyse.** Django passes only the ordered texts to `analysis.pipeline.compare(passages)`. The engine prepares each passage once, computes its measurements and then calculates the pairwise scores.
3. **Return.** The engine returns per-passage measurements, match positions, pairwise results and reasons for unavailable metrics. Use passage positions as references so repeated names cannot overwrite results.
4. **Save.** Django assigns the signed-in owner, adds the analysis version and saves the run, passages and results in one database transaction.
5. **Display.** Redirect to the saved run’s Results page. Django loads the run for its owner and renders the tables. Refreshing the page repeats only this read.
6. **Reopen.** Selecting a historical run uses the same Results page and stored data. A newly duplicated comparison uses the current analysis version.

### 4.3 Proposed repository layout

| Path | Responsibility |
| --- | --- |
| `config/` and `manage.py` | Django configuration, project routing and management commands. |
| `accounts/` | Registration, login, logout and account preferences. |
| `comparisons/` | Forms, views, routes, run and passage models, and database migrations. |
| `analysis/preprocessing.py` | Shared word and sentence rules, normalised text and positions in the original. |
| `analysis/passage.py` | Shared immutable passage models, written words, numerical summaries and original character positions. |
| `analysis/words.py` and `normalisation.py` | Written word extraction, comparison forms and spelling normalisation. |
| `analysis/references.py` and `validation.py` | Reference recognition, input validation and passage warnings. |
| `analysis/numbers.py` and `special_numbers.py` | Ordinary numerical expressions, dates, times, fractions and ratios. |
| `analysis/ranges.py` | Ordinary numerical range recognition. |
| `analysis/mixed_numbers.py` | Mixed numerical components and grouped numerical expressions. |
| `analysis/mixed_ranges.py` | Mixed numerical ranges, inheritance, ambiguity and passage scanning. |
| `analysis/numerical_preprocessing.py` | Consolidated numerical preprocessing, recognition priority, overlap resolution and vocabulary exclusions. |
| `docs/number-recognition.md` | Numerical grammar, supported formats, exclusions, counting conventions and limitations. |
| `analysis/statistics_metrics.py`, `vocabulary.py`, `punctuation.py` | Passage measurements and frequencies. |
| `analysis/phrases.py`, `grammar.py`, `similarity.py` | Phrase discovery, grammatical features and pairwise scores. |
| `analysis/pipeline.py` | Coordinate the analysis and return one structured result. |
| `templates/` and `static/` | Shared layout, page templates, styles and browser scripts. |
| `tests/` | Analysis tests, Django integration tests and example passages. |
| `requirements.md` and `docs/metrics.md` | Product requirements and detailed metric definitions with examples. |
| `README.md`, `requirements.txt` and `.gitignore` | Setup instructions, Python dependencies and exclusions for local files. |

## 5. Saved data

One user can own many runs. Each successful run contains at least two ordered passages and one saved set of results.

| Record | Stored information |
| --- | --- |
| User | Django account ID, username and Django-managed password hash. Link preferences to the account if implemented. |
| Run | Run ID, owner, name, creation timestamp, status, passage count, analysis version and structured results in a Django `JSONField`. |
| Passage | Passage ID, parent run, position, name, category, note and original text. Each position is unique within a run. |

- Store raw measurements and match positions with the results. Derive display rates from the saved counts so switching units never requires reprocessing.
- Record the analysis version whenever rules, model versions or formulas change. Keep earlier runs readable with their original scores.
- Restrict every list, view, rename, duplicate and delete request to the signed-in owner, including requests made directly by URL.
- Use Django authentication and form protections. Treat pasted passages as plain text, including when highlighting matches. Keep the local database, secrets, virtual environment and private test passages out of Git.

## 6. Development sequence

Development is organised into broad implementation phases.

Automated tests accompany each implemented feature. Completed
recognition rules should be revisited when integration tests or
real-world passages reveal specific issues.

### Phase 1 — Development environment

- Configure Git and GitHub.
- Configure VS Code and Python.
- Create the virtual environment.
- Install dependencies and the English spaCy model.
- Configure project exclusions.

### Phase 2 — Project foundation

- Create the Django project.
- Establish the application structure.
- Configure the initial database.
- Establish the independent analysis package.
- Configure automated testing.

### Phase 3 — Text preprocessing

| Stage | Responsibility |
| --- | --- |
| 3.1 | Establish preprocessing and comparison rules. |
| 3.2 | Implement shared passage models and original character positions. |
| 3.3 | Establish spaCy loading and linguistic token extraction. |
| 3.4 | Implement input validation, references and passage warnings. |
| 3.5 | Implement written word extraction, normalisation and numerical recognition. |
| 3.5A | Implement individual mixed numerical range endpoints. |
| 3.5B | Implement scale inheritance, currency compatibility and ambiguity resolution. |
| 3.5C | Implement range connectors, arithmetic exclusions and complex endpoints. |
| 3.5D | Implement full passage scanning and numerical overlap filtering. |
| 3.5E | Consolidate numerical preprocessing, passage integration and documentation. |
| 3.6 | Complete linguistic preprocessing and spaCy integration. |
| 3.7 | Assemble the complete preprocessing pipeline and regression tests. |

Phase 3 should produce a consistent ProcessedPassage containing
original text, written words, numerical information, sentences,
paragraphs, linguistic tokens, punctuation and eligible vocabulary
terms.

### Phase 4 — Descriptive statistics and writing-style metrics

- Word, character, sentence and paragraph counts.
- Average sentence and word length.
- Vocabulary diversity.
- Word frequency and repetition.
- Punctuation preferences.
- Numerical writing conventions.
- Contraction and spelling preferences.
- Grammatical category measurements.
- Relative frequencies per 10 or 25 words.

### Phase 5 — Vocabulary, phrases and similarity analysis

- Wording overlap.
- Content-word overlap.
- Word frequency similarity.
- Repeated phrases and predefined sentence patterns.
- Pairwise comparisons between passages.
- Original matching positions.
- Unavailable score handling.
- Consolidated analysis pipeline.
- Analysis result structure and versioning.

### Phase 6 — Backend integration and persistence

- Connect the analysis engine to Django.
- Implement run and passage models.
- Store original text, metadata and analysis results.
- Implement database migrations.
- Maintain analysis versions.
- Establish account ownership and transaction boundaries.

### Phase 7 — Frontend implementation

- Passage input interface.
- Dynamic passage selection.
- Optional passage names and categories.
- Comparison submission.
- Results tables and visualisations.
- Highlighting matched text.
- Relative frequency switching.
- Responsive layout and accessibility.
- Integration with the live analysis engine.

### Phase 8 — Authentication and run management

- Account registration and authentication.
- Login and logout.
- User-specific comparison history.
- Viewing and reopening completed runs.
- Search, sorting, renaming and deletion.
- Duplicating previous runs.
- User preferences and settings.
- Account isolation and access control testing.

### Phase 9 — Application integration and release

- End-to-end application testing.
- Regression testing.
- Performance evaluation.
- Accessibility and usability improvements.
- Error handling and recovery.
- Documentation and installation instructions.
- Final local release acceptance checks.
- Optional deployment and production configuration.

### Development milestones

| Milestone | Expected outcome |
| --- | --- |
| Phase 3 | Complete and reusable text preprocessing system. |
| Phase 5 | Standalone analysis engine supporting passage comparisons. |
| Phase 6 | Persistent backend capable of storing analysis results. |
| Phase 7 | Functional browser-based comparison application. |
| Phase 8 | Account-based application with private comparison history. |
| Phase 9 | Tested application ready for local release and optional deployment. |

## 7. Acceptance checks

Use these scenarios to verify the first local release.

- [ ] **First visit.** Create an account, log in, see an empty history and open Home with two empty passages.
- [ ] **Editing.** Add a third passage, cancel its removal and confirm that all text and metadata remain. Submit a blank box and verify that only the invalid box is flagged.
- [ ] **Label independence.** Compare the same passages with different categories, names and notes. All measurements and similarity scores stay the same.
- [ ] **Frequencies.** Switch between raw counts, per 10 and per 25 words. Check the values in section 3.2 and confirm the run count stays unchanged.
- [ ] **Phrase inspection.** Select a repeated phrase and verify that the highlighted occurrences match its count in each passage.
- [ ] **Similarity.** Verify the worked example, identical texts, disjoint vocabulary, insufficient text and a three-passage matrix. Swapping the passage order preserves each pair’s score.
- [ ] **Recovery.** Simulate a failed save. The user can retry with their inputs intact and no incomplete run appears.
- [ ] **Persistence.** Restart the server, log in, search for a run and reopen it. Check that the saved results remain unchanged after an analysis version update.
- [ ] **Duplication.** Abandon one duplicate, then edit and compare another. Only the completed copy appears as a new run. Renaming or deleting it leaves the original intact.
- [ ] **Privacy.** Use a second account to try viewing, renaming, duplicating and deleting another user’s run. Each attempt fails without exposing the passages. Log out and verify that private pages require login.
- [ ] **Usability.** Complete a comparison by keyboard and on a narrow screen. Read each metric alongside the correct passage name.

## 8. Open decisions and later work

The following defaults are proposals. Resolve them during the indicated phase and record the final rules so the UI, tests and calculations agree.

| Decision | Starting proposal | Resolve by |
| --- | --- | --- |
| Language and counting rules | Start with English. Preserve the source, compare words case-insensitively and keep common words. Define how contractions, hyphens, numbers, whitespace and abbreviations count. | Phase 3 |
| Sentence variation and punctuation | Use population standard deviation in words. Specify whether to count individual parenthesis marks or pairs. | Phase 4 |
| Phrase length and pattern rules | Start with consecutive two-word and three-word sequences within a sentence. Define overlap, punctuation boundaries, matching rules and the initial pattern list. | Phase 5 |
| Similarity definitions | Verify Jaccard and cosine on hand-worked examples. Report phrase lengths separately and define rounding and unavailable cases. | Phase 6 |
| Size limits | Time the pipeline on short and long examples before choosing maximum passage length and number of passages. Show the limits on Home. | Phase 8 |
| Settings | Begin with a preferred frequency unit. Decide whether additional preferences are useful. | Phase 12 |

Potential later additions include Google sign-in, more languages, and separate similarity measures for sentence length distributions, punctuation habits and grammatical patterns.