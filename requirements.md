# Reread or Rewrite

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

For two passages, display one score per metric. For three or more, show a labelled matrix for each metric. Calculate each pair once and mirror its score across the diagonal. With three passages A, B and C, the pairs are A–B, A–C and B–C.

| Proposed metric | Calculation | What a higher score means |
| --- | --- | --- |
| Vocabulary overlap | Jaccard similarity of the sets of distinct words. Divide the number shared by the number present in either passage. | More of the vocabulary is shared. |
| Word frequency similarity | Cosine similarity of word count vectors aligned to the same vocabulary. Include a zero for a word absent from one passage. | The passages use words in more similar proportions. |
| Phrase overlap | Jaccard similarity of distinct sequences of the same length, using the same sequence rules in both passages. | More exact word sequences are shared. |

Display each score separately as a percentage. If a passage lacks the words or eligible phrases required by a metric, show **N/A** and explain why. Reserve **0%** for a valid comparison with no overlap. The scores describe wording and usage. They do not establish shared meaning, quality or authorship.

**Worked example.** “Cats chase mice” and “Cats chase birds” share two distinct words out of four, giving **50% vocabulary overlap**. If comparing two-word phrases, they share “cats chase” out of three distinct phrases, giving **33.3% phrase overlap**.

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
| Similarity | Python sets and scikit-learn | Calculate Jaccard overlap and cosine similarity. |
| Persistence | Django ORM and SQLite locally | Store accounts, runs, passages and result data across restarts. Consider PostgreSQL for a shared deployment. |
| Testing | pytest and pytest-django | Verify analysis functions, page behaviour, database operations and account isolation. |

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

Work through the phases in order. Each checkpoint describes a working result that can be demonstrated before moving on. Add tests alongside the functions they cover.

| Phase | Work | Checkpoint |
| --- | --- | --- |
| 1. Set up the environment | Open the existing repository in VS Code. Create a virtual environment, record dependencies, install the English model and configure Git exclusions. | A fresh environment can run Python, load the model and start the test runner using the README. |
| 2. Create the project | Create the Django project, accounts and comparisons apps, analysis package and test folders. Apply initial migrations. | Django’s system check passes and the local development server starts. |
| 3. Define text processing | Record the counting rules in `docs/metrics.md`. Implement tokenisation, sentence and paragraph boundaries, word normalisation and match positions. | Example passages containing contractions, punctuation and line breaks produce expected words and sentences. |
| 4. Calculate basic statistics | Implement length, vocabulary, repetition, punctuation and relative frequency calculations. | The comma example in section 3.2 passes, including conversion between both units. |
| 5. Analyse language and phrases | Add adjective counts, selected word groups, predefined patterns and repeated word sequences. | Matching positions point to the correct parts of the original text, including repeated matches. |
| 6. Compare passages | Implement all three similarity metrics, distinct pair generation and unavailable results. | Hand-calculated examples agree with the scores. Three passages produce exactly three unique pairs. |
| 7. Assemble the pipeline | Combine the analysis functions behind one Python entry point. Define the result format and analysis version. | A terminal call with two or more texts returns a complete result without a browser or database. |
| 8. Build the screens | Create Home and Results with sample data. Add responsive passage entry, optional metadata, live counts, validation and clear controls. | A user can move from two to four passages without losing input and inspect a sample comparison. |
| 9. Connect the engine | Submit the form to Django, call the pipeline and render real results. Add rate switching, explanations and match highlighting. | The same inputs produce the same numbers in the browser and terminal. Invalid inputs remain editable. |
| 10. Save and retrieve runs | Add Run and Passage models, migrations and a history list. Use a local test account as the owner while building the pages. | A completed run survives a server restart. Reopening it leaves the history count unchanged. |
| 11. Complete account access | Build sign-up, login and logout. Connect each operation to the signed-in account and test with two or three users. | A second account cannot access the first account’s data through the UI or a direct request. |
| 12. Finish run management | Add search, date sorting, rename, delete, new run, duplicate and the agreed settings. | Editing a duplicate leaves the source intact. A successful comparison adds one new entry. |
| 13. Verify the local release | Run the acceptance checks below, refine the layout, test keyboard navigation and document setup and usage. | A fresh checkout can reproduce the complete workflow using the README. |
| 14. Optional deployment | Select a host and persistent database, configure production settings and backups, and migrate any data that should be retained. | A deployed test account can save and reopen a run after a restart. Verify a backup can be restored. |

**Milestones.** Phase 7 delivers a standalone analysis engine. Phase 9 delivers a working browser comparison. Phase 13 completes the local application with private saved history. Deployment is a separate decision.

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