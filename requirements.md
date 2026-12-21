**Purpose of the application**

The application allows users to compare multiple passages of text to explore differences in word usage and writing style.

Users can optionally label passages according to how they were produced, allowing them to compare examples of human writing, AI writing, and mixed writing. These labels are supplied by the user; the application does not determine whether a passage was written by AI.

**1\. Entering passages**

* Users can enter multiple passages into separate text boxes.  
* Users can add or remove text boxes, with at least two passages required for a comparison.  
* Users can give each passage a name, such as “Original draft” or “Revised version”.  
* Users can optionally assign each passage a category, such as:  
  * AI generated  
  * Human written  
  * AI generated and paraphrased by a human  
  * Human written and edited using AI  
  * Mixed human and AI writing  
  * Other / Unspecified  
* Users can optionally add a note describing how a passage was produced.

**2\. Comparing passages**

* Users can press a **Compare** button to analyse the entered passages.  
* The application provides multiple measures that describe differences in wording and writing style.  
* Possible measures include the following. The exact selection and calculation methods will be decided later.

| Area | Possible measures |
| ----- | ----- |
| Text length | Word count, sentence count, paragraph count |
| Sentence structure | Average sentence length and variation in sentence length |
| Vocabulary | Vocabulary variety, average word length, frequently used words |
| Repetition | Repeated words and phrases within each passage |
| Wording overlap | Words and phrases shared between passages |
| Writing habits | Punctuation usage and use of selected types of words, such as pronouns or connecting words |

* The method for comparing more than two passages will be decided later, such as comparing every pair or comparing passages against a selected reference.

**3\. Viewing results**

* Users can view the measurements for each passage alongside one another.  
* Results clearly identify passages using their names and optional categories.  
* Each metric includes a short explanation of what it measures and how to interpret it.  
* Where appropriate, results show shared words, distinctive words, or repeated phrases to make the differences easier to understand.  
* The exact layout and use of tables, charts, and text highlighting will be decided during interface sketching.

**4\. Comparison history**

* Users can view a list of their previous comparison runs.  
* Each run records the date and time, input passages, passage names, optional labels and notes, and analysis results.  
* Users can open a previous run to review its inputs and results.  
* The history interface can take inspiration from the list of pipeline executions in SageMaker.

**5\. User accounts**

* Users can register, log in, and log out.  
* Each user can access their own comparison history.  
* The initial version will support username and password login.  
* Google sign-in may be added later.

**Suggested development order**

1. Build text entry and comparison for two passages using a small initial set of metrics.  
2. Build the results view with explanations of those metrics.  
3. Support additional passages, passage names, optional categories, and notes.  
4. Save comparison runs and build the history view.  
5. Add accounts and associate saved runs with their owners.  
6. Refine the interface and expand the available analysis.

**Decisions to make next**

* Which metrics belong in the first version?  
* How should comparisons involving three or more passages work?  
* What passage lengths and languages will initially be supported?  
* How should the results be presented so users can understand the differences?  
* Should users be able to name, delete, or rerun saved comparisons?





# New changes decided

## User flow

```mermaid
flowchart TD
    L["Login page"] -->|Sign up| S["Create account"]
    S -->|Account created| L
    L -->|Successful login| H["Home page"]
    H -->|New comparison| P["Choose and enter passages"]
    P -->|Compare| C["Analyse passages"]
    C -->|Success| A["Save completed run"]
    A --> R["Results page"]
    H -->|Runs| B["Completed runs"]
    B -->|View saved run| R
    R -.->|New run| H
    R -.->|Duplicate run| H
```

The solid arrows show how users reach Results. The dotted arrows show how they can start another comparison. **New run** opens Home with two empty passages. **Duplicate run** opens Home with an editable copy of the selected run’s inputs.

## Additional functional requirements

### 1. Login and sign-up

- The landing page provides username and password fields, a **Show/Hide password** control, a **Log in** button and a **Sign up** link.
- New users return to the login page after creating an account. Successful login opens Home. If login fails, the page displays an error and lets the user try again.
- Home displays the user’s name and provides access to **Runs**, **Settings** and **Log out**. Logging out returns the user to the login page.
- During development, use two or three test accounts to verify that each user can access only their own runs.

### 2. Home page and passage entry

- Start with two text boxes. Users can change the number of passages, with a minimum of two. Keep existing entries when adding boxes. Ask for confirmation before removing a box that contains user input.
- Give each passage an optional name, category and note. Use **Text 1**, **Text 2** and so on for unnamed passages. Default the category to **Unspecified**.
- Categories describe how users say each passage was produced. They have no effect on scores. The application does not infer authorship or AI use.
- Display a live word count for each passage and let users optionally name the entire run.
- Provide a **Clear** action to reset the form. Ask before discarding entered text.
- When the user selects **Compare**, check that each selected box contains text. If a box is empty or contains only spaces, identify it and preserve the other inputs.
- On larger screens, use two columns for two or four passages and three columns for three, five or six passages. Wrap additional passages onto a new row and stack the boxes on narrow screens.

### 3. Results page

Show passage names and user-supplied categories above the corresponding columns. Explain what each metric measures, what its units are and how to interpret the result.

#### A. General statistics and word use

- Show word, character, sentence and paragraph counts, average word length, average sentence length in words and variation in sentence length.
- Show the number of distinct words and distinct adjectives in each passage. List frequently used words and their counts.
- Identify words shared by the selected passages and words found in only one passage. Keep these lists separate from the most frequent words within each passage.

#### B. Punctuation and relative frequency

- Count full stops, commas, colons, semicolons, question marks, slashes, em dashes and parentheses separately.
- For occurrences of words, phrases, sentence patterns and punctuation, let users switch between raw counts, occurrences per 25 words and occurrences per 10 words. Use the same unit across all passages.
- Calculate the relative frequency as `occurrences ÷ total words in the passage × selected unit`. Show the raw count and passage length alongside the rate so users can judge how much text it represents.
- Keep totals, distinct word counts, averages and similarity scores in their original units.

For example, a passage with 4 commas in 50 words and one with 8 commas in 100 words both use 2 commas per 25 words. Changing the unit changes the scale of the result. A single extra comma can still have a large effect in a short passage.

#### C. Phrases and sentence patterns

- Count predefined phrases such as “rather than” and sentence patterns such as “It’s not X, it’s Y”, where X and Y can vary.
- Automatically identify repeated sequences of words within each passage and show which sequences also appear in other passages.
- Use one row per phrase or pattern and one column per passage. Show zero where a pattern is absent.
- Let users select a count to highlight matching occurrences in the original passage.

#### D. Similarity between passages

Compare every distinct pair of passages. For two passages, show one score per metric. For three or more, show a labelled comparison matrix for each metric so users can see which pairs are most alike.

| Proposed initial metric | What it compares |
| --- | --- |
| Vocabulary overlap | The proportion of distinct words shared by both passages out of all distinct words in either passage |
| Word frequency similarity | How closely the two passages follow the same pattern of relative word use |
| Phrase overlap | How many distinct word sequences the passages share relative to all distinct sequences in either passage |

Display each score separately with an explanation of what a higher value means. Show **N/A** with a reason when there is too little text to calculate a metric. Sentence length distributions, punctuation habits and grammatical patterns are candidates for additional similarity scores. Exact formulas and phrase lengths remain open for review.

### 4. Completed runs and history

- Save each successful comparison automatically with its run name, date and time, passage count, original passages, passage names, categories, notes and results. Use the date and time as a fallback name.
- List the signed-in user’s runs with the run name, date and time, passage count, status and available actions. Support searching by name and sorting by date.
- Let users view, rename, duplicate or delete a saved run. Opening a run displays its saved inputs and results without repeating the analysis or adding another history entry.
- Make **New run** and **Duplicate run** available on Results. Also allow duplication directly from Completed Runs.
- Duplicating a run copies its passage count, texts, names, categories and notes into Home. Users can edit these inputs and give the copy a new run name. The original run stays unchanged.
- A duplicate becomes a separate history entry only after the user selects **Compare** and the analysis succeeds. Leaving the draft creates no entry.