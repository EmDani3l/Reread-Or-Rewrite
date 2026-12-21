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