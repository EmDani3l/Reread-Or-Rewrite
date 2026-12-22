# Reread-Or-Rewrite
Is a text reread or rewritten?

Started as of 21/12/2026

I wanted to make this little project of my own to see what can be done with basic NLP (Natural Language Processing)
Since AI has become so widespread and mainstream now, I just wanted to know how much human writing can look different from AI produced text.
Though there are definitely instances of patterns which can be observed just by looking to know that there are signs of AI writing, I was curious to see how my own writing or others' writing could change in terms of how they sounded or how different it could end up being.

As of first writing this, I am still not too sure how exactly I will implement everything, since text processing is still a lot more probabilistic as comapred to comparing pure numbers and vectors.


## Development environment

### Technology stack

- Python 3.13
- Django 5.2 LTS
- HTML, CSS and JavaScript
- Django Templates
- spaCy
- scikit-learn
- SQLite
- pytest and pytest-django

### Local setup (Windows PowerShell)

Clone the repository.

```powershell
git clone https://github.com/EmDani3l/Reread-Or-Rewrite.git
Set-Location Reread-Or-Rewrite
```

Create and activate a virtual environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies.

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the English language model was not installed through
requirements.txt, download it separately.

```powershell
python -m spacy download en_core_web_sm
```

Verify the installation.

```powershell
python -m pip check
python -m django --version
python -m pytest --version
python -c "import spacy; spacy.load('en_core_web_sm'); print('Model loaded successfully')"
```