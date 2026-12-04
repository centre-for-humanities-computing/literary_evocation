"""
Redact the copyrighted English source texts (Hemingway, "The Old Man and the Sea";
Plath, "Ariel") from the public data files, keeping all scores and row keys.

- Full-text originals are copied once to data/private_full_text/ (gitignored).
- SENTENCE / SENTENCE_ENGLISH are replaced with REDACTED for prose and poetry rows.
- SENTENCE_LENGTH (nltk wordpunct tokens, as in analysis.py) is stored so the
  analysis still runs on the redacted data.
- TEXT_ID names the individual text: 'hemingway' for prose, the poem title for Plath.

Run from the repo root:  python data/data_cleaning/redact_english_texts.py
Texts can be restored by joining the private copy on the row keys.
"""
import json
import os
import shutil

import nltk

REDACTED = '[REDACTED]'
PRIVATE_DIR = 'data/private_full_text'
FILES = {
    'data/fiction4_data.json': None,         # has CATEGORY
    'annotation/fiction_2.json': None,       # has CATEGORY
    'annotation/plath_data.json': 'poetry',  # Plath only, no CATEGORY column
}
TEXT_COLS = ['SENTENCE', 'SENTENCE_ENGLISH']


def n_tokens(s):
    return len(nltk.wordpunct_tokenize(str(s).lower()))


def is_title(s):
    return isinstance(s, str) and s.strip().isupper()


os.makedirs(PRIVATE_DIR, exist_ok=True)

for path, fixed_cat in FILES.items():
    backup = os.path.join(PRIVATE_DIR, os.path.basename(path))
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    # always work from the full-text copy, so the script can be rerun
    with open(backup, 'r') as f:
        data = json.load(f)

    keys = list(data['SENTENCE'].keys())
    cat = data['CATEGORY'] if fixed_cat is None else {k: fixed_cat for k in keys}

    data.setdefault('SENTENCE_LENGTH', {})
    data.setdefault('TEXT_ID', {})
    current_poem = None
    n_red = 0
    for k in keys:  # keys are in corpus order; poem titles precede their lines
        s = data['SENTENCE'][k]
        data['SENTENCE_LENGTH'][k] = n_tokens(s)
        c = cat[k]
        if c == 'poetry':
            if is_title(s):
                current_poem = s.strip().title()
            data['TEXT_ID'][k] = current_poem
        elif c == 'prose':
            data['TEXT_ID'][k] = 'hemingway'
        else:
            data['TEXT_ID'][k] = data.get('id', {}).get(k)
        if c in ('prose', 'poetry'):
            for col in TEXT_COLS:
                if col in data:
                    data[col][k] = REDACTED
            n_red += 1

    with open(path, 'w') as f:
        json.dump(data, f)
    print(f'{path}: redacted {n_red} of {len(keys)} rows')
