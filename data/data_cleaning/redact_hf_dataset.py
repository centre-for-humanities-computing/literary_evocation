"""
Redact the copyrighted English texts (Hemingway, Plath) in the Hugging Face
dataset chcaa/fiction4sentiment and purge them from the repo history.

What it does:
  1. Downloads the current parquet and keeps a full-text copy in
     data/private_full_text/fiction4sentiment_full.parquet (gitignored).
  1b. Drops 112 hymn rows that copy the line before them (same scores).
  2. Replaces `text` with [REDACTED] for org_lang == 'en' (prose + poetry).
  3. Adds columns, computed from the full text before redaction:
       sentence_id  stable row key (= the old __index_level_0__, = the row keys
                    in data/fiction4_data.json), for joining the texts back
       text_id      individual text: poem title for Plath, otherwise `id`
       n_words      whitespace-separated words
       n_tokens     nltk wordpunct tokens (the "No. words" in the README table)
  4. Uploads data + updated card, then squashes the repo history so the old
     texts can't be downloaded from earlier revisions.

Usage (from repo root; needs `huggingface-cli login` with write access to chcaa):
    python data/data_cleaning/redact_hf_dataset.py           # dry run, writes files locally only
    python data/data_cleaning/redact_hf_dataset.py --push    # upload + squash history
"""
import argparse
import os
import re

import nltk
import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download

REPO = 'chcaa/fiction4sentiment'
REDACTED = '[REDACTED]'
PRIVATE_DIR = 'data/private_full_text'
OUT_DIR = 'data/hf_upload'

# --- fill in before pushing -------------------------------------------------
LICENSE = 'cc-by-4.0'   # annotations + Danish texts; English texts are not included
CONTACT = 'Pascale Feldkamp (pascale.feldkamp@cas.au.dk)'
CHANGE_DATE = "2026-12"
# -----------------------------------------------------------------------------


def build_dataframe():
    # Always build from the private full-text copy of the ORIGINAL HF data (6,300 rows),
    # so the script can be rerun after the hub version has been redacted.
    full = os.path.join(PRIVATE_DIR, 'fiction4sentiment_full.parquet')
    if not os.path.exists(full):
        path = hf_hub_download(REPO, 'data/train-00000-of-00001.parquet', repo_type='dataset')
        df = pd.read_parquet(path)
        if (df['text'] == REDACTED).any():
            raise SystemExit(f'{REPO} is already redacted and {full} is missing; restore it first')
        os.makedirs(PRIVATE_DIR, exist_ok=True)
        df.to_parquet(full, index=False)
    df = pd.read_parquet(full)
    if (df['text'] == REDACTED).any() or len(df) != 6300:
        raise SystemExit(f'{full} is not the original full-text data')

    df = df.rename(columns={'__index_level_0__': 'sentence_id'})
    df = df.sort_values('sentence_id', key=lambda s: s.astype(int)).reset_index(drop=True)

    # Hymns: 112 rows are copies of the line right before them, with the same scores
    # (repeated refrain lines). Drop them, so each annotation appears once, as in the
    # fairy tales. Sentence IDs of the remaining rows don't change.
    key = df[['category', 'text', 'annotator_1', 'annotator_2', 'annotator_3']].astype(str).agg('|'.join, axis=1)
    copied = (df['category'] == 'hymns') & (key == key.shift())
    df = df[~copied].reset_index(drop=True)
    print(f'dropped {copied.sum()} copied hymn rows')

    df['n_words'] = df['text'].str.split().str.len()
    df['n_tokens'] = df['text'].apply(lambda x: len(nltk.wordpunct_tokenize(x.lower())))

    # Plath: poem titles are all-caps rows that precede each poem's lines
    text_id, poem = [], None
    for cat, t, i in zip(df['category'], df['text'], df['id']):
        if cat == 'poetry':
            if t.strip().isupper():
                poem = t.strip().title()
            text_id.append(poem)
        else:
            text_id.append(i)
    df['text_id'] = text_id

    en = df['org_lang'] == 'en'
    df.loc[en, 'text'] = REDACTED
    assert df.loc[df['category'].isin(['prose', 'poetry']), 'text'].eq(REDACTED).all()
    print(f'redacted {en.sum()} of {len(df)} rows; {df.loc[df.category == "poetry", "text_id"].nunique()} poems')

    cols = ['sentence_id', 'text', 'label', 'category', 'author', 'id', 'text_id', 'year', 'org_lang',
            'n_words', 'n_tokens', 'annotator_1', 'annotator_2', 'annotator_3', 'tr_xlm_roberta', 'vader']
    return df[cols].reset_index(drop=True)


def update_card(card, df):
    head, body = card.split('---\n', 2)[1:]
    head = re.sub(r'^license: .*\n', '', head, flags=re.M)
    if LICENSE:
        head = f'license: {LICENSE}\n' + head

    # remove anything a previous run added, so the script can be rerun on the live card
    body = re.sub(r'\n### ⚠️ English texts\n.*?(?=\n## Some tags:)', '', body, flags=re.S)
    body = re.sub(r'\n## License\n.*?(?=\n## Citation)', '', body, flags=re.S)
    body = re.sub(r'\n- (sentence_id|text_id|n_words|n_tokens|org_lang): [^\n]*', '', body)

    # refresh annotation and token counts in the table
    names = {'fairytales': 'Fairy tales', 'hymns': 'Hymns', 'prose': 'Prose', 'poetry': 'Poetry'}
    for cat, name in names.items():
        sub = df[df['category'] == cat]
        body = re.sub(
            rf'(\| \*\*{name}\*\*\s*\|[^|]*\|)\s*[\d,]+\s*\|\s*[\d,]+\s*\|',
            lambda m: f'{m.group(1)} {len(sub):,}   | {sub["n_tokens"].sum():,}      |', body)

    words = df.groupby('category')['n_words'].sum()
    note = (
        '\n### ⚠️ English texts\n\n'
        'The sentences from Hemingway (*The Old Man and the Sea*) and Plath (*Ariel*) are still under '
        'copyright, so their `text` is `[REDACTED]`. All annotations, scores and metadata are public. '
        f'The texts are available on request for research use (no redistribution); contact {CONTACT}. '
        'They can be joined back on `sentence_id`.\n'
        '\n### Changes\n\n'
        f'- {CHANGE_DATE}: English texts redacted; added `sentence_id`, `text_id`, `n_words`, `n_tokens`. '
        'Removed 112 hymn rows that repeated the previous line with identical scores (repeated refrain lines), '
        'so each annotation appears once. Hymns: 2,026 → 1,914 rows; total: 6,300 → 6,188. '
        'Repeated short sentences in the fairy tales were already removed.\n'
    )
    body = body.replace('\n## Some tags:', note + '\n## Some tags:')
    body = body.replace(
        '- id: parent story or collection of text',
        '- id: parent story or collection of text\n'
        '- sentence_id: stable identifier of the sentence (use it to join redacted texts)\n'
        '- text_id: individual text (poem title for Plath; story or hymn collection otherwise)\n'
        '- n_words: number of whitespace-separated words in the sentence\n'
        '- n_tokens: number of tokens (nltk wordpunct, incl. punctuation); the "No. words" in the table above\n'
        '- org_lang: original language of the text (en/dk)',
    )
    if LICENSE:
        body = body.replace('\n## Citation', f'\n## License\n\nAnnotations and Danish texts: {LICENSE}. '
                            'English texts: not included (see above).\n\n## Citation')
    print('word counts (whitespace):', words.to_dict())
    return '---\n' + head + '---\n' + body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--push', action='store_true', help='upload and squash history')
    args = ap.parse_args()

    df = build_dataframe()
    card = open(hf_hub_download(REPO, 'README.md', repo_type='dataset')).read()
    new_card = update_card(card, df)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_parquet(os.path.join(OUT_DIR, 'train.parquet'), index=False)
    open(os.path.join(OUT_DIR, 'README.md'), 'w').write(new_card)
    print(f'wrote {OUT_DIR}/ -- check README.md and train.parquet before pushing')

    if not args.push:
        return
    if LICENSE is None or '[' in CONTACT:
        print('note: LICENSE and/or CONTACT not set; the card will say so as-is')

    Dataset.from_pandas(df, preserve_index=False).push_to_hub(
        REPO, commit_message='Redact copyrighted English texts; add sentence_id, text_id, n_words, n_tokens')
    # push_to_hub updated the card's dataset_info (new columns); add our text to that version
    api = HfApi()
    pushed = open(hf_hub_download(REPO, 'README.md', repo_type='dataset', force_download=True)).read()
    api.upload_file(path_or_fileobj=update_card(pushed, df).encode(), path_in_repo='README.md',
                    repo_id=REPO, repo_type='dataset', commit_message='Update dataset card')
    api.super_squash_history(repo_id=REPO, repo_type='dataset',
                             commit_message='Fiction4 with English texts redacted')
    print('pushed and squashed. Check the card renders and that old revisions are gone:')
    print(f'  https://huggingface.co/datasets/{REPO}/commits/main')


if __name__ == '__main__':
    main()
