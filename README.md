# LegalChatbot

Describe a legal problem in your own words. LegalChatbot asks for any missing
details, finds the sections of law that apply, and explains them in plain
language with the law quoted next to the answer.

It covers selected laws of the United States, United Kingdom, Canada, Australia,
India and the European Union.

> General information, not legal advice. It can be wrong. Check anything
> important with a lawyer or a legal aid office.

## What makes it careful

- **It answers from the law it holds, not from memory.** Every rule in an answer
  points to a numbered source. You can open the exact text, with the section
  number, the date of the copy and a link to the official version.
- **Code checks the model.** A statement that points to a source that doesn't
  exist is marked "(no source)". If the answer names a section that wasn't in its
  sources, the page says so.
- **It says when it doesn't know.** If the library has no law on the question,
  the answer says that first.
- **Urgent help comes first.** Signs of danger, abuse, a child at risk or
  self-harm bring up local emergency numbers, even if the model is down.
- **It doesn't keep what people type.** Nothing is saved or logged by the app.
  Messages do go to the AI provider to write the reply.

## Run it

You need Python 3.11 or newer and an OpenAI API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your key in `.env`, then:

```bash
streamlit run app.py
```

The first question downloads a small embedding model (about 70 MB).

### Settings

| Name | Default | What it does |
| --- | --- | --- |
| `OPENAI_API_KEY` | none, required | Key for the AI provider |
| `LLM_MODEL` | `gpt-6-luna` | Model that reads questions and writes answers |
| `OPENAI_BASE_URL` | OpenAI | Any OpenAI-compatible service, such as Groq |
| `LLM_PROVIDER_NAME` | `OpenAI` | Name shown in the privacy note. Keep it true |
| `CONTACT_EMAIL` | none | Shown in the privacy note |
| `MAX_QUESTIONS_PER_SESSION` | 15 | Limit for one conversation |
| `MAX_QUESTIONS_PER_DAY` | 300 | Limit for the whole site |
| `MAX_INPUT_CHARS` | 4000 | Longest message accepted |

## Put it online

**Streamlit Community Cloud** is free and works straight from GitHub:

1. Go to [share.streamlit.io](https://share.streamlit.io), choose this repository and `app.py`.
2. Under Advanced settings pick Python 3.12, and add `OPENAI_API_KEY = "..."` to Secrets.
3. Deploy.

**Docker** works on any host that runs containers. The app listens on `$PORT`
and reports its health at `/_stcore/health`.

```bash
docker build -t legalchatbot .
```

```bash
docker run -p 8501:8501 --env-file .env legalchatbot
```

Before you share the link:

- Set a monthly spending limit with your AI provider. The daily cap in the app is
  held in memory, so it resets when the app restarts.
- Ask a few real questions for each country and read the sources.
- Have a lawyer look at the notices, above all if you plan to charge.

## How it works

```
what the person wrote
   -> intake.py      one model call: facts, area of law, search phrases, missing details
   -> (one round of follow-up questions, which can be skipped)
   -> retriever.py   search by meaning (FAISS) and by words (SQLite), then merge
   -> answer.py      one model call: an answer written only from the sources found
   -> citations.py   plain code checks every source number and section
```

| Path | What is there |
| --- | --- |
| `app.py` | The page |
| `src/pipeline/` | The steps above, the prompts, limits and safety notices |
| `src/library/` | Turns official files into citable sections and builds the index |
| `data/sources.json` | Every law in the library, its date and official link |
| `index/` | The built index |
| `evals/` | Questions with known answers, to measure the search |

## The library

`data/sources.json` is the list of record, and the page shows it to visitors.
A test opens every file and checks that it really is the law it claims to be.

| Country | What is there | Text as of |
| --- | --- | --- |
| United Kingdom | 28 Acts: work, renting, consumer, family, crime, driving, data | 30 December 2026 |
| India | 25 central Acts, including the 2023 criminal laws and three labour codes | 2025 to 2026 |
| Canada | 8 federal statutes and the Constitution | July 2025 (Constitution: 2013) |
| United States | Titles 18, 21, 29, part of 42, and the criminal procedure rules | 2025 |
| European Union | GDPR, AI Act, product safety, climate | as first published |
| Australia | Commonwealth Criminal Code, volume 1 | February 2025 |

To add or replace a law:

1. Save the official file in `data/<country>/`. For the UK that is the
   `data.xml` version from legislation.gov.uk, compressed with `gzip`. Elsewhere
   it is the official PDF.
2. Add it to `data/sources.json`, with the date of the text and the parser that
   fits its layout.
3. Rebuild that country. Only new passages are embedded, so this is quick.

```bash
pip install -r requirements-dev.txt
```

```bash
python -m src.library.build india
```

4. Add a question about it to `evals/retrieval.json`.

Laws change. Plan to refresh the library a few times a year, and update the dates.
When a change is in force but the official text doesn't show it yet, add an
`updates` entry to the source. Two are there now: the end of section 21 evictions
and the six-month rule for unfair dismissal from 1 January 2027.

### Known gaps

- **United States, Canada and Australia:** federal law only. Most rent, family,
  traffic and injury questions are decided by state or provincial law, so the
  answer will often be that the library has nothing.
- **United Kingdom:** nothing on immigration, tax, wills or benefits. Mostly the
  law of England and Wales. legislation.gov.uk can lag behind the newest changes.
- **India:** no state law, so nothing on most rent control. Nothing on succession,
  Muslim or Christian marriage, or the Indian Penal Code, which still applies to
  offences before 1 July 2024.
- **Australia:** only volume 1 of the Criminal Code, so not hacking or drugs.

## Check your changes

```bash
ruff check . && pytest -q
```

```bash
python -m evals.run
```

The second command measures the search on 81 questions. Last result: the right
section was in the top 8 for 68 of 68 questions the library covers when searched in
statute wording, which is what the model writes, and for 54 of 68 in the person's
own words, which is only the fallback. The search settings were tuned on these same
questions, so expect somewhat less on new ones. For 13 questions the library does
not cover, the search returned nothing for 3 and loosely related law for 10. Then it
is up to the model to say that nothing fits.

The last check uses the real model, so it needs your key and costs a few cents. Run it
before you launch, and whenever you change the prompts or the model:

```bash
python -m evals.live
```

It sends 14 questions through the same steps as the app, and checks for the right law,
the right warning, or an honest "we don't have that". Read the answers it saves in
`evals/live_answers.md` too.

## Credits

UK text contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Other statutes belong to their governments and publishers. Built with Streamlit, FAISS,
SQLite and FastEmbed.
