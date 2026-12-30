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
  points to a numbered source. You can open the exact text, with the section,
  page and date of the copy.
- **Code checks the model.** Source numbers that don't exist are removed. If the
  answer names a section that wasn't in its sources, the page says so.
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
| `src/library/` | Turns PDFs into citable sections and builds the index |
| `data/sources.json` | Every law in the library, its date and official link |
| `index/` | The built index |
| `evals/` | Questions with known answers, to measure the search |

## The library

`data/sources.json` is the list of record, and the page shows it to visitors.
A test opens every PDF and checks that it really is the law it claims to be.

To add or replace a law:

1. Save the official PDF in `data/<country>/`.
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

### Known gaps

- **United States, Canada and Australia:** federal law only. Most rent, family,
  traffic and injury questions are decided by state or provincial law.
- **United Kingdom:** nothing yet on renting, divorce, consumer rights or unfair
  dismissal. Two Acts are the text as first passed, and are marked as outdated.
- **India:** nothing yet on consumer, marriage, labour (beyond a wages bill),
  limitation or right to information law. See `data/misfiled/README.md`.
- **Australia:** only the Commonwealth Criminal Code, volume 1.

## Check your changes

```bash
ruff check . && pytest -q
```

```bash
python -m evals.run
```

The second command measures the search on 54 questions. Last result: the right
section was in the top 8 for 42 of 42 questions the library covers. For 12 it
does not cover, the search returned nothing for 3, and loosely related law for 9.
Then it is up to the model to say that nothing fits, so test that by hand with the
model you choose.

## Credits

Statutes belong to their governments and publishers. Built with Streamlit, FAISS,
SQLite and FastEmbed.
