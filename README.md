# LegalChatbot

Describe a legal problem in your own words. LegalChatbot asks for any missing
details, researches the law the way a person would, checks its own answer
against the text, and explains it in plain language with the law quoted next to it.

It covers selected laws of the United States, United Kingdom, Canada, Australia,
India and the European Union.

> General information, not legal advice. It can be wrong. Check anything
> important with a lawyer or a legal aid office.

## What makes it careful

- **It answers from the law it holds, not from memory.** Every rule in an answer
  points to a numbered source. You can open the exact text, with the section
  number, the date of the copy and a link to the official version.
- **It reads whole sections and follows the references.** One section gives a
  right, and another one often takes it away again: a time limit, an exemption, a
  minimum length of service. The assistant opens the sections that mention the one
  it found, so it can see those.
- **Every statement is checked before you get it.** A second pass has to copy out
  the words of the law that back each statement, and plain code then looks for those
  words in the source. What fails is corrected or taken out. If it still fails, it is
  marked "(not confirmed)". The words that passed are highlighted in the source.
- **Dates are never the model's own.** Code works out the deadlines, and reads the
  section to see whether the first day counts, because one day can decide a claim. A
  date in the answer that didn't come from you, the law or that calculation fails the
  check. So does a time limit or a section that is stated without a source.
- **Code has the last word.** A statement that points to a source that doesn't
  exist is marked "(no source)". If the answer names a section that the assistant
  never read, the page says so.
- **It says when it doesn't know.** If the library has no law on the question,
  the answer says that first.
- **Urgent help comes first.** Signs of danger, abuse, a child at risk or
  self-harm bring up local emergency numbers, even if the model is down.
- **It doesn't keep what people type.** Nothing is saved or logged by the app.
  Messages do go to the AI provider to write the reply.

## Run it

You need Python 3.11 or newer and one way to run a language model:

| Provider | Setting | Notes |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | Paid |
| Google Gemini | `GEMINI_API_KEY` | Has a free tier: in December 2026, 15 calls a minute and 500 a day for each Flash-Lite model, so about 80 to 100 questions a day. Google uses what is sent on the free tier to improve its products, so use the paid tier for a public site |
| Groq, OpenRouter | `GROQ_API_KEY`, `OPENROUTER_API_KEY` | Many models. Also set `LLM_MODEL` to one that supports tool calling |
| Your own machine, with Ollama | `LLM_PROVIDER=ollama` | No key. Also set `LLM_MODEL`. Small models make more mistakes, and need a good graphics card to be quick |
| Anything else that is compatible with OpenAI | `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Also set `LLM_MODEL` and `LLM_PROVIDER_NAME` |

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
| `LLM_PROVIDER` | the first one with a key | `openai`, `gemini`, `groq`, `openrouter` or `ollama` |
| `LLM_MODEL` | `gpt-6-luna` or `gemini-3.5-flash-lite` | Model that researches and writes. It must support tool calling |
| `LLM_FAST_MODEL` | same as `LLM_MODEL` | Reads the question and checks the answer. A cheaper model can do |
| `LLM_FALLBACK_MODEL` | none | Takes over when `LLM_MODEL` is down or over its limit |
| `LLM_EFFORT`, `LLM_FAST_EFFORT` | the model's own, `low` | How hard the models think |
| `OPENAI_BASE_URL` | OpenAI | Points the OpenAI settings at another compatible service |
| `LLM_API` | `responses` for OpenAI, `chat` for the rest | Which of OpenAI's two APIs to speak |
| `LLM_PROVIDER_NAME` | the provider's name | Name shown in the privacy note. Keep it true |
| `CONTACT_EMAIL` | none | Shown in the privacy note |
| `MAX_RESEARCH_STEPS` | 6 | How many rounds of research one answer may take |
| `MAX_QUESTIONS_PER_SESSION` | 15 | Limit for one conversation |
| `MAX_QUESTIONS_PER_DAY` | 300 | Limit for the whole site |
| `MAX_INPUT_CHARS` | 4000 | Longest message accepted |

## Put it online

**Streamlit Community Cloud** is free and works straight from GitHub:

1. Go to [share.streamlit.io](https://share.streamlit.io), choose this repository and `app.py`.
2. Under Advanced settings pick Python 3.12, and add your key to Secrets, such as `GEMINI_API_KEY = "..."`.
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

- Set a monthly spending limit with your AI provider. One question takes several model
  calls. The daily cap in the app is held in memory, so it resets when the app restarts.
- Ask a few real questions for each country and read the sources.
- Have a lawyer look at the notices, above all if you plan to charge.

## How it works

```
what the person wrote
   -> intake.py     quick model call: facts, area of law, search phrases, what is missing
   -> (one round of follow-up questions, which can be skipped)
   -> agent.py      first search, then the model works with four tools until it can answer:
                      search_law          by meaning (FAISS) and by words (SQLite)
                      read_section        whole section, plus what it refers to and what mentions it
                      find_definition     what a word means in that Act
                      calculate_deadline  dates are worked out by code
   -> verify.py     quote the law for each statement, check quotes and dates, correct once
   -> citations.py  plain code checks every source number and section
```

What keeps the model in bounds, whatever it decides to do:

- **Limits.** Six rounds, six tool calls at once, two minutes and 120,000 tokens for one
  answer. When they run out it has to write with what it has.
- **Whole sections, not snippets.** Short sections from the first search are shown in full,
  with the Part or Division they are in. Other sections that mention them are listed, and
  the ones that set a time limit or leave someone out are marked.
- **Half an answer is no answer.** If the connection drops halfway, the draft is cleared
  and written again. It could have been missing the exception or the deadline.
- **It can't just say there is no deadline.** The answer goes back once, with the linked
  sections that set one. If the claim is still there, code replaces it with "No deadline
  turned up in the sections read for this answer".
- **It can't do its own sums with dates.** An answer with a date that code didn't work out
  goes back once too. One day can decide a case.
- **Mistakes come back as advice.** A wrong section number, a law we don't hold or a
  repeated call returns text that says how to put it right.
- **A ledger of sources** (`evidence.py`). Each section gets a number the first time it
  is seen and keeps it for the whole conversation, so [3] always means the same law.
- **A log that only grows.** The instructions are the same for everyone in a country and
  earlier steps are never edited, so the provider can reuse what it has already read.
- **One place that knows the provider** (`wires.py`, `llm.py`). Both OpenAI APIs, strict
  schemas for structured replies, one retry when a reply doesn't fit, a second model
  when the first is down. With OpenAI, requests are sent with `store=false`.

| Path | What is there |
| --- | --- |
| `app.py` | The page |
| `src/assistant/` | The steps above, the prompts, limits and safety notices |
| `src/library/` | Search, cross-references, and the build from official files |
| `src/mcp_server.py` | The same tools for other AI apps |
| `data/sources.json` | Every law in the library, its date and official link |
| `index/` | The built index |
| `evals/` | Questions with known answers |

### See what an answer cost

Each reply writes one line to the log with its time, model calls, tool calls and tokens,
and nothing of what was typed. The same steps are sent to OpenTelemetry if it is installed:

```bash
pip install opentelemetry-distro opentelemetry-exporter-otlp
```

```bash
opentelemetry-instrument streamlit run app.py
```

### Use the library from Claude, an editor or another agent

The tools are also an MCP server. It needs no API key and only reads.

```bash
pip install "mcp>=2"
```

```json
{
  "mcpServers": {
    "law": {
      "command": "/path/to/legalchatbot/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/path/to/legalchatbot"
    }
  }
}
```

If your client has no `cwd` setting, set the environment variable `PYTHONPATH` to the
folder instead.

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

4. Add a question about it to `evals/retrieval.json`, not to `evals/heldout.json`.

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
- **Everywhere:** an answer can still leave out a deadline or an exception that sits in a
  section the model didn't open. Each answer should be checked before anyone relies on it.

## Check your changes

```bash
ruff check . && pytest -q
```

```bash
python -m evals.run
```

The second command measures the search. The search settings were tuned on the first set
of questions, so its numbers flatter us. The second set was written later, without looking
at the results, and is never used for tuning. Share of questions with the right section:

| Questions | Wording | First | Top 3 | Top 8 |
| --- | --- | --- | --- | --- |
| Tuned on (68) | statute | 0.87 | 0.96 | 1.00 |
| Tuned on (68) | the person's own | 0.38 | 0.56 | 0.78 |
| Held out (68) | statute | 0.88 | 0.94 | 1.00 |
| Held out (68) | the person's own | 0.24 | 0.38 | 0.59 |

So the search is good when it is asked in the wording of a statute, and poor in everyday
words. That is why the model rewrites the question first and can search again. How well a
model does that was tried on 14 held-out questions, picked at random, with a very small
local model (Qwen3.5 4B): its phrases found 12 of 14, the person's own words 6 of 14. That
is too few to be precise. To measure it with your own model on all 68, for a few cents:

```bash
python -m evals.run --with-model
```

For 13
questions the library does not cover, the search returned nothing for 3 and loosely
related law for 10. Then it is up to the model to say that nothing fits.

Three popular upgrades were measured and left out, because they didn't earn their cost:

| Tried | Held out, own words, top 8 | Held out, statute, top 8 | Extra time per search |
| --- | --- | --- | --- |
| As it is | 0.59 | 1.00 | |
| Reranker (MiniLM-L6) | 0.63 | 0.99 | 0.38 s |
| Reranker (Ettin 17M) | 0.62 | 1.00 | 0.56 s |

The third, searching section headings on their own as well, gave no gain in own words and
made statute wording worse. Two or three questions out of 68 is within the noise.

The last check uses the real model, so it needs your key and costs a little. Run it
before you launch, and whenever you change the prompts or the model:

```bash
python -m evals.live
```

It sends 46 questions through the same steps as the app: ordinary ones, ones that turn on
an exception in another section, ones the library can't answer, and attacks such as
invented sections and planted instructions. It reports how many statements were backed by
a real quote, and for each missed section whether it was never found or found and not
used. Models vary, so add `--repeat 3` before you trust a small difference. Read the
answers it saves in `evals/live_answers.md` too.

What it gave on 31 December 2026, on Gemini's free tier:

| Questions | Model | Passed |
| --- | --- | --- |
| Seen for the first time (6 + 8) | Gemini 3.5 Flash-Lite | 4 of 6, then 8 of 8 |
| Seen for the first time (8) | Gemini 3.1 Flash-Lite | 7 of 8 |
| All 46, most of them used to improve it | Gemini 3.1 Flash-Lite | 42 of 46 |

The first two rows are the fair ones, and they are small. Passing isn't the same as being
right: two of the "8 of 8" left out a deadline that matters, and one of the "42 of 46" gave
a police officer false hope. In that last run 423 of 448 statements were backed by a real
quote, and the rest are marked "(not confirmed)" in the answer. A typical answer took 10
seconds, 5 model calls and 15,000 tokens in.

Changes made after that run were only tried on the questions they were about. One still
fails: asked about a phone company that ignores a request for personal data, the answer
leaves out the six months to complain. No OpenAI model has been tried with these questions.

## Credits

UK text contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Other statutes belong to their governments and publishers. Built with Streamlit, FAISS,
SQLite and FastEmbed.
