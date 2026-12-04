# Rental Agreement Risk Analyzer

Review a text-based rental agreement PDF against a tenant's preferences. LangChain sends the extracted text to OpenAI and validates the structured response with Pydantic. Reports print as JSON and include page or clause references where available.

## Setup

Use Python 3.10 or later. From the extracted project directory, install the dependencies in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment. The default model is `gpt-4o-mini`. Set `OPENAI_MODEL` to use another OpenAI model that supports tool calling.

## Run

```bash
python rental_analyzer.py examples/lease_a.pdf examples/preferences.txt
python rental_analyzer.py examples/lease_a.pdf examples/preferences.txt --compare examples/lease_b.pdf
```

Replace the fictional example PDFs and UTF-8 preferences file with your inputs. Use one preference per line for readability. Redirect stdout to a file to save the JSON report.

The report includes key terms, risky and missing clauses, each party's obligations, a risk score, renegotiation points, and a summary keyed by clause heading. Scores range from 0 to 100. The app applies a minimum score of 60 when the model identifies at least three risky clauses. Comparison mode evaluates both leases against the same preferences, shows both reports, and recommends the lower-scoring agreement or reports a tie.

Run OCR first for scans without selectable text. The full extracted text and preferences are sent to OpenAI, so redact personal details you do not want to share. Treat the results as screening guidance and verify flags against the original lease.
