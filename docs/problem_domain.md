# Problem Domain Description

## Use case: campus policy assistant for Lakeview Institute of Technology

Students at an engineering college constantly ask the same operational questions: *How much attendance do I need? What does a late library book cost? Which CGPA do I need for placements? Can I get a refund if I withdraw?* The answers exist, but they are scattered over handbooks, circulars and PDFs that are long, inconsistent in format and rarely read. The administrative office answers the same questions by phone and email every semester, and students who rely on hearsay make costly mistakes (missing a re-evaluation deadline of 7 days, or a scholarship deadline of 31 August).

A general-purpose LLM cannot help here: it has never seen this institute's rules, and when asked it will *hallucinate* plausible numbers ("85% attendance", "₹5 per day"). A wrong answer about an exam rule is worse than no answer. The system therefore has to **ground every answer in the institute's own documents, cite them, and say "I don't know" when the documents are silent.**

## Knowledge base (Option D - custom domain)

| Document | Format | Content |
|---|---|---|
| `student_handbook.md` | Markdown | Attendance, grading scale, registration, academic integrity, grievance process |
| `examination_regulations.md` | Markdown | Assessment weights, conduct, re-evaluation, supplementary exams |
| `library_policy.md` | Markdown | Hours, borrowing limits, fines, digital resources |
| `hostel_rules.md` | Markdown | Charges, in-times, mess rebate, visitors |
| `fee_and_scholarship_policy.md` | Markdown | Fee schedule, scholarships, refunds, loans |
| `it_acceptable_use_policy.md` | Markdown | Wi-Fi, passwords/MFA, prohibited use |
| `placement_policy.pdf` | PDF (2 pages) | Eligibility, tiered offers, conduct |
| `faq.csv` | CSV (9 rows) | Certificates, ID cards, transport, branch change |

The documents are fictional but written to resemble real institutional policies, with realistic numeric detail so that correctness is checkable. They deliberately mix three formats, because real knowledge bases are never uniform. To adapt the project, replace the files in `data/raw/` with your own documents (or add URLs to `data/urls.txt`) and run `python ingest.py --rebuild`; nothing else changes.

## Users and success criteria

- **Primary users:** students and applicants; secondary: administrative staff who want a consistent first-line answer.
- **Success means:** (1) correct figures and conditions, (2) every answer traceable to a source file/page, (3) refusal on out-of-scope questions, (4) response in a few seconds on commodity hardware (local 8B model or a free-tier API).

## Scope and limitations

- The assistant explains written policy; it does not replace the Dean's office for exceptions or individual decisions.
- Answers are only as current as the indexed documents; re-ingest after every policy revision.
- Table-heavy PDFs may lose structure during text extraction; Markdown/CSV sources are preferred where available.
