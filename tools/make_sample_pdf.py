"""Regenerates data/raw/placement_policy.pdf (sample PDF knowledge-base document).

    pip install reportlab && python tools/make_sample_pdf.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "placement_policy.pdf"
styles = getSampleStyleSheet()
H1, H2, B = styles["Title"], styles["Heading2"], styles["BodyText"]


def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, B)) for i in items],
                        bulletType="bullet", start="\u2022", bulletFontName="Helvetica")


s = [Paragraph("Placement Policy - Lakeview Institute of Technology", H1),
     Paragraph("Issued by the Training and Placement Cell (fictional sample document).", B), Spacer(1, 10),
     Paragraph("1. Eligibility", H2),
     Paragraph("To register for campus placements a student must satisfy all of the following conditions:", B),
     bullets(["A minimum CGPA of <b>6.5</b> at the time of registration.",
              "<b>No active backlogs</b>. Backlogs must be cleared before the first drive of the placement season.",
              "A resume verified by the Placement Cell by <b>20 August</b>.",
              "No pending disciplinary action or unpaid dues."]),
     Spacer(1, 8),
     Paragraph("2. Offer Tiers and the Tiered Placement Policy", H2),
     Paragraph("Companies are grouped into tiers according to the annual cost-to-company (CTC) offered:", B),
     bullets(["<b>Tier 3:</b> CTC below INR 6 lakh per annum",
              "<b>Tier 2:</b> CTC from INR 6 lakh to INR 12 lakh per annum",
              "<b>Tier 1:</b> CTC above INR 12 lakh per annum"]),
     Spacer(1, 6),
     Paragraph("A student who has accepted an offer in Tier 3 may apply to Tier 2 and Tier 1 companies. A student placed "
               "in Tier 2 may apply only to Tier 1 companies. A student placed in Tier 1 is considered fully placed and "
               "cannot sit for any further drives.", B),
     PageBreak(),
     Paragraph("3. Internships and Pre-Placement Offers", H2),
     Paragraph("An internship of at least <b>8 weeks</b> in the summer after the sixth semester is mandatory for all "
               "students who register for placements. Companies may convert internships into Pre-Placement Offers (PPOs). "
               "A student who accepts a PPO is treated as placed in the corresponding tier.", B), Spacer(1, 8),
     Paragraph("4. Code of Conduct", H2),
     bullets(["Attendance at the company's <b>Pre-Placement Talk (PPT) is mandatory</b> for all students who have applied.",
              "A student who does not attend a drive after registering without prior permission is <b>debarred from the "
              "next two drives</b>.",
              "A student who <b>withdraws after accepting an offer</b> is debarred from the remainder of the placement process.",
              "Submitting false information in a resume leads to immediate debarment and is reported to the Disciplinary Committee.",
              "Students must dress formally and be present 15 minutes before any scheduled interview."]),
     Spacer(1, 8),
     Paragraph("5. Training Support", H2),
     Paragraph("The Placement Cell conducts aptitude workshops, resume clinics and <b>two mock interviews per student</b> "
               "before the placement season starts in September. Students can book additional mock interviews through "
               "the placement portal. Contact: placements@lakeview.example.edu, extension 4250.", B)]

SimpleDocTemplate(str(OUT), pagesize=A4, title="Placement Policy",
                  leftMargin=56, rightMargin=56, topMargin=56, bottomMargin=56).build(s)
print("wrote", OUT)
