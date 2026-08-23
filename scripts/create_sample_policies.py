import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def create_pdf(filename: str, title: str, pages_content: list[list[str]]):
    """
    Creates a PDF file with specific content divided into pages.
    pages_content is a list of pages, where each page is a list of paragraph strings.
    """
    output_path = Path(__file__).resolve().parent.parent / "data" / "policies" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1E3A8A"),
        alignment=0,
        spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=8,
    )

    story = []

    for page_num, page_paragraphs in enumerate(pages_content, start=1):
        if page_num == 1:
            story.append(Paragraph(title, title_style))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#3B82F6"), spaceAfter=15))
        else:
            story.append(Paragraph(f"{title} — Page {page_num}", heading_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#9CA3AF"), spaceAfter=10))

        for text in page_paragraphs:
            if text.startswith("### "):
                story.append(Paragraph(text[4:], heading_style))
            else:
                story.append(Paragraph(text, body_style))

        # Force page break for subsequent pages in list
        if page_num < len(pages_content):
            from reportlab.platypus import PageBreak
            story.append(PageBreak())

    doc.build(story)
    print(f"Generated PDF: {output_path}")


def generate_sample_policies():
    # 1. Employee Leave Policy
    leave_pages = [
        # Page 1
        [
            "### Section 1: Overview & Entitlements",
            "This document details the leave rules and regulations for all regular employees at Acme Corp.",
            "Full-time regular employees are entitled to 20 calendar days of annual paid leave per calendar year. "
            "In addition, employees receive 10 days of paid sick leave and 5 days of casual leave annually.",
            "### Section 2: Leave Approval Process",
            "All leave requests must be submitted through the HR Portal at least 5 business days in advance. "
            "Leave requests exceeding 3 consecutive days require prior written approval from the department manager.",
        ],
        # Page 2
        [
            "### Section 3: Probation Restrictions",
            "Employees currently serving their initial 6-month probation period are not eligible to take paid annual leave. "
            "However, probation employees may utilize unpaid emergency leave or accrued sick leave upon approval from HR.",
            "### Section 4: Contractor Leave Rules",
            "Independent contractors, third-party consultants, and temporary workers are NOT entitled to paid annual leave, "
            "sick leave, or casual leave. Contractors are compensated exclusively for billable hours worked as specified in their independent service contracts.",
        ],
    ]
    create_pdf("employee_leave_policy.pdf", "Employee Leave Policy", leave_pages)

    # 2. Remote Work Policy
    remote_pages = [
        # Page 1
        [
            "### Section 1: Scope & Eligibility",
            "Acme Corp supports flexible work practices for eligible employees. Regular employees who have successfully completed "
            "their 6-month probation period are eligible to apply for remote work / Work From Home (WFH) privileges.",
            "### Section 2: Remote Work Allowance",
            "Eligible full-time employees may work remotely up to 3 days per week (e.g., Monday and Friday remote, Tuesday through Thursday in-office). "
            "All remote work schedules must be approved in writing by the direct line manager and HR department.",
            "### Section 3: Office Attendance Requirements",
            "Employees must maintain a minimum in-office attendance of 2 core days per week. Attendance at mandatory in-person team meetings is required regardless of remote work schedules.",
        ],
        # Page 2
        [
            "### Section 4: Probationary Period Restrictions",
            "Employees serving their 6-month probation period are required to work in the office 5 days per week. "
            "Remote work privileges do not apply during probation unless explicit executive waiver is granted by the VP of Human Resources.",
        ],
    ]
    create_pdf("remote_work_policy.pdf", "Remote Work Policy", remote_pages)

    # 3. Expense Policy
    expense_pages = [
        # Page 1
        [
            "### Section 1: Travel & Travel Reimbursements",
            "All business travel must be pre-approved by the department director. Flights must be booked in Economy Class. "
            "Business class travel is strictly prohibited except for international flights exceeding 10 hours of continuous duration.",
            "### Section 2: Meal Reimbursement Limits",
            "The daily meal allowance limit for domestic business travel is $50 USD per day (or 5,000 INR for domestic India travel). "
            "Alcoholic beverages will not be reimbursed under any circumstances.",
        ],
        # Page 2
        [
            "### Section 3: Accommodation & Receipts",
            "Standard hotel accommodations are reimbursed up to $150 USD per night. Itemized receipts are mandatory for all expense claims exceeding $25 USD.",
            "### Section 4: Submission Deadlines",
            "Expense claims must be submitted via the finance portal within 30 calendar days from the date of expenditure. Claims submitted after 30 days will be rejected automatically.",
        ],
    ]
    create_pdf("expense_policy.pdf", "Expense & Travel Policy", expense_pages)

    # 4. HR Policy Addendum (Intentional Policy Conflict for Remote Work days)
    hr_addendum_pages = [
        # Page 1
        [
            "### Section 3.1: Remote Work Schedule (Annex B)",
            "Notice of updated HR operational guidelines regarding remote working arrangements:",
            "To ensure optimal cross-team collaboration, regular full-time employees may work remotely up to 2 days per week upon supervisor approval. "
            "Employees are required to spend 3 days per week in the office.",
        ]
    ]
    create_pdf("hr_policy_addendum.pdf", "HR Policy Addendum", hr_addendum_pages)


if __name__ == "__main__":
    generate_sample_policies()
