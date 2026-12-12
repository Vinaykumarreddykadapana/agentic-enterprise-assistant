from pathlib import Path
from uuid import UUID
from xml.sax.saxutils import escape

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from reportlab.lib.pagesizes import A4

from reportlab.lib.units import inch


REPORT_DIRECTORY = Path("reports")

REPORT_DIRECTORY.mkdir(exist_ok=True)


def generate_report_files(
    report,
    validation,
    evidence,
    approval,
    charts=None
):

    """
    Export an approved report.

    File names come from the approval request, so repeating an
    export replaces the same files instead of adding new ones.
    """

    if not validation.get("approved"):

        raise ValueError(
            "Report failed automated validation"
        )

    if not approval.get("reviewer"):

        raise ValueError("Report has not been approved")

    # Also prevents any other text from reaching the path.

    report_id = str(UUID(approval["request_id"]))

    status = f"Approved by {approval['reviewer']}."

    markdown_path = (
        REPORT_DIRECTORY / f"report_{report_id}.md"
    )

    pdf_path = (
        REPORT_DIRECTORY / f"report_{report_id}.pdf"
    )

    sections = {

        "Executive Summary":
            [report["executive_summary"]],

        "Key Findings":
            report["key_findings"],

        "Recommendations":
            report["recommendations"],

        "Limitations":
            report["limitations"]

    }

    source_lines = []

    for source_id, item in evidence.items():

        if "analysis_type" in item:

            description = (
                item["analysis_type"]
                + " analytics"
            )

            # Predictions always show which model made them.

            if item.get("model_version"):

                description += (
                    f" (model {item['model_version']}, "
                    f"{item['source']}, {item['predicted_at']})"
                )

            elif item.get("model"):

                description += (
                    f" (model {item['model']}, {item['source']})"
                )

        elif "source" in item:

            description = item["source"]

        else:

            description = "SQL query result"

        source_lines.append(
            f"[{source_id}] {description}"
        )

    sections["Evidence Sources"] = source_lines

    markdown = [

        f"# {report['title']}",

        f"Status: {status}"

    ]

    for heading, items in sections.items():

        markdown.append(f"\n## {heading}")

        for item in items:

            markdown.append(f"- {item}")

    markdown_path.write_text(
        "\n\n".join(markdown),
        encoding="utf-8"
    )

    styles = getSampleStyleSheet()

    story = [

        Paragraph(
            escape(report["title"]),
            styles["Title"]
        ),

        Spacer(1, 12),

        Paragraph(
            escape(status),
            styles["Normal"]
        ),

        Spacer(1, 12)

    ]

    for heading, items in sections.items():

        story.append(
            Paragraph(
                escape(heading),
                styles["Heading2"]
            )
        )

        for item in items:

            story.append(
                Paragraph(
                    escape(str(item)),
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 8))

    for chart in charts or []:

        chart_path = Path(chart)

        if chart_path.exists():

            image = Image(str(chart_path))

            scale = min(
                6.5 * inch / image.imageWidth,
                4.5 * inch / image.imageHeight
            )

            image.drawWidth = image.imageWidth * scale

            image.drawHeight = image.imageHeight * scale

            story.append(image)

            story.append(Spacer(1, 12))

    document = SimpleDocTemplate(

        str(pdf_path),

        pagesize=A4,

        title=report["title"]

    )

    document.build(story)

    return {

        "markdown_path": str(markdown_path),

        "pdf_path": str(pdf_path)

    }