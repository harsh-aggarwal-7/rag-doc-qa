"""Script to generate three multi-page public-domain sample PDFs for testing and evaluation."""

from pathlib import Path
from fpdf import FPDF

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent


def _write_multipage_pdf(filename: str, title: str, pages: list[tuple[str, list[str]]]) -> None:
    """Create a clean multi-page PDF with extractable text using fpdf2.

    What: Renders a document title, section headings, and paragraphs across pages.
    Why: Gives the project deterministic, multi-page test PDFs with exact page numbers
    for unit tests and retrieval evaluation.
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for page_num, (heading, paragraphs) in enumerate(pages, start=1):
        pdf.add_page()
        if page_num == 1:
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 9, title)
            pdf.ln(3)

        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, heading)
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 11)
        for paragraph in paragraphs:
            pdf.multi_cell(0, 6.5, paragraph)
            pdf.ln(3)

    output_path = SAMPLE_DOCS_DIR / filename
    pdf.output(str(output_path))


def generate_all_samples() -> None:
    """Generate all three sample PDF documents in `sample_docs/`."""
    apollo_pages = [
        (
            "Page 1: Mission Launch and Crew",
            [
                (
                    "Apollo 11 was the American spaceflight that first landed humans on the Moon. "
                    "The mission launched from Kennedy Space Center Launch Complex 39A in Merritt Island, "
                    "Florida, on July 16, 1969, at 13:32 UTC aboard a three-stage Saturn V rocket."
                ),
                (
                    "The three-person crew consisted of Commander Neil Armstrong, Lunar Module Pilot "
                    "Edwin 'Buzz' Aldrin, and Command Module Pilot Michael Collins. Armstrong and Aldrin "
                    "descended to the lunar surface while Collins remained in lunar orbit aboard the "
                    "Command and Service Module Columbia."
                ),
                (
                    "The Saturn V launch vehicle stood 363 feet (110.6 meters) tall and burned liquid "
                    "oxygen and kerosene (RP-1) in its five F-1 first-stage engines to escape Earth's gravity."
                ),
            ],
        ),
        (
            "Page 2: Lunar Landing and Surface Operations",
            [
                (
                    "On July 20, 1969, at 20:17 UTC, the Lunar Module Eagle touched down on the Moon's "
                    "Sea of Tranquility (Mare Tranquillitatis). Upon landing, Neil Armstrong radioed to "
                    "Mission Control in Houston: 'Houston, Tranquility Base here. The Eagle has landed.'"
                ),
                (
                    "Six hours and thirty-nine minutes after landing, on July 21 at 02:56 UTC, Armstrong "
                    "stepped onto the lunar surface and spoke the famous words: 'That's one small step "
                    "for a man, one giant leap for mankind.' Aldrin joined him about 19 minutes later."
                ),
                (
                    "During their extravehicular activity (EVA) lasting roughly two and a half hours, "
                    "the astronauts deployed the Early Apollo Scientific Experiments Package, planted a "
                    "United States flag, and collected 21.55 kilograms (47.5 pounds) of lunar rock and soil samples."
                ),
            ],
        ),
        (
            "Page 3: Ascent, Return, and Recovery",
            [
                (
                    "After spending 21 hours and 36 minutes on the lunar surface, Armstrong and Aldrin "
                    "fired the Lunar Module Eagle ascent engine to lift off and rendezvous with Michael "
                    "Collins in the Command Module Columbia."
                ),
                (
                    "The crew began their Trans-Earth Injection burn on July 22 and returned safely to "
                    "Earth. Columbia splashed down in the Pacific Ocean, roughly 900 miles southwest of "
                    "Hawaii, on July 24, 1969, at 16:50 UTC."
                ),
                (
                    "Divers from the recovery aircraft carrier USS Hornet retrieved the astronauts and "
                    "spacecraft. Because scientists worried about unknown lunar microbes, the crew spent "
                    "21 days in biological quarantine inside the Mobile Quarantine Facility and Lunar "
                    "Receiving Laboratory."
                ),
            ],
        ),
    ]

    pep8_pages = [
        (
            "Page 1: Layout, Indentation, and Line Length",
            [
                (
                    "PEP 8 is the official style guide for Python code, authored primarily by Guido van Rossum, "
                    "Barry Warsaw, and Alyssa Coghlan. Its central philosophy is that code is read much more "
                    "often than it is written, so readability and visual consistency matter."
                ),
                (
                    "Python code should use 4 spaces per indentation level and never mix tabs and spaces. "
                    "Spaces are the preferred indentation method in Python 3."
                ),
                (
                    "All lines should be limited to a maximum of 79 characters. For flowing long blocks of text "
                    "with fewer structural restrictions, such as docstrings or comments, the line length should "
                    "be limited to 72 characters."
                ),
            ],
        ),
        (
            "Page 2: Imports, Blank Lines, and Naming Conventions",
            [
                (
                    "Imports should always be placed at the top of the file and grouped into three sections "
                    "separated by a blank line: (1) standard library imports, (2) related third-party imports, "
                    "and (3) local application or library-specific imports."
                ),
                (
                    "Top-level function and class definitions should be surrounded by two blank lines. "
                    "Method definitions inside a class should be separated by a single blank line."
                ),
                (
                    "PEP 8 recommends specific naming conventions: function and variable names should use "
                    "lowercase_with_underscores (snake_case), class names should follow CapWords (PascalCase), "
                    "and module-level constants should use ALL_CAPS_WITH_UNDERSCORES."
                ),
            ],
        ),
        (
            "Page 3: Programming Recommendations and Comparisons",
            [
                (
                    "Comparisons to singletons like None should always be written with 'is' or 'is not', "
                    "never the equality operators '==' or '!='. For example, write 'if x is not None:' "
                    "rather than 'if x != None:'."
                ),
                (
                    "Boolean values should not be compared to True or False using '=='. Instead of "
                    "'if flag == True:', write 'if flag:'. Also, for sequences such as lists, strings, or "
                    "tuples, use the fact that empty sequences are falsy ('if not seq:')."
                ),
                (
                    "When catching exceptions, mention specific exceptions whenever possible instead of "
                    "using a bare 'except:' clause. A bare except catches SystemExit and KeyboardInterrupt, "
                    "making it harder to interrupt a program with Ctrl+C."
                ),
            ],
        ),
    ]

    parks_pages = [
        (
            "Page 1: Yellowstone and the Birth of National Parks",
            [
                (
                    "Yellowstone National Park, established on March 1, 1872, by an act of the United States "
                    "Congress signed by President Ulysses S. Grant, is widely recognized as the world's first "
                    "national park. It spans parts of Wyoming, Montana, and Idaho."
                ),
                (
                    "Yellowstone sits atop a volcanic hotspot and contains roughly half of the world's active "
                    "geysers. Its most famous geyser, Old Faithful, erupts approximately every 90 minutes, "
                    "shooting boiling water up to 180 feet into the air."
                ),
                (
                    "In 1916, President Woodrow Wilson signed the National Park Service Organic Act, which "
                    "created the National Park Service (NPS) within the Department of the Interior to conserve "
                    "scenery, wildlife, and historic objects unimpaired for future generations."
                ),
            ],
        ),
        (
            "Page 2: Grand Canyon National Park",
            [
                (
                    "Grand Canyon National Park in northern Arizona protects one of the most dramatic geological "
                    "formations on Earth. Over millions of years, the Colorado River carved the steep-sided "
                    "gorge through layered red rock strata."
                ),
                (
                    "The Grand Canyon is 277 river miles (446 kilometers) long, up to 18 miles (29 kilometers) "
                    "wide, and reaches a maximum depth of over a mile (6,093 feet or 1,857 meters)."
                ),
                (
                    "Most visitors view the canyon from the South Rim, which remains open year-round at an "
                    "elevation of roughly 7,000 feet, whereas the higher North Rim (around 8,000 feet) closes "
                    "during heavy winter snowfall."
                ),
            ],
        ),
        (
            "Page 3: Yosemite and Sequoia in California",
            [
                (
                    "Yosemite National Park lies in California's Sierra Nevada mountain range and is famous for "
                    "its glacier-carved granite cliffs, giant sequoia groves, and towering waterfalls such as "
                    "Yosemite Falls."
                ),
                (
                    "Two of Yosemite Valley's most iconic granite monoliths are El Capitan, a 3,000-foot vertical "
                    "rock formation popular with rock climbers, and Half Dome, which rises nearly 4,800 feet "
                    "above the valley floor."
                ),
                (
                    "Further south in the Sierra Nevada, Sequoia National Park is home to the General Sherman "
                    "Tree. Measured by trunk volume (about 52,500 cubic feet), General Sherman is the largest "
                    "known living single-stem tree on Earth."
                ),
            ],
        ),
    ]

    _write_multipage_pdf(
        "nasa_apollo_11_summary.pdf",
        "Apollo 11 Lunar Mission Summary",
        apollo_pages,
    )
    _write_multipage_pdf(
        "python_pep8_style_guide.pdf",
        "Python PEP 8 Style Guide Essentials",
        pep8_pages,
    )
    _write_multipage_pdf(
        "us_national_parks_overview.pdf",
        "United States National Parks Overview",
        parks_pages,
    )


if __name__ == "__main__":
    generate_all_samples()
    print("Generated 3 sample PDFs in sample_docs/")
