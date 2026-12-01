import re
from langchain_core.documents import Document

#written by copilot, tweaked
CHAPTER_HEADER_RE = re.compile(
    r"^CHAPTER\s+(?P<chapter>\d+(?:\.\d+)*-\d+(?:\.\d+)*)\s*$",
    re.IGNORECASE,
)
SECTION_HEADER_RE = re.compile(
    r"^\s*(?P<section>\d+(?:\.\d+)*-\d+(?:\.\d+)*-\d{3,}(?:\.\d+)*)"
    r"[ \t\u00a0]+(?P<section_title>\S.*)$"
)

THREE_NON_BREAKING_SPACES_RE = re.compile(r"(?:\xa0){3}")

#written by copilot, tweaked
def parse_sections(text: str) -> list[Document]: 
    lines = text.splitlines()
    chapters = [
        (index, match.group("chapter"))
        for index, line in enumerate(lines)
        if (match := CHAPTER_HEADER_RE.match(line.strip())) is not None
    ]

    documents = []
    for chapter_index, (chapter_start, chapter_number) in enumerate(chapters):
        chapter_end = (
            chapters[chapter_index + 1][0]
            if chapter_index + 1 < len(chapters)
            else len(lines)
        )
        headings = []
        for line_index in range(chapter_start + 1, chapter_end):
            match = SECTION_HEADER_RE.match(lines[line_index])
            if (
                match is not None
                and match.group("section").rsplit("-", 1)[0] == chapter_number
                and match.group("section_title")[0].isupper()
            ):
                headings.append((line_index, match))

        if not headings:
            continue

        first_section = headings[0][1].group("section")
        body_start = next(
            (
                index
                for index, match in headings[1:]
                if match.group("section") == first_section
            ),
            None,
        )
        if body_start is None:
            continue

        section_headings = [
            (index, match) for index, match in headings if index >= body_start
        ]
        for heading_index, (start, match) in enumerate(section_headings):
            end = (
                section_headings[heading_index + 1][0]
                if heading_index + 1 < len(section_headings)
                else chapter_end
            )
            section_number = match.group("section")
            title_number, chapter_part, *_ = section_number.split("-")
            page_content = " ".join(lines[start:end]).strip()
            #page_content = re.sub(r"\xa0", "", re.sub(r"\s+", " ", page_content).strip())  # Replace multiple whitespace characters with a single space and strip leading/trailing whitespace
            
            if page_content:
                docs = THREE_NON_BREAKING_SPACES_RE.split(page_content)  # Split on \xa0\xa0\xa0 (three non-breaking spaces) which indicates a new paragraph or section within the same section
                for doc in docs:
                    doc = re.sub(r"\s+", " ", THREE_NON_BREAKING_SPACES_RE.sub("", doc)).strip()  # clean up extra whitespace and remove the three non-breaking spaces
                    if doc and not SECTION_HEADER_RE.match(doc):  # Only add non-empty documents that are not the section title itself
                        documents.append(
                            Document(
                                page_content=doc.strip(),
                                metadata={
                                    "section": section_number,
                                    "section_title": match.group("section_title").strip(),
                                    "chapter": f"{title_number}-{chapter_part}",
                                    "title": title_number,
                                    "source_line": start + 1,
                                },
                            )
                        )
                

    if not documents:
        raise ValueError("No municipal code sections were found in the input file.")
    return documents





