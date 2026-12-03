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

SINGLE_INDENT = re.compile(r"(?:(?:\xa0){3})[^(\xa0)]*", re.MULTILINE)

THREE_NON_BREAKING_SPACES_RE = re.compile(r"(?:\xa0){3}", re.MULTILINE)

INDENTED_CHUNK_RE = re.compile(r"(?:(?:\xa0){3})+[^(\xa0)]*", re.MULTILINE)

#written by copilot, tweaked
def parse_sections(text: str) -> list[Document]: 
    lines = text.splitlines()
    chapters = [
        (index, match.group("chapter"))
        for index, line in enumerate(lines)
        if (match := CHAPTER_HEADER_RE.match(line.strip())) is not None
    ]
    #print(f"Found {len(chapters)} chapters in the municipal code.")
    documents = []
    for chapter_index, (chapter_start, chapter_number) in enumerate(chapters):
        #print(f"chapter: {chapter_number}")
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

        #print('Found ' + str(len(headings)) + ' headings in chapter ' + chapter_number)
        #print('headings: ' + str(headings))    
        if not headings:
            continue

        first_section = headings[0][1].group("section")
        #print('first_section: ' + first_section)
        body_start = next(
            (
                index
                for index, match in headings[1:]
                if match.group("section") == first_section
            ),
            None,
        )
        #print('body_start: ' + str(body_start))
        if body_start is None:
            continue

        section_headings = [
            (index, match) for index, match in headings if index >= body_start
        ]
        #print(section_headings)
        for heading_index, (start, match) in enumerate(section_headings):
            end = (
                section_headings[heading_index + 1][0]
                if heading_index + 1 < len(section_headings)
                else chapter_end
            )
            section_number = match.group("section")
            title_number, chapter_part, *_ = section_number.split("-")
            page_content = " ".join(lines[start:end]).strip()
            #print('section: ' + section_number + ' title: ' + match.group("section_title").strip() + ' start: ' + str(start) + ' end: ' + str(end) + ' content length: ' + str(len(page_content)))
            
            if page_content:
                docs = SINGLE_INDENT.split(page_content) #split into sections with only one indent
                #print('docs: ' + str(docs))
                for doc in docs:
                    doc = re.sub(r"\s+", " ", THREE_NON_BREAKING_SPACES_RE.sub("", doc)).strip()  # clean up extra whitespace and remove the three non-breaking spaces
                    if doc and not SECTION_HEADER_RE.match(doc):  # Only add non-empty documents that are not the section title itself
                        #print('Document added: ' + doc + '...')  # print the document for debugging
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




def chunk_section_UNUSED(text: str) -> list[str]:
    first_chunk = re.match(r"[^\xa0]*", text).group(0)
    separated_chunks = INDENTED_CHUNK_RE.findall(text)
    headings = [first_chunk] if first_chunk else []
    chunks = []
    last_indentation_level=0
    last_chunk = separated_chunks[0] if separated_chunks else ""
    #print('trying to chunk section:\n' + text + '\n')
    for separated_chunk in separated_chunks:
        number_of_indents = len(re.findall(r"(?:\xa0){3}", separated_chunk))
        if number_of_indents > last_indentation_level:
            headings.append(last_chunk)
            separated_chunk = ''.join(headings) + '\n' + separated_chunk
        elif number_of_indents < last_indentation_level:
            headings = headings[:number_of_indents]
            separated_chunk = ''.join(headings) + '\n' + separated_chunk
        elif number_of_indents == last_indentation_level:
            separated_chunk = ''.join(headings) + '\n' + separated_chunk        
        last_chunk = separated_chunk
        last_indentation_level = number_of_indents
        print('Chunked section:\n' + separated_chunk + '\n')
        chunks.append(separated_chunk)
    #print(f"Chunked section into {len(chunks)} chunks.")
    #print('original text:\n' + text)
    #print('****\n')
    #print('****\n'.join(chunks))
    #print('****\n')   
    return chunks    
    #docs = THREE_NON_BREAKING_SPACES_RE.split(text)  # Split on \xa0\xa0\xa0 (three non-breaking spaces) which indicates a new paragraph or section within the same section

