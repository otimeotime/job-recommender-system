"""Make small PDF files for the tests, without extra libraries. Text can only use Windows-1252
characters.
"""


def _escape(text):
    """Usage: Escape the special characters of PDF text.
    Input: text.
    Output: the escaped text.
    """
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages, drawings=None):
    """Usage: Make a PDF from lines of text.
    Input: pages (each a list of lines, or of (x, y, lines) blocks), drawings (PDF drawing commands
    per page, or None).
    Output: the PDF as bytes.
    """
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    page_ids = []
    for number, page in enumerate(pages):
        blocks = page if page and isinstance(page[0], tuple) else ([(50, 780, page)] if page else [])
        stream = []
        for x, y, lines in blocks:
            stream.append(f"BT /F1 10 Tf 12 TL {x} {y} Td")
            stream += [f"({_escape(line)}) Tj T*" for line in lines]
            stream.append("ET")
        if drawings and number < len(drawings) and drawings[number]:
            stream.append(drawings[number])
        body = "\n".join(stream).encode("cp1252")
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body))
        content_id = len(objects)
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % content_id)
        page_ids.append(len(objects))
    kids = " ".join(f"{i} 0 R" for i in page_ids).encode()
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))

    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)
