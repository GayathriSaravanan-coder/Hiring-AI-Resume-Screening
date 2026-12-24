import io
import unittest
import zipfile
from unittest.mock import patch

from docx import Document

from src import extract
from src.extract import (
    extract_experience_years,
    extract_info,
    load_many,
    process_uploads,
    read_resume,
)


RESUME_TEXT = (
    "Experienced data scientist with five years of Python, SQL, analytics, "
    "machine learning, dashboard development, and stakeholder communication."
)


class UploadedFile:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def make_docx(text, include_extras=True):
    document = Document()
    document.add_paragraph(text)
    if include_extras:
        document.sections[0].header.paragraphs[0].text = "Professional profile"
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Skills"
        table.cell(0, 1).text = "Communication"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pdf(text):
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 750 Td ({escaped}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
         b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii")
        + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def make_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buffer.getvalue()


class ResumeExtractionTests(unittest.TestCase):
    def test_age_and_course_duration_are_not_extracted_as_work_experience(self):
        text = (
            "Age: 25 years old. Course duration: 2 years. "
            "Completed a 1 year course. "
            "Worked for 3 years in data science."
        )

        self.assertEqual(extract_experience_years(text), 3)
        self.assertEqual(extract_info(text)["Experience"], "3 years")

    def test_age_and_course_duration_alone_are_not_experience(self):
        text = (
            "Age 25 years old. Course duration: 2 years. "
            "Completed a 1 year course."
        )

        self.assertEqual(extract_experience_years(text), 0)
        self.assertEqual(extract_info(text)["Experience"], "Not stated")

    def test_reads_text_from_pdf(self):
        uploaded = UploadedFile("candidate.pdf", make_pdf(RESUME_TEXT))

        text = read_resume(uploaded)

        self.assertIn("Experienced data scientist", text)
        self.assertIn("stakeholder communication", text)

    def test_reads_text_from_docx_paragraph_header_and_table(self):
        uploaded = UploadedFile("candidate.docx", make_docx(RESUME_TEXT))

        text = read_resume(uploaded)

        self.assertIn("Experienced data scientist", text)
        self.assertIn("Professional profile", text)
        self.assertIn("Communication", text)

    def test_empty_files_are_reported_and_excluded(self):
        candidates, reports = process_uploads([
            UploadedFile("empty.pdf", b""),
            UploadedFile("empty.docx", b""),
        ])

        self.assertEqual(candidates, [])
        self.assertEqual([report["status"] for report in reports], ["failure", "failure"])
        self.assertTrue(all("empty" in report["message"].lower() for report in reports))

    def test_invalid_docx_and_pdf_are_reported(self):
        candidates, reports = process_uploads([
            UploadedFile("invalid.docx", b"not a DOCX package"),
            UploadedFile("invalid.pdf", b"not a PDF document"),
        ])

        self.assertEqual(candidates, [])
        self.assertEqual([report["status"] for report in reports], ["failure", "failure"])

    def test_password_protected_pdf_has_clear_error(self):
        uploaded = UploadedFile("locked.pdf", b"%PDF-1.4")
        with patch.object(extract, "_pdfium_text", side_effect=ValueError("Password required")), \
                patch.object(extract, "_pdfplumber_text", side_effect=ValueError("Password required")):
            with self.assertRaisesRegex(extract.ResumeExtractionError, "password-protected"):
                read_resume(uploaded)

    def test_short_resume_is_excluded_with_reason(self):
        candidates, reports = process_uploads([
            UploadedFile("short.docx", make_docx("Too short", include_extras=False)),
        ])

        self.assertEqual(candidates, [])
        self.assertEqual(reports[-1]["status"], "failure")
        self.assertIn("at least 50", reports[-1]["message"])

    def test_corrupted_zip_is_reported_without_candidates(self):
        damaged = bytearray(make_zip([("note.txt", b"integrity check")]))
        payload_offset = damaged.find(b"integrity check")
        damaged[payload_offset] ^= 0x01

        candidates, reports = process_uploads([
            UploadedFile("damaged.zip", bytes(damaged)),
        ])

        self.assertEqual(candidates, [])
        self.assertEqual(reports[-1]["status"], "failure")
        self.assertIn("integrity", reports[-1]["message"])

    def test_zip_with_unsafe_path_is_rejected(self):
        archive = make_zip([
            ("../candidate.docx", make_docx(RESUME_TEXT)),
            ("candidate.docx", make_docx(RESUME_TEXT)),
        ])

        candidates, reports = process_uploads([UploadedFile("unsafe.zip", archive)])

        self.assertEqual(candidates, [])
        self.assertEqual(reports[-1]["status"], "failure")
        self.assertIn("unsafe file path", reports[-1]["message"])

    def test_nested_archive_rejects_the_whole_zip(self):
        nested = make_zip([("nested.zip", b"not extracted")])
        outer = make_zip([
            ("candidate.docx", make_docx(RESUME_TEXT)),
            ("nested.zip", nested),
        ])

        candidates, reports = process_uploads([UploadedFile("batch.zip", outer)])

        self.assertEqual(candidates, [])
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["status"], "failure")
        self.assertIn("Nested archives", reports[0]["message"])

    def test_zip_resume_is_loaded_and_legacy_list_api_remains(self):
        archive = make_zip([
            ("applicants/candidate.docx", make_docx(RESUME_TEXT)),
            ("__MACOSX/._candidate.docx", make_docx(RESUME_TEXT)),
        ])
        uploaded = UploadedFile("applicants.zip", archive)

        candidates, reports = process_uploads([uploaded])

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["name"], "candidate")
        self.assertTrue(any(report["status"] == "success" for report in reports))
        self.assertEqual(load_many([uploaded]), candidates)

    def test_duplicate_resume_text_is_processed_once(self):
        data = make_docx(RESUME_TEXT)
        candidates, reports = process_uploads([
            UploadedFile("first.docx", data),
            UploadedFile("copy.docx", data),
        ])

        self.assertEqual(len(candidates), 1)
        self.assertEqual([report["status"] for report in reports], ["success", "skipped"])
        self.assertIn("Duplicate", reports[-1]["message"])

    def test_zip_size_limits_are_checked_before_reading_members(self):
        archive = make_zip([("note.txt", b"0123456789")])
        with patch.object(extract, "MAX_ZIP_UNCOMPRESSED_BYTES", 5):
            candidates, reports = process_uploads([UploadedFile("large.zip", archive)])

        self.assertEqual(candidates, [])
        self.assertEqual(reports[-1]["status"], "failure")
        self.assertIn("decompression limit", reports[-1]["message"])

    def test_single_file_size_limit_is_checked(self):
        data = make_pdf(RESUME_TEXT)
        with patch.object(extract, "MAX_FILE_BYTES", len(data) - 1):
            candidates, reports = process_uploads([
                UploadedFile("large.pdf", data),
            ])

        self.assertEqual(candidates, [])
        self.assertEqual(reports[-1]["status"], "failure")
        self.assertIn("limit", reports[-1]["message"])


if __name__ == "__main__":
    unittest.main()
