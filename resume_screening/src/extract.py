import hashlib
import io
import re
import stat
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

import pdfplumber
import pypdfium2 as pdfium
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

EDUCATION = [("phd", "PhD"), ("doctorate", "PhD"), ("mba", "MBA"),
             ("master", "Master's"), ("m.tech", "Master's"), ("m.sc", "Master's"),
             ("m.e", "Master's"), ("bachelor", "Bachelor's"), ("b.tech", "Bachelor's"),
             ("b.e", "Bachelor's"), ("b.sc", "Bachelor's"), ("b.com", "Bachelor's"),
             ("diploma", "Diploma")]

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_ZIP_MEMBERS = 500
MAX_ZIP_MEMBER_BYTES = 20 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 200
MAX_RESUMES_PER_SCREENING = 200
MIN_RESUME_TEXT_CHARS = 50
_YEAR_COUNT = re.compile(r"(?P<years>\d{1,2})\+?\s*(?:years?|yrs?)\b", re.I)
_AGE_BEFORE_YEAR = re.compile(r"\b(?:age|aged)\s*(?:is\s*)?[:\-]?\s*$", re.I)
_AGE_AFTER_YEAR = re.compile(r"^\s*(?:old|of\s+age)\b", re.I)
_COURSE_BEFORE_YEAR = re.compile(
    r"\b(?:course|program|programme|degree|diploma|training|study)"
    r"(?:\s+\w+){0,3}\s+(?:lasted|takes|took|duration(?:\s+of)?|"
    r"length|is|was|for)[:\-]?\s*$",
    re.I,
)
_COURSE_AFTER_YEAR = re.compile(
    r"^\s+(?:of\s+)?(?:a\s+)?(?:(?:\w+)\s+){0,2}"
    r"(?:course|program|programme|degree|diploma|training|study)\b",
    re.I,
)

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
NESTED_ARCHIVE_EXTENSIONS = {
    ".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz",
}


class ResumeExtractionError(ValueError):
    """Raised when an uploaded document cannot be safely read or has no text."""


def _normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return " ".join(text.split())


def _is_password_error(error):
    details = f"{type(error).__name__} {error}".casefold()
    return any(word in details for word in ("password", "decrypt", "encrypted"))


def _pdfium_text(data):
    document = None
    try:
        document = pdfium.PdfDocument(data)
        pages = []
        for page in document:
            text_page = page.get_textpage()
            try:
                pages.append(text_page.get_text_range())
            finally:
                text_page.close()
        return " ".join(pages)
    finally:
        if document is not None:
            document.close()


def _pdf_text(data):
    extracted = []
    errors = []
    readers = (
        _pdfium_text,
        lambda value: _pdfplumber_text(value),
    )
    for reader in readers:
        try:
            text = reader(data)
            if text:
                extracted.append(text)
        except Exception as error:
            errors.append(error)

    if extracted:
        return max(extracted, key=lambda text: len(_normalize_text(text)))
    if any(_is_password_error(error) for error in errors):
        raise ResumeExtractionError(
            "PDF is password-protected. Remove its password and upload it again."
        ) from errors[-1]
    raise ResumeExtractionError(
        "Could not read the PDF. It may be corrupted, unsupported, or image-only."
    ) from (errors[-1] if errors else None)


def _pdfplumber_text(data):
    with pdfplumber.open(io.BytesIO(data), password="") as pdf:
        return " ".join(page.extract_text() or "" for page in pdf.pages)


def _validate_zip(archive, *, require_docx_parts=False, reject_nested=True):
    infos = archive.infolist()
    if not infos:
        raise ResumeExtractionError("ZIP archive is empty.")
    if len(infos) > MAX_ZIP_MEMBERS:
        raise ResumeExtractionError(
            f"ZIP archive exceeds the {MAX_ZIP_MEMBERS}-entry limit."
        )

    total_size = 0
    names = set()
    for info in infos:
        raw_name = info.filename
        normalized_name = raw_name.replace("\\", "/")
        path_parts = normalized_name.split("/")
        if (not raw_name or "\x00" in raw_name or normalized_name.startswith("/")
                or re.match(r"^[A-Za-z]:", normalized_name)
                or any(part == ".." for part in path_parts)):
            raise ResumeExtractionError("ZIP archive contains an unsafe file path.")

        mode = (info.external_attr >> 16) & 0xFFFF
        if stat.S_ISLNK(mode):
            raise ResumeExtractionError("ZIP archive contains a symbolic link.")
        if info.flag_bits & 0x1:
            raise ResumeExtractionError("Encrypted ZIP entries are not supported.")

        suffix = PurePosixPath(normalized_name).suffix.casefold()
        if reject_nested and suffix in NESTED_ARCHIVE_EXTENSIONS:
            raise ResumeExtractionError(
                "Nested archives are not supported. Upload resumes directly in one ZIP."
            )
        if info.file_size < 0 or info.compress_size < 0:
            raise ResumeExtractionError("ZIP archive contains invalid size metadata.")
        if info.file_size > MAX_ZIP_MEMBER_BYTES:
            raise ResumeExtractionError(
                f"ZIP member exceeds the {MAX_ZIP_MEMBER_BYTES // (1024 * 1024)} MB limit."
            )
        total_size += info.file_size
        if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ResumeExtractionError(
                "ZIP archive exceeds the "
                f"{MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MB total "
                "decompression limit."
            )
        if (info.file_size
                > max(info.compress_size, 1) * MAX_ZIP_COMPRESSION_RATIO):
            raise ResumeExtractionError(
                "ZIP archive contains an entry with an unsafe compression ratio."
            )
        names.add(normalized_name)

    if require_docx_parts and not {
        "[Content_Types].xml", "word/document.xml"
    }.issubset(names):
        raise ResumeExtractionError("DOCX package is missing required document parts.")

    try:
        if archive.testzip() is not None:
            raise ResumeExtractionError("ZIP archive failed its integrity check.")
    except ResumeExtractionError:
        raise
    except Exception as error:
        raise ResumeExtractionError("ZIP archive is corrupted or unsupported.") from error
    return infos


def _docx_text(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            _validate_zip(archive, require_docx_parts=True, reject_nested=False)
        document = Document(io.BytesIO(data))
    except ResumeExtractionError:
        raise
    except Exception as error:
        raise ResumeExtractionError("Could not read the DOCX. The file may be invalid or corrupted.") from error

    pieces = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            pieces.append(block.text)
        elif isinstance(block, Table):
            pieces.extend(cell.text for row in block.rows for cell in row.cells)
    for section in document.sections:
        for story in (section.header, section.footer):
            pieces.extend(paragraph.text for paragraph in story.paragraphs)
            pieces.extend(
                cell.text
                for table in story.tables
                for row in table.rows
                for cell in row.cells
            )
    return " ".join(pieces)


def _extract_resume(name, data):
    suffix = Path(name).suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ResumeExtractionError("Unsupported file type. Use PDF or DOCX.")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ResumeExtractionError("Uploaded file data is not valid.")
    data = bytes(data)
    if not data:
        raise ResumeExtractionError("File is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ResumeExtractionError(
            f"File exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
        )

    text = _pdf_text(data) if suffix == ".pdf" else _docx_text(data)
    normalized = _normalize_text(text)
    if not normalized:
        raise ResumeExtractionError(
            "No readable text was extracted. The file may be empty or image-only."
        )
    return normalized


def _uploaded_payload(upload):
    name = getattr(upload, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ResumeExtractionError("Uploaded file has no valid filename.")
    getvalue = getattr(upload, "getvalue", None)
    if not callable(getvalue):
        raise ResumeExtractionError("Uploaded file data could not be read.")
    try:
        return name, getvalue()
    except Exception as error:
        raise ResumeExtractionError("Uploaded file data could not be read.") from error


def read_resume(file):
    """Read a PDF or DOCX upload and return normalized, non-empty text."""
    name, data = _uploaded_payload(file)
    return _extract_resume(name, data)


def _report(reports, name, status, message):
    reports.append({"name": name, "status": status, "message": message})


def _add_resume(name, data, items, reports, seen_text):
    if len(items) >= MAX_RESUMES_PER_SCREENING:
        _report(
            reports, name, "failure",
            f"Screening is limited to {MAX_RESUMES_PER_SCREENING} readable resumes.",
        )
        return
    try:
        text = _extract_resume(name, data)
        if len(text) < MIN_RESUME_TEXT_CHARS:
            raise ResumeExtractionError(
                f"Only {len(text)} readable characters were extracted; "
                f"at least {MIN_RESUME_TEXT_CHARS} are required."
            )
    except ResumeExtractionError as error:
        _report(reports, name, "failure", str(error))
        return

    fingerprint = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
    if fingerprint in seen_text:
        _report(reports, name, "skipped", "Duplicate resume text; skipped.")
        return
    seen_text.add(fingerprint)
    items.append({"name": Path(name).stem, "text": text})
    _report(reports, name, "success", f"Extracted {len(text)} characters.")


def _process_zip(name, data, items, reports, seen_text):
    if not data:
        _report(reports, name, "failure", "ZIP file is empty.")
        return
    if len(data) > MAX_FILE_BYTES:
        _report(
            reports, name, "failure",
            f"ZIP file exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB upload limit.",
        )
        return

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = _validate_zip(archive)
            resume_infos = [
                info for info in infos
                if not info.is_dir()
                and PurePosixPath(info.filename.replace("\\", "/")).suffix.casefold()
                in SUPPORTED_EXTENSIONS
                and "__MACOSX" not in info.filename.replace("\\", "/")
            ]
            if not resume_infos:
                raise ResumeExtractionError("ZIP archive contains no PDF or DOCX resumes.")
            if len(resume_infos) > MAX_RESUMES_PER_SCREENING:
                raise ResumeExtractionError(
                    f"ZIP archive exceeds the {MAX_RESUMES_PER_SCREENING}-resume limit."
                )

            _report(
                reports, name, "success",
                f"Archive validated; found {len(resume_infos)} PDF/DOCX resume(s).",
            )
            for info in infos:
                if info.is_dir() or info in resume_infos or "__MACOSX" in info.filename:
                    continue
                _report(
                    reports, info.filename, "skipped",
                    "Unsupported archive entry; only PDF and DOCX resumes are processed.",
                )

            for info in resume_infos:
                try:
                    with archive.open(info) as member:
                        member_data = member.read(MAX_ZIP_MEMBER_BYTES + 1)
                    if len(member_data) > MAX_ZIP_MEMBER_BYTES:
                        raise ResumeExtractionError(
                            "ZIP member exceeds the "
                            f"{MAX_ZIP_MEMBER_BYTES // (1024 * 1024)} MB limit."
                        )
                    if len(member_data) != info.file_size:
                        raise ResumeExtractionError("ZIP member is incomplete or corrupted.")
                    _add_resume(
                        info.filename, member_data, items, reports, seen_text
                    )
                except ResumeExtractionError as error:
                    _report(reports, info.filename, "failure", str(error))
                except Exception as error:
                    _report(
                        reports, info.filename, "failure",
                        "Could not read this ZIP member; it may be corrupted.",
                    )
    except ResumeExtractionError as error:
        _report(reports, name, "failure", str(error))
    except Exception as error:
        _report(
            reports, name, "failure",
            "ZIP archive is corrupted, encrypted, or uses unsupported compression.",
        )


def process_uploads(files):
    """Return valid candidate records and per-file processing reports."""
    items = []
    reports = []
    seen_text = set()
    for upload in files or []:
        try:
            name, data = _uploaded_payload(upload)
        except ResumeExtractionError as error:
            _report(reports, getattr(upload, "name", "Uploaded file"), "failure", str(error))
            continue

        if Path(name).suffix.casefold() == ".zip":
            _process_zip(name, data, items, reports, seen_text)
        else:
            _add_resume(name, data, items, reports, seen_text)
    return items, reports


def load_many(files):
    """Backwards-compatible helper returning only readable, unique resumes."""
    items, _ = process_uploads(files)
    return items


def extract_experience_years(text):
    """Extract year counts while excluding age and course-duration mentions."""
    value = str(text)
    years = []
    for match in _YEAR_COUNT.finditer(value):
        clause_start = max(
            (value.rfind(separator, 0, match.start()) + 1
             for separator in ".!?,;\n\r"),
            default=0,
        )
        clause_end_candidates = [
            value.find(separator, match.end()) for separator in ".!?,;\n\r"
        ]
        clause_end = min(
            (position for position in clause_end_candidates if position >= 0),
            default=len(value),
        )
        before = value[max(clause_start, match.start() - 48):match.start()]
        after = value[match.end():min(clause_end, match.end() + 48)]
        if _AGE_BEFORE_YEAR.search(before) or _AGE_AFTER_YEAR.search(after):
            continue
        if _COURSE_BEFORE_YEAR.search(before) or _COURSE_AFTER_YEAR.search(after):
            continue
        years.append(int(match.group("years")))
    return max(years, default=0)


def extract_info(text):
    low = text.lower()
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
    phone = re.search(r"(\+?\d[\d\s\-]{8,}\d)", text)
    years = extract_experience_years(low)
    edu = next((label for key, label in EDUCATION
                if re.search(r"\b" + re.escape(key) + r"\b", low)), "Not found")
    cert = "Yes" if re.search(r"certif", low) else "No"
    return {
        "Email": email.group(0) if email else "Not found",
        "Phone": phone.group(1).strip() if phone else "Not found",
        "Experience": f"{years} years" if years else "Not stated",
        "Education": edu,
        "Certifications": cert,
    }
