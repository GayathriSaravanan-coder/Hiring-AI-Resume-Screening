
import sqlite3
import os
from pathlib import Path
from contextlib import contextmanager

import pandas as pd
from src.extract import extract_info

DB = Path(__file__).resolve().parent.parent / "screening.db"


def persistence_enabled():
    """Local history is opt-in-disabled for public/deployment environments."""
    value = os.getenv("HIRING_AI_DISABLE_PERSISTENCE", "").strip().casefold()
    return value not in {"1", "true", "yes", "on"}


@contextmanager
def conn():
    """Open a database connection and always close it after use."""
    connection = sqlite3.connect(DB, timeout=5)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        with connection:
            yield connection
    finally:
        connection.close()


def init():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, description TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS candidates(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT, email TEXT, phone TEXT,
            experience TEXT, education TEXT);
        CREATE TABLE IF NOT EXISTS scores(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER, candidate_id INTEGER,
            similarity REAL, skill_match REAL, score REAL, status TEXT,
            FOREIGN KEY(job_id) REFERENCES jobs(id),
            FOREIGN KEY(candidate_id) REFERENCES candidates(id));
        """)


def save_run(title, description, res):
    if not persistence_enabled():
        return None

    init()

    with conn() as c:
        job_id = c.execute(
            "INSERT INTO jobs(title, description) VALUES(?, ?)",
            (title, description)
        ).lastrowid

        for _, r in res.iterrows():
            info = extract_info(r["Resume"])

            cand_id = c.execute(
                "INSERT INTO candidates(name, email, phone, experience, education) "
                "VALUES(?, ?, ?, ?, ?)",
                (
                    r["Name"],
                    info["Email"],
                    info["Phone"],
                    info["Experience"],
                    info["Education"],
                ),
            ).lastrowid

            c.execute(
                "INSERT INTO scores(job_id, candidate_id, similarity, skill_match, score, status) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    cand_id,
                    float(r["similarity"]),
                    float(r["skill_match"]),
                    float(r["Score"]),
                    r["Status"],
                ),
            )

    return job_id


def update_run(job_id, res):
    """Update an existing screening with the currently displayed score and labels."""
    if not persistence_enabled():
        return

    init()

    with conn() as c:
        rows = c.execute(
            "SELECT id, candidate_id FROM scores WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()

        if len(rows) != len(res):
            raise ValueError(
                "Saved screening candidate count does not match the current results."
            )

        if not rows:
            raise ValueError("No saved screening exists for this run.")

        for (_, candidate_id), (_, r) in zip(rows, res.iterrows()):
            info = extract_info(r["Resume"])

            c.execute(
                "UPDATE candidates SET name = ?, email = ?, phone = ?, "
                "experience = ?, education = ? WHERE id = ?",
                (
                    r["Name"],
                    info["Email"],
                    info["Phone"],
                    info["Experience"],
                    info["Education"],
                    candidate_id,
                ),
            )

            c.execute(
                "UPDATE scores SET similarity = ?, skill_match = ?, score = ?, status = ? "
                "WHERE job_id = ? AND candidate_id = ?",
                (
                    float(r["similarity"]),
                    float(r["skill_match"]),
                    float(r["Score"]),
                    r["Status"],
                    job_id,
                    candidate_id,
                ),
            )


def history(blind=False):
    if not persistence_enabled():
        return pd.DataFrame(
            columns=[
                "job",
                "candidate",
                "email",
                "score",
                "status",
                "screened_on",
            ]
        )

    init()

    with conn() as c:
        result = pd.read_sql_query(
            """
            SELECT j.title AS job, c.name AS candidate, c.email,
                   s.score, s.status, j.created_at AS screened_on
            FROM scores s
            JOIN jobs j ON j.id = s.job_id
            JOIN candidates c ON c.id = s.candidate_id
            ORDER BY j.id DESC, s.score DESC
            """,
            c,
        )

    if blind:
        result["candidate"] = [
            f"Candidate {index + 1}" for index in range(len(result))
        ]
        result["email"] = "Hidden in blind mode"

    return result
