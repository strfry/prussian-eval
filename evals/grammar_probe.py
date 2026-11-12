"""Pseudo-tool ``grammar(chapter)`` — probes which grammar chapters a model asks for.

The tool description carries a table of contents in academic terms; the
tool itself has no content yet and answers every call with a stub.  The
calls show up in the transcript (``tool`` events), so a run with
``-T grammar_probe=true`` tells us which chapters are worth writing and
under which names models look for them.
"""

from __future__ import annotations

from inspect_ai.tool import Tool, tool

CHAPTERS = {
    "Nominal morphology": [
        "Case system and case usage",
        "Noun declension",
        "Grammatical gender",
        "Adjective agreement",
        "Definite (pronominal) adjectives",
        "Comparison of adjectives",
        "Adverb formation",
        "Cardinal numerals",
        "Ordinal numerals",
    ],
    "Pronouns": [
        "Personal pronouns",
        "Possessive pronouns",
        "Reflexive pronouns",
        "Demonstrative pronouns",
        "Interrogative pronouns",
        "Relative pronouns",
        "Indefinite and negative pronouns",
        "Articles and definiteness",
    ],
    "Verbal morphology": [
        "Present tense conjugation",
        "Preterite",
        "Future tense",
        "Perfect and pluperfect",
        "Passive voice",
        "Subjunctive",
        "Optative and imperative",
        "Modus relativus (reported speech)",
        "Participles",
        "Infinitive",
        "Gerund (converb)",
        "Reflexive verbs",
        "Modal verbs",
        "Copula and existential constructions",
    ],
    "Syntax": [
        "Word order",
        "Questions (yes/no and wh-questions)",
        "Negation",
        "Prepositions and case government",
        "Genitive attributes",
        "Subordinate clauses",
        "Coordination",
        "Impersonal constructions",
    ],
}

_STUB = ("This chapter is not available yet. Continue with the other tools.")


def _toc() -> str:
    return "\n".join(
        f"{part}:\n" + "\n".join(f"  - {c}" for c in chapters)
        for part, chapters in CHAPTERS.items()
    )


@tool
def grammar() -> Tool:
    async def execute(chapter: str) -> str:
        return _STUB

    execute.__doc__ = (
        "Read one chapter of the Prussian reference grammar.\n\n"
        "Chapters:\n" + _toc() + "\n\n"
        "Args:\n"
        "    chapter: chapter title from the list above.\n"
    )
    return execute
