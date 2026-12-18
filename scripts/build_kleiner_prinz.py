"""Build a DE→Prussian eval set from the Twanksta-normalised Kleiner Prinz pairs.

Input is the output of ``fst/src/prussian_fst/normalize_source.py`` (pairs
with ``pr_twanksta``, ``unknown``, ``ambiguous``).  Only pairs whose Prussian
side normalised completely and unambiguously are kept; the German sentence is
the input, the normalised Prussian sentence the target.  Focus tokens are the
content words (FST POS outside the function-word classes), with the lemma
when all analyses agree on it.

The text is copyrighted (Saint-Exupéry / Palmaitis), so the output stays
local: data/kleiner_prinz*.jsonl is gitignored.  ``--langs de,lt,lv`` gives
all three source versions as input (the Prussian follows the French
original; each version takes its own liberties).

  uv run python scripts/build_kleiner_prinz.py \\
      ~/projekte/prussian-llm/data/kleiner_prinz/pairs/all_pairs.twanksta.jsonl

  uv run inspect eval evals/reconstruction.py --model ... \\
      -T dataset=data/kleiner_prinz.jsonl -T instruct=basevocab -T agent=basic \\
      -T prefix="Translate from German: "

  uv run python scripts/build_kleiner_prinz.py --langs de,lt,lv \\
      --out data/kleiner_prinz_multi.jsonl …/all_pairs.twanksta.jsonl
  … -T dataset=data/kleiner_prinz_multi.jsonl \\
      -T 'prefix="Translate into Old Prussian (the same sentence in three versions):\\n"'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from prussian_fst import api

_OUT = Path(__file__).resolve().parent.parent / "data" / "kleiner_prinz.jsonl"
_WORD = re.compile(r"[^\W\d_]+")
# FST POS without lexical content for the focus metric
_FUNCTION_POS = {"Pr", "Adp", "Po", "CC", "CS", "Pcle", "Pron", "Interj"}
_LANG_NAMES = {"de": "German", "lt": "Lithuanian", "lv": "Latvian"}


def focus_tokens(text: str) -> list[dict]:
    words = _WORD.findall(text)
    analyses = api.tags(sorted({w.lower() for w in words}))
    focus = []
    for w in words:
        readings = analyses[w.lower()]["analyses"]
        if not readings or any(tags[0] in _FUNCTION_POS for _, tags in readings):
            continue
        lemmas = {lemma for lemma, _ in readings}
        focus.append({"form": w, "lemma": lemmas.pop() if len(lemmas) == 1 else w.lower()})
    return focus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs", type=Path)
    ap.add_argument("--out", type=Path, default=_OUT)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--max-words", type=int, default=30)
    ap.add_argument("--langs", default="de",
                    help="comma-separated source versions for the input, e.g. de,lt,lv; "
                         "with several, each line is labelled with its language")
    args = ap.parse_args()
    langs = args.langs.split(",")

    kept = 0
    with args.pairs.open(encoding="utf-8") as src, args.out.open("w", encoding="utf-8") as out:
        for line in src:
            p = json.loads(line)
            gold = p["pr_twanksta"].strip()
            n_words = len(_WORD.findall(gold))
            if p["unknown"] or p["ambiguous"] or not all(p.get(k, "").strip() for k in langs):
                continue
            if not args.min_words <= n_words <= args.max_words:
                continue
            sid = f"klp-{p['chapter']}-{p['idx']}"
            out.write(json.dumps({
                "id": sid,
                "input": (p[langs[0]].strip() if len(langs) == 1 else "\n".join(
                    f"{_LANG_NAMES[k]}: {p[k].strip()}" for k in langs)),
                "target": gold[:1].lower() + gold[1:],
                "metadata": {
                    "gold": gold,
                    "source": p["pr"],
                    **{k: p.get(k, "") for k in ("de", "lt", "lv")},
                    "focus": focus_tokens(gold),
                    "n_words": n_words,
                    "sent_id": sid,
                    "chapter": p["chapter"],
                },
            }, ensure_ascii=False) + "\n")
            kept += 1
    print(f"{kept} samples → {args.out}")


if __name__ == "__main__":
    main()
