"""Fill subgen.xml's <Date> and <Changes> from the commits that changed the template.

Run by .github/workflows/template_changelog.yml after a push to main or dev that touches subgen.xml:
    python .github/scripts/template_changelog.py <before-sha> <after-sha>

Unraid shows <Changes> to users as the template's changelog, and catduckgnaf's copy of the template is
synced from it. Each run puts one dated entry on top, listing the subject line of every non-merge commit
in the push that changed subgen.xml, and keeps the newest MAX_ENTRIES entries.

It does nothing (exit 0, file untouched) when the push already changed the <Changes> text itself: a
hand-written entry, this script's own commit, or a dev-to-main merge that carries dev's entry.
"""
import datetime
import re
import subprocess
import sys
from xml.sax.saxutils import escape

TEMPLATE = "subgen.xml"
MAX_ENTRIES = 10
EMPTY_SHA = "0" * 40
CHANGES = re.compile(r"(<Changes>)(.*?)(</Changes>)", re.DOTALL)
DATE = re.compile(r"<Date>[^<]*</Date>")
ENTRY_HEAD = re.compile(r"^### \d{4}-\d{2}-\d{2}$", re.MULTILINE)


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def changes_at(ref):
    try:
        text = git("show", f"{ref}:{TEMPLATE}")
    except subprocess.CalledProcessError:
        return None
    m = CHANGES.search(text)
    return m.group(2).strip() if m else None


def subjects(rng):
    out = git("log", "--no-merges", "--reverse", "--format=%s", rng, "--", TEMPLATE)
    seen, result = set(), []
    for s in (line.strip() for line in out.splitlines()):
        if s and s not in seen:
            seen.add(s)
            result.append(s)
    return result


def update(text, today, items):
    m = CHANGES.search(text)
    if not m:
        raise SystemExit(f"{TEMPLATE} has no <Changes> element")
    old = m.group(2).strip()
    # earlier entries made by this script; anything before the first one is a free-text note, kept as one entry
    starts = [e.start() for e in ENTRY_HEAD.finditer(old)]
    if starts:
        entries = [old[a:b].strip() for a, b in zip(starts, starts[1:] + [len(old)])]
        if starts[0] > 0:
            entries.append(old[:starts[0]].strip())
    else:
        entries = [old] if old else []
    new = "\n".join([f"### {today}"] + [f"- {escape(s)}" for s in items])
    body = "\n\n".join([new] + entries[:MAX_ENTRIES - 1])
    text = text[:m.start()] + m.group(1) + body + m.group(3) + text[m.end():]
    return DATE.sub(f"<Date>{today}</Date>", text, count=1)


def main():
    before, after = sys.argv[1], sys.argv[2]
    base = f"{after}~1" if before == EMPTY_SHA else before
    rng = f"{base}..{after}"
    if changes_at(base) != changes_at(after):
        print("The push already edits <Changes>; leaving it as is.")
        return
    items = subjects(rng)
    if not items:
        print("No non-merge commit in the push changed the template.")
        return
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    with open(TEMPLATE, encoding="utf-8") as f:
        text = f.read()
    with open(TEMPLATE, "w", encoding="utf-8") as f:
        f.write(update(text, today, items))
    print(f"Added {len(items)} change(s) for {today}.")


if __name__ == "__main__":
    main()
