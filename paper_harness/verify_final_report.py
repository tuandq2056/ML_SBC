import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
DRAFTS = ROOT / "artifacts" / "drafts"
OUT = ROOT / "artifacts" / "final_report.md"

PARTS = [
    DRAFTS / "sec_1_intro_related.md",
    DRAFTS / "sec_2_method.md",
    DRAFTS / "sec_3_experiments.md",
    DRAFTS / "sec_4_discussion_appendix.md",
]


def merge_report() -> str:
    chunks = []
    for p in PARTS:
        text = p.read_text(encoding="utf-8").strip()
        chunks.append(text)
    merged = "\n\n---\n\n".join(chunks) + "\n"
    OUT.write_text(merged, encoding="utf-8")
    return merged


def verify(text: str) -> int:
    errors = []
    lines = text.splitlines()
    word_count = len(text.split())
    print(f"[INFO] Merged {OUT.name}: {len(lines)} lines, {word_count:,} words, {len(text.encode('utf-8')):,} bytes")

    # 1. Check [TODO: tags
    todos = re.findall(r"\[TODO:[^\]]*\]", text)
    print(f"[CHECK 1] Remaining [TODO:] tags: {len(todos)}")
    if todos:
        errors.append(f"Found remaining TODO tags: {todos}")

    # 2. Check Equation tags strictly 1..10 in order
    eq_tags = [int(m) for m in re.findall(r"\\tag\{(\d+)\}", text)]
    print(f"[CHECK 2] Equation tags in order: {eq_tags}")
    if eq_tags != list(range(1, 11)):
        errors.append(f"Equation tags mismatch: expected 1..10, got {eq_tags}")

    # 3. Check Tables & Figures headings
    tables = re.findall(r"\*\*(Table\s+(?:\d+|[AB]\.\d+))[:\s]", text)
    figures = re.findall(r"\*\*(Figure\s+\d+)[:\s]", text)
    refs = re.findall(r"^- \*\*\[(\d+)\]\*\*", text, flags=re.MULTILINE)
    print(f"[CHECK 3] Tables found: {tables}")
    print(f"[CHECK 3] Figures found: {figures}")
    print(f"[CHECK 3] References found: {[int(r) for r in refs]}")
    expected_tables = [f"Table {i}" for i in range(1, 10)] + ["Table A.1", "Table B.1", "Table B.2"]
    if tables != expected_tables:
        errors.append(f"Tables mismatch: expected {expected_tables}, got {tables}")
    if figures != ["Figure 1", "Figure 2", "Figure 3"]:
        errors.append(f"Figures mismatch: got {figures}")
    if [int(r) for r in refs] != list(range(1, 15)):
        errors.append(f"References mismatch: got {refs}")

    # 4. Check balanced $ per line (ignoring $$ display blocks)
    odd_dollar_lines = []
    in_code = False
    for idx, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        stripped = line.replace(r"\$", "").replace("$$", "")
        if stripped.count("$") % 2 != 0:
            odd_dollar_lines.append((idx, line[:100]))
    print(f"[CHECK 4] Unbalanced inline $ lines: {len(odd_dollar_lines)}")
    if odd_dollar_lines:
        errors.append(f"Unbalanced $ on lines: {odd_dollar_lines[:5]}")

    # 5. Check banned hallucinated / rejected strings from review_r1.md
    banned = [
        "0.00935",
        "+140 W",
        "p_exact",
        "50 phòng biên",
        "~4.50 ms",
        "~3.80 ms",
        "~2.50 ms",
        "< 1.00 ms",
        "~6.85 ms",
        " bps",
        "108 commits",
        "\\kappa_c",
        "\\mathcal{L}_{\\text{comf}",
    ]
    found_banned = [b for b in banned if b in text]
    print(f"[CHECK 5] Banned / rejected review_r1 strings found: {found_banned}")
    if found_banned:
        errors.append(f"Found banned strings: {found_banned}")

    # 6. Verify required ground-truth numbers from evidence_ledger.md
    required = [
        "0.00931",
        "0.00957",
        "0.00958",
        "0.00971",
        "0.00984",
        "0.00997",
        "0.0066471258",
        "+1.20860",
        "+0.76694",
        "-54.48",
        "-9.65",
        "2.68 ms",
        "4.33 ms",
        "-9.6949",
        "-399.641",
        "10,128,384",
        "0.0445°C",
        "1.585",
        "+1.507",
        "111",
    ]
    missing_req = [r for r in required if r not in text]
    print(f"[CHECK 6] Missing required ground-truth numbers: {missing_req}")
    if missing_req:
        errors.append(f"Missing required numbers: {missing_req}")

    if errors:
        print("\n[FAIL] Verification errors:")
        for e in errors:
            print("  -", e)
        return 1
    print("\n[PASS] ALL 6 AUTOMATED VERIFICATION CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    merged_text = merge_report()
    sys.exit(verify(merged_text))
