# OCR (PP-StructureV3) — notes for Claude

Document OCR on the RTX 2050 (4 GB). Usage is in `README.md`, settings are in `config.yaml`.
The voice collector uses the same GPU, so pause it before large OCR jobs.

## Known issues (as of 22 Nov 2026, from the 18 Nov runs)

1. **The second, smaller table on a page comes out with the wrong shape.**
   - Invoice: 4x2 table, 12.5% of cells exact.
   - Bank statement: second table, 17% of cells exact.
   - Every value from those tables appears in the text (100% of cells found anywhere), so recognition is fine.
   - The fault is in table detection and structure: the small table seems to be merged into, or split from, the table next to it.
   - Details are in `output/test_report.md`.
2. **343 unplaced text lines on `Thesis_hafsa_new.pdf` (117 pages).**
   - The layout model put these lines in no block, so they appear only in the `.txt` fallback and not in the `.md` or `.docx`.
   - Check whether they are real body text or only headers, footers and page numbers.
3. **Formula recognition is off** (`use_formula_recognition: false`, to save VRAM).
   - The thesis has 153 formula blocks, which therefore are not converted to LaTeX.
   - If formulas matter, turn it on for that document only and watch GPU memory (peak was about 2.5 GB without it).

## Reference numbers

- Thesis, 117 pages: 255 s (about 2.2 s per page), peak GPU memory about 2551 MB.
- Test set: every number read correctly (35/35, 45/45, 48/48) and every key field read correctly.
