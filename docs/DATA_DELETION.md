# Data-deletion procedure

The consent text (survey/CHANGES.md item 17) promises that responses are deleted
after the course. Real responses are never committed, but they do exist on the
group's computers and in the shared Google Sheet. Run this checklist after the
course ends (or as soon as the group agrees the data is no longer needed).

## What counts as personal data

- `data/raw/` - the Google Sheets CSV export, free text included. **Most sensitive.**
- `data/clean/` - cleaned/encoded copies, including the anonymised free text.
- `results/real/` and `figures/real/` - per-student tables (anonymous ids, no text).
- The Google Sheet behind the form and the form itself (delete the sheet, close the form).
- Any downloads of the CSV left in Downloads, OneDrive, email or chat attachments.

Fake practice data (`data/fake/`) is made up and needs no deletion.

## Checklist

- [ ] Stop collecting responses (close the form) and export anything still needed for the report.
- [ ] Delete the local raw and cleaned data with the script:
      `python -m roommate.delete_data` (dry run) then
      `python -m roommate.delete_data --yes`
- [ ] Delete `results/real/` and `figures/real/` if they were produced (the script does this).
- [ ] Delete the Google Sheet (File -> Move to trash -> delete permanently) and the form responses tab.
- [ ] Delete stray copies: Downloads, OneDrive, email attachments, chat files.
- [ ] Ask each group member to confirm their copy is gone (record who confirmed).
- [ ] Record the deletion date in the report appendix.

## Note on secure deletion

A normal delete removes the file from the filesystem; on an SSD with TRIM the
data is not recoverable in practice, but no software can guarantee it. If the
course asks for proof, record the date, the folders and who confirmed.

## Script safety

`roommate/delete_data.py` only ever deletes four fixed paths inside the project
folder (see `TARGETS`), refuses to touch anything outside it, and does nothing
without `--yes`.
