# Submission inputs still needed

This file tracks the user-provided information that the automated DSP submission
pipeline cannot infer from experiments or source files. Some filenames still contain
`TSP` because they are reused by the stricter evidence pipeline.

## 1. Applied Sciences decision text

Replace the placeholder contents of:

```text
$env:USERPROFILE\Desktop\AppliedSciences_decision_paste_here.txt
```

with the complete unedited Applied Sciences decision email. Keep administrative
headers, editor text, and manuscript identifiers if they are present.

The import gate requires:

- at least 200 characters;
- the terms `Applied Sciences` and `decision`;
- no `DECISION_TEXT_PLACEHOLDER` text.

## 2. Supporting document fields

After the decision text has been imported, run:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_supporting_documents.py `
  --project . `
  --target-journal "Digital Signal Processing" `
  --corresponding-author "<name and email>" `
  --funding-statement "<exact funding statement>" `
  --conflict-statement "<exact conflict-of-interest statement>" `
  --previous-decision-date "<YYYY-MM-DD>" `
  --previous-manuscript-id "<Applied Sciences manuscript id>"
```

Required values:

- corresponding author name and email;
- exact funding statement;
- exact conflict-of-interest statement;
- Applied Sciences decision date;
- Applied Sciences manuscript identifier.

## 3. Current automation-owned waits

These should complete without manual edits once their prerequisites are ready:

- finish LOCATA dev/eval downloads;
- extract and verify LOCATA `dataset_manifest.json`;
- run formal LOCATA evaluation, classical baselines, and paired ablations;
- populate final result tables;
- render the final manuscript PDF after audited DSP result text is available;
- run the final audit and write `results/formal/pipeline_complete.json`.
