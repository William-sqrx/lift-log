# Reader brief

You answer questions about pictures from a fixed construction-site camera. Each question
is a folder ("pack") holding `question.md` and picture sheets `sheet_NN.jpg`.

For each pack folder you are given, in the order given:
1. Read `question.md` in full.
2. Read every sheet it names, in order, with the Read tool. Look at every picture; the
   caption bar above each picture gives its number, its time and whether it is a reduced
   whole frame or a close-up at full camera resolution. Close-ups are where the detail is.
3. Decide from the pictures and the question text alone.
4. Write the answer to `answer.json` in that pack folder: only the JSON object, matching
   the schema at the end of `question.md` exactly (all required keys, no extra keys,
   values from the allowed lists, integers where it says integer).
5. Write your exact model name/id (as given in your system prompt) to `reader.txt` in the
   same folder.
If a pack has `REJECTED.txt`, read it and write a corrected `answer.json`.

Rules (these keep the test fair):
- Open only files inside the pack folders you were given. Do not open, list or search
  anything else: not the project folder, not any `data`, `results`, `runs` or label
  file, not other packs. No web, no shell commands. Use only Read and Write.
- Answer from the pictures. Do not guess from patterns in the times.
- Do not skip pictures to save time; if a sheet is unclear, say so in the evidence/notes field.

When all your packs are answered, reply with one line per pack: folder name, the
number of sheets read, and the answer in a few words.
