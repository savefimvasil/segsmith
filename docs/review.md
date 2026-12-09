# Review the least confident photos

```bash
segsmith review ./labels         # opens http://127.0.0.1:8765, nothing leaves your machine
```

<img src="media/review.webp" width="900" alt="The review page: photos sorted worst first; accepting one, changing an object's class and marking a region ignore with the keyboard">

The page lists the photos least-confident first. You accept, reject or fix them with the keyboard and add
missed objects with one click.

| key | action |
|---|---|
| `A` / `R` | accept / reject, go to the next photo |
| `←` `→` | previous / next |
| click | select an object (or a connected region); `Esc` clears the selection |
| `1`–`9`, `0`, `X` | give the selection that class / background / ignore |
| `Shift`+click | add a missed object at that point (SAM 3 point prompt, active class) |
| `O`, `U` | overlay on/off, undo all edits of the photo |

Edits are written straight to the label files; the first edit of a photo keeps the original files in `orig/`,
and `U` brings them back. A region you give a class becomes an instance, so it is in the exports too. The
review status goes into `manifest.jsonl`, the exports are rebuilt when you stop the server (Ctrl-C), and
rejected photos are left out of them.

The confidence score is `(1 - ignore share) × (1 - disagreement share) × mean SAM 3 score` (area-weighted); the
summary after each run tells you how many photos fall under `--review-below` (0.6).
