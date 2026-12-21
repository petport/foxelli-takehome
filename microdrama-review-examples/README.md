# Example episodes for the review tool

Five episodes from four of our series, each with every cut the editor uploaded
and the timecoded notes our strategists left on it. Use them to see what useful
feedback looks like and to test your AI review against it. Two are episodes 4
and 6 of the same series, so you can try series memory on them.

- Bound to the Demon King, Episode 04: 4 cuts, 24 notes
- Bound to the Demon King, Episode 06: 5 cuts, 20 notes
- Everyone But Her, Episode 12: 4 cuts, 27 notes
- The Haunted Crew, Episode 01: 3 cuts, 38 notes
- The Villain's Therapist, Episode 01: 5 cuts, 34 notes

## Layout

    <Series>/
      series.json        the series bible (logline, tone, world...), the characters, and which image shows whom
      cast/              reference images of the characters, as the editors use them to generate shots
      <Episode>/
        v1.mp4, v2.mp4   every cut, oldest first; the highest number is the latest cut
        notes.json       notes per version: time in seconds, an m:ss.s timecode, the text, any replies
        notes.md         the same notes, easier to read

A note on version N was written while watching vN.mp4, so its time points into
that cut. Later cuts often fix the issue, move the moment or remove it. Keeping
track of that is the problem the tool is meant to solve. The latest cut of an
episode may have no notes yet.

Cast image names follow the editors' library, so a character can have more than
one image (two looks, a reference sheet) and names may differ in case or detail
from the bible. The cuts are re-encoded to keep the download small; picture size
and timing are unchanged.

Strategists write quickly and informally, so some notes are a single word or
refer back to an earlier cut. These episodes are internal material: please
don't share them outside this task.
