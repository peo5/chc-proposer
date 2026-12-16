"""Replay stored atoms.

PATH is either
  * a gens file (.jsonl, rows {"stem", "path", "samples": [text, ...]}): the row whose `path`
    basename equals the problem file's basename (or whose `stem` does) supplies the samples;
  * any other file: its whole text is one sample, lines like `inv: (<= i n)`.
"""
import json
import os


class FileProposer:
    def __init__(self, path):
        self.path, self.rows = path, None
        if path.endswith(".jsonl"):
            self.rows = [json.loads(line) for line in open(path)]

    def propose(self, src, ctx, name=None):
        """Samples for the problem called `name` (a file basename or a stem)."""
        if self.rows is None:
            return [open(self.path).read()]
        for r in self.rows:
            if name in (r.get("stem"), os.path.basename(r.get("path", ""))):
                return list(r["samples"])
        return []
