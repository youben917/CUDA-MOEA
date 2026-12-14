"""The release workflow runs this check before publishing either artifact."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ReleaseNotesTests(unittest.TestCase):
    def test_bilingual_changelog(self):
        metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version = "([^"]+)"', metadata, re.MULTILINE).group(1)
        histories = []
        for filename, heading in (("README.md", "Changelog"), ("README.zh-CN.md", "更新日志")):
            text = (ROOT / filename).read_text(encoding="utf-8")
            self.assertIn(f"](#{heading.lower()})", text, filename)
            _, marker, rest = text.partition(f"\n## {heading}\n")
            self.assertTrue(marker, filename)
            section = rest.split("\n## ", 1)[0]
            entries = re.split(r"^### v(\d+\.\d+\.\d+)\s*$", section, flags=re.MULTILINE)
            versions = entries[1::2]
            self.assertEqual(versions[:1], [version], filename)
            self.assertEqual(len(versions), len(set(versions)), filename)
            self.assertRegex(entries[2], r"(?m)^- \S", filename)
            histories.append(versions)
        self.assertEqual(*histories)


if __name__ == "__main__":
    unittest.main()
