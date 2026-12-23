"""The guidance file every coding agent reads at the start: small enough to be read whole, and pointing at files that exist."""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AgentDocsTest(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            self.text = f.read()

    def test_small_enough(self):
        self.assertLess(len(self.text.encode()), 10000, "AGENTS.md가 너무 김: 자세한 내용은 docs/로 옮기고 링크만 남길 것(일부 도구는 32 KiB에서 잘라 읽음)")

    def test_named_files_exist(self):
        for path in re.findall(r"`((?:docs|scripts|tests)/[^`\s]+)`", self.text):
            self.assertTrue(os.path.exists(os.path.join(ROOT, path)), f"AGENTS.md가 가리키는 파일 없음: {path}. 옮겼으면 링크를 고칠 것")


if __name__ == "__main__":
    unittest.main()
