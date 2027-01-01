"""Portable checks using only the standard library and the distributed files."""
from pathlib import Path
import hashlib
import sys
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "study"))
import tools_cli as cli


class Study(TestCase):
    def test_radical(self):
        self.assertIn("x = 8", cli.exercise(["solve", "sqrt(x+1)=3"]))

    def test_steps(self):
        self.assertIn("same solution", cli.exercise(["linear", "2*x+2=10", "2*x=8", "x=4"]))
        self.assertIn("line 2", cli.exercise(["quadratic", "x^2=9", "x=3"]))

    def test_motion(self):
        question = "initial velocity=0 m/s; final velocity=12 m/s; displacement=36 m. Find elapsed time."
        self.assertIn("6 s", cli.exercise(["motion", question]))

    def test_quizzes(self):
        for cmd, answer in [("energy", "7 m/s"), ("derivatives", "2*x")]:
            with patch("builtins.input", side_effect=[answer, "quit"]), patch("builtins.print") as output:
                self.assertEqual(cli.exercise([cmd]), "Quiz closed.")
                self.assertIn("Question 1", str(output.call_args_list[0]))
                self.assertIn("correct", str(output.call_args_list[1]).lower())

    def test_vm(self):
        code = cli.exercise(["compile", "Hi"])
        self.assertIn('"Hi"', cli.exercise(["run", code]))
        with self.assertRaises(ValueError):
            cli.exercise(["compile", "X" * 61])
        with self.assertRaises(ValueError):
            cli.exercise(["run", "["])


class Distribution(TestCase):
    def test_desktop_assets(self):
        for path in ("web/index.html", "web/chat.html", "web/app.js", "web/chat-app.js",
                     "web/manual.pdf", "engine/fresh_digit_bpe_2048.json"):
            self.assertTrue((ROOT / "foundry" / path).is_file(), path)
        self.assertTrue((ROOT / "foundry/web/manual.pdf").read_bytes().startswith(b"%PDF"))

    def test_source_checksums(self):
        for row in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            expected, name = row.split("  ", 1)
            actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, name)


if __name__ == "__main__":
    main()
