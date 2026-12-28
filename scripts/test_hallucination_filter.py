"""Unit tests for deterministic hallucination filtering."""
import unittest

from hallucination_filter import detect_segment


class HallucinationFilterTests(unittest.TestCase):
    def test_long_character_run(self):
        self.assertIn("long_repeated_character_run", detect_segment("pleaseeeeeeeeeeeeeeeee stop"))

    def test_repeated_word(self):
        self.assertIn("repeated_word", detect_segment("the the the the the"))

    def test_repeated_phrase(self):
        self.assertIn("repeated_phrase", detect_segment("hello there hello there hello there"))

    def test_dictionary_echo_requires_dense_list(self):
        terms = {f"term{i}" for i in range(12)}
        self.assertIn("dictionary_echo", detect_segment(
            ", ".join(sorted(terms)), terms))
        self.assertNotIn("dictionary_echo", detect_segment(
            "I use term1 in a normal sentence.", terms))

    def test_normal_spoken_text_is_not_flagged(self):
        self.assertEqual([], detect_segment(
            "I opened the settings menu and selected the audio device."))


if __name__ == "__main__":
    unittest.main()
