import unittest

from src.adapters.preprocessing.text_cleaner import NLTKPreprocessor


class TestNLTKPreprocessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preprocessor = NLTKPreprocessor()

    def test_lowercases_and_removes_common_stopwords(self):
        result = self.preprocessor.clean("THIS is a TEST message")
        self.assertIn("test", result)
        self.assertIn("message", result)
        self.assertNotIn("this", result)

    def test_replaces_urls(self):
        result = self.preprocessor.clean("Visit https://example.com now")
        self.assertIn("urltoken", result)
        self.assertNotIn("https", result)


if __name__ == "__main__":
    unittest.main()
