import unittest

from config.llm_config import LLMConfigError, ProviderConfig, build_llm_config


class TestLLMConfig(unittest.TestCase):
    def test_build_llm_config_ollama_defaults(self):
        cfg = ProviderConfig(
            provider="ollama",
            model="llama3",
            temperature=0.5,
            base_url="http://localhost:11434/v1",
        )
        llm = build_llm_config(cfg)
        self.assertEqual(llm["temperature"], 0.5)
        self.assertEqual(llm["config_list"][0]["model"], "llama3")
        self.assertTrue(llm["config_list"][0]["base_url"].startswith("http://localhost:11434"))

    def test_build_llm_config_temperature_validation(self):
        cfg = ProviderConfig(provider="ollama", model="llama3", temperature=3.0)
        with self.assertRaises(LLMConfigError):
            build_llm_config(cfg)


if __name__ == "__main__":
    unittest.main()

