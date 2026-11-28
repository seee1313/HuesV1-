import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for model tests")
class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import HuesV1Pro

        cls.module = HuesV1Pro

    def test_tokenizer_round_trip_keeps_words(self):
        tokenizer = self.module.DynamicWordTokenizer()
        ids = tokenizer.encode("Привет бро!", learn_vocab=True)
        self.assertEqual(tokenizer.decode(ids), "Привет бро!")

    def test_unknown_tokens_do_not_mutate_vocab_when_learning_is_disabled(self):
        tokenizer = self.module.DynamicWordTokenizer()
        vocab_size = tokenizer.next_id
        ids = tokenizer.encode("слово_которого_нет", learn_vocab=False)
        self.assertEqual(ids[1], 1)
        self.assertEqual(tokenizer.next_id, vocab_size)

    def test_model_forward_returns_expected_shapes(self):
        model = self.module.EvolvingBrain1M(vocab_limit=64, d_model=16, n_heads=4, initial_experts=3)
        token_ids = torch.tensor([[2, 7, 3]], dtype=torch.long)
        logits, hidden, active = model.forward_150_passes(token_ids, num_passes=2)
        self.assertEqual(tuple(logits.shape), (1, 3, 64))
        self.assertEqual(tuple(hidden.shape), (1, 3, 16))
        self.assertTrue(active)
        self.assertLessEqual(len(active), 4)


if __name__ == "__main__":
    unittest.main()
