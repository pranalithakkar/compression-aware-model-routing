import unittest
from carouter.scoring import score_response


class TestScoring(unittest.TestCase):
    def check(self, dataset, reference, response, correct, status="parsed"):
        result = score_response({"dataset": dataset, "reference": reference}, response)
        self.assertIs(result["correct"], correct)
        self.assertEqual(result["parse_status"], status)

    def test_gsm8k(self):
        for response in ["120", "Final answer: 120.0", "**Final answer:** 120", "10 + 110 = 120\nFinal answer: 120", "Final answer: \\boxed{120}", "Reasoning\n#### 120", "The answer is 120."]:
            with self.subTest(response=response):
                self.check("gsm8k", "120", response, True)
        self.check("gsm8k", "1200", "Final answer: $1,200", True)
        self.check("gsm8k", "-2.5", "Final answer: −2.50", True)
        self.check("gsm8k", "120", "Final answer: 110", False)
        self.check("gsm8k", "120", "120 - 10 = 110", False, "unparsed")
        self.check("gsm8k", "120", "Final answer: 120 or 110", False, "unparsed")
        self.check("gsm8k", "120", "Final answer:", False, "unparsed")
        self.check("gsm8k", "120", "Final answer: 120\nFinal answer: 110", False)

    def test_gsm8k_sentence_and_boxed(self):
        # Real Qwen2.5-1.5B outputs from the pilot that the strict parser rejected.
        def check_q(reference, response, correct, question="", status="parsed"):
            result = score_response({"dataset": "gsm8k", "reference": reference, "question": question}, response)
            self.assertIs(result["correct"], correct, response)
            self.assertEqual(result["parse_status"], status, response)
        check_q("20", "Step 3: 10 birds * 2 wings/bird = 20 wings\n\nFinal answer: 20 wings", True)
        check_q("1520", "$1600 - $80 = $1520\n\nFinal answer: Miley paid $1520.", True)
        check_q("38", "Final answer: Tom has 38 photos.", True)
        check_q("45", "Final answer: 45 kg", True)
        check_q("10", "\\[ x = 10 \\]\nFinal answer: 10 meters after the 3rd turn", True)
        # Restated givens from the question are ignored when they make the line ambiguous.
        check_q("360", "Final answer: Miriam can take care of 360 flowers in 6 days of work.", True,
                question="Miriam takes care of 60 flowers a day. How many flowers in 6 days?")
        check_q("70", "Final answer: Katherine will spend $70.00 filling all 5 hanging baskets.", True,
                question="Katherine fills 5 hanging baskets ...")
        check_q("249", "### Final Answer:\nLuna's total monthly budget is \\(\\boxed{249}\\).", True)
        check_q("249", "R + F + P = 249\nSo the total is \\(\\boxed{249}\\) dollars.", True)
        check_q("38", "Final answer: Tom has 37 photos.", False)
        # Hedging between boxed values gets no credit.
        check_q("120", "Maybe \\(\\boxed{110}\\). Actually it is \\(\\boxed{120}\\).", False, status="unparsed")
        check_q("120", "So \\boxed{120}. Check: \\boxed{120}.", True)
        # Still ambiguous or missing: stays unparsed.
        check_q("360", "Final answer: 360 flowers in 6 days", False, status="unparsed")
        check_q("6", "the probability is approximately 6.1224%.", False, status="unparsed")

    def test_mmlu(self):
        for response in ["B", "b.", "(B)", "Final answer: B", "Option B", "A is wrong.\nFinal answer: B"]:
            with self.subTest(response=response):
                self.check("mmlu", "B", response, True)
        self.check("mmlu", "B", "Final answer: A", False)
        self.check("mmlu", "B", "A or B", False, "unparsed")
        self.check("mmlu", "B", "B is not correct", False, "unparsed")
        self.check("mmlu", "B", "", False, "unparsed")

    def test_nq(self):
        refs = ["William Shakespeare", "Shakespeare"]
        for response in ["Shakespeare", "Final answer: WILLIAM SHAKESPEARE.", "**Final answer:** Shakespeare"]:
            with self.subTest(response=response):
                self.check("nq", refs, response, True)
        self.check("nq", ["United States"], "The United States.", True)
        self.check("nq", refs, "Charles Dickens", False)
        self.check("nq", refs, "Not Shakespeare", False)
        self.check("nq", refs, "Final answer:", False, "unparsed")

    def test_nq_numeric_and_multiline(self):
        for answer in ["−273.15", "20 February\n2018", "270 (−18)"]:
            with self.subTest(answer=answer):
                self.check("nq", [answer], "Final answer: " + answer, True)
        self.check("nq", ["−273.15"], "Final answer: -273.15", True)
        self.check("nq", ["−273.15"], "Final answer: 273.15", False)
        self.check("nq", ["−273.15"], "Final answer: -27315", False)
        self.check("nq", ["270 (−18)"], "Final answer: 270 (18)", False)
        self.check("nq", ["20 February\n2018"], "Final answer: 20 February 2018", True)
        self.check("nq", ["20 February\n2018"], "Final answer: 20 February", False)
        self.check("nq", ["Jane Austen"], "Final answer: Jane Austen\nNot Jane Austen", False)

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            score_response({"dataset": "mmlu", "reference": "B"}, None)
        with self.assertRaises(ValueError):
            score_response({"dataset": "unknown", "reference": "B"}, "B")
        with self.assertRaises(ValueError):
            score_response({"dataset": "nq", "reference": []}, "B")


if __name__ == "__main__":
    unittest.main()
