import csv
from pathlib import Path
import tempfile
import unittest

from features import candidates, features
from model import select
from solve import VERTICALS, choose_price, evaluate, write_csv


class SolutionTests(unittest.TestCase):
    def test_only_buyer_and_exact_form(self):
        chat = [
            (False, "<PERSON_NAME-#17> " + r"\uD83C" + " за 12,5к?"),
            (True, "14 тысяч"),
            (False, "Мой предел 13\u00a0000 ₽."),
        ]
        self.assertEqual([match[0] for _, _, match in candidates(chat)], ["12,5к", "13\u00a0000 ₽"])

    def test_threshold(self):
        ranked = [[], [(0.44999, 0, "4к")], [(0.45, 1, "9 тыс")]]
        self.assertEqual(select(ranked, 0.45), ["NONE", "NONE", "9 тыс"])

    def test_macro_f1_exact_string(self):
        # записи 8к и 8000 не совпадают
        rows = [{"vertical": "Goods", "target": x} for x in ("10к", "8к", "6к", "NONE", "NONE")]
        rows.extend({"vertical": v, "target": "20"} for v in VERTICALS[1:])
        pred = ["10к", "8000", "NONE", "4", "NONE", "20", "20", "20"]
        self.assertAlmostEqual(evaluate(rows, pred), (1 / 3 + 3) / 4)

    def test_service_threshold(self):
        rows = [{"vertical": "Services"}, {"vertical": "Goods"}]
        options = [[(0.35, 0, "5к")], [(0.35, 0, "5к")]]
        self.assertEqual(choose_price(rows, options), ["5к", "NONE"])

    def test_compound_prices(self):
        chat = [(False, "за 12,5к или 20 т.р. и 1 млн 50")]
        self.assertEqual([m[0] for _, _, m in candidates(chat)], ["12,5к", "20 т.р.", "1 млн 50"])

    def test_words(self):
        chat = [(False, "предложу пятьсот тысяч рублей"), (True, "миллион")]
        self.assertEqual([m[0] for _, _, m in candidates(chat)], ["пятьсот тысяч рублей"])

    def test_range(self):
        chat = [(False, "бюджет 10-12 тыс")]
        self.assertEqual([m[0] for _, _, m in candidates(chat)], ["10", "12 тыс"])

    def test_budget(self):
        chat = [(True, "какой бюджет?"), (False, "хотелось бы в тысяч 5 уложиться")]
        self.assertEqual([m[0] for _, _, m in candidates(chat)], ["тысяч 5"])

    def test_higher_offer(self):
        chat = [(False, "предлагаю 6,1"), (True, "хотел бы 7"), (False, "тогда 6,2")]
        first, last = features("Realty", chat)
        self.assertEqual(first[2]["raised_later"], 1)
        self.assertEqual(last[2]["increased"], 1)

    def test_threshold_inclusive(self):
        rows = [{"vertical": "Services"}, {"vertical": "Goods"}]
        options = [[(0.30, 0, "400")], [(0.375, 0, "10к")]]
        self.assertEqual(choose_price(rows, options), ["400", "10к"])

    def test_best_candidate(self):
        ranked = [[(0.8, 2, "13 тысяч"), (0.7, 0, "12 тысяч")], []]
        self.assertEqual(select(ranked, 0.45), ["13 тысяч", "NONE"])

    def test_output_format(self):
        rows = [{"chat_id": "007", "messages": [(False, "до 1,5к"), (True, "2к")]}]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "answer.csv"
            write_csv(out, rows, ["1,5к"])
            with out.open(encoding="utf-8", newline="") as fp:
                self.assertEqual(
                    list(csv.reader(fp)), [["chat_id", "target_price"], ["007", "1,5к"]]
                )
            for values in (["2к"], [""], [" 1,5к"], []):
                with self.assertRaises(ValueError):
                    write_csv(out, rows, values)


if __name__ == "__main__":
    unittest.main()
