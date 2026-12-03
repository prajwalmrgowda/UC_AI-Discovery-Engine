"""Offline tests: no API calls. Run with  python -m unittest discover -s tests"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402

TEXT = "Booked AC service before summer. It leaked again next week and nobody answered, so I called our local guy."


class FakeClient:
    """Mimics client.chat.completions.create and returns a canned JSON reply."""

    def __init__(self, reply):
        content = json.dumps(reply)
        self.chat = SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])))


class VerifyTests(unittest.TestCase):
    def test_keeps_real_quotes_ignoring_case_and_punctuation(self):
        out = engine.verify({"themes": [{"theme": "aftercare", "type": "barrier", "quote": "it leaked again next week"}]}, TEXT)
        self.assertEqual(len(out["themes"]), 1)
        self.assertEqual(out["dropped_quotes"], 0)

    def test_drops_invented_quotes_and_bad_labels(self):
        raw = {
            "themes": [{"theme": "aftercare", "type": "barrier", "quote": "the technician was rude"},
                       {"theme": "not_a_theme", "type": "barrier", "quote": "leaked again"}],
            "alternatives": [{"type": "local_provider", "quote": "called our local guy"},
                             {"type": "whatsapp_group", "quote": "asked on whatsapp"}],
            "need_trigger": {"summary": "summer", "quote": "before winter"},
            "repeat_signal": "maybe", "category": "spaceship",
        }
        out = engine.verify(raw, TEXT)
        self.assertEqual(out["themes"], [])
        self.assertEqual([a["type"] for a in out["alternatives"]], ["local_provider"])
        self.assertIsNone(out["need_trigger"])
        self.assertEqual(out["dropped_quotes"], 4)
        self.assertEqual(out["repeat_signal"], "unknown")
        self.assertEqual(out["category"], "unknown")


class AnalyzeTests(unittest.TestCase):
    def test_batch_results_matched_by_id_and_code_fences_ok(self):
        reply = {"results": [{"id": "a", "relevant": True, "category": "ac_appliance", "repeat_signal": "unknown",
                              "themes": [{"theme": "need_timing", "type": "enabler", "quote": "before summer"}]},
                             {"id": "zzz", "relevant": True}]}
        out = engine.analyze(FakeClient(reply), [{"id": "a", "text": TEXT}])
        self.assertEqual(list(out), ["a"])
        self.assertEqual(out["a"]["themes"][0]["theme"], "need_timing")
        self.assertEqual(engine.parse_json("```json\n{\"results\": []}\n```"), {"results": []})


class SplitTests(unittest.TestCase):
    def test_bad_review_is_isolated_and_marked_failed(self):
        class Client:
            """Returns broken JSON whenever review 'bad' is in the batch."""
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self, messages, **_):
                items = json.loads(messages[1]["content"])
                if any(r["id"] == "bad" for r in items):
                    content = "{not json"
                else:
                    content = json.dumps({"results": [{"id": r["id"], "relevant": True} for r in items]})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        batch = [{"id": i, "text": TEXT} for i in ["a", "b", "bad", "c"]]
        out = engine.analyze_safely(Client(), batch, log=lambda *_: None)
        self.assertEqual(sorted(out), ["a", "b", "bad", "c"])
        self.assertTrue(out["bad"]["failed"])
        self.assertFalse(out["a"].get("failed", False))


class RedactionTests(unittest.TestCase):
    def test_phone_numbers_and_emails_are_removed(self):
        import collect
        out = collect.clean("call me 90000 00000 or +91 9876543210,  mail a.b@x.com  ok")
        self.assertEqual(out, "call me [phone] or [phone], mail [email] ok")
        self.assertEqual(collect.clean("I paid 1500 rupees in 2026"), "I paid 1500 rupees in 2026")


def sample_frame():
    reviews = pd.DataFrame([
        {"id": "1", "source": "play_store", "url": "u", "date": "", "rating": 1, "text": "x"},
        {"id": "2", "source": "play_store", "url": "u", "date": "", "rating": 5, "text": "y"},
        {"id": "3", "source": "app_store", "url": "u", "date": "", "rating": 1, "text": "z"},
    ])
    def a(i, signal, themes):
        return {"id": i, "relevant": True, "category": "cleaning", "repeat_signal": signal,
                "themes": [{"theme": t, "type": "barrier", "quote": "q"} for t in themes],
                "alternatives": [], "need_trigger": None, "dropped_quotes": 0}
    analysis = {"1": a("1", "stopped", ["aftercare", "support"]), "2": a("2", "returned", ["habit_loyalty"]),
                "3": a("3", "wont_return", ["aftercare"])}
    return engine.joined(reviews, analysis)


class AggregationTests(unittest.TestCase):
    def test_theme_table_compares_groups(self):
        table = engine.theme_table(sample_frame()).set_index("theme")
        self.assertEqual(table.loc["aftercare", "reviews"], 2)
        self.assertAlmostEqual(table.loc["aftercare", "share_raw"], 2 / 3)
        # Two 1★ reviews (both aftercare) and one 5★ (not): equal star weighting gives 1/2, not 2/3.
        self.assertAlmostEqual(table.loc["aftercare", "share_balanced"], 0.5)
        self.assertEqual(table.loc["aftercare", "share_non_return_signal"], 1.0)
        self.assertEqual(table.loc["aftercare", "share_return_signal"], 0.0)

    def test_golden_evaluation(self):
        golden = pd.DataFrame([{"id": "1", "themes": "aftercare; support", "repeat_signal": "stopped", "category": "cleaning"},
                               {"id": "3", "themes": "reliability", "repeat_signal": "unknown", "category": "cleaning"}])
        summary, detail = engine.evaluate_golden(sample_frame(), golden)
        self.assertEqual(summary["items"], 2)
        self.assertAlmostEqual(summary["theme_precision"], 2 / 3)
        self.assertAlmostEqual(summary["theme_recall"], 2 / 3)
        self.assertEqual(summary["repeat_signal_agreement"], 0.5)


class CorrectionAndExportTests(unittest.TestCase):
    def test_correction_overrides_ai_labels_and_keeps_quotes(self):
        reviews = pd.DataFrame([{"id": "1", "source": "play_store", "url": "u", "date": "", "rating": 1, "text": "x"}])
        analysis = {"1": {"id": "1", "relevant": True, "category": "cleaning", "repeat_signal": "unknown",
                          "themes": [{"theme": "support", "type": "barrier", "quote": "q"}],
                          "alternatives": [], "need_trigger": None, "dropped_quotes": 0}}
        fix = {"1": {"fields": {"repeat_signal": "stopped", "category": "ac_appliance",
                                "barrier_themes": ["support", "aftercare"], "enabler_themes": []}}}
        ai = engine.joined(reviews, analysis)
        df = engine.joined(reviews, analysis, fix)
        self.assertEqual(ai.repeat_signal[0], "unknown")
        self.assertEqual((df.repeat_signal[0], df.category[0], df.group[0]), ("stopped", "ac_appliance", "non-return signal"))
        self.assertTrue(df.corrected[0])
        quotes = {t["theme"]: t["quote"] for t in df.themes[0]}
        self.assertEqual(quotes["support"], "q")
        self.assertIn("reviewer", quotes["aftercare"])

    def test_csv_export_neutralises_formulas(self):
        out = engine.csv_bytes(pd.DataFrame({"text": ["=HYPERLINK(1)", "fine"]})).decode()
        self.assertIn("'=HYPERLINK", out)


if __name__ == "__main__":
    unittest.main()
