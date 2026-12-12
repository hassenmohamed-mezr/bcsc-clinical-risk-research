"""Phase-1 fix: menopausal status follows the BCSC definition.

BCSC codes menopaus = 1 as "postmenopausal or age >= 55", and the training data
has no other code for women aged 55+. Before Phase 1, an input such as
age 62 / is_postmenopausal=False produced menopaus = 0, a combination the models
never saw.
"""
from __future__ import annotations

import unittest


from bcsc_risk.inference import predictor as SUPMT
from bcsc_risk.data.load import load_split
from bcsc_risk.features.mapping import (
    RawInputMapper,
    human_to_interface_record,
    input_warnings,
)

FIELDS = (
    "age", "bmi", "has_given_birth", "age_at_first_birth", "is_postmenopausal",
    "menopause_type", "currently_on_hrt", "first_degree_relatives_with_breast_cancer",
    "breast_density", "prior_breast_procedure", "last_mammogram_result",
)


def patient(**values):
    return {field: values.get(field) for field in FIELDS}


def bcsc_menopaus(record):
    return RawInputMapper().transform(human_to_interface_record(record))["menopaus"]


def codes(record):
    return warnings_codes(input_warnings(record))


def warnings_codes(items):
    return [item["code"] for item in items]


class TestMenopauseRule(unittest.TestCase):
    def test_training_data_has_no_other_code_at_55_plus(self):
        X, _, _ = load_split("train")
        self.assertEqual(set(X.loc[X["agegrp"] >= 5, "menopaus"].unique()), {1})
        self.assertNotIn(1, set(X.loc[X["agegrp"] <= 2, "menopaus"].unique()))

    def test_age_55_plus_is_postmenopausal_whatever_the_input(self):
        for value in (True, False, None):
            with self.subTest(is_postmenopausal=value):
                self.assertEqual(bcsc_menopaus(patient(age=62, is_postmenopausal=value)), 1)
        self.assertEqual(bcsc_menopaus(patient(age=55)), 1)

    def test_under_55_keeps_the_input(self):
        self.assertEqual(bcsc_menopaus(patient(age=54, is_postmenopausal=False)), 0)
        self.assertEqual(bcsc_menopaus(patient(age=54, is_postmenopausal=True)), 1)
        self.assertEqual(bcsc_menopaus(patient(age=54)), 9)

    def test_override_matches_explicit_postmenopausal(self):
        explicit = SUPMT.predict_patient(patient(age=62, is_postmenopausal=True), verbose=False)
        for value in (False, None):
            with self.subTest(is_postmenopausal=value):
                result = SUPMT.predict_patient(patient(age=62, is_postmenopausal=value), verbose=False)
                self.assertEqual(result["weighted_average"], explicit["weighted_average"])

    def test_warnings(self):
        self.assertIn("menopause_overridden_by_age", codes(patient(age=62, is_postmenopausal=False)))
        self.assertIn("menopause_inferred_from_age", codes(patient(age=62)))
        self.assertIn("out_of_training_distribution", codes(patient(age=40, is_postmenopausal=True)))
        self.assertIn("many_unknown_fields", codes(patient(age=48)))
        full = patient(
            age=48, bmi=24, has_given_birth=True, age_at_first_birth=27, is_postmenopausal=False,
            first_degree_relatives_with_breast_cancer="0", breast_density="scattered fibroglandular",
            prior_breast_procedure=False, last_mammogram_result="negative",
        )
        self.assertEqual(input_warnings(full), [])

    def test_hrt_still_requires_explicit_postmenopausal(self):
        # Unchanged validation: menopause details need is_postmenopausal=True.
        from bcsc_risk.features.mapping import InputMappingError

        with self.assertRaises(InputMappingError):
            human_to_interface_record(patient(age=62, is_postmenopausal=False, currently_on_hrt=True))


if __name__ == "__main__":
    unittest.main()
