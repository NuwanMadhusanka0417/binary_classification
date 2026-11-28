import unittest

from src.result_naming import run_tag


class RunTagTests(unittest.TestCase):
    def test_tuned_classifier_tag_is_canonical_for_every_classifier(self):
        expected = {
            'rf': 'AID_1_concat_nf18_dim1000_rf_tune50_seed42_k10',
            'lr': 'AID_1_concat_nf18_dim1000_lr_tune50_seed42_k10',
            'xgb': 'AID_1_concat_nf18_dim1000_xgb_tune50_seed42_k10',
        }
        for clf, tag in expected.items():
            with self.subTest(clf=clf):
                self.assertEqual(
                    run_tag(
                        'AID_1', 'concat', 18, 1000, clf, False, 50, 42, 10),
                    tag,
                )

    def test_balance_precedes_tuning_in_tag(self):
        self.assertEqual(
            run_tag(
                'AID_1', 'concat', 18, 1000, 'rf', True, 50, 42, 10),
            'AID_1_concat_nf18_dim1000_rf_bal_tune50_seed42_k10',
        )


if __name__ == '__main__':
    unittest.main()
