import unittest

import numpy as np

from cardamom_grader import (FEATURE_NAMES, GRADES, MLPClassifier,
                             classification_metrics, colour_rule_grade,
                             colour_rule_predict, connected_components,
                             detect_capsules, foreground_score,
                             match_detections, otsu_threshold, render_tray,
                             segment)
from cardamom_grader.components import extract_features
from cardamom_grader.metrics import confusion_matrix, detection_metrics
from cardamom_grader.pipeline import collect_split
from cardamom_grader.renderer import sample_capsule
from cardamom_grader.segmentation import closing, dilate, erode, opening


def feature_vector(**overrides):
    f = np.zeros(len(FEATURE_NAMES))
    defaults = {"mean_excess_green": 0.7, "width_est": 20.0}
    defaults.update(overrides)
    for k, v in defaults.items():
        f[FEATURE_NAMES.index(k)] = v
    return f


class TestRenderer(unittest.TestCase):
    def test_image_shape_and_range(self):
        img, caps = render_tray(np.random.default_rng(0))
        self.assertEqual(img.shape, (224, 224, 3))
        self.assertGreaterEqual(img.min(), 0.0)
        self.assertLessEqual(img.max(), 1.0)
        self.assertTrue(10 <= len(caps) <= 14)

    def test_deterministic_with_seed(self):
        a, _ = render_tray(np.random.default_rng(3))
        b, _ = render_tray(np.random.default_rng(3))
        np.testing.assert_allclose(a, b)

    def test_different_seeds_differ(self):
        a, _ = render_tray(np.random.default_rng(3))
        b, _ = render_tray(np.random.default_rng(4))
        self.assertFalse(np.allclose(a, b))

    def test_grades_valid(self):
        _, caps = render_tray(np.random.default_rng(1), n_capsules=12)
        self.assertEqual(len(caps), 12)
        for c in caps:
            self.assertIn(c.grade, range(5))
            self.assertGreater(c.semi_major, c.semi_minor)

    def test_capsule_dict(self):
        d = sample_capsule(np.random.default_rng(0), 50, 50).as_dict()
        self.assertEqual(d["grade_name"], GRADES[d["grade"]])

    def test_brightness_dims_image(self):
        bright, _ = render_tray(np.random.default_rng(5), brightness=1.0)
        dim, _ = render_tray(np.random.default_rng(5), brightness=0.7)
        self.assertLess(dim.mean(), bright.mean())

    def test_warm_shift_boosts_red_cuts_blue(self):
        plain, _ = render_tray(np.random.default_rng(5))
        warm, _ = render_tray(np.random.default_rng(5), warm_shift=0.07)
        self.assertGreater(warm[:, :, 0].mean(), plain[:, :, 0].mean())
        self.assertLess(warm[:, :, 2].mean(), plain[:, :, 2].mean())

    def test_all_grades_appear_over_many_trays(self):
        rng = np.random.default_rng(0)
        grades = set()
        for _ in range(30):
            _, caps = render_tray(rng)
            grades.update(c.grade for c in caps)
        self.assertEqual(grades, set(range(5)))


class TestSegmentation(unittest.TestCase):
    def test_otsu_bimodal(self):
        vals = np.concatenate([np.zeros(500), np.ones(500)])
        self.assertTrue(0.0 < otsu_threshold(vals) < 1.0)

    def test_otsu_constant(self):
        self.assertEqual(otsu_threshold(np.full(10, 0.5)), 0.5)

    def test_otsu_empty_raises(self):
        with self.assertRaises(ValueError):
            otsu_threshold(np.array([]))

    def test_foreground_score_green_beats_tray(self):
        img = np.ones((4, 4, 3)) * np.array([0.63, 0.59, 0.53])
        img[0, 0] = [0.13, 0.52, 0.20]
        score = foreground_score(img)
        self.assertGreater(score[0, 0], score[2, 2])

    def test_segment_finds_capsules(self):
        img, caps = render_tray(np.random.default_rng(2))
        mask, thr = segment(img)
        self.assertEqual(mask.shape, img.shape[:2])
        self.assertTrue(0.16 <= thr <= 0.34)
        hits = sum(mask[int(c.centre_y), int(c.centre_x)] for c in caps)
        self.assertGreaterEqual(hits, len(caps) - 2)

    def test_erode_shrinks_dilate_grows(self):
        m = np.zeros((9, 9), bool)
        m[3:6, 3:6] = True
        self.assertEqual(erode(m).sum(), 1)
        self.assertEqual(dilate(m).sum(), 25)

    def test_opening_removes_speck(self):
        m = np.zeros((9, 9), bool)
        m[4, 4] = True
        self.assertEqual(opening(m).sum(), 0)

    def test_closing_fills_hole(self):
        m = np.ones((7, 7), bool)
        m[3, 3] = False
        self.assertTrue(closing(m)[3, 3])


class TestComponents(unittest.TestCase):
    def test_two_components(self):
        m = np.zeros((10, 10), bool)
        m[1:3, 1:3] = True
        m[7:9, 7:9] = True
        labels, k = connected_components(m)
        self.assertEqual(k, 2)
        self.assertNotEqual(labels[1, 1], labels[7, 7])

    def test_diagonal_is_connected_8way(self):
        m = np.zeros((5, 5), bool)
        m[1, 1] = m[2, 2] = True
        _, k = connected_components(m)
        self.assertEqual(k, 1)

    def test_empty_mask(self):
        labels, k = connected_components(np.zeros((5, 5), bool))
        self.assertEqual(k, 0)
        self.assertEqual(labels.max(), 0)

    def test_detect_capsules_count_close(self):
        img, caps = render_tray(np.random.default_rng(6))
        mask, _ = segment(img)
        dets = detect_capsules(img, mask)
        self.assertLessEqual(abs(len(dets) - len(caps)), 2)

    def test_feature_length_and_finite(self):
        img, _ = render_tray(np.random.default_rng(6))
        mask, _ = segment(img)
        for d in detect_capsules(img, mask):
            self.assertEqual(len(d["features"]), len(FEATURE_NAMES))
            self.assertTrue(np.all(np.isfinite(d["features"])))

    def test_extract_features_direct(self):
        img = np.ones((20, 20, 3)) * np.array([0.1, 0.5, 0.2])
        labels = np.zeros((20, 20), dtype=np.int32)
        labels[5:15, 5:10] = 1
        ys, xs = np.nonzero(labels == 1)
        f = extract_features(img, labels, 1, ys, xs)
        self.assertEqual(f[FEATURE_NAMES.index("area")], 50.0)


class TestMLP(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = np.vstack([rng.normal(mu, 0.4, (60, 4))
                            for mu in (-2, 0, 2)])
        self.y = np.repeat([0, 1, 2], 60)

    def test_learns_separable_data(self):
        model = MLPClassifier(4, n_classes=3, hidden=(16,), seed=0)
        model.fit(self.x, self.y, epochs=60, seed=0)
        self.assertGreater(np.mean(model.predict(self.x) == self.y), 0.9)

    def test_proba_rows_sum_to_one(self):
        model = MLPClassifier(4, n_classes=3, hidden=(8,), seed=0)
        model.fit(self.x, self.y, epochs=5, seed=0)
        np.testing.assert_allclose(
            model.predict_proba(self.x).sum(axis=1), 1.0, atol=1e-6)

    def test_history_recorded(self):
        model = MLPClassifier(4, n_classes=3, hidden=(8,), seed=0)
        model.fit(self.x, self.y, epochs=21, seed=0)
        self.assertGreaterEqual(len(model.history_), 3)
        self.assertLess(model.history_[-1]["loss"],
                        model.history_[0]["loss"] + 0.5)

    def test_predict_shape(self):
        model = MLPClassifier(4, n_classes=3, hidden=(8,), seed=0)
        self.assertEqual(model.predict(self.x[:7]).shape, (7,))


class TestMetrics(unittest.TestCase):
    def test_perfect_classification(self):
        m = classification_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["macro_f1"], 1.0)
        self.assertEqual(m["grade_mae"], 0.0)

    def test_grade_mae_and_within_one(self):
        m = classification_metrics([0, 4], [1, 2])
        self.assertEqual(m["grade_mae"], 1.5)
        self.assertEqual(m["within_one_grade"], 0.5)

    def test_confusion_matrix(self):
        cm = confusion_matrix([0, 0, 1], [0, 1, 1], n_classes=2)
        np.testing.assert_array_equal(cm, [[1, 1], [0, 1]])

    def test_per_class_support(self):
        m = classification_metrics([0, 0, 1], [0, 1, 1], n_classes=2)
        self.assertEqual([p["support"] for p in m["per_class"]], [2, 1])

    def test_detection_metrics(self):
        d = detection_metrics(tp=8, fp=2, fn=2, count_errors=[0, 1, -1])
        self.assertAlmostEqual(d["precision"], 0.8)
        self.assertAlmostEqual(d["f1"], 0.8)
        self.assertAlmostEqual(d["count_mae_per_tray"], 2 / 3)

    def test_match_detections(self):
        class GT:
            centre_y, centre_x = 50.0, 50.0
        dets = [{"centre_y": 51.0, "centre_x": 49.0},
                {"centre_y": 150.0, "centre_x": 150.0}]
        pairs, fp, fn = match_detections(dets, [GT()])
        self.assertEqual((len(pairs), fp, fn), (1, 1, 0))


class TestBaseline(unittest.TestCase):
    def test_premium_rule(self):
        self.assertEqual(colour_rule_grade(feature_vector()), 0)

    def test_good_rule(self):
        self.assertEqual(
            colour_rule_grade(feature_vector(mean_excess_green=0.58)), 1)

    def test_fair_rule(self):
        self.assertEqual(
            colour_rule_grade(feature_vector(mean_excess_green=0.40)), 2)

    def test_defective_rule(self):
        self.assertEqual(
            colour_rule_grade(feature_vector(mean_excess_green=0.20)), 3)

    def test_reject_dark_rule(self):
        f = feature_vector(mean_excess_green=0.10, dark_frac=0.4)
        self.assertEqual(colour_rule_grade(f), 4)

    def test_dark_green_not_rejected(self):
        # Deep-green premium capsules have dark shaded edges.
        f = feature_vector(mean_excess_green=0.70, dark_frac=0.3)
        self.assertEqual(colour_rule_grade(f), 0)

    def test_predict_batch(self):
        x = np.stack([feature_vector(),
                      feature_vector(mean_excess_green=0.1, dark_frac=0.5)])
        np.testing.assert_array_equal(colour_rule_predict(x), [0, 4])


class TestPipeline(unittest.TestCase):
    def test_collect_split_shapes(self):
        split = collect_split(np.random.default_rng(11), 6)
        self.assertEqual(split["x"].shape[1], len(FEATURE_NAMES))
        self.assertEqual(len(split["x"]), len(split["y"]))
        self.assertGreater(split["detection"]["f1"], 0.8)

    def test_collect_split_lighting_shift_runs(self):
        split = collect_split(np.random.default_rng(11), 4,
                              brightness=0.78, warm_shift=0.07)
        self.assertGreater(len(split["y"]), 0)


if __name__ == "__main__":
    unittest.main()
