"""Analytic PCA residual, holdout isolation, persistence, and comparison tests."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.PCS import PCAAnomalyDetector, PCAConfig
from src.PCS.config import load_pca_config
from src.PCS.data import prepare_pca_data
from src.PCS.run import run_experiment
from src.main import build_parser, run_experiment as run_main_experiment
from src.step4.evaluation import evaluate_result, compare_with_paper, write_comparison_report

ROOT = Path(__file__).resolve().parents[2]


class PCATests(unittest.TestCase):
    def test_exact_reconstruction_error_and_quantile(self):
        fit = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
        cal = np.array([[0., 1.], [0., 2.], [0., 3.]])
        model = PCAAnomalyDetector(PCAConfig(n_components=1, threshold_quantile=.5, batch_size=1))
        model.fit(fit, cal)
        np.testing.assert_allclose(model.calibration_scores, [1., 4., 9.])
        self.assertEqual(model.threshold, 4.)
        result = model.detect(np.array([[3., 2.], [3., 3.]]))
        np.testing.assert_allclose(result.scores, [4., 9.])
        np.testing.assert_array_equal(result.predictions, [0, 1])  # strict >

    def test_batching_and_future_data_do_not_change_scores(self):
        rng = np.random.default_rng(3)
        fit, cal, test = rng.normal(size=(100, 4)), rng.normal(size=(20, 4)), rng.normal(size=(15, 4))
        models = [PCAAnomalyDetector(PCAConfig(n_components=2, batch_size=b)).fit(fit, cal)
                  for b in (1, 7)]
        np.testing.assert_allclose(models[0].detect(test).scores, models[1].detect(test).scores)
        np.testing.assert_allclose(models[0].detect(test[:5]).scores, models[0].detect(test).scores[:5])

    def test_fit_only_scaling_and_chronological_calibration(self):
        train = np.array([[0., 2.], [1., 2.], [2., 2.], [3., 2.], [100., 2.], [200., 2.]])
        test = np.array([[7., 2.], [9., 2.], [11., 2.], [13., 2.]])
        data = prepare_pca_data(train, test, [0, 1, 1, 1], .3, 2)
        self.assertEqual(data.split_index, 4)
        np.testing.assert_allclose(data.mean, [1.5, 2.])
        np.testing.assert_allclose(data.scale, [np.sqrt(1.25), 1.])
        np.testing.assert_allclose(data.calibration, [[(150-1.5)/np.sqrt(1.25), 0.]])
        np.testing.assert_array_equal(data.labels, [0, 1])
        changed = prepare_pca_data(train, test * 1000, [1, 1, 0, 0], .3, 2)
        np.testing.assert_array_equal(data.fit, changed.fit)
        np.testing.assert_array_equal(data.calibration, changed.calibration)

    def test_invalid_configs_and_data(self):
        for args in ({"n_components": True}, {"n_components": 0}, {"n_components": 1.0},
                     {"threshold_quantile": 1.}, {"calibration_fraction": False},
                     {"batch_size": 0}, {"svd_solver": "auto"}):
            with self.assertRaises(ValueError):
                PCAConfig(**args)
        model = PCAAnomalyDetector(PCAConfig(n_components=1))
        with self.assertRaises(RuntimeError):
            model.detect(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            model.fit(np.ones((3, 2)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            model.fit(np.array([[1., 0.], [2., np.nan]]), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            prepare_pca_data(np.ones((4, 2)), np.ones((4, 2)), None, .2, 10)

    def test_pca_result_and_report_not_mislabeled_topoma(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = json.loads((ROOT / 'configs/pca/config.json').read_text())
            config['model']['n_components'] = 1
            config['preprocessing']['downsample'] = 2
            config_path = folder / 'input_config.json'
            config_path.write_text(json.dumps(config))
            load_pca_config(config_path)
            train, test = folder/'train.npy', folder/'test.npz'
            np.save(train, rng.normal(size=(100, 3)))
            np.savez(test, x=rng.normal(size=(20, 3)), y=np.tile([0, 0, 1, 1], 5))
            args = argparse.Namespace(config=config_path, train=train, test=test, dataset='SWaT')
            output = folder/'run'
            output.mkdir()
            summary = run_experiment(args, output)
            metrics = evaluate_result(summary['output'])
            self.assertEqual(metrics['metadata']['method'], 'PCA')
            self.assertEqual(metrics['samples'], 10)
            rows = compare_with_paper(metrics, ROOT/'docs/paper_table1.csv', 'SWaT')
            self.assertTrue(all(row['implementation_method'] == 'PCA' for row in rows))
            pca = next(row for row in rows if row['paper_method'] == 'PCA')
            self.assertAlmostEqual(pca['paper_f1'], .23)
            paths = write_comparison_report(metrics, rows, folder/'compare', 'own PCA test')
            with Path(paths['experiment.csv']).open(encoding='utf-8-sig') as handle:
                self.assertEqual(next(csv.DictReader(handle))['method'], 'PCA')
            self.assertIn('本次 PCA 實作', Path(paths['report.md']).read_text())
            with self.assertRaises(ValueError):
                compare_with_paper(metrics, ROOT/'docs/paper_table1.csv', 'WADI')
            # Reconstruct saved predictions with array artifacts only (no pickle).
            with np.load(output/'model.npz') as model, np.load(test) as original:
                x = np.median(original['x'].reshape(-1, 2, 3), axis=1)
                z = (x-model['mean'])/model['scale']
                centered = z-model['pca_mean']
                residual = centered - (centered @ model['components'].T) @ model['components']
                predictions = (np.sum(residual**2, axis=1) > model['threshold']).astype(np.int8)
            with np.load(summary['output']) as saved:
                np.testing.assert_array_equal(predictions, saved['predictions'])
            # The required shared main.py interface dispatches to the same PCA.
            main_args = build_parser().parse_args(['--method', 'PCA', '--config', str(config_path),
                                                   '--train', str(train), '--test', str(test)])
            main_folder = folder/'via_main'
            main_folder.mkdir()
            routed = run_main_experiment(main_args, main_folder)
            self.assertEqual(routed['method'], 'PCA')
            self.assertEqual(routed['metrics'], summary['metrics'])
            self.assertEqual(routed['threshold'], summary['threshold'])


if __name__ == '__main__':
    unittest.main()
