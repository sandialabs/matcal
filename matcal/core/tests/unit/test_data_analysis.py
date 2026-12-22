import numpy as np

import matcal.core as matcal_core
from matcal.core.data import DataCollection, convert_dictionary_to_data
from matcal.core.data_analysis import (
    BootstrapResamplingResults,
    bootstrap_resample_data_collection,
    determine_line_intersection,
    determine_pt2_offset_yield,
    determine_slope_and_intercept,
)
from matcal.core.state import State
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest


class TestPt2PercentOffsetYield(MatcalUnitTest):

    def setUp(self):
        super().setUp(__file__)

    def test_determine_slope_and_intercept(self):
        x = np.array([0, 4])
        y = np.e*x-np.pi

        data = convert_dictionary_to_data({"x":x, "y":y})
        m,b = determine_slope_and_intercept(data, 0, "x", "y")
        self.assertAlmostEqual(m, np.e)
        self.assertAlmostEqual(b, -np.pi)

    def test_determine_line_intersection(self):
        intersect = determine_line_intersection(0,0, 1, -1)
        self.assertEqual(intersect, (1,0))

        intersect = determine_line_intersection(-1,0, 1, -1)
        self.assertEqual(intersect, (0.5,-0.5))

        intersect = determine_line_intersection(-2,0, 1, -1)
        self.assertAlmostEqual(intersect, (1.0/3,-2.0/3))

    def _get_simple_data(self):
        emod = 1e3
        hmod = 1e1
        transition = 1e2
        strain = np.linspace(0,0.5, 100)
        stress = emod*strain
        transition_strain = transition/emod
        plasticity = stress > transition
        stress[plasticity]  = transition + hmod*(strain[plasticity]
                                                 -transition_strain)
        stress_strain_data = convert_dictionary_to_data({
            "engineering_stress":stress,
            "engineering_strain":strain})
        return stress_strain_data, emod

    def test_determine_pt2_offset_yield(self):
        stress_strain_data, emod = self._get_simple_data()
        pt2_offset_yield = determine_pt2_offset_yield(stress_strain_data, emod)
        self.assertAlmostEqual(10.1/99, pt2_offset_yield[0])
        self.assertAlmostEqual((10.1/99-0.002)*emod, pt2_offset_yield[1])

    def test_determine_pt2_offset_yield_different_field_names(self):
        stress_strain_data, emod = self._get_simple_data()
        strain_field = "strain"
        stress_field = "stress"

        stress_strain_data.rename_field("engineering_strain", strain_field)
        stress_strain_data.rename_field("engineering_stress", stress_field)

        pt2_offset_yield = determine_pt2_offset_yield(stress_strain_data, emod,
                                                      strain_field=strain_field, 
                                                      stress_field=stress_field)
        self.assertAlmostEqual(10.1/99, pt2_offset_yield[0])
        self.assertAlmostEqual((10.1/99-0.002)*emod, pt2_offset_yield[1])


    def test_determine_pt2_offset_yield_plot(self):
        import matplotlib.pyplot as plt
        plt.close('all')
        stress_strain_data, emod = self._get_simple_data()
        pt2_offset_yield = determine_pt2_offset_yield(stress_strain_data, emod, 
                                                      plot=True, 
                                                      blocking_plot=False)
        self.assertEqual(len(plt.get_fignums()), 1)
        plt.close('all')


def _make_trajectory(name, final_time, state, start_time=0.0):
    time = np.linspace(start_time, final_time, 11)
    data = convert_dictionary_to_data({"time": time, "load": 2.0 * time})
    data.set_name(name)
    data.set_state(state)
    return data


class TestBootstrapResampleDataCollection(MatcalUnitTest):

    def setUp(self):
        super().setUp(__file__)
        self.state = State("cold", temperature=200)
        self.other_state = State("hot", temperature=500)
        final_times = [1.0, 0.4, 1.0, 0.6]
        self.cold_data = [
            _make_trajectory(f"cold_{index}", final_time, self.state)
            for index, final_time in enumerate(final_times)
        ]
        self.data_collection = DataCollection("tests", *self.cold_data)

    def _resample(self, number_of_resamples=20, **kwargs):
        return bootstrap_resample_data_collection(
            self.data_collection, number_of_resamples, random_generator=0, **kwargs
        )

    def test_returns_requested_number_of_resamples_per_state(self):
        self.data_collection.add(_make_trajectory("hot_0", 1.0, self.other_state))
        results = self._resample(7)
        self.assertIsInstance(results, BootstrapResamplingResults)
        self.assertEqual(len(results.data_collection["cold"]), 7)
        self.assertEqual(len(results.data_collection["hot"]), 7)
        np.testing.assert_array_equal(results.source_indices["hot"], np.zeros(7))

    def test_resamples_are_renamed_copies_with_source_state_and_values(self):
        results = self._resample(5)
        for number, (data, index) in enumerate(
            zip(results.data_collection["cold"], results.source_indices["cold"])
        ):
            source = self.cold_data[index]
            self.assertEqual(data.name, f"{source.name}_resample_{number}")
            self.assertEqual(data.state, self.state)
            np.testing.assert_array_equal(data["load"], source["load"])
            self.assertIsNot(data, source)

    def test_full_trajectories_included_once_first(self):
        results = self._resample(2)
        np.testing.assert_array_equal(results.source_indices["cold"], [0, 2])

    def test_full_trajectories_detected_within_tolerance(self):
        self.data_collection.add(_make_trajectory("cold_4", 1.0 - 1e-9, self.state))
        results = self._resample(3)
        np.testing.assert_array_equal(results.source_indices["cold"], [0, 2, 4])

    def test_length_measured_as_independent_field_range(self):
        shifted = _make_trajectory("cold_4", 10.5, self.state, start_time=10.0)
        self.data_collection.add(shifted)
        results = self._resample(2)
        np.testing.assert_array_equal(results.source_indices["cold"], [0, 2])

    def test_without_forced_full_trajectories(self):
        results = self._resample(50, include_full_trajectories_once=False)
        indices = results.source_indices["cold"]
        self.assertEqual(len(indices), 50)
        self.assertTrue(np.all((indices >= 0) & (indices < 4)))

    def test_length_weighted_draws_favor_long_trajectories(self):
        results = self._resample(4000, include_full_trajectories_once=False)
        counts = np.bincount(results.source_indices["cold"], minlength=4)
        expected = 4000 * np.array([1.0, 0.4, 1.0, 0.6]) / 3.0
        np.testing.assert_allclose(counts, expected, rtol=0.1)

    def test_uniform_draws(self):
        results = self._resample(
            4000, include_full_trajectories_once=False, length_weighted=False
        )
        counts = np.bincount(results.source_indices["cold"], minlength=4)
        np.testing.assert_allclose(counts, np.full(4, 1000), rtol=0.1)

    def test_zero_probability_for_zero_length_trajectory(self):
        self.data_collection.add(_make_trajectory("cold_4", 0.0, self.state))
        results = self._resample(200, include_full_trajectories_once=False)
        self.assertNotIn(4, results.source_indices["cold"])

    def test_seed_makes_resampling_repeatable(self):
        first = self._resample(10)
        second = self._resample(10)
        np.testing.assert_array_equal(
            first.source_indices["cold"], second.source_indices["cold"]
        )

    def test_accepts_generator(self):
        results = bootstrap_resample_data_collection(
            self.data_collection, 3, random_generator=np.random.default_rng(1)
        )
        self.assertEqual(len(results.source_indices["cold"]), 3)

    def test_custom_independent_field(self):
        results = self._resample(2, independent_field="load")
        np.testing.assert_array_equal(results.source_indices["cold"], [0, 2])

    def test_too_few_resamples_for_full_trajectories_raises(self):
        with self.assertRaises(ValueError):
            self._resample(1)

    def test_all_zero_length_with_weighting_raises(self):
        data = _make_trajectory("flat", 0.0, self.state)
        collection = DataCollection("flat", data)
        with self.assertRaises(ValueError):
            bootstrap_resample_data_collection(
                collection, 3, include_full_trajectories_once=False
            )
        results = bootstrap_resample_data_collection(
            collection, 3, include_full_trajectories_once=False, length_weighted=False
        )
        np.testing.assert_array_equal(results.source_indices["cold"], [0, 0, 0])

    def test_missing_independent_field_raises(self):
        with self.assertRaises(KeyError):
            self._resample(2, independent_field="strain")

    def test_non_1d_independent_field_raises(self):
        data = convert_dictionary_to_data({"time": np.ones((3, 2))})
        with self.assertRaises(ValueError):
            bootstrap_resample_data_collection(DataCollection("field", data), 2)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(TypeError):
            bootstrap_resample_data_collection(self.cold_data, 2)
        with self.assertRaises(ValueError):
            self._resample(0)
        with self.assertRaises(TypeError):
            self._resample(2.0)
        with self.assertRaises(TypeError):
            self._resample(2, length_weighted=1)
        with self.assertRaises(TypeError):
            self._resample(2, include_full_trajectories_once="yes")
        with self.assertRaises(ValueError):
            self._resample(2, full_length_relative_tolerance=1.0)
        with self.assertRaises(ValueError):
            self._resample(2, independent_field="")

    def test_exported_from_matcal_core(self):
        self.assertIn("bootstrap_resample_data_collection", matcal_core.__all__)
        self.assertIs(
            matcal_core.bootstrap_resample_data_collection,
            bootstrap_resample_data_collection,
        )
