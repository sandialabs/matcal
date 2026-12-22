from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from matcal.core.data import Data, DataCollection
from matcal.core.utilities import (
    check_item_is_correct_type,
    check_value_is_bool,
    check_value_is_nonempty_str,
    check_value_is_positive_integer,
    check_value_is_real_between_values,
)


def determine_slope_and_intercept(data, first_index, independent_field_name, 
                                  dependent_field_name):
    """
    This function will determine the intercept and slope
    of a line through two consecutive points in a data set. 

    :param data: the data for which the slope and intercept will 
        be determined.
    :type data: :class:`~matcal.core.data.Data`

    :param first_index: the index of the first point of the consecutive 
       points of interest
    :type first_index: int

    :param x_field: the independent variable field name
    :type x_field: str

    :param y_field: the independent variable field name
    :type y_field: str

    :return: slope and intercept
    :rtype: tuple(float, float)
    """
    
    x_pt1 = data[independent_field_name][first_index]
    y_pt1 = data[dependent_field_name][first_index]
    
    x_pt2 = data[independent_field_name][first_index+1]
    y_pt2 = data[dependent_field_name][first_index+1]
    
    m = (y_pt2-y_pt1)/(x_pt2-x_pt1)
    b = y_pt1 - m*x_pt1
    return m,b


def determine_line_intersection(m1, b1, m2, b2):
    """
    This function determines
    the intersection point location
    for two two-dimensional lines given their slopes 
    and intercepts. 

    :parameter m1: the slope of the first line
    :type m1: float

    :parameter b1: the intercept of the first line
    :type m1: float
    
    :parameter m2: the slope of the second line
    :type m2: float

    :parameter b2: the intercept of the second line
    :type m1: float
    
    :return: intersection point independent and dependent field values
    :rtype: tuple(float, float)
    """
    intersection_x = (b1 - b2)/(m2-m1)
    intersection_y = m1*intersection_x+b1
    return intersection_x, intersection_y


def determine_pt2_offset_yield(stress_strain_data, elastic_mod,  
                               strain_field="engineering_strain", 
                               stress_field="engineering_stress", 
                               plot=False, show_plot=True, 
                               blocking_plot=True):
    """
    This function calculates the 0.2% offset 
    yield stress values for a given data set.

    :param stress_strain_data: the data set that the function 
        will operate on and use 
        to calculate the 0.2% offset stress.
    :type stress_strain_data: :class:`~matcal.core.data.Data`

    :param elastic_mod: the elastic modulus for the material from which the data
        was collected. The units must match the units of the provided
        experimental stress strain data.

    :param strain_field: the name of the field for the strain 
        values in the data set
    :type strain_field: str

    :param stress_field: the name of the field for the stress 
        values in the data set
    :type stress_field: str

    :param plot: optionally plot the provided stress strain data, the 0.2% 
        offset elastic data, and the 0.2% yield stress for the data set.
    :type plot: bool

    :param show_plot: boolean to show or not show the plot when the function 
        is called.
    :type plot: bool
    
    :param blocking_plot: If True, this stops the code until 
        the figure is closed. If False, the code continues after the figure is 
        made
    :type blocking_plot: bool

    :return: the 0.2% offset strain (first index) and stress (second index)
    :rtype: tuple(float, float)
    """
    elastic_stress = elastic_mod*stress_strain_data[strain_field]-elastic_mod*0.002
    error = stress_strain_data[stress_field] - elastic_stress
    error = error[error > 0]
    m,b=determine_slope_and_intercept(stress_strain_data,len(error)-1, 
                                      strain_field, stress_field)
    yield_point = determine_line_intersection(m, b, elastic_mod,                                                
                                                -elastic_mod*0.002)
    if plot:
        _plot_pt2_off_set(stress_strain_data, strain_field, 
                          stress_field,
                          elastic_stress, yield_point, show_plot, 
                          blocking_plot)
    return yield_point

def _plot_pt2_off_set(stress_strain_data, strain_field, 
                      stress_field, elastic_stress, yield_pt, show_plot, 
                      blocking_plot):
    strain = stress_strain_data[strain_field]
    stress = stress_strain_data[stress_field]
    plt.plot(strain, stress, '.')
    pts_to_plot = elastic_stress < stress
    plt.plot(strain[pts_to_plot], elastic_stress[pts_to_plot], 'r-', 
             label="offset elastic data")
    plt.plot(yield_pt[0], yield_pt[1], 'o', label="0.2% offset yield")
    plt.xlabel(strain_field)
    plt.ylabel(stress_field)
    if show_plot:
        plt.show(block=blocking_plot)


@dataclass(frozen=True)
class BootstrapResamplingResults:
    """
    The results of
    :func:`~matcal.core.data_analysis.bootstrap_resample_data_collection`.

    :ivar data_collection: the resampled data. For each state it holds copies of
        the source data sets, renamed ``<source name>_resample_<number>``.
    :ivar source_indices: for each state name, the index in the source data
        collection's list for that state of each resampled data set.
    """

    data_collection: DataCollection
    source_indices: dict[str, np.ndarray]


def bootstrap_resample_data_collection(
    data_collection: DataCollection,
    number_of_resamples: int,
    independent_field: str = "time",
    include_full_trajectories_once: bool = True,
    length_weighted: bool = True,
    full_length_relative_tolerance: float = 1.0e-6,
    random_generator: np.random.Generator | int | None = None,
) -> BootstrapResamplingResults:
    """
    Bootstrap resample the temporal (1D) data sets in a data collection, state
    by state. This is for collections where some data sets are truncated
    trajectories that are shorter than the others, such as tests that ended
    early. The number of data sets and the length of each trajectory are read
    from the data. The length of a trajectory is the range of its
    independent field, and a trajectory is full if its length is within
    ``full_length_relative_tolerance`` of the longest trajectory in its state.

    For each state, if ``include_full_trajectories_once`` is True, each full
    trajectory is included once, so the end of the independent field range,
    which only full trajectories cover, always has data. The remaining
    resamples are drawn with replacement from all data sets in the state. If
    ``length_weighted`` is True, they are drawn with probability proportional
    to trajectory length, so longer trajectories are favored; otherwise all
    data sets are equally likely.

    :param data_collection: the data to resample. Every data set must
        contain the independent field as a 1D (global) field.
    :param number_of_resamples: the number of resampled data sets to make for
        each state.
    :param independent_field: the field that measures trajectory length, such
        as time.
    :param include_full_trajectories_once: include each full trajectory once
        before drawing the remaining resamples.
    :param length_weighted: draw with probability proportional to trajectory
        length instead of uniformly.
    :param full_length_relative_tolerance: the relative tolerance, in [0, 1),
        to the longest trajectory in a state for a trajectory to count as full.
    :param random_generator: a NumPy random generator, or a seed for one, to
        make the resampling repeatable. By default a new unseeded generator is
        used.

    :return: the resampled data collection and the source index of each
        resampled data set.

    :raises TypeError: if an argument has the wrong type.
    :raises ValueError: if ``number_of_resamples`` is not positive or is less
        than the number of full trajectories in a state when they are
        included once, if the tolerance is not in [0, 1), if the independent
        field is not 1D, or if all trajectories in a state have zero length
        when ``length_weighted`` is True.
    :raises KeyError: if a data set does not have the independent field.
    """
    _verify_bootstrap_inputs(
        data_collection,
        number_of_resamples,
        independent_field,
        include_full_trajectories_once,
        length_weighted,
        full_length_relative_tolerance,
    )
    sampler = _TrajectorySampler(
        number_of_resamples,
        include_full_trajectories_once,
        length_weighted,
        full_length_relative_tolerance,
        np.random.default_rng(random_generator),
    )
    return _resample_states(data_collection, independent_field, sampler)


def _verify_bootstrap_inputs(
    data_collection: DataCollection,
    number_of_resamples: int,
    independent_field: str,
    include_full_trajectories_once: bool,
    length_weighted: bool,
    full_length_relative_tolerance: float,
) -> None:
    check_item_is_correct_type(data_collection, DataCollection, "data_collection")
    check_value_is_positive_integer(number_of_resamples, "number_of_resamples")
    check_value_is_nonempty_str(independent_field, "independent_field")
    check_value_is_bool(
        include_full_trajectories_once, "include_full_trajectories_once"
    )
    check_value_is_bool(length_weighted, "length_weighted")
    check_value_is_real_between_values(
        full_length_relative_tolerance, 0, 1, "full_length_relative_tolerance"
    )


@dataclass(frozen=True)
class _TrajectorySampler:
    number_of_resamples: int
    include_full_trajectories_once: bool
    length_weighted: bool
    full_length_relative_tolerance: float
    random_generator: np.random.Generator

    def draw_indices(self, lengths: np.ndarray, state_name: str) -> np.ndarray:
        forced_indices = self._forced_indices(lengths, state_name)
        number_of_draws = self.number_of_resamples - len(forced_indices)
        drawn_indices = self.random_generator.choice(
            len(lengths),
            size=number_of_draws,
            replace=True,
            p=self._draw_probabilities(lengths, state_name),
        )
        return np.concatenate([forced_indices, drawn_indices]).astype(int)

    def _forced_indices(self, lengths: np.ndarray, state_name: str) -> np.ndarray:
        if not self.include_full_trajectories_once:
            return np.array([], dtype=int)
        full_indices = _full_trajectory_indices(
            lengths, self.full_length_relative_tolerance
        )
        if len(full_indices) > self.number_of_resamples:
            raise ValueError(
                f"The number of resamples, {self.number_of_resamples}, must be at "
                f"least the number of full trajectories, {len(full_indices)}, in "
                f'state "{state_name}" when include_full_trajectories_once is True.'
            )
        return full_indices

    def _draw_probabilities(
        self, lengths: np.ndarray, state_name: str
    ) -> np.ndarray | None:
        if not self.length_weighted:
            return None
        total_length = np.sum(lengths)
        if total_length <= 0:
            raise ValueError(
                f'All trajectories in state "{state_name}" have zero length, so '
                "they cannot be length weighted. Use length_weighted=False."
            )
        return lengths / total_length


def _resample_states(
    data_collection: DataCollection,
    independent_field: str,
    sampler: _TrajectorySampler,
) -> BootstrapResamplingResults:
    resampled_collection = DataCollection(f"{data_collection.name} bootstrap")
    source_indices = {}
    for state in data_collection:
        state_data = data_collection[state]
        lengths = _trajectory_lengths(state_data, independent_field)
        indices = sampler.draw_indices(lengths, state.name)
        resampled_collection.add(_resampled_copies(state_data, indices))
        source_indices[state.name] = indices
    return BootstrapResamplingResults(resampled_collection, source_indices)


def _trajectory_lengths(state_data: list[Data], independent_field: str) -> np.ndarray:
    return np.array(
        [_trajectory_length(data, independent_field) for data in state_data]
    )


def _trajectory_length(data: Data, independent_field: str) -> float:
    if independent_field not in data.field_names:
        raise KeyError(
            f'The independent field "{independent_field}" is not in data set '
            f'"{data.name}".'
        )
    values = np.asarray(data[independent_field])
    if values.ndim != 1:
        raise ValueError(
            f'The independent field "{independent_field}" in data set '
            f'"{data.name}" must be 1D (temporal) data, but has shape '
            f"{values.shape}."
        )
    return float(np.max(values) - np.min(values))


def _full_trajectory_indices(
    lengths: np.ndarray, relative_tolerance: float
) -> np.ndarray:
    full_length_threshold = np.max(lengths) * (1.0 - relative_tolerance)
    return np.flatnonzero(lengths >= full_length_threshold)


def _resampled_copies(state_data: list[Data], indices: np.ndarray) -> list[Data]:
    copies = []
    for resample_number, source_index in enumerate(indices):
        source_data = state_data[source_index]
        copies.append(_renamed_copy(source_data, resample_number))
    return copies


def _renamed_copy(source_data: Data, resample_number: int) -> Data:
    copied_data = source_data.copy()
    # Data.set_name validates with inspect.stack(), which costs tens of
    # milliseconds per call; this name is built from an already valid name.
    copied_data._name = f"{source_data.name}_resample_{resample_number}"
    return copied_data
