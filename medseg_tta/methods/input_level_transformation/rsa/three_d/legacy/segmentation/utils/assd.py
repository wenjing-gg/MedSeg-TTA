import numpy as np
from scipy import ndimage
import math


def compute_average_surface_distance(surface_distances):
    distances_gt_to_pred = surface_distances["distances_gt_to_pred"]
    distances_pred_to_gt = surface_distances["distances_pred_to_gt"]
    surfel_areas_gt = surface_distances["surfel_areas_gt"]
    surfel_areas_pred = surface_distances["surfel_areas_pred"]
    average_distance_gt_to_pred = (
        np.sum(distances_gt_to_pred * surfel_areas_gt) / np.sum(surfel_areas_gt))
    average_distance_pred_to_gt = (
        np.sum(distances_pred_to_gt * surfel_areas_pred) /
        np.sum(surfel_areas_pred))
    return (average_distance_gt_to_pred, average_distance_pred_to_gt)


def compute_surface_distances(mask_gt,
                              mask_pred,
                              spacing_mm):

    _assert_is_bool_numpy_array("mask_gt", mask_gt)
    _assert_is_bool_numpy_array("mask_pred", mask_pred)
    ENCODE_NEIGHBOURHOOD_2D_KERNEL = np.array([[8, 4], [2, 1]])

    if not len(mask_gt.shape) == len(mask_pred.shape) == len(spacing_mm):
        raise ValueError("The arguments must be of compatible shape. Got mask_gt "
                        "with {} dimensions ({}) and mask_pred with {} dimensions "
                        "({}), while the spacing_mm was {} elements.".format(
                            len(mask_gt.shape),
                            mask_gt.shape, len(mask_pred.shape), mask_pred.shape,
                         len(spacing_mm)))

    num_dims = len(spacing_mm)
    if num_dims == 2:
        neighbour_code_to_surface_area = (
            create_table_neighbour_code_to_contour_length(spacing_mm))
        kernel = ENCODE_NEIGHBOURHOOD_2D_KERNEL
        full_true_neighbours = 0b1111

    bbox_min, bbox_max = _compute_bounding_box(mask_gt | mask_pred)
    if bbox_min is None:
        return {
            "distances_gt_to_pred": np.array([]),
            "distances_pred_to_gt": np.array([]),
            "surfel_areas_gt": np.array([]),
            "surfel_areas_pred": np.array([]),
        }

    cropmask_gt = _crop_to_bounding_box(mask_gt, bbox_min, bbox_max)
    cropmask_pred = _crop_to_bounding_box(mask_pred, bbox_min, bbox_max)

    neighbour_code_map_gt = ndimage.filters.correlate(
        cropmask_gt.astype(np.uint8), kernel, mode="constant", cval=0)
    neighbour_code_map_pred = ndimage.filters.correlate(
        cropmask_pred.astype(np.uint8), kernel, mode="constant", cval=0)

    borders_gt = ((neighbour_code_map_gt != 0) &
                    (neighbour_code_map_gt != full_true_neighbours))
    borders_pred = ((neighbour_code_map_pred != 0) &
                    (neighbour_code_map_pred != full_true_neighbours))

    if borders_gt.any():
        distmap_gt = ndimage.morphology.distance_transform_edt(
            ~borders_gt, sampling=spacing_mm)
    else:
        distmap_gt = np.Inf * np.ones(borders_gt.shape)

    if borders_pred.any():
        distmap_pred = ndimage.morphology.distance_transform_edt(
            ~borders_pred, sampling=spacing_mm)
    else:
        distmap_pred = np.Inf * np.ones(borders_pred.shape)

    surface_area_map_gt = neighbour_code_to_surface_area[neighbour_code_map_gt]
    surface_area_map_pred = neighbour_code_to_surface_area[
        neighbour_code_map_pred]

    distances_gt_to_pred = distmap_pred[borders_gt]
    distances_pred_to_gt = distmap_gt[borders_pred]
    surfel_areas_gt = surface_area_map_gt[borders_gt]
    surfel_areas_pred = surface_area_map_pred[borders_pred]

    if distances_gt_to_pred.shape != (0,):
        distances_gt_to_pred, surfel_areas_gt = _sort_distances_surfels(
            distances_gt_to_pred, surfel_areas_gt)

    if distances_pred_to_gt.shape != (0,):
        distances_pred_to_gt, surfel_areas_pred = _sort_distances_surfels(
            distances_pred_to_gt, surfel_areas_pred)

    return {
        "distances_gt_to_pred": distances_gt_to_pred,
        "distances_pred_to_gt": distances_pred_to_gt,
        "surfel_areas_gt": surfel_areas_gt,
        "surfel_areas_pred": surfel_areas_pred,
    }


def _compute_bounding_box(mask):
    num_dims = len(mask.shape)
    bbox_min = np.zeros(num_dims, np.int64)
    bbox_max = np.zeros(num_dims, np.int64)

    proj_0 = np.amax(mask, axis=tuple(range(num_dims))[1:])
    idx_nonzero_0 = np.nonzero(proj_0)[0]
    if len(idx_nonzero_0) == 0:
        return None, None

    bbox_min[0] = np.min(idx_nonzero_0)
    bbox_max[0] = np.max(idx_nonzero_0)

    for axis in range(1, num_dims):
        max_over_axes = list(range(num_dims))
        max_over_axes.pop(axis)
        max_over_axes = tuple(max_over_axes)
        proj = np.amax(mask, axis=max_over_axes)
        idx_nonzero = np.nonzero(proj)[0]
        bbox_min[axis] = np.min(idx_nonzero)
        bbox_max[axis] = np.max(idx_nonzero)

    return bbox_min, bbox_max


def _sort_distances_surfels(distances, surfel_areas):
    sorted_surfels = np.array(sorted(zip(distances, surfel_areas)))
    return sorted_surfels[:, 0], sorted_surfels[:, 1]


def _crop_to_bounding_box(mask, bbox_min, bbox_max):
    cropmask = np.zeros((bbox_max - bbox_min) + 2, np.uint8)

    num_dims = len(mask.shape)
    if num_dims == 2:
        cropmask[0:-1, 0:-1] = mask[bbox_min[0]:bbox_max[0] + 1,
                                    bbox_min[1]:bbox_max[1] + 1]
    elif num_dims == 3:
        cropmask[0:-1, 0:-1, 0:-1] = mask[bbox_min[0]:bbox_max[0] + 1,
                                        bbox_min[1]:bbox_max[1] + 1,
                                        bbox_min[2]:bbox_max[2] + 1]
    else:
        assert False

    return cropmask


def create_table_neighbour_code_to_contour_length(spacing_mm):
    neighbour_code_to_contour_length = np.zeros([16])

    vertical = spacing_mm[0]
    horizontal = spacing_mm[1]
    diag = 0.5 * math.sqrt(spacing_mm[0]**2 + spacing_mm[1]**2)
    neighbour_code_to_contour_length[int("00"
                                        "01", 2)] = diag

    neighbour_code_to_contour_length[int("00"
                                        "10", 2)] = diag

    neighbour_code_to_contour_length[int("00"
                                        "11", 2)] = horizontal

    neighbour_code_to_contour_length[int("01"
                                        "00", 2)] = diag

    neighbour_code_to_contour_length[int("01"
                                        "01", 2)] = vertical

    neighbour_code_to_contour_length[int("01"
                                        "10", 2)] = 2*diag

    neighbour_code_to_contour_length[int("01"
                                        "11", 2)] = diag

    neighbour_code_to_contour_length[int("10"
                                        "00", 2)] = diag

    neighbour_code_to_contour_length[int("10"
                                        "01", 2)] = 2*diag

    neighbour_code_to_contour_length[int("10"
                                        "10", 2)] = vertical

    neighbour_code_to_contour_length[int("10"
                                        "11", 2)] = diag

    neighbour_code_to_contour_length[int("11"
                                        "00", 2)] = horizontal

    neighbour_code_to_contour_length[int("11"
                                        "01", 2)] = diag

    neighbour_code_to_contour_length[int("11"
                                        "10", 2)] = diag

    return neighbour_code_to_contour_length


def _assert_is_bool_numpy_array(name, array):
    _assert_is_numpy_array(name, array)
    if array.dtype != bool:
        raise ValueError("The argument {!r} should be a numpy array of type bool, "
                        "not {}".format(name, array.dtype))
  
def _assert_is_numpy_array(name, array):
    if not isinstance(array, np.ndarray):
        raise ValueError("The argument {!r} should be a numpy array, not a "
                        "{}".format(name, type(array)))


def cal_assd(pred, gt, spacing=(0.6, 0,6)):
    if pred.max() == 0:
        assd = 10
    else:
        surface_distances = compute_surface_distances(gt>0, pred>0, spacing_mm=spacing)
        average_distance_gt_to_pred, average_distance_pred_to_gt = compute_average_surface_distance(surface_distances)
        assd = (average_distance_gt_to_pred + average_distance_pred_to_gt) / 2
    return assd
