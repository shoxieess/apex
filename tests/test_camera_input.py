import base64
import io
from types import SimpleNamespace

import airsim
import numpy as np
from PIL import Image

from uav_search.airsim_utils import get_images


def test_detector_and_qwen_receive_same_rgb_colors_and_aligned_depth():
    buffer = io.BytesIO()
    Image.new('RGB', (2, 1), (240, 70, 20)).save(buffer, format='PNG')
    png = buffer.getvalue()
    position = airsim.Vector3r(1, 2, -10)
    orientation = airsim.Quaternionr()

    class Camera:
        def simGetImages(self, requests):
            assert len(requests) == 2
            assert requests[0].compress and not requests[0].pixels_as_float
            assert requests[1].image_type == airsim.ImageType.DepthPlanar
            return [SimpleNamespace(image_data_uint8=png),
                    SimpleNamespace(width=2, height=1, image_data_float=[3., 4.],
                                    camera_position=position, camera_orientation=orientation)]

    image, depth, pos, rotation, encoded_png, b64 = get_images(Camera())
    assert image.mode == 'RGB'
    assert image.getpixel((0, 0)) == (240, 70, 20)
    assert base64.b64decode(b64) == encoded_png == png
    assert np.array_equal(np.array(image), np.array(Image.open(io.BytesIO(base64.b64decode(b64)))))
    np.testing.assert_array_equal(depth, [[3., 4.]])
    assert pos is position and rotation is orientation


def test_high_resolution_rgb_mask_aligns_to_actual_depth_resolution():
    from uav_search.map_updating_numpy import downsample_masks
    mask = np.zeros((1024, 1024), dtype=bool)
    mask[400:500, 600:700] = True
    output, empty = downsample_masks([mask, None], target_shape=(256, 256))
    assert output.shape == (256, 256) and empty is None
    expected = np.zeros((256, 256), dtype=bool)
    expected[100:125, 150:175] = True
    np.testing.assert_array_equal(output, expected)


def test_ground_reference_comes_from_observed_depth_and_camera_pose():
    from uav_search.visual_candidates import visible_ground_height
    position = airsim.Vector3r(25, 30, -10)
    down = airsim.to_quaternion(-np.pi/2, 0, 0)
    ground = visible_ground_height(np.full((64,64),10.), position, down)
    assert abs(ground) < 1e-5
