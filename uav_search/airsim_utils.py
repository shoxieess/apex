import airsim
from PIL import Image
import base64
import io

def get_images(client: airsim.MultirotorClient) -> tuple:
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, True),
        airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True, False),
    ])

    rgb_response = responses[0]
    depth_response = responses[1]

    # AirSim's uncompressed scene bytes are BGR in this packaged environment.
    # Decode one canonical PNG for DINO, SAM and Qwen so their colors agree.
    rgb_vis = rgb_response.image_data_uint8
    pil_image = Image.open(io.BytesIO(rgb_vis)).convert('RGB')
    
    depth_image = airsim.get_pfm_array(depth_response)

    camera_position = depth_response.camera_position
    camera_orientation = depth_response.camera_orientation

    b64_image = base64.b64encode(rgb_vis).decode("utf-8")
    from uav_search.trace import emit
    emit('camera_observation', rgb=rgb_vis, depth=depth_image,
         camera_position=camera_position, camera_orientation=camera_orientation,
         depth_type='DepthPlanar', color_contract='PNG decoded RGB')

    return pil_image, depth_image, camera_position, camera_orientation, rgb_vis, b64_image

def get_train_images(client: airsim.MultirotorClient) -> tuple:
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True, False),
    ])

    depth_response = responses[0]
    
    depth_image = airsim.get_pfm_array(depth_response)

    camera_position = depth_response.camera_position
    camera_orientation = depth_response.camera_orientation

    return depth_image, camera_position, camera_orientation


def get_forward_depth(client):
    response = client.simGetImages([airsim.ImageRequest('1', airsim.ImageType.DepthPlanar, True, False)])[0]
    return airsim.get_pfm_array(response), response.camera_position, response.camera_orientation

def get_eval_images(client: airsim.MultirotorClient) -> tuple:
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, True),
    ])
    
    rgb_vis = responses[0].image_data_uint8
    b64_image = base64.b64encode(rgb_vis).decode("utf-8")
    
    return b64_image
