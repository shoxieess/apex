"""Local inference configuration. Secrets are loaded only from environment/.env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DEVICE = os.getenv("APEX_DEVICE", "cpu")
DINO_MODEL_DIR = str(ROOT / "models/models-grounding-dino-base")
SAM_MODEL_DIR = str(ROOT / "models/models-sam-vit-base")
ACTION_MODEL_PATH = str(ROOT / "models/f_ppo_num_4_final_400000.zip")
STATS_PATH = str(ROOT / "models/vec_normalize_f_ppo_num_4_final.pkl")


def airsim_client(timeout_value=15):
    import airsim
    client = airsim.MultirotorClient(
        ip=os.getenv("AIRSIM_HOST", "127.0.0.1"),
        port=int(os.getenv("AIRSIM_PORT", "41460")), timeout_value=timeout_value,
    )
    from uav_search.trace import enabled, RPCProxy
    if enabled():
        client.client = RPCProxy(client.client)
    return client
