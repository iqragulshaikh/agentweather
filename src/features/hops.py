import os
import time

import hopsworks
from dotenv import load_dotenv

load_dotenv()


def _login():
    return hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                           project=os.getenv("HOPSWORKS_PROJECT"))


def get_project():
    return _login()


def get_fs():
    return _login().get_feature_store()


def read_group(fs, name, version=2, tries=3, wait_s=20):
    """Read a feature group with a long query timeout (documented option) and retries."""
    last = None
    for attempt in range(1, tries + 1):
        try:
            fg = fs.get_feature_group(name, version=version)
            return fg.read(read_options={"arrow_flight_config": {"timeout": 900}})
        except Exception as e:
            last = e
            print(f"[read {name} attempt {attempt}/{tries}] failed: {type(e).__name__}")
            if attempt < tries:
                time.sleep(wait_s * attempt)
    raise last


if __name__ == "__main__":
    fs = get_fs()
    print("Connected. Feature store:", fs.name)