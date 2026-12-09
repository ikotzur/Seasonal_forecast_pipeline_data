"""Simplified EarthAccess MODIS Data Wrapper for Firedpy."""
import earthaccess
import os
import requests

import logging

logger = logging.getLogger(__name__)


class _DummyAuth:
    authenticated = False
    username = None
    password = None


class MODISEarthAccess:
    """Simplified EarthAccess-based MODIS data access for Firedpy."""

    def __init__(self):
        """Initialize MODISEarthAccess object."""
        self._auth_instance = None

    @property
    def _earthaccess(self):
        if self._auth_instance is None:
            self._authenticate()
        if self._auth_instance is None:
            return _DummyAuth()
        return self._auth_instance

    @property
    def _username(self):
        return getattr(self._earthaccess, "username", None)

    @property
    def _password(self):
        return getattr(self._earthaccess, "password", None)

    def _authenticate(self):
        # Authenticate on demand; fail gracefully if offline
        if self._auth_instance is not None:
            return self._auth_instance
        try:
            auth = earthaccess.login(strategy="all")
            if auth:
                self._auth_instance = auth
                return auth
        except Exception as e:
            logger.warning(f"EarthAccess authentication skipped or failed: {e}")
        return None

    def download_file(self, url, dest_path):
        """Download file with earthaccess authentication.

        Parameters
        ----------
        url : str
            Target Earthaccess file URL.
        dest_path : str
            Target local file path.

        Returns
        -------
        bool : True if download successful, False if request not authenticated
               or if down load fails.
        """
        try:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)

            # Use requests with earthaccess authentication
            response = requests.get(
                url,
                auth=(self._username, self._password),
                stream=True
            )
            response.raise_for_status()

            with open(dest_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            logger.info(f"Downloaded: {os.path.basename(dest_path)}")
            return True

        except Exception as e:
            logger.error(f"Download failed for {url}: {e}")
            return False
