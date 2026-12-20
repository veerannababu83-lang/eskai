import base64
import json
from pathlib import Path

from app.config import settings
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_pem_private_key(raw_value: str) -> object | None:
    value = raw_value.strip().replace("\\n", "\n")
    if not value or "..." in value:
        return None

    try:
        return serialization.load_pem_private_key(
            value.encode("utf-8"),
            password=None,
        )
    except ValueError:
        return None


def _read_private_key_file() -> bytes | None:
    for candidate in (Path.cwd() / "private_key.pem", _REPO_ROOT / "private_key.pem"):
        if candidate.exists():
            data = candidate.read_bytes()
            if data:
                return data
    return None


def load_private_key() -> object:
    """
    Load the RSA private key.

    The private key must ONLY be available to the
    decryption/read service.
    """

    env_value = settings.RSA_PRIVATE_KEY.strip().replace("\\n", "\n")
    if env_value and "..." not in env_value:
        try:
            return serialization.load_pem_private_key(
                env_value.encode("utf-8"),
                password=None,
            )
        except ValueError as exc:
            raise ValueError("RSA_PRIVATE_KEY is not a valid PEM private key") from exc

    private_key_pem = _read_private_key_file()

    if not private_key_pem:
        raise ValueError("private_key.pem is not configured")

    try:
        return serialization.load_pem_private_key(
            private_key_pem.replace(b"\\n", b"\n"),
            password=None,
        )
    except ValueError as exc:
        raise ValueError("private_key.pem is not a valid PEM private key") from exc


def aes256_decrypt_json(encrypted_data: dict) -> dict:

    required_fields = [
        "encrypted",
        "nonce",
        "tag",
        "encrypted_key",
    ]

    for field in required_fields:
        if field not in encrypted_data:
            raise ValueError(
                f"Encrypted payload must contain '{field}'"
            )

    algorithm = encrypted_data.get("algorithm")

    if algorithm and algorithm != "RSA-OAEP-SHA256+A256GCM":
        raise ValueError(
            f"Unsupported encryption algorithm: {algorithm}"
        )

    version = encrypted_data.get("version")

    if version is not None and version != 1:
        raise ValueError(
            f"Unsupported encryption version: {version}"
        )

    private_key = load_private_key()

    try:
        ciphertext = base64.b64decode(
            encrypted_data["encrypted"],
            validate=True,
        )

        nonce = base64.b64decode(
            encrypted_data["nonce"],
            validate=True,
        )

        tag = base64.b64decode(
            encrypted_data["tag"],
            validate=True,
        )

        encrypted_aes_key = base64.b64decode(
            encrypted_data["encrypted_key"],
            validate=True,
        )

    except Exception as exc:
        raise ValueError(
            "Encrypted payload contains invalid Base64 data"
        ) from exc

    if len(nonce) != 12:
        raise ValueError(
            "AES-GCM nonce must be exactly 12 bytes"
        )

    if len(tag) != 16:
        raise ValueError(
            "AES-GCM authentication tag must be exactly 16 bytes"
        )

    try:
        aes_key = private_key.decrypt(
            encrypted_aes_key,
            padding.OAEP(
                mgf=padding.MGF1(
                    algorithm=hashes.SHA256()
                ),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )
    except Exception as exc:
        raise ValueError(
            "Unable to decrypt the AES encryption key"
        ) from exc

    if len(aes_key) != 32:
        raise ValueError(
            "Decrypted AES key is not a valid 256-bit key"
        )

    try:
        aesgcm = AESGCM(aes_key)

        plaintext = aesgcm.decrypt(
            nonce,
            ciphertext + tag,
            None,
        )

    except Exception as exc:
        raise ValueError(
            "AES-GCM decryption failed: ciphertext may be "
            "corrupted or the wrong private key was used"
        ) from exc

    try:
        return json.loads(
            plaintext.decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Decrypted data is not valid UTF-8 JSON"
        ) from exc