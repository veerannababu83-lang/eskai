import base64
import json
import os
from pathlib import Path

from app.config import settings
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_pem_public_key(raw_value: str) -> object | None:
    value = raw_value.strip().replace("\\n", "\n")
    if not value or "..." in value:
        return None

    try:
        return serialization.load_pem_public_key(value.encode("utf-8"))
    except ValueError:
        return None


def _read_public_key_file() -> bytes | None:
    for candidate in (Path.cwd() / "public_key.pem", _REPO_ROOT / "public_key.pem"):
        if candidate.exists():
            data = candidate.read_bytes()
            if data:
                return data
    return None


def load_public_key() -> object:
    """
    Load the RSA public key.

    The public key can safely be available to the encryption/write service.
    """

    env_value = settings.RSA_PUBLIC_KEY.strip().replace("\\n", "\n")
    if env_value and "..." not in env_value:
        try:
            return serialization.load_pem_public_key(env_value.encode("utf-8"))
        except ValueError as exc:
            raise ValueError("RSA_PUBLIC_KEY is not a valid PEM public key") from exc

    public_key_pem = _read_public_key_file()

    if not public_key_pem:
        raise ValueError("public_key.pem is not configured")

    try:
        return serialization.load_pem_public_key(
            public_key_pem.replace(b"\\n", b"\n")
        )
    except ValueError as exc:
        raise ValueError("public_key.pem is not a valid PEM public key") from exc


def aes256_encrypt_json(data: dict) -> dict:

    public_key = load_public_key()
    aes_key = AESGCM.generate_key(bit_length=256)

    nonce = os.urandom(12)
 
    plaintext = json.dumps(
        data,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    
    aesgcm = AESGCM(aes_key)
    encrypted_with_tag = aesgcm.encrypt(
        nonce,
        plaintext,
        None,
    )
    ciphertext = encrypted_with_tag[:-16]
    tag = encrypted_with_tag[-16:]

    encrypted_aes_key = public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(
                algorithm=hashes.SHA256()
            ),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    return {
        "encrypted": base64.b64encode(ciphertext).decode("utf-8"),
        "nonce": base64.b64encode(nonce).decode("utf-8"),
        "tag": base64.b64encode(tag).decode("utf-8"),
        "encrypted_key": base64.b64encode(
            encrypted_aes_key
        ).decode("utf-8"),
        "algorithm": "RSA-OAEP-SHA256+A256GCM",
        "version": 1,
    }