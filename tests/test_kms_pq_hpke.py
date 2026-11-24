# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for kms_pq_hpke. They don't call AWS and need no credentials.

The draft-ietf-hpke-pq-05 test vectors (Appendix A) include the recipient's
private key, which can't be imported into AWS KMS. FakeKms stands in for the
KMS client and decapsulates locally with that key, so hpke_open runs unchanged.
"""

import base64
import json
import os
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hpke, serialization
from cryptography.hazmat.primitives.asymmetric import ec, mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import kms_pq_hpke as m

VECTORS = json.loads(
    (Path(__file__).parent / "test-vectors-pq.json").read_text()
)
KEM_BY_ID = {v.id: k for k, v in m.KEMS.items()}
KDF_BY_ID = {v.id: k for k, v in m.KDFS.items()}
AEAD_BY_ID = {v.id: k for k, v in m.AEADS.items()}
PRIVATE_KEY_TYPES = {
    hpke.KEM.MLKEM768: mlkem.MLKEM768PrivateKey,
    hpke.KEM.MLKEM1024: mlkem.MLKEM1024PrivateKey,
}
KEY_ARN = "arn:aws:kms:us-west-2:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab"


class FakeKms:
    """Stands in for a KMS client: decapsulates locally with a private key."""

    def __init__(self, private_key: Any) -> None:
        """Hold the ML-KEM private key that AWS KMS would protect."""
        self._key = private_key

    def decapsulate(
        self,
        KeyId: str,
        EncapsulationAlgorithm: str,
        SharedSecretCiphertextBlob: bytes,
    ) -> dict[str, bytes]:
        """Mimic KMS Decapsulate, including its length check."""
        assert EncapsulationAlgorithm == "ML_KEM"
        expected = len(self._key.public_key().public_bytes_raw())  # Npk
        enc_len = {1184: 1088, 1568: 1568}[
            expected
        ]  # Nenc for ML-KEM-768/1024
        if len(SharedSecretCiphertextBlob) != enc_len:
            raise ClientError(
                {
                    "Error": {
                        "Code": "InvalidCiphertextException",
                        "Message": "length",
                    }
                },
                "Decapsulate",
            )
        return {
            "SharedSecret": self._key.decapsulate(
                SharedSecretCiphertextBlob
            )
        }

    def get_public_key(self, KeyId: str) -> dict[str, Any]:
        """Mimic KMS GetPublicKey: return the DER SubjectPublicKeyInfo and key spec."""
        public_key = self._key.public_key()
        spec = {1184: "ML_KEM_768", 1568: "ML_KEM_1024"}[
            len(public_key.public_bytes_raw())
        ]
        der = public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return {"KeySpec": spec, "PublicKey": der}


def _vector_suite(vector: dict[str, Any]) -> m.Suite:
    return m.Suite(
        KEM_BY_ID[vector["kem_id"]],
        KDF_BY_ID[vector["kdf_id"]],
        AEAD_BY_ID[vector["aead_id"]],
    )


def _new_key(algorithm: str) -> Any:
    return PRIVATE_KEY_TYPES[m.HPKE_ALGORITHMS[algorithm].kem].generate()


# --- draft-ietf-hpke-pq-05 test vectors (Appendix A) ---------------------------


@pytest.mark.parametrize(
    "vector", VECTORS, ids=lambda v: f"kem-{v['kem_id']:#06x}"
)
def test_suite_id_matches_vector(vector: dict[str, Any]) -> None:
    """_suite_id reproduces the vector's suite_id (RFC 9180, Section 5.1)."""
    assert m._suite_id(_vector_suite(vector)) == bytes.fromhex(
        vector["suite_id"]
    )


@pytest.mark.parametrize(
    "vector", VECTORS, ids=lambda v: f"kem-{v['kem_id']:#06x}"
)
def test_key_schedule_matches_vector(vector: dict[str, Any]) -> None:
    """_key_schedule_base reproduces the vector's key and base_nonce."""
    key, base_nonce = m._key_schedule_base(
        _vector_suite(vector),
        bytes.fromhex(vector["shared_secret"]),
        bytes.fromhex(vector["info"]),
    )
    assert key == bytes.fromhex(vector["key"])
    assert base_nonce == bytes.fromhex(vector["base_nonce"])


@pytest.mark.parametrize(
    "vector", VECTORS, ids=lambda v: f"kem-{v['kem_id']:#06x}"
)
def test_fake_decapsulate_matches_vector(vector: dict[str, Any]) -> None:
    """The vector's private key decapsulates its enc to its shared secret."""
    private_key = PRIVATE_KEY_TYPES[
        KEM_BY_ID[vector["kem_id"]]
    ].from_seed_bytes(bytes.fromhex(vector["skRm"]))
    assert private_key.public_key().public_bytes_raw() == bytes.fromhex(
        vector["pkRm"]
    )
    shared_secret = FakeKms(private_key).decapsulate(
        KeyId=KEY_ARN,
        EncapsulationAlgorithm="ML_KEM",
        SharedSecretCiphertextBlob=bytes.fromhex(vector["enc"]),
    )["SharedSecret"]
    assert shared_secret == bytes.fromhex(vector["shared_secret"])


@pytest.mark.parametrize(
    "vector", VECTORS, ids=lambda v: f"kem-{v['kem_id']:#06x}"
)
def test_first_encryption_decrypts(vector: dict[str, Any]) -> None:
    """The derived key and base_nonce open the vector's first ciphertext.

    The vectors use non-empty AAD, which hpke_open doesn't (RFC 9180, Section
    8.1), so this test calls AES-GCM directly after the same key schedule.
    """
    key, base_nonce = m._key_schedule_base(
        _vector_suite(vector),
        bytes.fromhex(vector["shared_secret"]),
        bytes.fromhex(vector["info"]),
    )
    first = vector["encryptions"][0]
    plaintext = AESGCM(key).decrypt(
        base_nonce, bytes.fromhex(first["ct"]), bytes.fromhex(first["aad"])
    )
    assert plaintext == bytes.fromhex(first["pt"])


# --- Round trips and interoperability ------------------------------------------


@pytest.mark.parametrize("algorithm", sorted(m.HPKE_ALGORITHMS))
def test_seal_then_open(algorithm: str) -> None:
    """hpke_open recovers what hpke_seal encrypted, with the same info."""
    private_key = _new_key(algorithm)
    ciphertext = m.hpke_seal(
        algorithm, private_key.public_key(), b"hello", b"ctx"
    )
    assert m.hpke_open(
        FakeKms(private_key), KEY_ARN, algorithm, ciphertext, b"ctx"
    ) == (b"hello")


@pytest.mark.parametrize("algorithm", sorted(m.HPKE_ALGORITHMS))
def test_open_matches_pyca_decrypt(algorithm: str) -> None:
    """hpke_open agrees with pyca/cryptography's own HPKE decryption."""
    private_key = _new_key(algorithm)
    suite = hpke.Suite(*m.HPKE_ALGORITHMS[algorithm])
    ciphertext = m.hpke_seal(
        algorithm, private_key.public_key(), b"interop", b"i"
    )
    assert suite.decrypt(ciphertext, private_key, info=b"i") == b"interop"
    assert m.hpke_open(
        FakeKms(private_key), KEY_ARN, algorithm, ciphertext, b"i"
    ) == (b"interop")


def test_ciphertext_size() -> None:
    """The ciphertext is enc || AEAD ciphertext: Nenc + plaintext + 16-byte tag."""
    algorithm = "HPKE_MLKEM1024_SHA384_AES256GCM"
    ciphertext = m.hpke_seal(
        algorithm, _new_key(algorithm).public_key(), b"x" * 26
    )
    assert len(ciphertext) == 1568 + 26 + m.TAG_LEN


# --- Errors ----------------------------------------------------------------------


def test_seal_rejects_non_mlkem_key() -> None:
    """A public key that isn't ML-KEM raises TypeError."""
    ec_key = ec.generate_private_key(ec.SECP256R1()).public_key()
    with pytest.raises(TypeError):
        m.hpke_seal("HPKE_MLKEM1024_SHA384_AES256GCM", ec_key, b"x")  # type: ignore[arg-type]


def test_seal_rejects_key_for_other_kem() -> None:
    """An ML-KEM-768 public key with an ML-KEM-1024 algorithm raises ValueError."""
    key_768 = mlkem.MLKEM768PrivateKey.generate().public_key()
    with pytest.raises(ValueError, match="ML_KEM_1024"):
        m.hpke_seal("HPKE_MLKEM1024_SHA384_AES256GCM", key_768, b"x")


def test_unknown_algorithm() -> None:
    """An algorithm name that isn't in HPKE_ALGORITHMS raises ValueError."""
    key = mlkem.MLKEM1024PrivateKey.generate().public_key()
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        m.hpke_seal("HPKE_MLKEM512_SHA256_AES128GCM", key, b"x")


def test_open_rejects_short_ciphertext() -> None:
    """A ciphertext shorter than enc plus the tag raises ValueError before KMS."""
    algorithm = "HPKE_MLKEM1024_SHA384_AES256GCM"
    with pytest.raises(ValueError, match="too short"):
        m.hpke_open(
            FakeKms(_new_key(algorithm)), KEY_ARN, algorithm, b"x" * 1583
        )


@pytest.mark.parametrize("change", ["info", "ciphertext", "enc", "key"])
def test_open_detects_wrong_input(change: str) -> None:
    """Wrong info, a modified ciphertext or enc, or the wrong key raises InvalidTag."""
    algorithm = "HPKE_MLKEM768_SHA256_AES256GCM"
    private_key = _new_key(algorithm)
    ciphertext = bytearray(
        m.hpke_seal(algorithm, private_key.public_key(), b"m", b"a")
    )
    info = b"a"
    if change == "info":
        info = b"b"
    elif change == "ciphertext":
        ciphertext[-1] ^= 1
    elif change == "enc":
        ciphertext[
            0
        ] ^= 1  # implicit rejection: decapsulates to a wrong secret
    else:
        private_key = _new_key(algorithm)
    with pytest.raises(InvalidTag):
        m.hpke_open(
            FakeKms(private_key),
            KEY_ARN,
            algorithm,
            bytes(ciphertext),
            info,
        )


# --- Command line ----------------------------------------------------------------


@pytest.fixture
def fake_kms(monkeypatch: pytest.MonkeyPatch) -> FakeKms:
    """Route the CLI's KMS client to a FakeKms with a new ML-KEM-1024 key."""
    fake = FakeKms(mlkem.MLKEM1024PrivateKey.generate())
    monkeypatch.setattr(m, "_kms_client", lambda key_arn: fake)
    return fake


def _cli(*args: str) -> int:
    return m.main(list(args))


def test_cli_encrypt_and_decrypt(fake_kms: FakeKms, tmp_path: Path) -> None:
    """encrypt (with --kms-key-arn) and decrypt round-trip a file."""
    (tmp_path / "in.txt").write_bytes(b"Hello, post-quantum world!")
    (tmp_path / "info").write_bytes(b"example.com/pq-hpke-demo/v1")
    common = ["--encryption-algorithm", "HPKE_MLKEM1024_SHA384_AES256GCM"]
    common += ["--info", str(tmp_path / "info"), "--kms-key-arn", KEY_ARN]
    assert _cli("encrypt", "--plaintext", str(tmp_path / "in.txt"),
                "--ciphertext", str(tmp_path / "c.bin"), *common) == 0  # fmt: skip
    assert _cli("decrypt", "--ciphertext", str(tmp_path / "c.bin"),
                "--plaintext", str(tmp_path / "out.txt"), *common) == 0  # fmt: skip
    assert (
        tmp_path / "out.txt"
    ).read_bytes() == b"Hello, post-quantum world!"
    if os.name == "posix":
        assert (tmp_path / "out.txt").stat().st_mode & 0o777 == 0o600


def test_cli_encrypt_with_pem_public_key(
    fake_kms: FakeKms, tmp_path: Path
) -> None:
    """encrypt with --public-key produces a ciphertext that decrypt opens."""
    pem = fake_kms._key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    (tmp_path / "pub.pem").write_bytes(pem)
    (tmp_path / "in.txt").write_bytes(b"pem")
    alg = ["--encryption-algorithm", "HPKE_MLKEM1024_SHA384_AES256GCM"]
    assert _cli("encrypt", "--public-key", str(tmp_path / "pub.pem"),
                "--plaintext", str(tmp_path / "in.txt"),
                "--ciphertext", str(tmp_path / "c.bin"), *alg) == 0  # fmt: skip
    assert _cli("decrypt", "--kms-key-arn", KEY_ARN,
                "--ciphertext", str(tmp_path / "c.bin"),
                "--plaintext", str(tmp_path / "out.txt"), *alg) == 0  # fmt: skip
    assert (tmp_path / "out.txt").read_bytes() == b"pem"


def test_cli_wrong_key_spec_is_reported(
    fake_kms: FakeKms, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Decrypting with an algorithm for another key spec reports a clear error."""
    algorithm = "HPKE_MLKEM768_SHA256_AES256GCM"
    other = _new_key(algorithm)
    (tmp_path / "c.bin").write_bytes(
        m.hpke_seal(algorithm, other.public_key(), b"x")
    )
    assert _cli("decrypt", "--kms-key-arn", KEY_ARN,
                "--ciphertext", str(tmp_path / "c.bin"),
                "--plaintext", str(tmp_path / "out.txt"),
                "--encryption-algorithm", algorithm) == 1  # fmt: skip
    assert "needs an ML_KEM_768 KMS key" in capsys.readouterr().err
    assert not (tmp_path / "out.txt").exists()


def _mlkem512_spki() -> bytes:
    """Return a DER SubjectPublicKeyInfo for an ML-KEM-512 public key.

    pyca/cryptography can't create ML-KEM-512 keys, so this builds the
    structure by hand: AlgorithmIdentifier with OID 2.16.840.1.101.3.4.4.1
    and an 800-byte public key of zeros.
    """
    oid = bytes.fromhex("0609608648016503040401")
    algorithm = b"\x30" + bytes([len(oid)]) + oid
    key = b"\x03\x82\x03\x21\x00" + bytes(800)  # BIT STRING, 801 bytes
    body = algorithm + key
    return b"\x30\x82" + len(body).to_bytes(2, "big") + body


def test_cli_encrypt_rejects_mlkem512_pem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """encrypt --public-key with an ML-KEM-512 key prints a clear error."""
    pem_path = tmp_path / "mlkem512.pem"
    pem_path.write_bytes(
        b"-----BEGIN PUBLIC KEY-----\n"
        + base64.encodebytes(_mlkem512_spki())
        + b"-----END PUBLIC KEY-----\n"
    )
    (tmp_path / "in.txt").write_bytes(b"x")
    assert _cli("encrypt", "--public-key", str(pem_path),
                "--plaintext", str(tmp_path / "in.txt"),
                "--ciphertext", str(tmp_path / "c.bin"),
                "--encryption-algorithm",
                "HPKE_MLKEM768_SHA256_AES256GCM") == 1  # fmt: skip
    err = capsys.readouterr().err
    assert f"{pem_path} doesn't contain a supported public key" in err
    assert "use an ML_KEM_768 or ML_KEM_1024 public key" in err
    assert "Traceback" not in err
    assert not (tmp_path / "c.bin").exists()


@pytest.mark.parametrize("key_spec", ["ML_KEM_512", "RSA_2048"])
def test_cli_encrypt_rejects_unsupported_kms_key_spec(
    key_spec: str,
    fake_kms: FakeKms,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """encrypt --kms-key-arn names the key spec and the supported ones."""
    monkeypatch.setattr(
        fake_kms,
        "get_public_key",
        lambda KeyId: {"KeySpec": key_spec, "PublicKey": b""},
    )
    (tmp_path / "in.txt").write_bytes(b"x")
    assert _cli("encrypt", "--kms-key-arn", KEY_ARN,
                "--plaintext", str(tmp_path / "in.txt"),
                "--ciphertext", str(tmp_path / "c.bin"),
                "--encryption-algorithm",
                "HPKE_MLKEM768_SHA256_AES256GCM") == 1  # fmt: skip
    err = capsys.readouterr().err
    assert f"{KEY_ARN} has KeySpec {key_spec}" in err
    assert "supported key specs are ML_KEM_768, ML_KEM_1024" in err
    assert not (tmp_path / "c.bin").exists()


@pytest.mark.skipif(os.name != "posix", reason="Unix permissions only")
def test_cli_refuses_shared_plaintext_file(
    fake_kms: FakeKms, tmp_path: Path
) -> None:
    """decrypt won't overwrite a plaintext file that other users can read."""
    algorithm = "HPKE_MLKEM1024_SHA384_AES256GCM"
    ciphertext = m.hpke_seal(
        algorithm, fake_kms._key.public_key(), b"secret"
    )
    (tmp_path / "c.bin").write_bytes(ciphertext)
    shared = tmp_path / "shared.txt"
    shared.write_bytes(b"old")
    shared.chmod(0o644)
    assert _cli("decrypt", "--kms-key-arn", KEY_ARN,
                "--ciphertext", str(tmp_path / "c.bin"), "--plaintext", str(shared),
                "--encryption-algorithm", algorithm) == 1  # fmt: skip
    assert shared.read_bytes() == b"old"
