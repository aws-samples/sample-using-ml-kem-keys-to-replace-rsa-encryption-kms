# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

r"""PQ-HPKE encryption and decryption with ML-KEM keys in AWS KMS.

Sample code for the AWS Security Blog post "Using ML-KEM keys in AWS KMS
to replace RSA encryption".

PQ-HPKE (RFC 9180 Base mode with the ML-KEM KEMs from
draft-ietf-hpke-pq-05) using an ML-KEM key pair in AWS KMS.

  hpke_seal  runs on the sender with only the ML-KEM public key and
             uses the HPKE implementation in pyca/cryptography.
  hpke_open  calls KMS Decapsulate to recover the shared secret, so the
             ML-KEM private key never leaves AWS KMS, then runs the
             RFC 9180 key schedule and AEAD decryption locally.

The ciphertext format is enc || aead_ciphertext, the same format
produced by cryptography's hpke.Suite.encrypt(). As RFC 9180 Section 8.1
recommends for single-shot use, context goes in info and the AEAD
associated data is always empty. If another HPKE library seals a message
for hpke_open, it must also use empty associated data.

Requires: Python 3.10+, boto3 >= 1.43.119 (KMS ML-KEM APIs), and
cryptography >= 50.0 (ML-KEM and HPKE support). For post-quantum TLS to
AWS KMS, Python must be linked to OpenSSL 3.5 or later. To check, run:
  python3 -c "import ssl; print(ssl.OPENSSL_VERSION)"

Usage:

  python3 -m pip install -r requirements.txt

  Encrypt with a PEM-encoded ML-KEM public key (no call to AWS KMS):
    python3 kms_pq_hpke.py encrypt --public-key <public-key.pem> \
        --plaintext <in-file> --ciphertext <out-file> \
        --encryption-algorithm <algorithm> [--info <info-file>]

  Encrypt with the public key of an ML-KEM KMS key
  (needs kms:GetPublicKey):
    python3 kms_pq_hpke.py encrypt --kms-key-arn <key-arn> \
        --plaintext <in-file> --ciphertext <out-file> \
        --encryption-algorithm <algorithm> [--info <info-file>]

  Decrypt with an ML-KEM KMS key (needs kms:Decapsulate):
    python3 kms_pq_hpke.py decrypt --kms-key-arn <key-arn> \
        --ciphertext <in-file> --plaintext <out-file> \
        --encryption-algorithm <algorithm> [--info <info-file>]

  <algorithm> is one of the following:
    HPKE_MLKEM1024_SHA384_AES256GCM   (requires an ML_KEM_1024 KMS key)
    HPKE_MLKEM768_SHA384_AES256GCM    (requires an ML_KEM_768 KMS key)
    HPKE_MLKEM768_SHA256_AES256GCM    (requires an ML_KEM_768 KMS key)

  Decryption needs the same algorithm and info bytes that were used to
  encrypt. The info file is read as raw bytes, including any trailing
  newline. The AWS Region is taken from the key ARN. This code doesn't
  create or delete KMS keys; manage your ML-KEM keys separately.

  decrypt creates the plaintext file with owner-only permissions (600).
  On macOS and Linux, it refuses to write to an existing file that other
  users can access.

  To use the functions in your own code, import this module and call
  hpke_seal() on the sender and hpke_open() on the recipient with the
  same algorithm and info value.

Security notes:

  * Before calling hpke_seal, the sender must verify that the public key
    belongs to the intended recipient. hpke_seal encrypts to whatever
    key it's given, so a substituted key lets an attacker read the
    message.
  * Base mode doesn't authenticate the sender: anyone with the public
    key can create a ciphertext. If the recipient needs to know who sent
    a message, use PSK mode or sign the message.
  * Python can't reliably erase secrets from memory. The shared secret
    and the derived AES key remain in memory until they are garbage
    collected. If you need stronger guarantees, use an implementation
    that zeroizes key material.
  * draft-ietf-hpke-pq is not yet a final RFC. Store the algorithm name
    with each ciphertext so that you can migrate if the final standard
    changes.
"""

import argparse
import os
import struct
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from cryptography.exceptions import InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, hmac, hpke, serialization
from cryptography.hazmat.primitives.asymmetric import mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

if TYPE_CHECKING:  # Type hints; checking needs boto3-stubs[kms].
    from mypy_boto3_kms import KMSClient
else:
    KMSClient = Any

__all__ = ["HPKE_ALGORITHMS", "hpke_open", "hpke_seal", "main"]

MlKemPublicKey = mlkem.MLKEM768PublicKey | mlkem.MLKEM1024PublicKey


class Kem(NamedTuple):
    """HPKE parameters of an ML-KEM KEM."""

    id: int  # 2-byte identifier for KEM
    key_spec: str  # matching AWS KMS key spec
    public_key_len: int  # raw public key length in bytes; Npk in RFC 9180


class Kdf(NamedTuple):
    """HPKE parameters of a KDF."""

    id: int  # 2-byte identifier for KDF
    hash: hashes.HashAlgorithm


class Aead(NamedTuple):
    """HPKE parameters of an AEAD."""

    id: int  # 2-byte identifier for AEAD
    key_len: int  # key length in bytes; Nk in RFC 9180


class Suite(NamedTuple):
    """The KEM, KDF, and AEAD of one HPKE ciphersuite."""

    kem: hpke.KEM
    kdf: hpke.KDF
    aead: hpke.AEAD


# HPKE algorithm identifiers: draft-ietf-hpke-pq Table 2, RFC 9180
# Tables 3 and 5. Each entry maps an ML-KEM KEM to its 2-byte HPKE
# identifier, the matching AWS KMS key spec, and its raw public key
# length (Npk), which hpke_seal checks.
KEMS = {
    hpke.KEM.MLKEM768: Kem(0x0041, "ML_KEM_768", 1184),
    hpke.KEM.MLKEM1024: Kem(0x0042, "ML_KEM_1024", 1568),
}
# Each entry maps an HKDF variant to its 2-byte HPKE identifier and the
# hash function that the key schedule uses.
KDFS = {
    hpke.KDF.HKDF_SHA256: Kdf(0x0001, hashes.SHA256()),
    hpke.KDF.HKDF_SHA384: Kdf(0x0002, hashes.SHA384()),
}
# Each entry maps an AES-GCM variant to its 2-byte HPKE identifier and
# key length (Nk). hpke_open always decrypts with pyca's AESGCM class,
# so ChaCha20Poly1305 isn't listed.
AEADS = {
    hpke.AEAD.AES_128_GCM: Aead(0x0001, 16),
    hpke.AEAD.AES_256_GCM: Aead(0x0002, 32),
}
# Same for both AES256GCM and AES128GCM.
NONCE_LEN = 12  # AES-GCM nonce length; Nn in RFC 9180
TAG_LEN = 16  # AES-GCM tag length; Nt in RFC 9180

# Supported HPKE ciphersuites, by the name passed to
# --encryption-algorithm. pyca/cryptography doesn't support ML-KEM-512,
# so ML_KEM_512 keys aren't supported.
HPKE_ALGORITHMS = {
    "HPKE_MLKEM1024_SHA384_AES256GCM": Suite(
        hpke.KEM.MLKEM1024, hpke.KDF.HKDF_SHA384, hpke.AEAD.AES_256_GCM
    ),
    "HPKE_MLKEM768_SHA384_AES256GCM": Suite(
        hpke.KEM.MLKEM768, hpke.KDF.HKDF_SHA384, hpke.AEAD.AES_256_GCM
    ),
    "HPKE_MLKEM768_SHA256_AES256GCM": Suite(
        hpke.KEM.MLKEM768, hpke.KDF.HKDF_SHA256, hpke.AEAD.AES_256_GCM
    ),
}


def _get_suite(algorithm: str) -> Suite:
    """Return the Suite (KEM, KDF, AEAD) for an algorithm name."""
    if algorithm not in HPKE_ALGORITHMS:
        raise ValueError(
            f"Unsupported algorithm {algorithm}; see HPKE_ALGORITHMS"
        )
    return HPKE_ALGORITHMS[algorithm]


def hpke_seal(
    algorithm: str,
    public_key: MlKemPublicKey,
    plaintext: bytes,
    info: bytes = b"",
) -> bytes:
    """Encrypt plaintext to the holder of an ML-KEM private key.

    Implements single-shot Seal<MODE> with MODE = Base (RFC 9180,
    Section 6.1) and the ML-KEM KEM from draft-ietf-hpke-pq, Section 3,
    using pyca/cryptography. Needs only the public key, so it runs
    anywhere without calling AWS KMS. Returns enc || ct.
    """
    suite = _get_suite(algorithm)
    kem = KEMS[suite.kem]
    if not isinstance(public_key, MlKemPublicKey):
        raise TypeError("The public key is not an ML-KEM public key")
    if len(public_key.public_bytes_raw()) != kem.public_key_len:
        raise ValueError(
            f"{algorithm} needs an {kem.key_spec} public key "
            f"({kem.public_key_len} bytes)"
        )
    # Optional info binds the ciphertext to its purpose; hpke_open must
    # use the same value.
    return hpke.Suite(*suite).encrypt(plaintext, public_key, info=info)


def hpke_open(
    kms: KMSClient,
    key_id: str,
    algorithm: str,
    ciphertext: bytes,
    info: bytes = b"",
) -> bytes:
    """Decrypt an hpke_seal ciphertext with KMS Decapsulate.

    Implements single-shot Open<MODE> with MODE = Base (RFC 9180,
    Section 6.1). AWS KMS performs the KEM's Decap (draft-ietf-hpke-pq,
    Section 3); this function runs the key schedule and the AEAD
    decryption.

    Raises cryptography.exceptions.InvalidTag if the ciphertext or the
    info value is wrong, or if the KMS key is a different key with the
    same key spec. Raises botocore.exceptions.ClientError if Decapsulate
    fails, for example InvalidCiphertextException when the key spec
    doesn't match the algorithm. Raises ValueError for an unsupported
    algorithm or a ciphertext that is too short.
    """
    suite = _get_suite(algorithm)
    enc_len = suite.kem.enc_length()
    if len(ciphertext) < enc_len + TAG_LEN:
        raise ValueError(f"The ciphertext is too short for {algorithm}")
    enc, aead_ciphertext = ciphertext[:enc_len], ciphertext[enc_len:]

    # The ML-KEM private key stays in AWS KMS. Only the 32-byte shared
    # secret is returned to the caller. Decapsulate rejects an enc whose
    # length doesn't match the key spec, so a key that doesn't match the
    # algorithm fails here.
    shared_secret = kms.decapsulate(
        KeyId=key_id,
        EncapsulationAlgorithm="ML_KEM",
        SharedSecretCiphertextBlob=enc,
    )["SharedSecret"]

    key, base_nonce = _key_schedule_base(suite, shared_secret, info)
    # Single-shot HPKE (RFC 9180, Section 6) seals one message per
    # encapsulation, so its sequence number is 0 and the AES-GCM nonce
    # is base_nonce itself.
    return AESGCM(key).decrypt(base_nonce, aead_ciphertext, None)


# --- RFC 9180 key schedule (Sections 4 and 5.1), Base mode ------------


def _suite_id(suite: Suite) -> bytes:
    """Return suite_id: "HPKE" || kem_id || kdf_id || aead_id.

    Defined in RFC 9180, Section 5.1.
    """
    return b"HPKE" + struct.pack(
        ">HHH", KEMS[suite.kem].id, KDFS[suite.kdf].id, AEADS[suite.aead].id
    )


def _labeled_extract(
    suite: Suite, salt: bytes, label: bytes, ikm: bytes
) -> bytes:
    """LabeledExtract: HKDF-Extract with the HPKE label prefix.

    Defined in RFC 9180, Section 4.
    """
    hash_alg = KDFS[suite.kdf].hash
    h = hmac.HMAC(salt or b"\x00" * hash_alg.digest_size, hash_alg)
    h.update(b"HPKE-v1" + _suite_id(suite) + label + ikm)
    return h.finalize()


def _labeled_expand(
    suite: Suite, prk: bytes, label: bytes, info: bytes, length: int
) -> bytes:
    """LabeledExpand: HKDF-Expand with the HPKE label prefix.

    Defined in RFC 9180, Section 4.
    """
    labeled_info = (
        struct.pack(">H", length)
        + b"HPKE-v1"
        + _suite_id(suite)
        + label
        + info
    )
    return HKDFExpand(KDFS[suite.kdf].hash, length, labeled_info).derive(
        prk
    )


def _key_schedule_base(
    suite: Suite, shared_secret: bytes, info: bytes
) -> tuple[bytes, bytes]:
    """Derive the AEAD key and base_nonce (RFC 9180, Section 5.1).

    Implements KeySchedule with mode_base (Table 1 in RFC 9180) and an
    empty psk and psk_id. The exporter secret isn't derived, because
    single-shot encryption doesn't use it.
    """
    mode_base = b"\x00"  # mode_base, RFC 9180, Table 1
    psk_id_hash = _labeled_extract(suite, b"", b"psk_id_hash", b"")
    info_hash = _labeled_extract(suite, b"", b"info_hash", info)
    key_schedule_context = mode_base + psk_id_hash + info_hash
    secret = _labeled_extract(suite, shared_secret, b"secret", b"")
    key = _labeled_expand(
        suite,
        secret,
        b"key",
        key_schedule_context,
        AEADS[suite.aead].key_len,
    )
    base_nonce = _labeled_expand(
        suite, secret, b"base_nonce", key_schedule_context, NONCE_LEN
    )
    return key, base_nonce


# --- Command line -----------------------------------------------------


def _kms_client(key_arn: str) -> KMSClient:
    """Return a KMS client for the AWS Region in a KMS key ARN."""
    parts = key_arn.split(":")
    if (
        len(parts) < 6
        or parts[0] != "arn"
        or parts[2] != "kms"
        or not parts[3]
    ):
        raise ValueError(f"{key_arn} is not a KMS key ARN")
    return boto3.client("kms", region_name=parts[3])


def _read(path: str) -> bytes:
    """Return the contents of a file as bytes."""
    with open(path, "rb") as f:
        return f.read()


def _write(path: str, data: bytes) -> None:
    """Write data to a file, creating or overwriting it."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _write_private(path: str, data: bytes) -> None:
    """Write data to a file that only its owner can access.

    A new file is created with mode 600. An existing file that other
    users can access is left unchanged (not truncated) and raises
    ValueError.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "wb") as f:
        if os.name == "posix" and os.fstat(fd).st_mode & 0o077:
            raise ValueError(
                f"{path} is accessible by other users; restrict it to "
                "its owner (chmod 600) or choose a new file"
            )
        f.truncate()
        f.write(data)


def _encrypt(args: argparse.Namespace) -> None:
    """Run encrypt: load the public key, then call hpke_seal."""
    key_specs = [
        kem.key_spec
        for kem in sorted(KEMS.values(), key=lambda k: k.public_key_len)
    ]
    if args.public_key:
        try:
            public_key = serialization.load_pem_public_key(
                _read(args.public_key)
            )
        except UnsupportedAlgorithm as e:
            raise ValueError(
                f"{args.public_key} doesn't contain a supported public "
                f"key ({e}); use an {' or '.join(key_specs)} public key"
            ) from e
    else:
        kms = _kms_client(args.kms_key_arn)
        response = kms.get_public_key(KeyId=args.kms_key_arn)
        if response["KeySpec"] not in key_specs:
            raise ValueError(
                f"{args.kms_key_arn} has KeySpec {response['KeySpec']}; "
                f"supported key specs are {', '.join(key_specs)}"
            )
        public_key = serialization.load_der_public_key(
            response["PublicKey"]
        )
    if not isinstance(public_key, MlKemPublicKey):
        raise TypeError("The public key is not an ML-KEM public key")
    info = _read(args.info) if args.info else b""
    plaintext = _read(args.plaintext)
    ciphertext = hpke_seal(
        args.encryption_algorithm, public_key, plaintext, info
    )
    _write(args.ciphertext, ciphertext)


def _decrypt(args: argparse.Namespace) -> None:
    """Run decrypt: call hpke_open and write the plaintext privately."""
    info = _read(args.info) if args.info else b""
    kms = _kms_client(args.kms_key_arn)
    try:
        ciphertext = _read(args.ciphertext)
        plaintext = hpke_open(
            kms,
            args.kms_key_arn,
            args.encryption_algorithm,
            ciphertext,
            info,
        )
    except ClientError as e:
        if e.response["Error"]["Code"] == "InvalidCiphertextException":
            kem = KEMS[HPKE_ALGORITHMS[args.encryption_algorithm].kem]
            raise ValueError(
                f"{args.encryption_algorithm} needs an {kem.key_spec} "
                f"KMS key: {e.response['Error']['Message']}"
            ) from e
        raise
    except InvalidTag:
        raise ValueError(
            "Decryption failed: the ciphertext, info, algorithm, or KMS "
            "key is wrong, or the ciphertext was modified"
        ) from None
    _write_private(args.plaintext, plaintext)


def main(argv: list[str] | None = None) -> int:
    """Run the encrypt or decrypt command and return the exit status."""
    parser = argparse.ArgumentParser(
        description="PQ-HPKE encryption with ML-KEM keys in AWS KMS"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    enc = commands.add_parser(
        "encrypt", help="encrypt a file with an ML-KEM public key"
    )
    key = enc.add_mutually_exclusive_group(required=True)
    key.add_argument(
        "--public-key",
        metavar="PEM_FILE",
        help="PEM file with the recipient's ML-KEM public key",
    )
    key.add_argument(
        "--kms-key-arn", help="ARN of the recipient's ML-KEM KMS key"
    )
    enc.add_argument(
        "--plaintext", required=True, metavar="FILE", help="file to encrypt"
    )
    enc.add_argument(
        "--ciphertext", required=True, metavar="FILE", help="output file"
    )

    dec = commands.add_parser(
        "decrypt", help="decrypt a file with an ML-KEM KMS key"
    )
    dec.add_argument(
        "--kms-key-arn", required=True, help="ARN of the ML-KEM KMS key"
    )
    dec.add_argument(
        "--ciphertext",
        required=True,
        metavar="FILE",
        help="file to decrypt",
    )
    dec.add_argument(
        "--plaintext",
        required=True,
        metavar="FILE",
        help="output file (owner-only permissions)",
    )

    for p in (enc, dec):
        p.add_argument(
            "--encryption-algorithm", required=True, choices=HPKE_ALGORITHMS
        )
        p.add_argument(
            "--info",
            metavar="FILE",
            help=(
                "file whose bytes are the HPKE info value (default: empty)"
            ),
        )

    args = parser.parse_args(argv)
    try:
        (_encrypt if args.command == "encrypt" else _decrypt)(args)
    except (
        ValueError,
        TypeError,
        OSError,
        ClientError,
        BotoCoreError,
    ) as e:
        print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
