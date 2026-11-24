# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Optional end-to-end test against a real ML-KEM KMS key.

Skipped unless KMS_PQ_HPKE_TEST_KEY_ARN names an ML-KEM KMS key that your
credentials can call kms:GetPublicKey and kms:Decapsulate on. Set
KMS_PQ_HPKE_TEST_ALGORITHM to test a ciphersuite other than the default.
"""

import os

import pytest
from botocore.exceptions import ClientError
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import mlkem

import kms_pq_hpke as m

KEY_ARN = os.environ.get("KMS_PQ_HPKE_TEST_KEY_ARN")
ALGORITHM = os.environ.get(
    "KMS_PQ_HPKE_TEST_ALGORITHM", "HPKE_MLKEM1024_SHA384_AES256GCM"
)


@pytest.mark.skipif(
    not KEY_ARN, reason="set KMS_PQ_HPKE_TEST_KEY_ARN to run"
)
def test_round_trip_with_kms() -> None:
    """Seal with the key's public key from GetPublicKey, then open with Decapsulate."""
    assert KEY_ARN is not None
    kms = m._kms_client(KEY_ARN)
    public_key = serialization.load_der_public_key(
        kms.get_public_key(KeyId=KEY_ARN)["PublicKey"]
    )
    assert isinstance(public_key, m.MlKemPublicKey)
    ciphertext = m.hpke_seal(
        ALGORITHM, public_key, b"integration", b"tests/v1"
    )
    assert m.hpke_open(
        kms, KEY_ARN, ALGORITHM, ciphertext, b"tests/v1"
    ) == (b"integration")


@pytest.mark.skipif(
    not KEY_ARN, reason="set KMS_PQ_HPKE_TEST_KEY_ARN to run"
)
def test_wrong_key_spec_with_kms() -> None:
    """A ciphertext for the other key spec fails in Decapsulate."""
    assert KEY_ARN is not None
    kms = m._kms_client(KEY_ARN)
    key_spec = kms.get_public_key(KeyId=KEY_ARN)["KeySpec"]
    other_key: mlkem.MLKEM768PrivateKey | mlkem.MLKEM1024PrivateKey
    if key_spec == "ML_KEM_1024":
        other = "HPKE_MLKEM768_SHA384_AES256GCM"
        other_key = mlkem.MLKEM768PrivateKey.generate()
    else:
        other = "HPKE_MLKEM1024_SHA384_AES256GCM"
        other_key = mlkem.MLKEM1024PrivateKey.generate()
    ciphertext = m.hpke_seal(other, other_key.public_key(), b"x")
    with pytest.raises(ClientError) as excinfo:
        m.hpke_open(kms, KEY_ARN, other, ciphertext)
    error = excinfo.value.response["Error"]
    assert error["Code"] == "InvalidCiphertextException"
