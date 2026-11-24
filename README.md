# Using ML-KEM keys to replace RSA encryption for AWS KMS

This sample shows how to replace RSA encryption (RSAES-OAEP) in [AWS Key Management Service (AWS KMS)](https://aws.amazon.com/kms/) with a quantum-resistant alternative. It implements base-mode Hybrid Public Key Encryption (HPKE) as defined in [RFC 9180](https://www.rfc-editor.org/info/rfc9180/) with the ML-KEM KEMs from [draft-ietf-hpke-pq-05](https://datatracker.ietf.org/doc/draft-ietf-hpke-pq/), using an ML-KEM key in AWS KMS.

Senders encrypt with the recipient's ML-KEM public key, either from a PEM file (without calling AWS KMS), or from `GetPublicKey`. Recipients decrypt by calling the AWS KMS `Decapsulate` API, so the ML-KEM private key stays in AWS KMS, and the application runs the HPKE key schedule and AES-GCM decryption locally.

You can use it as a command-line tool (`encrypt` and `decrypt`), or import `hpke_seal` and `hpke_open` into your own Python code. It supports `ML_KEM_768` and `ML_KEM_1024` keys and three HPKE ciphersuites. Its unit tests check it against the draft-ietf-hpke-pq-05 test vectors and need no AWS credentials. It's the companion code for the AWS Security Blog post "Using ML-KEM keys in AWS KMS to replace RSA encryption".

The ciphertext is `enc || aead_ciphertext`, the same layout that pyca/cryptography's `hpke.Suite.encrypt()` produces.

## Requirements

- Python 3.10 or later
- [boto3](https://aws.amazon.com/sdk-for-python/) 1.43.119 or later and pyca/cryptography 50.0 or later (`requirements.txt`)
- An ML-KEM KMS key (`ML_KEM_768` or `ML_KEM_1024`) in a Region where AWS KMS supports ML-KEM keys. This code doesn't create or delete KMS keys.
- For post-quantum TLS to AWS KMS, Python linked to OpenSSL 3.5 or later. To check: `python3 -c "import ssl; print(ssl.OPENSSL_VERSION)"`

## Setup

```bash
git clone https://github.com/aws-samples/sample-using-ml-kem-keys-to-replace-rsa-encryption-kms.git
cd sample-using-ml-kem-keys-to-replace-rsa-encryption-kms
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Usage

```bash
KEY_ARN=arn:aws:kms:us-east-1:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab
printf 'Hello, post-quantum world!' > message.txt
printf 'example.com/pq-hpke-demo/v1' > info.txt

# Encrypt with the key's public key (needs kms:GetPublicKey).
# Use --public-key <file.pem> instead of --kms-key-arn to encrypt without calling AWS KMS.
python3 kms_pq_hpke.py encrypt --kms-key-arn $KEY_ARN \
    --plaintext message.txt --ciphertext message.hpke \
    --encryption-algorithm HPKE_MLKEM1024_SHA384_AES256GCM --info info.txt

# Decrypt (needs kms:Decapsulate).
python3 kms_pq_hpke.py decrypt --kms-key-arn $KEY_ARN \
    --ciphertext message.hpke --plaintext decrypted.txt \
    --encryption-algorithm HPKE_MLKEM1024_SHA384_AES256GCM --info info.txt
```

| Ciphersuite (`--encryption-algorithm`) | KMS key spec |
|---|---|
| `HPKE_MLKEM1024_SHA384_AES256GCM` | `ML_KEM_1024` |
| `HPKE_MLKEM768_SHA384_AES256GCM` | `ML_KEM_768` |
| `HPKE_MLKEM768_SHA256_AES256GCM` | `ML_KEM_768` |

Decryption needs the same ciphersuite and `info` bytes that were used to encrypt; store the ciphersuite name with each ciphertext. The AWS Region comes from the key ARN. `decrypt` writes the plaintext with owner-only permissions (600) and refuses to overwrite an existing file that other users can access. Run `python3 kms_pq_hpke.py --help` for all options.

## Tests

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest
```

The unit tests need no AWS credentials. They check the code against the draft-ietf-hpke-pq-05 test vectors in `tests/test-vectors-pq.json` (ML-KEM-768/HKDF-SHA256/AES-128-GCM and ML-KEM-1024/HKDF-SHA384/AES-256-GCM): the `suite_id`, the key schedule, decapsulation, and decryption. The vectors' private keys can't be imported into AWS KMS, so a fake KMS client decapsulates locally with them, and `hpke_open` runs unchanged. The tests also cover round trips for all three ciphersuites, interoperability with pyca/cryptography's HPKE, error handling, and the command line.

To also run an end-to-end test against a real ML-KEM KMS key:

```bash
KMS_PQ_HPKE_TEST_KEY_ARN=$KEY_ARN python3 -m pytest tests/test_kms_integration.py
```

## Security

- Before encrypting, make sure the public key belongs to the intended recipient, for example by obtaining it through a trusted channel or comparing its fingerprint to a trusted value.
- Base mode doesn't authenticate the sender: anyone with the public key can create a ciphertext. If the recipient needs to know who sent a message, use PSK mode or a digital signature.
- Follow least privilege: senders need only the public key, which you can distribute or let them get with `kms:GetPublicKey`, and only the recipient needs `kms:Decapsulate`.
- draft-ietf-hpke-pq is not yet a final RFC. Store the ciphersuite name with each ciphertext so that you can migrate if the final standard changes.
- `hpke_open` implements the RFC 9180 key schedule itself (`_key_schedule_base` and its helpers), using only the HMAC and HKDF primitives from pyca/cryptography. The unit tests check it against the draft-ietf-hpke-pq-05 test vectors and pyca/cryptography's own HPKE decryption.

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file. The test vectors are licensed under the Revised BSD License; see [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
