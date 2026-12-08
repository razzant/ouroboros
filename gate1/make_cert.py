#!/usr/bin/env python3
"""Gate 1 (P10): self-signed ECDSA P-256 door certificates, generated where the server runs.

  make_cert.py OUT_DIR NAME [NAME ...]

For every NAME it writes NAME.key.pem (PKCS#8, unencrypted, mode 0600 where the OS honours it) and
NAME.cert.pem, and prints one JSON line with the public certificate (PEM), its SHA-256 fingerprint over
the DER encoding and the two paths. The private key is never printed.

Profile = the v3 door identity of research/90-windows-peer/inbound/PLAN-INBOUND.md §2.1: subject and issuer
CN=peer.localhost, SAN DNS:peer.localhost, BasicConstraints CA:TRUE pathlen 0 (critical), KeyUsage
digitalSignature + keyCertSign (critical), ExtendedKeyUsage serverAuth, valid 2020-01-01T00:00:00Z to
2099-12-31T23:59:59Z. Every NAME gets its own key, so two certificates share names and differ in key: the
second one is the imposter / wrong certificate of the probes.
"""
import datetime as dt
import hashlib
import json
import os
import sys

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

HOST_NAME = "peer.localhost"


def make(out_dir: str, name: str) -> dict:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST_NAME)])
    cert = (x509.CertificateBuilder()
            .subject_name(subject).issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc))
            .not_valid_after(dt.datetime(2099, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(HOST_NAME)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    key_path = os.path.join(out_dir, f"{name}.key.pem")
    cert_path = os.path.join(out_dir, f"{name}.cert.pem")
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    pem = cert.public_bytes(serialization.Encoding.PEM)
    with open(cert_path, "wb") as f:
        f.write(pem)
    der = cert.public_bytes(serialization.Encoding.DER)
    return {"name": name, "cert_path": cert_path, "key_path": key_path, "cert_pem": pem.decode("ascii"),
            "sha256": hashlib.sha256(der).hexdigest(), "curve": "P-256",
            "profile": "PLAN §2.1: CN/SAN peer.localhost, CA:TRUE pathlen 0, serverAuth, 2020..2099"}


def main() -> int:
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    for name in sys.argv[2:]:
        print(json.dumps(make(out_dir, name)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
