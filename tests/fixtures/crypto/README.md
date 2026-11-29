# Crypto compatibility fixtures

`private.pem` / `public.pem` are a **throwaway Ed25519 test key pair**, generated only to sign
`signed.halo` for the compatibility tests in `tests/crypto/` and `native/halo_crypto_test.cpp`.
They protect nothing. Never use them to sign real archives.

`encrypted.halo` uses the password defined in `tests/crypto/test_crypto_archives.py`.
