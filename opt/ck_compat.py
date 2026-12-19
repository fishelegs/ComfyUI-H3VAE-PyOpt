"""Versions with the H3 rowwise and prequantized INT8 interfaces."""

INT8_VERSIONS = ("0.2.34", "0.2.39")


def require_int8_version(version):
    if version not in INT8_VERSIONS:
        raise RuntimeError(
            f"int8_decode requires comfy-kitchen {' or '.join(INT8_VERSIONS)}; "
            f"found {version or 'not installed'}"
        )
