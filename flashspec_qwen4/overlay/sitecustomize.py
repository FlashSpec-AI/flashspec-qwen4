"""Serving workers only; fail closed if installation fails."""
import os

if os.environ.get("FLASHSPEC_OVERLAY") == "1":
    try:
        from flashspec_qwen4.fp8_guard import install
        install()
    except BaseException as exc:
        raise SystemExit("FlashSpec overlay failed") from exc
