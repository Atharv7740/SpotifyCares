# The judge lives in src/ so the web deploy bundles it (Vercel left eval/ out of the
# function, which made /api/judge fail with ModuleNotFoundError). Kept here so the
# eval scripts can keep importing `from eval.judge import judge`.
from src.judge import judge  # noqa: F401
