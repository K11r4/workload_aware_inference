"""Run the four original expression checks against one installed configuration."""
import asyncio
import json

from lib.load_generators.backend import VLLMBackend
from lib.runner import arguments, settings_for
from .quality import quality_probe


async def measure(settings, destination):
    destination.mkdir(parents=True, exist_ok=False)
    backend = VLLMBackend(settings.base_url, settings.model)
    try:
        await backend.health()
        result = await quality_probe(backend)
        (destination / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        await backend.close()


if __name__ == "__main__":
    args = arguments(__doc__, quality=True).parse_args()
    result = asyncio.run(measure(settings_for(args), args.out))
    print(json.dumps(result, indent=2))
