import asyncio
from viam.module.module import Module
from models.wave_detector import WaveDetector

print("hello here")
if __name__ == '__main__':
    print("here in __main__")
    asyncio.run(Module.run_from_registry())
